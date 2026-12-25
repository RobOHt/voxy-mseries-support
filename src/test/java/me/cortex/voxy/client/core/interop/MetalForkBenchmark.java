package me.cortex.voxy.client.core.interop;

import me.cortex.voxy.client.core.gpu.*;
import me.cortex.voxy.client.core.metal.*;
import me.cortex.voxy.client.core.rendering.util.HiZBuffer;
import me.cortex.voxy.tools.ShaderCompilerSmokeTest;
import org.joml.Matrix4f;
import org.lwjgl.system.MemoryUtil;

import java.nio.file.Path;
import java.util.*;

import static org.lwjgl.opengl.GL11C.GL_RGBA8;
import static org.lwjgl.opengl.GL30C.GL_DEPTH_COMPONENT32F;
import static org.lwjgl.opengl.GL30C.GL_R32F;

/**
 * Reproducible on-device Apple Silicon A/B benchmark comparing upstream
 * {@code srjefers/voxy-mseries-support@c9707bd} Metal paths against this
 * fork's optimized Metal 3.0 paths on the exact same GPU.
 *
 * <p>Every GPU A/B pair is interleaved inside the same iteration loop after
 * a GPU clock-stabilization warmup so Apple Silicon DVFS cannot skew one
 * side relative to the other.
 *
 * <p>Run with:
 * <pre>{@code
 * ./gradlew benchMetalFork --console=plain
 * }</pre>
 */
public final class MetalForkBenchmark {

    private static final int W = 1920;
    private static final int H = 1080;

    private static final String ICB_BENCH_VS = """
            #version 460 core
            layout(binding = 0, std430) readonly buffer QuadMeta {
                vec4 offsetAndColor[];
            };
            layout(location = 0) out vec4 vColor;
            layout(location = 1) out vec2 vUv;
            void main() {
                uint bi = uint(gl_BaseInstance);
                vec4 pos = offsetAndColor[bi * 2u];
                vColor = offsetAndColor[bi * 2u + 1u];
                uint vid = uint(gl_VertexID) & 3u;
                vec2 corner = vec2((vid & 1u) != 0u ? 1.0 : 0.0, (vid & 2u) != 0u ? 1.0 : 0.0);
                vUv = corner;
                gl_Position = vec4(pos.xy + corner * pos.z, 0.5, 1.0);
            }
            """;

    private static final String ICB_BENCH_FS = """
            #version 460 core
            layout(binding = 0) uniform sampler2D uAtlas;
            layout(binding = 2) uniform sampler2D uBound;
            layout(location = 0) in vec4 vColor;
            layout(location = 1) in vec2 vUv;
            layout(location = 0) out vec4 outColor;
            void main() {
                float boundD = texelFetch(uBound, ivec2(gl_FragCoord.xy), 0).r;
                if (gl_FragCoord.z < boundD) discard;
                vec4 tex = textureLod(uAtlas, vUv, 0.0);
                if (tex.a < 0.1) discard;
                outColor = vColor * tex;
            }
            """;

    private static final String COMPUTE_WORK_GLSL = """
            #version 460 core
            layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
            layout(binding = 0, std430) buffer Out { uint data[]; };
            void main() {
                uint idx = gl_GlobalInvocationID.x;
                uint v = data[idx];
                for (uint i = 0u; i < 64u; i++) {
                    v = (v * 1664525u + 1013904223u) ^ (v >> 13u);
                }
                data[idx] = v;
            }
            """;

    private static final String MSL_DEPTH_FILL_V = """
            #include <metal_stdlib>
            using namespace metal;
            struct VOut { float4 pos [[position]]; };
            vertex VOut main0(uint vid [[vertex_id]]) {
                float2 p = float2((vid & 1u) * 2.0f, (vid & 2u) * 2.0f);
                VOut o; o.pos = float4(p * 2.0f - 1.0f, 0.0f, 1.0f); return o;
            }
            """;

    private static final String MSL_DEPTH_FILL_F = """
            #include <metal_stdlib>
            using namespace metal;
            struct VOut { float4 pos [[position]]; };
            struct FOut { float depth [[depth(any)]]; };
            fragment FOut main0(VOut in [[stage_in]]) {
                FOut o;
                o.depth = (in.pos.x < 960.0f) ? 0.35f : 0.85f;
                return o;
            }
            """;

    private static final String MSL_BOUND_R32F_F = """
            #include <metal_stdlib>
            using namespace metal;
            struct VOut { float4 pos [[position]]; };
            struct FOut { float outBound [[color(0)]]; float depth [[depth(any)]]; };
            fragment FOut main0(VOut in [[stage_in]]) {
                FOut o;
                float d = (in.pos.x < 960.0f) ? 0.99f : 0.0f;
                o.depth = d;
                o.outBound = d;
                return o;
            }
            """;

    private static final String MSL_BOUND_DEPTH_F = """
            #include <metal_stdlib>
            using namespace metal;
            struct VOut { float4 pos [[position]]; };
            struct FOut { float depth [[depth(any)]]; };
            fragment FOut main0(VOut in [[stage_in]]) {
                FOut o;
                o.depth = (in.pos.x < 960.0f) ? 0.99f : 0.0f;
                return o;
            }
            """;

    private static double median(double[] vals) {
        double[] copy = vals.clone();
        Arrays.sort(copy);
        int n = copy.length;
        return (n & 1) == 1 ? copy[n / 2] : 0.5 * (copy[n / 2 - 1] + copy[n / 2]);
    }

    private static void busySpinNs(long durationNs) {
        long end = System.nanoTime() + durationNs;
        while (System.nanoTime() < end) {
            Thread.onSpinWait();
        }
    }

    /** Burns ~80 ms of compute so Apple Silicon GPU clocks lock at peak frequency. */
    private static void warmupGpuClocks(MetalRenderBackend gpu) {
        IGpuPipeline p = gpu.createComputePipeline(new ComputePipelineDesc(
                COMPUTE_WORK_GLSL, Map.of(), null, null, 64, 1, 1, "Bench.Warmup"));
        MetalBuffer buf = (MetalBuffer) gpu.createBuffer(65536 * 4L).zero();
        try {
            long end = System.nanoTime() + 120_000_000L;
            while (System.nanoTime() < end) {
                try (ComputeEncoder ce = gpu.beginComputePass()) {
                    ce.setPipeline(p); ce.setBuffer(0, buf, 0);
                    for (int k = 0; k < 8; k++) ce.dispatch(1024, 1, 1);
                }
                gpu.waitAsyncTimed(gpu.submitAsync());
            }
        } finally {
            buf.free(); p.close();
        }
    }

    public static void main(String[] args) throws Exception {
        var expand = ShaderCompilerSmokeTest.class.getDeclaredMethod("expandImports", Path.class, Path.class);
        expand.setAccessible(true);
        Path assets = Path.of("src/main/resources").toAbsolutePath();

        MetalRenderBackend gpu = new MetalRenderBackend();
        RenderBackendFactory.set(gpu);
        try {
            System.out.println("========================================================================");
            System.out.println(" Voxy Apple Silicon Metal Fork — Controlled Hardware A/B Benchmarks");
            System.out.println(" Resolution: " + W + "x" + H + " | OS: " + System.getProperty("os.name")
                    + " " + System.getProperty("os.version") + " (" + System.getProperty("os.arch") + ")");
            System.out.println("========================================================================");

            warmupGpuClocks(gpu);
            benchDrawSubmission(gpu);
            benchHiZ(gpu);
            benchChunkBoundMask(gpu);
            benchQuadsFragment(gpu, expand, assets);
            benchIrisDepthZeroBlit(gpu);
            benchPrefixSum(gpu, expand, assets);
            benchFramePipelining(gpu);

            System.out.println("========================================================================");
            System.out.println(" BENCHMARK COMPLETE");
            System.out.println("========================================================================");
        } finally {
            gpu.submit();
        }
    }

    private static void benchDrawSubmission(MetalRenderBackend gpu) throws Exception {
        System.out.println("\n[1] Terrain Draw Submission (HOT+MDIC Compute -> Terrain Draw, Interleaved A/B)");
        try (MetalIcbTerrainDriver icb = MetalIcbTerrainDriver.tryCreate(gpu)) {
            if (icb == null) throw new AssertionError("MetalIcbTerrainDriver unavailable");

            GraphicsPipelineDesc vDesc = new GraphicsPipelineDesc(
                    ICB_BENCH_VS, ICB_BENCH_FS, Map.of(), null, null, null, null,
                    new int[]{GL_RGBA8}, VertexLayout.EMPTY, PipelineState.DEFAULT, "Bench.Draw");
            IGpuPipeline icbPipe = MetalIcbTerrainDriver.tryCreateIcbPipeline(gpu, vDesc);
            IGpuPipeline dirPipe = gpu.createGraphicsPipeline(vDesc);
            IGpuPipeline compPipe = gpu.createComputePipeline(new ComputePipelineDesc(
                    COMPUTE_WORK_GLSL, Map.of(), null, null, 64, 1, 1, "Bench.Prepass"));

            MetalBuffer compBuf = (MetalBuffer) gpu.createBuffer(65536 * 4L).zero();
            MetalBuffer quadMeta = (MetalBuffer) gpu.createBuffer(4 * 32L);
            for (int i = 0; i < 4; i++) {
                long o = i * 32L;
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 0, -0.5f + 0.25f * i);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 4, -0.5f);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 8, 0.2f);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 12, 0f);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 16, 0.2f * (i + 1));
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 20, 0.8f);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 24, 0.4f);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 28, 1.0f);
            }
            MetalBuffer idxBuf = (MetalBuffer) gpu.createBuffer(12);
            short[] idx = {0, 1, 2, 2, 1, 3};
            for (int i = 0; i < 6; i++) MemoryUtil.memPutShort(idxBuf.getContentsPtr() + i * 2L, idx[i]);

            MetalBuffer drawCounts = (MetalBuffer) gpu.createBuffer(32).zero();
            MetalTexture atlas = (MetalTexture) gpu.createTexture();
            atlas.storeUploadable(GL_RGBA8, 1, 2, 2);
            long wBuf = MemoryUtil.nmemAlloc(16);
            for (int i = 0; i < 4; i++) MemoryUtil.memPutInt(wBuf + i * 4L, 0xFFFFFFFF);
            atlas.uploadSubImage2D(0, 0, 0, 2, 2, 0x1908, 0x1401, wBuf);
            MemoryUtil.nmemFree(wBuf);

            IGpuTexture boundR32f = gpu.createTexture().store(GL_R32F, 1, 64, 64);
            IGpuTexture target = gpu.createTexture().store(GL_RGBA8, 1, 64, 64);
            IGpuSampler samp = gpu.createSampler(SamplerDesc.builder()
                    .filter(SamplerDesc.Filter.NEAREST, SamplerDesc.Filter.NEAREST)
                    .mipFilter(SamplerDesc.MipFilter.NOT_MIPMAPPED)
                    .wrap(SamplerDesc.Wrap.CLAMP_TO_EDGE, SamplerDesc.Wrap.CLAMP_TO_EDGE).build());
            try {
                try (RenderEncoder clr = gpu.beginRenderPass(RenderPassDesc.builder(64, 64)
                        .clearColor(boundR32f, 0f, 0f, 0f, 0f).build())) {}
                gpu.submit();

                final int WARMUP = 6, ITERS = 25;
                String batchLabel = "0".equals(System.getenv("VOXY_METAL_DIRECT_DRAW"))
                        ? "c9707bd IndirectBatch" : "Fork DirectBatch(ICB=0)";

                for (int n : new int[]{3_500, 10_000, 20_000}) {
                    MetalBuffer cmds = (MetalBuffer) gpu.createBuffer((long) n * 20L);
                    for (int i = 0; i < n; i++) {
                        long o = (long) i * 20L;
                        MemoryUtil.memPutInt(cmds.getContentsPtr() + o + 0, 6);
                        MemoryUtil.memPutInt(cmds.getContentsPtr() + o + 4, 1);
                        MemoryUtil.memPutInt(cmds.getContentsPtr() + o + 8, 0);
                        MemoryUtil.memPutInt(cmds.getContentsPtr() + o + 12, 0);
                        MemoryUtil.memPutInt(cmds.getContentsPtr() + o + 16, i & 3);
                    }
                    MemoryUtil.memPutInt(drawCounts.getContentsPtr() + 12, n);
                    try {
                        double[] icbCpu = new double[ITERS], icbGpu = new double[ITERS];
                        double[] batchCpuOnly = new double[ITERS], batchCpuWait2 = new double[ITERS], batchGpu = new double[ITERS];

                        for (int it = -WARMUP; it < ITERS; it++) {
                            // Interleaved A: GPU-driven Metal 3.0 ICB (1 CB, 0 mid-frame waits)
                            long t0 = System.nanoTime();
                            try (ComputeEncoder ce = gpu.beginComputePass()) {
                                ce.setPipeline(compPipe); ce.setBuffer(0, compBuf, 0); ce.dispatch(512, 1, 1);
                            }
                            icb.encodeAllSlices(gpu, cmds, drawCounts, idxBuf, 0, n, 0, 0, 0, 0);
                            try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(64, 64)
                                    .clearColor(target, 0, 0, 0, 1).build())) {
                                enc.setPipeline(icbPipe); enc.setViewport(0, 0, 64, 64, 0, 1);
                                enc.setBuffer(0, quadMeta, 0);
                                icb.executeSlice((MetalRenderEncoder) enc, MetalIcbTerrainDriver.SLICE_OPAQUE,
                                        atlas, samp, null, null, boundR32f, samp, idxBuf);
                            }
                            long cbA = gpu.submitAsync();
                            double cA = (System.nanoTime() - t0) / 1e6;
                            double gA = gpu.waitAsyncTimed(cbA);

                            // Interleaved B: Batch loop WITH mandatory WAIT #2 after compute
                            long t1 = System.nanoTime();
                            try (ComputeEncoder ce = gpu.beginComputePass()) {
                                ce.setPipeline(compPipe); ce.setBuffer(0, compBuf, 0); ce.dispatch(512, 1, 1);
                            }
                            double gB1 = gpu.waitAsyncTimed(gpu.submitAsync()); // WAIT #2
                            long tDraw0 = System.nanoTime();
                            try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(64, 64)
                                    .clearColor(target, 0, 0, 0, 1).build())) {
                                enc.setPipeline(dirPipe); enc.setViewport(0, 0, 64, 64, 0, 1);
                                enc.setBuffer(0, quadMeta, 0);
                                enc.setTexture(0, atlas); enc.setSampler(0, samp);
                                enc.setTexture(2, boundR32f); enc.setSampler(2, samp);
                                enc.bindIndexBuffer(idxBuf, RenderEncoder.INDEX_TYPE_UINT16, 0);
                                enc.drawIndexedIndirect(RenderEncoder.PRIMITIVE_TRIANGLES, cmds, 0, n, 20);
                            }
                            long cbB = gpu.submitAsync();
                            long tEnd = System.nanoTime();
                            double cBOnly = (tEnd - tDraw0) / 1e6;
                            double cBWait = (tEnd - t1) / 1e6;
                            double gB2 = gpu.waitAsyncTimed(cbB);

                            if (it >= 0) {
                                icbCpu[it] = cA; icbGpu[it] = gA;
                                batchCpuOnly[it] = cBOnly; batchCpuWait2[it] = cBWait; batchGpu[it] = gB1 + gB2;
                            }
                        }

                        System.out.printf(Locale.ROOT,
                                "  %5d draws | %-23s: CPU(draw)=%.3fms CPU(+WAIT#2)=%.3fms GPU=%.3fms%n",
                                n, batchLabel, median(batchCpuOnly), median(batchCpuWait2), median(batchGpu));
                        System.out.printf(Locale.ROOT,
                                "              | %-23s: CPU(total)=%.3fms (0 waits)   GPU=%.3fms  => CPU %.1fx faster (%.1fx incl. WAIT#2)%n",
                                "Fork Metal 3.0 ICB",
                                median(icbCpu), median(icbGpu),
                                median(batchCpuOnly) / Math.max(median(icbCpu), 1e-6),
                                median(batchCpuWait2) / Math.max(median(icbCpu), 1e-6));
                    } finally {
                        cmds.free();
                    }
                }
            } finally {
                samp.close(); target.free(); boundR32f.free(); atlas.free();
                drawCounts.free(); idxBuf.free(); quadMeta.free(); compBuf.free();
                compPipe.close(); dirPipe.close(); icbPipe.close();
            }
        }
    }

    private static void benchHiZ(MetalRenderBackend gpu) {
        System.out.println("\n[2] 1920x1080 HiZ Pyramid (Render-Pass + 8.3 MB Blit vs Zero-Blit Compute, Interleaved A/B)");
        IGpuTexture depthTex = gpu.createTexture().store(GL_DEPTH_COMPONENT32F, 1, W, H);
        IGpuBuffer depthBlitBuf = gpu.createBuffer((long) W * H * 4L);
        IGpuPipeline fillPipe = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                MSL_DEPTH_FILL_V, MSL_DEPTH_FILL_F, null, null, 0, VertexLayout.EMPTY,
                new PipelineState(new PipelineState.DepthState(true, true, PipelineState.CompareOp.ALWAYS),
                        PipelineState.BlendState.OPAQUE, PipelineState.RasterState.NO_CULL), "Bench.FillD"));
        HiZBuffer hizCompute = new HiZBuffer(GL_DEPTH_COMPONENT32F);
        HiZBuffer hizRender = new HiZBuffer(GL_DEPTH_COMPONENT32F);
        try {
            try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(W, H)
                    .depthAttachment(depthTex, 0, RenderPassDesc.LoadAction.CLEAR, RenderPassDesc.StoreAction.STORE, 1.0f).build())) {
                enc.setPipeline(fillPipe); enc.setViewport(0, 0, W, H, 0, 1);
                enc.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
            }
            gpu.submit();

            final int WARMUP = 6, ITERS = 25, BATCH = 8;
            Matrix4f vp = new Matrix4f();
            double[] compCpu = new double[ITERS], compGpu = new double[ITERS];
            double[] rendCpu = new double[ITERS], rendGpu = new double[ITERS];

            for (int it = -WARMUP; it < ITERS; it++) {
                long t0 = System.nanoTime();
                for (int b = 0; b < BATCH; b++) {
                    hizCompute.buildMipChainFromDepthTexMetal(depthTex, W, H, false, vp, 0, 0, 0);
                }
                long cbC = gpu.submitAsync();
                double cC = (System.nanoTime() - t0) / 1e6 / BATCH;
                double gC = gpu.waitAsyncTimed(cbC) / BATCH;

                long t1 = System.nanoTime();
                for (int b = 0; b < BATCH; b++) {
                    gpu.copyTextureToBuffer(depthTex, depthBlitBuf, W, H);
                    hizRender.buildMipChainFromDepthBufferMetal(depthBlitBuf, W, H, false, vp, 0, 0, 0);
                }
                long cbR = gpu.submitAsync();
                double cR = (System.nanoTime() - t1) / 1e6 / BATCH;
                double gR = gpu.waitAsyncTimed(cbR) / BATCH;

                if (it >= 0) {
                    compCpu[it] = cC; compGpu[it] = gC;
                    rendCpu[it] = cR; rendGpu[it] = gR;
                }
            }
            System.out.printf(Locale.ROOT,
                    "  Render-pass (8.3 MB blit + 10 passes): CPU=%.3fms GPU=%.3fms%n",
                    median(rendCpu), median(rendGpu));
            System.out.printf(Locale.ROOT,
                    "  Zero-blit MSL compute (2 dispatches) : CPU=%.3fms GPU=%.3fms  => CPU %.1fx faster, GPU %.2fx faster (8.3 -> 0 MB blit)%n",
                    median(compCpu), median(compGpu),
                    median(rendCpu) / Math.max(median(compCpu), 1e-6),
                    median(rendGpu) / Math.max(median(compGpu), 1e-6));
        } finally {
            hizRender.free(); hizCompute.free(); fillPipe.close(); depthBlitBuf.free(); depthTex.free();
        }
    }

    private static void benchChunkBoundMask(MetalRenderBackend gpu) {
        System.out.println("\n[3] 1920x1080 Chunk-Bound Mask Generation (c9707bd Depth+8.3MB Blit vs Zero-Blit R32F, Interleaved A/B)");
        IGpuTexture depthTex = gpu.createTexture().store(GL_DEPTH_COMPONENT32F, 1, W, H);
        IGpuTexture r32fTex = gpu.createTexture().store(GL_R32F, 1, W, H);
        IGpuBuffer ssbo = gpu.createBuffer((long) W * H * 4L);
        PipelineState depthGreater = new PipelineState(
                new PipelineState.DepthState(true, true, PipelineState.CompareOp.GREATER),
                PipelineState.BlendState.OPAQUE, PipelineState.RasterState.NO_CULL);
        IGpuPipeline pLegacy = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                MSL_DEPTH_FILL_V, MSL_BOUND_DEPTH_F, null, null, 0, VertexLayout.EMPTY, depthGreater, "Bench.BoundSSBO"));
        IGpuPipeline pR32f = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                MSL_DEPTH_FILL_V, MSL_BOUND_R32F_F, null, null, GL_R32F, VertexLayout.EMPTY, depthGreater, "Bench.BoundR32F"));
        try {
            final int WARMUP = 6, ITERS = 25, BATCH = 8;
            double[] legGpu = new double[ITERS], r32fGpu = new double[ITERS];
            for (int it = -WARMUP; it < ITERS; it++) {
                for (int b = 0; b < BATCH; b++) {
                    try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(W, H)
                            .depthAttachment(depthTex, 0, RenderPassDesc.LoadAction.CLEAR, RenderPassDesc.StoreAction.STORE, 0.0f).build())) {
                        enc.setPipeline(pLegacy); enc.setViewport(0, 0, W, H, 0, 1);
                        enc.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
                    }
                    gpu.copyTextureToBuffer(depthTex, ssbo, W, H);
                }
                double gLeg = gpu.waitAsyncTimed(gpu.submitAsync()) / BATCH;

                for (int b = 0; b < BATCH; b++) {
                    try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(W, H)
                            .clearColor(r32fTex, 0f, 0f, 0f, 0f)
                            .depthAttachment(depthTex, 0, RenderPassDesc.LoadAction.CLEAR, RenderPassDesc.StoreAction.DONT_CARE, 0.0f).build())) {
                        enc.setPipeline(pR32f); enc.setViewport(0, 0, W, H, 0, 1);
                        enc.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
                    }
                }
                double gR32f = gpu.waitAsyncTimed(gpu.submitAsync()) / BATCH;

                if (it >= 0) {
                    legGpu[it] = gLeg;
                    r32fGpu[it] = gR32f;
                }
            }
            System.out.printf(Locale.ROOT,
                    "  c9707bd (Depth STORE + 8.3 MB blit)  : GPU=%.3fms%n", median(legGpu));
            System.out.printf(Locale.ROOT,
                    "  Fork R32F (Depth DONT_CARE, 0 MB)    : GPU=%.3fms  => %.2fx faster (8.3 -> 0 MB blit)%n",
                    median(r32fGpu), median(legGpu) / Math.max(median(r32fGpu), 1e-6));
        } finally {
            pR32f.close(); pLegacy.close(); ssbo.free(); r32fTex.free(); depthTex.free();
        }
    }

    private static void benchQuadsFragment(MetalRenderBackend gpu, java.lang.reflect.Method expand, Path assets) throws Exception {
        System.out.println("\n[4] 1920x1080 Real quads.frag Shading (6x overdraw, 50% Sodium-occluded, Interleaved A/B)");
        String qvSrc = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/lod/gl46/quads3.vert"), assets);
        String qfSrc = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/lod/gl46/quads.frag"), assets);
        String upstreamQfPath = System.getenv("VOXY_BENCH_UPSTREAM_QUADS_FRAG");
        String baselineQfSrc = (upstreamQfPath != null && !upstreamQfPath.isBlank())
                ? (String) expand.invoke(null, Path.of(upstreamQfPath).toAbsolutePath(), assets)
                : qfSrc;
        String baseTag = (upstreamQfPath != null && !upstreamQfPath.isBlank()) ? "c9707bd shader" : "SSBO config";

        Map<String, String> baseDefs = new LinkedHashMap<>();
        baseDefs.put("VOXY_METAL_BI_FIX", ""); baseDefs.put("VOXY_FORCE_OPAQUE_ALPHA", "");
        baseDefs.put("VOXY_LOD_DIST_MIP", ""); baseDefs.put("VOXY_ATLAS_MAX_LOD", "3.0");
        baseDefs.put("VOXY_LOD_DIST_MIP_BIAS", "0.0"); baseDefs.put("VOXY_LOD_MIP_DISCARD", "");
        baseDefs.put("VOXY_LOD_MIP_DISCARD_ALPHA", "0.5"); baseDefs.put("VOXY_LOD_PLANT_EDGEFADE", "");
        baseDefs.put("VOXY_LOD_PLANT_EDGE_ANISO", "3.0"); baseDefs.put("VOXY_LOD_ABS_INDENT", "");
        baseDefs.put("VOXY_LOD_STEP_ALL", ""); baseDefs.put("VOXY_WLOG_TINT_FIX", "");
        baseDefs.put("USE_ENV_FOG", "");
        baseDefs.put("NO_SHADE_FACE_TINT", "1.0f"); baseDefs.put("UP_FACE_TINT", "1.0f");
        baseDefs.put("DOWN_FACE_TINT", "0.5f"); baseDefs.put("Z_AXIS_FACE_TINT", "0.8f"); baseDefs.put("X_AXIS_FACE_TINT", "0.6f");

        Map<String, String> ssboAoDefs = new LinkedHashMap<>(baseDefs);
        ssboAoDefs.put("VOXY_METAL_BOUND_SSBO", "");
        ssboAoDefs.put("VOXY_LOD_AO", "");

        Map<String, String> r32fAoDefs = new LinkedHashMap<>(baseDefs);
        r32fAoDefs.put("VOXY_LOD_AO", "");

        Map<String, String> r32fNoAoDefs = new LinkedHashMap<>(baseDefs);

        PipelineState state = new PipelineState(
                new PipelineState.DepthState(true, true, PipelineState.CompareOp.ALWAYS),
                PipelineState.BlendState.OPAQUE, PipelineState.RasterState.NO_CULL);

        IGpuPipeline pSsboAo = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                qvSrc, baselineQfSrc, ssboAoDefs, null, null, null, null, new int[]{GL_RGBA8}, VertexLayout.EMPTY, state, "Bench.Quads.SSBO_AO"));
        IGpuPipeline pR32fAo = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                qvSrc, qfSrc, r32fAoDefs, null, null, null, null, new int[]{GL_RGBA8}, VertexLayout.EMPTY, state, "Bench.Quads.R32F_AO"));
        IGpuPipeline pR32fNoAo = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                qvSrc, qfSrc, r32fNoAoDefs, null, null, null, null, new int[]{GL_RGBA8}, VertexLayout.EMPTY, state, "Bench.Quads.R32F_NoAO"));

        // Build 6 layers x 16x16 = 1,536 individual 1x1 block quads covering 1920x1080
        // (realistic LOD block boundaries so MSAA 4x exercises real edge multisampling!).
        final int QUADS = 6 * 16 * 16;
        MetalBuffer mdicUniform = (MetalBuffer) gpu.createBuffer(1024).zero();
        MetalBuffer posScratch = (MetalBuffer) gpu.createBuffer(16 * 16L).zero();
        MetalBuffer geomBuf = (MetalBuffer) gpu.createBuffer((QUADS + 1024) * 8L).zero();
        MetalBuffer modelBuf = (MetalBuffer) gpu.createBuffer(16 * 64L).zero();
        MetalBuffer colourBuf = (MetalBuffer) gpu.createBuffer(64 * 4L).zero();
        MetalBuffer boundSsbo = (MetalBuffer) gpu.createBuffer(16L + (long) W * H * 4L);
        MetalBuffer idxBuf = (MetalBuffer) gpu.createBuffer(6 * QUADS * 2L).zero();
        for (int q = 0; q < QUADS; q++) {
            long o = q * 12L; int v = q * 4;
            MemoryUtil.memPutShort(idxBuf.getContentsPtr() + o + 0, (short) (v + 1));
            MemoryUtil.memPutShort(idxBuf.getContentsPtr() + o + 2, (short) (v + 0));
            MemoryUtil.memPutShort(idxBuf.getContentsPtr() + o + 4, (short) (v + 2));
            MemoryUtil.memPutShort(idxBuf.getContentsPtr() + o + 6, (short) (v + 1));
            MemoryUtil.memPutShort(idxBuf.getContentsPtr() + o + 8, (short) (v + 2));
            MemoryUtil.memPutShort(idxBuf.getContentsPtr() + o + 10, (short) (v + 3));
        }

        long sp = boundSsbo.getContentsPtr();
        MemoryUtil.memPutInt(sp + 0, W);
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                MemoryUtil.memPutFloat(sp + 16L + ((long) y * W + x) * 4L, x < W / 2 ? 0.99f : 0.0f);
            }
        }

        long m1 = modelBuf.getContentsPtr() + 64L;
        int fullFace = (15 << 4) | (15 << 12);
        for (int f = 0; f < 6; f++) MemoryUtil.memPutInt(m1 + f * 4L, fullFace);
        MemoryUtil.memPutInt(m1 + 24, 8);          // modelIsShaded => active AO
        MemoryUtil.memPutInt(m1 + 28, 0xFFFFFFFF);
        int qi = 0;
        for (int layer = 0; layer < 6; layer++) {
            for (int by = 0; by < 16; by++) {
                for (int bx = 0; bx < 16; bx++) {
                    // 1x1 block face at (bx, by, z=31)
                    long quadVal = 3L | (0L << 3) | (0L << 7) | (31L << 11)
                            | ((long) bx << 16) | ((long) by << 21) | (1L << 26) | (0xFFL << 55);
                    MemoryUtil.memPutLong(geomBuf.getContentsPtr() + (long) qi * 8L, quadVal);
                    qi++;
                }
            }
        }
        int occBase = QUADS + 8;
        for (int i = occBase; i < occBase + 700; i++) {
            MemoryUtil.memPutLong(geomBuf.getContentsPtr() + (long) i * 8L, 0x55AA55AA33CC33CCL);
        }

        Matrix4f proj = new Matrix4f().setPerspective((float) Math.toRadians(60.0), (float) W / H, 0.5f, 4000f);
        Matrix4f mv = new Matrix4f().lookAt(8f, 8f, 5f, 8f, 8f, 0f, 0f, 1f, 0f);
        Matrix4f mvp = new Matrix4f(proj).mul(mv);
        long up = mdicUniform.getContentsPtr();
        mvp.get(MemoryUtil.memByteBuffer(up, 64));
        MemoryUtil.memPutInt(up + 76, 1);
        MemoryUtil.memPutFloat(up + 80, 8f); MemoryUtil.memPutFloat(up + 84, 8f); MemoryUtil.memPutFloat(up + 88, 5f);
        MemoryUtil.memPutFloat(up + 96, 1f / 4000f); MemoryUtil.memPutFloat(up + 100, 0f); MemoryUtil.memPutFloat(up + 104, 1f);
        MemoryUtil.memPutFloat(up + 112, 0.7f); MemoryUtil.memPutFloat(up + 116, 0.8f); MemoryUtil.memPutFloat(up + 120, 1.0f); MemoryUtil.memPutFloat(up + 124, 1.0f);
        MemoryUtil.memPutFloat(up + 128, 2.0f / (proj.m11() * H));

        int secHi = (((-1) >> 4) & 0xFFFFF);
        int secLo = (((-1) & 0xF) << 28);
        MemoryUtil.memPutInt(posScratch.getContentsPtr() + 0, secHi);
        MemoryUtil.memPutInt(posScratch.getContentsPtr() + 4, secLo);
        MemoryUtil.memPutInt(posScratch.getContentsPtr() + 8, occBase + 1); // z = occBase + 1 (active AO)

        MetalTexture atlas = (MetalTexture) gpu.createTexture();
        atlas.storeUploadable(GL_RGBA8, 4, 256 * 3 * 16, 16 * 2 * 16);
        long tile = MemoryUtil.nmemAlloc(16 * 16 * 4);
        for (int i = 0; i < 256; i++) MemoryUtil.memPutInt(tile + i * 4L, 0xFF55AA44);
        atlas.uploadSubImage2D(0, 64, 16, 16, 16, 0x1908, 0x1401, tile);
        MemoryUtil.nmemFree(tile);

        MetalTexture lightTex = (MetalTexture) gpu.createTexture();
        lightTex.storeUploadable(GL_RGBA8, 1, 16, 16);
        long lm = MemoryUtil.nmemAlloc(16 * 16 * 4);
        for (int i = 0; i < 256; i++) MemoryUtil.memPutInt(lm + i * 4L, 0xFFFFFFFF);
        lightTex.uploadSubImage2D(0, 0, 0, 16, 16, 0x1908, 0x1401, lm);
        MemoryUtil.nmemFree(lm);

        IGpuTexture boundR32f = gpu.createTexture().store(GL_R32F, 1, W, H);
        IGpuTexture colorOut = gpu.createTexture().store(GL_RGBA8, 1, W, H);
        IGpuTexture depthOut = gpu.createTexture().store(GL_DEPTH_COMPONENT32F, 1, W, H);
        IGpuPipeline fillBoundR32f = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                MSL_DEPTH_FILL_V, MSL_BOUND_R32F_F, null, null, GL_R32F, VertexLayout.EMPTY,
                new PipelineState(new PipelineState.DepthState(true, true, PipelineState.CompareOp.ALWAYS),
                        PipelineState.BlendState.OPAQUE, PipelineState.RasterState.NO_CULL), "Bench.FillBoundR32F"));
        IGpuSampler nearest = gpu.createSampler(SamplerDesc.builder()
                .filter(SamplerDesc.Filter.NEAREST, SamplerDesc.Filter.NEAREST)
                .mipFilter(SamplerDesc.MipFilter.NEAREST)
                .wrap(SamplerDesc.Wrap.CLAMP_TO_EDGE, SamplerDesc.Wrap.CLAMP_TO_EDGE).build());
        IGpuSampler linear = gpu.createSampler(SamplerDesc.builder()
                .filter(SamplerDesc.Filter.LINEAR, SamplerDesc.Filter.LINEAR)
                .mipFilter(SamplerDesc.MipFilter.NOT_MIPMAPPED)
                .wrap(SamplerDesc.Wrap.CLAMP_TO_EDGE, SamplerDesc.Wrap.CLAMP_TO_EDGE).build());

        long perDrawBuf = MemoryUtil.nmemAlloc(16);
        MemoryUtil.memPutInt(perDrawBuf, 0);
        long msaaColor = MetalNative.mtlDeviceNewMultisampleTexture(gpu.device(), MetalFormatUtil.MTLPixelFormatRGBA8Unorm, W, H, 4, true);
        long msaaDepth = MetalNative.mtlDeviceNewMultisampleTexture(gpu.device(), MetalFormatUtil.MTLPixelFormatDepth32Float, W, H, 4, true);

        try {
            try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(W, H)
                    .clearColor(boundR32f, 0f, 0f, 0f, 0f)
                    .depthAttachment(depthOut, 0, RenderPassDesc.LoadAction.CLEAR, RenderPassDesc.StoreAction.DONT_CARE, 0f).build())) {
                enc.setPipeline(fillBoundR32f); enc.setViewport(0, 0, W, H, 0, 1);
                enc.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
            }
            gpu.submit();

            // Interleave all 5 variants in the SAME iteration loop to eliminate DVFS drift!
            final int WARMUP = 5, ITERS = 20;
            double[] tSsboAo4x = new double[ITERS];
            double[] tSsboAo1x = new double[ITERS];
            double[] tR32fAo4x = new double[ITERS];
            double[] tR32fAo1x = new double[ITERS];
            double[] tR32fNoAo1x = new double[ITERS];

            for (int it = -WARMUP; it < ITERS; it++) {
                double m0 = runOneQuadsPass(gpu, pSsboAo, true, true, QUADS, msaaColor, msaaDepth,
                        colorOut, depthOut, mdicUniform, geomBuf, modelBuf, colourBuf, posScratch, boundSsbo,
                        atlas, lightTex, boundR32f, nearest, linear, idxBuf, perDrawBuf, it == 0);
                double m1v = runOneQuadsPass(gpu, pSsboAo, true, false, QUADS, msaaColor, msaaDepth,
                        colorOut, depthOut, mdicUniform, geomBuf, modelBuf, colourBuf, posScratch, boundSsbo,
                        atlas, lightTex, boundR32f, nearest, linear, idxBuf, perDrawBuf, it == 0);
                double m2 = runOneQuadsPass(gpu, pR32fAo, false, true, QUADS, msaaColor, msaaDepth,
                        colorOut, depthOut, mdicUniform, geomBuf, modelBuf, colourBuf, posScratch, boundSsbo,
                        atlas, lightTex, boundR32f, nearest, linear, idxBuf, perDrawBuf, it == 0);
                double m3 = runOneQuadsPass(gpu, pR32fAo, false, false, QUADS, msaaColor, msaaDepth,
                        colorOut, depthOut, mdicUniform, geomBuf, modelBuf, colourBuf, posScratch, boundSsbo,
                        atlas, lightTex, boundR32f, nearest, linear, idxBuf, perDrawBuf, it == 0);
                double m4 = runOneQuadsPass(gpu, pR32fNoAo, false, false, QUADS, msaaColor, msaaDepth,
                        colorOut, depthOut, mdicUniform, geomBuf, modelBuf, colourBuf, posScratch, boundSsbo,
                        atlas, lightTex, boundR32f, nearest, linear, idxBuf, perDrawBuf, it == 0);

                if (it >= 0) {
                    tSsboAo4x[it] = m0;
                    tSsboAo1x[it] = m1v;
                    tR32fAo4x[it] = m2;
                    tR32fAo1x[it] = m3;
                    tR32fNoAo1x[it] = m4;
                }
            }

            double base = median(tSsboAo4x);
            double s1x = median(tSsboAo1x);
            double r4x = median(tR32fAo4x);
            double r1x = median(tR32fAo1x);
            double rNoAo = median(tR32fNoAo1x);
            System.out.printf(Locale.ROOT, "  Baseline (%s, SSBO + AO + 4x MSAA): GPU=%.3fms%n", baseTag, base);
            System.out.printf(Locale.ROOT, "  Baseline (%s, SSBO + AO + 1x MSAA): GPU=%.3fms (%.2fx vs 4x baseline)%n", baseTag, s1x, base / s1x);
            System.out.printf(Locale.ROOT, "  Fork LOD 0 (R32F + AO + 4x MSAA)            : GPU=%.3fms (%.2fx vs 4x baseline)%n", r4x, base / r4x);
            System.out.printf(Locale.ROOT, "  Fork LOD 0 default (R32F + AO + 1x MSAA)    : GPU=%.3fms (%.2fx vs 4x baseline, %.2fx vs 1x baseline)%n",
                    r1x, base / r1x, s1x / r1x);
            System.out.printf(Locale.ROOT, "  Fork LOD 1+ default (R32F + no-AO + 1x MSAA): GPU=%.3fms (%.2fx vs 4x baseline, %.2fx vs 1x baseline)%n",
                    rNoAo, base / rNoAo, s1x / rNoAo);
        } finally {
            MetalNative.mtlRelease(msaaColor);
            MetalNative.mtlRelease(msaaDepth);
            MemoryUtil.nmemFree(perDrawBuf);
            linear.close(); nearest.close(); fillBoundR32f.close();
            depthOut.free(); colorOut.free(); boundR32f.free(); lightTex.free(); atlas.free();
            idxBuf.free(); boundSsbo.free(); colourBuf.free(); modelBuf.free();
            geomBuf.free(); posScratch.free(); mdicUniform.free();
            pR32fNoAo.close(); pR32fAo.close(); pSsboAo.close();
        }
    }

    private static double runOneQuadsPass(
            MetalRenderBackend gpu, IGpuPipeline pipe, boolean useSsbo, boolean msaa4x, int quads,
            long msaaColor, long msaaDepth, IGpuTexture colorOut, IGpuTexture depthOut,
            IGpuBuffer mdicUniform, IGpuBuffer geomBuf, IGpuBuffer modelBuf, IGpuBuffer colourBuf,
            IGpuBuffer posScratch, IGpuBuffer boundSsbo,
            IGpuTexture atlas, IGpuTexture lightTex, IGpuTexture boundR32f,
            IGpuSampler nearest, IGpuSampler linear, IGpuBuffer idxBuf, long perDrawBuf, boolean verify) {
        RenderPassDesc pass = RenderPassDesc.builder(W, H)
                .clearColor(colorOut, 0.2f, 0.6f, 1.0f, 1.0f)
                .clearDepth(depthOut, 1.0f).build();
        try (RenderEncoder enc = msaa4x
                ? gpu.beginRenderPassMultisample(pass, new long[]{msaaColor}, msaaDepth, 4)
                : gpu.beginRenderPass(pass)) {
            enc.setPipeline(pipe);
            enc.setViewport(0, 0, W, H, 0, 1);
            enc.setBuffer(0, mdicUniform, 0);
            enc.setBuffer(1, geomBuf, 0);
            enc.setBuffer(3, modelBuf, 0);
            enc.setBuffer(4, colourBuf, 0);
            enc.setBuffer(5, posScratch, 0);
            enc.setBytes(6, perDrawBuf, 16);
            enc.setTexture(0, atlas); enc.setSampler(0, nearest);
            enc.setTexture(1, lightTex); enc.setSampler(1, linear);
            if (useSsbo) {
                enc.setBuffer(9, boundSsbo, 0);
            } else {
                enc.setTexture(2, boundR32f); enc.setSampler(2, nearest);
            }
            enc.bindIndexBuffer(idxBuf, RenderEncoder.INDEX_TYPE_UINT16, 0);
            enc.drawIndexed(RenderEncoder.PRIMITIVE_TRIANGLES, quads * 6, 1, 0, 0, 0);
        }
        double ms = gpu.waitAsyncTimed(gpu.submitAsync());
        if (verify) {
            byte[] left = gpu.readPixelsRGBA8(colorOut, W / 4, H / 2, 1, 1);
            byte[] right = gpu.readPixelsRGBA8(colorOut, 3 * W / 4, H / 2, 1, 1);
            int rL = left[0] & 0xFF, gL = left[1] & 0xFF, bL = left[2] & 0xFF;
            int rR = right[0] & 0xFF, gR = right[1] & 0xFF, bR = right[2] & 0xFF;
            if (bL < 200 || gR <= bR) {
                throw new AssertionError(String.format(
                        "Quads coverage verification failed! left(sky)=(%d,%d,%d) right(green)=(%d,%d,%d)",
                        rL, gL, bL, rR, gR, bR));
            }
        }
        return ms;
    }

    private static void benchIrisDepthZeroBlit(MetalRenderBackend gpu) {
        System.out.println("\n[5] 1920x1080 Iris Depth Restore + Export (c9707bd 16.6 MB Blits vs Zero-Blit depth2d, Interleaved A/B)");
        IGpuTexture srcDepth = gpu.createTexture().store(GL_DEPTH_COMPONENT32F, 1, W, H);
        IGpuTexture dstDepth = gpu.createTexture().store(GL_DEPTH_COMPONENT32F, 1, W, H);
        IGpuTexture exportRgba = gpu.createTexture().store(GL_RGBA8, 1, W, H);
        IGpuBuffer blitBuf = gpu.createBuffer((long) W * H * 4L);
        IGpuPipeline fillPipe = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                MSL_DEPTH_FILL_V, MSL_DEPTH_FILL_F, null, null, 0, VertexLayout.EMPTY,
                new PipelineState(new PipelineState.DepthState(true, true, PipelineState.CompareOp.ALWAYS),
                        PipelineState.BlendState.OPAQUE, PipelineState.RasterState.NO_CULL), "Bench.FillIrisD"));
        MetalDepthRestore restorer = new MetalDepthRestore(gpu);
        MetalDepthExport exporter = new MetalDepthExport(gpu);
        try {
            try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(W, H)
                    .depthAttachment(srcDepth, 0, RenderPassDesc.LoadAction.CLEAR, RenderPassDesc.StoreAction.STORE, 1.0f).build())) {
                enc.setPipeline(fillPipe); enc.setViewport(0, 0, W, H, 0, 1);
                enc.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
            }
            gpu.submit();

            final int WARMUP = 6, ITERS = 25, BATCH = 6;
            double[] legGpu = new double[ITERS], zeroGpu = new double[ITERS];
            for (int it = -WARMUP; it < ITERS; it++) {
                for (int b = 0; b < BATCH; b++) {
                    gpu.copyTextureToBuffer(srcDepth, blitBuf, W, H);
                    restorer.render(gpu, blitBuf, dstDepth, W, H);
                    gpu.copyTextureToBuffer(dstDepth, blitBuf, W, H);
                    exporter.render(gpu, blitBuf, exportRgba, W, H);
                }
                double gLeg = gpu.waitAsyncTimed(gpu.submitAsync()) / BATCH;

                for (int b = 0; b < BATCH; b++) {
                    restorer.renderFromDepthTex(gpu, srcDepth, dstDepth, W, H);
                    exporter.renderFromDepthTex(gpu, dstDepth, exportRgba, W, H);
                }
                double gZero = gpu.waitAsyncTimed(gpu.submitAsync()) / BATCH;

                if (it >= 0) {
                    legGpu[it] = gLeg;
                    zeroGpu[it] = gZero;
                }
            }
            System.out.printf(Locale.ROOT,
                    "  c9707bd (2x 8.3 MB depth blits + SSBO): GPU=%.3fms%n", median(legGpu));
            System.out.printf(Locale.ROOT,
                    "  Fork zero-blit depth2d (0 MB blit)    : GPU=%.3fms  => %.2fx faster (16.6 -> 0 MB/frame)%n",
                    median(zeroGpu), median(legGpu) / Math.max(median(zeroGpu), 1e-6));
        } finally {
            exporter.close(); restorer.close(); fillPipe.close();
            blitBuf.free(); exportRgba.free(); dstDepth.free(); srcDepth.free();
        }
    }

    private static void benchPrefixSum(MetalRenderBackend gpu, java.lang.reflect.Method expand, Path assets) throws Exception {
        System.out.println("\n[6] MDIC Prefix Sum Compute (c9707bd simple.comp vs Apple Silicon SIMD inital3.comp, Interleaved A/B)");
        String simpleSrc = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/util/prefixsum/simple.comp"), assets);
        simpleSrc = "#version 460 core\n" + simpleSrc.replaceFirst("(?m)^#version .+$", "");
        String simdSrc = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/util/prefixsum/inital3.comp"), assets);
        simdSrc = "#version 460 core\n" + simdSrc.replaceFirst("(?m)^#version .+$", "");

        IGpuPipeline pSimple = gpu.createComputePipeline(new ComputePipelineDesc(
                simpleSrc, Map.of("IO_BUFFER", "0"), null, null, 256, 1, 1, "Bench.PrefixSimple"));
        IGpuPipeline pSimd = gpu.createComputePipeline(new ComputePipelineDesc(
                simdSrc, Map.of("IO_BUFFER", "0"), null, null, 256, 1, 1, "Bench.PrefixSimd"));
        MetalBuffer io = (MetalBuffer) gpu.createBuffer(1024 * 4L);
        try {
            for (int i = 0; i < 1024; i++) MemoryUtil.memPutInt(io.getContentsPtr() + i * 4L, 1);
            final int WARMUP = 8, ITERS = 30, BATCH = 100;
            double[] simpleGpu = new double[ITERS], simdGpu = new double[ITERS];
            for (int it = -WARMUP; it < ITERS; it++) {
                try (ComputeEncoder ce = gpu.beginComputePass()) {
                    ce.setPipeline(pSimple); ce.setBuffer(0, io, 0);
                    for (int k = 0; k < BATCH; k++) ce.dispatch(1, 1, 1);
                }
                double gs = gpu.waitAsyncTimed(gpu.submitAsync()) / BATCH;

                try (ComputeEncoder ce = gpu.beginComputePass()) {
                    ce.setPipeline(pSimd); ce.setBuffer(0, io, 0);
                    for (int k = 0; k < BATCH; k++) ce.dispatch(1, 1, 1);
                }
                double gi = gpu.waitAsyncTimed(gpu.submitAsync()) / BATCH;

                if (it >= 0) {
                    simpleGpu[it] = gs;
                    simdGpu[it] = gi;
                }
            }
            System.out.printf(Locale.ROOT,
                    "  c9707bd simple.comp (non-subgroup)   : GPU=%.4fms%n", median(simpleGpu));
            System.out.printf(Locale.ROOT,
                    "  Fork inital3.comp (SIMD-group)       : GPU=%.4fms  => %.2fx faster%n",
                    median(simdGpu), median(simpleGpu) / Math.max(median(simdGpu), 1e-6));
        } finally {
            io.free(); pSimd.close(); pSimple.close();
        }
    }

    private static void benchFramePipelining(MetalRenderBackend gpu) throws Exception {
        System.out.println("\n[7] End-to-End Frame Pipelining (3x waitUntilCompleted vs Async Double-Buffered 0 Waits)");
        System.out.println("    Workload: HOT+MDIC compute + 3,500 draws + 1920x1080 HiZ + 5.0 ms simulated Sodium/GL work");
        try (MetalIcbTerrainDriver icb = MetalIcbTerrainDriver.tryCreate(gpu)) {
            GraphicsPipelineDesc vDesc = new GraphicsPipelineDesc(
                    ICB_BENCH_VS, ICB_BENCH_FS, Map.of(), null, null, null, null,
                    new int[]{GL_RGBA8}, VertexLayout.EMPTY, PipelineState.DEFAULT, "Bench.PipeDraw");
            IGpuPipeline icbPipe = MetalIcbTerrainDriver.tryCreateIcbPipeline(gpu, vDesc);
            IGpuPipeline dirPipe = gpu.createGraphicsPipeline(vDesc);
            IGpuPipeline compPipe = gpu.createComputePipeline(new ComputePipelineDesc(
                    COMPUTE_WORK_GLSL, Map.of(), null, null, 64, 1, 1, "Bench.PipeComp"));
            IGpuPipeline fillD = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                    MSL_DEPTH_FILL_V, MSL_DEPTH_FILL_F, null, null, 0, VertexLayout.EMPTY,
                    new PipelineState(new PipelineState.DepthState(true, true, PipelineState.CompareOp.ALWAYS),
                            PipelineState.BlendState.OPAQUE, PipelineState.RasterState.NO_CULL), "Bench.PipeFillD"));

            final int N = 3_500;
            MetalBuffer compBuf = (MetalBuffer) gpu.createBuffer(65536 * 4L).zero();
            MetalBuffer quadMeta = (MetalBuffer) gpu.createBuffer(4 * 32L);
            for (int i = 0; i < 4; i++) {
                long o = i * 32L;
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 0, -0.6f + 0.4f * i);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 4, -0.2f);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 8, 0.08f);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 12, 0f);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 16, 0.5f);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 20, 0.8f);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 24, 0.4f);
                MemoryUtil.memPutFloat(quadMeta.getContentsPtr() + o + 28, 1.0f);
            }
            MetalBuffer idxBuf = (MetalBuffer) gpu.createBuffer(12);
            short[] idx = {0, 1, 2, 2, 1, 3};
            for (int i = 0; i < 6; i++) MemoryUtil.memPutShort(idxBuf.getContentsPtr() + i * 2L, idx[i]);
            MetalBuffer cmds = (MetalBuffer) gpu.createBuffer((long) N * 20L);
            for (int i = 0; i < N; i++) {
                long o = (long) i * 20L;
                MemoryUtil.memPutInt(cmds.getContentsPtr() + o + 0, 6);
                MemoryUtil.memPutInt(cmds.getContentsPtr() + o + 4, 1);
                MemoryUtil.memPutInt(cmds.getContentsPtr() + o + 8, 0);
                MemoryUtil.memPutInt(cmds.getContentsPtr() + o + 12, 0);
                MemoryUtil.memPutInt(cmds.getContentsPtr() + o + 16, i & 3);
            }
            MetalBuffer drawCounts = (MetalBuffer) gpu.createBuffer(32).zero();
            MemoryUtil.memPutInt(drawCounts.getContentsPtr() + 12, N);
            MetalTexture atlas = (MetalTexture) gpu.createTexture();
            atlas.storeUploadable(GL_RGBA8, 1, 2, 2);
            long wBuf = MemoryUtil.nmemAlloc(16);
            for (int i = 0; i < 4; i++) MemoryUtil.memPutInt(wBuf + i * 4L, 0xFFFFFFFF);
            atlas.uploadSubImage2D(0, 0, 0, 2, 2, 0x1908, 0x1401, wBuf);
            MemoryUtil.nmemFree(wBuf);

            IGpuTexture boundR32f = gpu.createTexture().store(GL_R32F, 1, W, H);
            IGpuTexture targetA = gpu.createTexture().store(GL_RGBA8, 1, W, H);
            IGpuTexture targetB = gpu.createTexture().store(GL_RGBA8, 1, W, H);
            IGpuTexture depthTex = gpu.createTexture().store(GL_DEPTH_COMPONENT32F, 1, W, H);
            IGpuSampler samp = gpu.createSampler(SamplerDesc.builder()
                    .filter(SamplerDesc.Filter.NEAREST, SamplerDesc.Filter.NEAREST)
                    .mipFilter(SamplerDesc.MipFilter.NOT_MIPMAPPED)
                    .wrap(SamplerDesc.Wrap.CLAMP_TO_EDGE, SamplerDesc.Wrap.CLAMP_TO_EDGE).build());
            HiZBuffer hiz = new HiZBuffer(GL_DEPTH_COMPONENT32F);
            try {
                try (RenderEncoder clr = gpu.beginRenderPass(RenderPassDesc.builder(W, H)
                        .clearColor(boundR32f, 0f, 0f, 0f, 0f)
                        .depthAttachment(depthTex, 0, RenderPassDesc.LoadAction.CLEAR, RenderPassDesc.StoreAction.STORE, 0.5f).build())) {
                    clr.setPipeline(fillD); clr.setViewport(0, 0, W, H, 0, 1);
                    clr.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
                }
                gpu.submit();

                final long SODIUM_SIM_NS = 5_000_000L; // 5.0 ms simulated Sodium/OpenGL render-thread work
                final int WARMUP = 5, FRAMES = 40;
                Matrix4f vp = new Matrix4f();

                // A) Synchronous 3-wait model (c9707bd): WAIT #1 (HOT) + WAIT #2 (MDIC) + WAIT #3 (Bridge) -> then Sodium
                for (int f = 0; f < WARMUP; f++) {
                    try (ComputeEncoder ce = gpu.beginComputePass()) { ce.setPipeline(compPipe); ce.setBuffer(0, compBuf, 0); for (int k = 0; k < 4; k++) ce.dispatch(1024, 1, 1); }
                    gpu.submit(); // WAIT #1
                    try (ComputeEncoder ce = gpu.beginComputePass()) { ce.setPipeline(compPipe); ce.setBuffer(0, compBuf, 0); for (int k = 0; k < 4; k++) ce.dispatch(1024, 1, 1); }
                    gpu.submit(); // WAIT #2
                    try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(W, H).clearColor(targetA, 0, 0, 0, 1).build())) {
                        enc.setPipeline(dirPipe); enc.setViewport(0, 0, W, H, 0, 1);
                        enc.setBuffer(0, quadMeta, 0);
                        enc.setTexture(0, atlas); enc.setSampler(0, samp);
                        enc.setTexture(2, boundR32f); enc.setSampler(2, samp);
                        enc.bindIndexBuffer(idxBuf, RenderEncoder.INDEX_TYPE_UINT16, 0);
                        enc.drawIndexedIndirect(RenderEncoder.PRIMITIVE_TRIANGLES, cmds, 0, N, 20);
                    }
                    gpu.submit(); // WAIT #3
                }
                long tSync0 = System.nanoTime();
                for (int f = 0; f < FRAMES; f++) {
                    try (ComputeEncoder ce = gpu.beginComputePass()) { ce.setPipeline(compPipe); ce.setBuffer(0, compBuf, 0); for (int k = 0; k < 4; k++) ce.dispatch(1024, 1, 1); }
                    gpu.submit(); // WAIT #1
                    try (ComputeEncoder ce = gpu.beginComputePass()) { ce.setPipeline(compPipe); ce.setBuffer(0, compBuf, 0); for (int k = 0; k < 4; k++) ce.dispatch(1024, 1, 1); }
                    gpu.submit(); // WAIT #2
                    try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(W, H).clearColor(targetA, 0, 0, 0, 1).build())) {
                        enc.setPipeline(dirPipe); enc.setViewport(0, 0, W, H, 0, 1);
                        enc.setBuffer(0, quadMeta, 0);
                        enc.setTexture(0, atlas); enc.setSampler(0, samp);
                        enc.setTexture(2, boundR32f); enc.setSampler(2, samp);
                        enc.bindIndexBuffer(idxBuf, RenderEncoder.INDEX_TYPE_UINT16, 0);
                        enc.drawIndexedIndirect(RenderEncoder.PRIMITIVE_TRIANGLES, cmds, 0, N, 20);
                    }
                    gpu.submit(); // WAIT #3
                    busySpinNs(SODIUM_SIM_NS);
                }
                double syncFrameMs = (System.nanoTime() - tSync0) / 1e6 / FRAMES;

                // B) Async double-buffered 0-mid-frame-wait model (Fork)
                long pendingCb = 0;
                for (int f = 0; f < WARMUP; f++) {
                    if (pendingCb != 0) gpu.waitAsync(pendingCb);
                    IGpuTexture dst = (f & 1) == 0 ? targetA : targetB;
                    try (ComputeEncoder ce = gpu.beginComputePass()) { ce.setPipeline(compPipe); ce.setBuffer(0, compBuf, 0); for (int k = 0; k < 4; k++) ce.dispatch(1024, 1, 1); }
                    try (ComputeEncoder ce = gpu.beginComputePass()) { ce.setPipeline(compPipe); ce.setBuffer(0, compBuf, 0); for (int k = 0; k < 4; k++) ce.dispatch(1024, 1, 1); }
                    icb.encodeAllSlices(gpu, cmds, drawCounts, idxBuf, 0, N, 0, 0, 0, 0);
                    try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(W, H).clearColor(dst, 0, 0, 0, 1).build())) {
                        enc.setPipeline(icbPipe); enc.setViewport(0, 0, W, H, 0, 1);
                        enc.setBuffer(0, quadMeta, 0);
                        icb.executeSlice((MetalRenderEncoder) enc, MetalIcbTerrainDriver.SLICE_OPAQUE,
                                atlas, samp, null, null, boundR32f, samp, idxBuf);
                    }
                    hiz.buildMipChainFromDepthTexMetal(depthTex, W, H, false, vp, 0, 0, 0);
                    pendingCb = gpu.submitAsync();
                }
                if (pendingCb != 0) { gpu.waitAsync(pendingCb); pendingCb = 0; }

                long tAsync0 = System.nanoTime();
                for (int f = 0; f < FRAMES; f++) {
                    if (pendingCb != 0) gpu.waitAsync(pendingCb);
                    IGpuTexture dst = (f & 1) == 0 ? targetA : targetB;
                    try (ComputeEncoder ce = gpu.beginComputePass()) { ce.setPipeline(compPipe); ce.setBuffer(0, compBuf, 0); for (int k = 0; k < 4; k++) ce.dispatch(1024, 1, 1); }
                    try (ComputeEncoder ce = gpu.beginComputePass()) { ce.setPipeline(compPipe); ce.setBuffer(0, compBuf, 0); for (int k = 0; k < 4; k++) ce.dispatch(1024, 1, 1); }
                    icb.encodeAllSlices(gpu, cmds, drawCounts, idxBuf, 0, N, 0, 0, 0, 0);
                    try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(W, H).clearColor(dst, 0, 0, 0, 1).build())) {
                        enc.setPipeline(icbPipe); enc.setViewport(0, 0, W, H, 0, 1);
                        enc.setBuffer(0, quadMeta, 0);
                        icb.executeSlice((MetalRenderEncoder) enc, MetalIcbTerrainDriver.SLICE_OPAQUE,
                                atlas, samp, null, null, boundR32f, samp, idxBuf);
                    }
                    hiz.buildMipChainFromDepthTexMetal(depthTex, W, H, false, vp, 0, 0, 0);
                    pendingCb = gpu.submitAsync();
                    busySpinNs(SODIUM_SIM_NS);
                }
                if (pendingCb != 0) gpu.waitAsync(pendingCb);
                double asyncFrameMs = (System.nanoTime() - tAsync0) / 1e6 / FRAMES;

                System.out.printf(Locale.ROOT,
                        "  c9707bd sync (3 waits/frame, no overlap) : %.2f ms/frame (%.1f FPS)%n",
                        syncFrameMs, 1000.0 / syncFrameMs);
                System.out.printf(Locale.ROOT,
                        "  Fork async (0 mid-frame waits + overlap) : %.2f ms/frame (%.1f FPS)  => %.2fx faster%n",
                        asyncFrameMs, 1000.0 / asyncFrameMs, syncFrameMs / asyncFrameMs);
            } finally {
                hiz.free(); samp.close(); depthTex.free(); targetB.free(); targetA.free(); boundR32f.free();
                atlas.free(); drawCounts.free(); cmds.free(); idxBuf.free(); quadMeta.free(); compBuf.free();
                fillD.close(); compPipe.close(); dirPipe.close(); icbPipe.close();
            }
        }
    }
}
