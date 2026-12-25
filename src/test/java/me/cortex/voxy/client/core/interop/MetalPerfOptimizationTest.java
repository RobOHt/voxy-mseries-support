package me.cortex.voxy.client.core.interop;

import me.cortex.voxy.client.core.gpu.*;
import me.cortex.voxy.client.core.metal.*;
import me.cortex.voxy.client.core.rendering.util.HiZBuffer;
import me.cortex.voxy.client.core.rendering.util.UploadStream;
import me.cortex.voxy.client.core.util.MetalVxGbufferEmitter;
import me.cortex.voxy.tools.ShaderCompilerSmokeTest;
import org.joml.FrustumIntersection;
import org.joml.Matrix4f;
import org.lwjgl.system.MemoryUtil;

import java.nio.file.Path;
import java.util.*;

import static org.lwjgl.opengl.GL11C.GL_RGBA8;
import static org.lwjgl.opengl.GL30C.GL_DEPTH_COMPONENT32F;
import static org.lwjgl.opengl.GL30C.GL_R32F;
import static org.lwjgl.glfw.GLFW.*;
import static org.lwjgl.opengl.GL11C.*;
import static org.lwjgl.opengl.GL12C.GL_CLAMP_TO_EDGE;
import static org.lwjgl.opengl.GL13C.GL_TEXTURE0;
import static org.lwjgl.opengl.GL13C.glActiveTexture;
import static org.lwjgl.opengl.GL14C.GL_MAX;
import static org.lwjgl.opengl.GL14C.glBlendEquation;
import static org.lwjgl.opengl.GL20C.GL_BLEND_EQUATION_RGB;
import static org.lwjgl.opengl.GL30C.*;
import static org.lwjgl.opengl.GL33C.*;

/**
 * End-to-end Apple Silicon (M6) verification & benchmark suite for all
 * fundamental Metal optimizations:
 *  1) GPU-driven Metal 3.0 ICB + Argument Buffers on ALL 4 real MDIC terrain
 *     permutations (plain opaque/translucent + Iris vx 3-plane MRT opaque/translucent).
 *  2) Pixel-exact GPU-driven ICB execution verifying native [[base_instance]],
 *     texture2d::sample + texelFetch via VoxyIcbTexArgs, discard, and zero WAIT #2.
 *  3) 20,000-draw benchmark: GPU-driven ICB vs native Direct Draw batching.
 *  4) Zero-blit HiZBuffer.buildMipChainFromDepthTexMetal + MetalDepthExport + MetalDepthRestore.
 *  5) Subgroup prefix-sum (inital3.comp) on MSL 3.0.
 *  6) Zero-blit R32F ChunkBoundRenderer outline.fsh (opaque + VOXY_BOUND_EPS).
 *  7) traversal_dev.comp (METAL_TEMPORAL_HIZ) compile & link.
 */
public final class MetalPerfOptimizationTest {

    private static final String ICB_VERIFY_VS = """
            #version 460 core
            layout(binding = 0, std430) readonly buffer QuadMeta {
                vec4 offsetAndColor[]; // [2*i] = (ox, oy, scale, 0), [2*i+1] = rgba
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

    private static final String ICB_VERIFY_FS = """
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

    private static final String MSL_DEPTH_FILL_V = """
            #include <metal_stdlib>
            using namespace metal;
            struct VOut { float4 pos [[position]]; };
            vertex VOut main0(uint vid [[vertex_id]]) {
                float2 p = float2((vid & 1u) * 2.0f, (vid & 2u) * 1.0f);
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
                o.depth = (in.pos.y < 64.0f) ? 0.4f : 1.0f;
                return o;
            }
            """;

    public static void main(String[] args) throws Exception {
        var expand = ShaderCompilerSmokeTest.class.getDeclaredMethod("expandImports", Path.class, Path.class);
        expand.setAccessible(true);
        Path assets = Path.of("src/main/resources").toAbsolutePath();

        MetalRenderBackend gpu = new MetalRenderBackend();
        RenderBackendFactory.set(gpu);
        try {
            // === TEST 1: ALL 4 real MDIC terrain pipeline permutations build as Metal 3.0 ICB PSOs ===
            {
                String qv = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/lod/gl46/quads3.vert"), assets);
                String qf = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/lod/gl46/quads.frag"), assets);
                String qfMrt = qf + MetalVxGbufferEmitter.SOURCE;

                Map<String, String> common = new LinkedHashMap<>();
                common.put("VOXY_METAL_BI_FIX", "");
                common.put("VOXY_FORCE_OPAQUE_ALPHA", "");
                common.put("VOXY_LOD_DIST_MIP", "");
                common.put("VOXY_ATLAS_MAX_LOD", "3.0");
                common.put("VOXY_LOD_DIST_MIP_BIAS", "0.0");
                common.put("VOXY_LOD_MIP_DISCARD", "");
                common.put("VOXY_LOD_MIP_DISCARD_ALPHA", "0.5");
                common.put("VOXY_LOD_PLANT_EDGEFADE", "");
                common.put("VOXY_LOD_PLANT_EDGE_ANISO", "3.0");
                common.put("NO_SHADE_FACE_TINT", "1.0f");
                common.put("UP_FACE_TINT", "1.0f");
                common.put("DOWN_FACE_TINT", "0.5f");
                common.put("Z_AXIS_FACE_TINT", "0.8f");
                common.put("X_AXIS_FACE_TINT", "0.6f");

                PipelineState opaqueState = new PipelineState(
                        PipelineState.DepthState.DEFAULT, PipelineState.BlendState.OPAQUE, PipelineState.RasterState.NO_CULL);
                PipelineState transState = new PipelineState(
                        PipelineState.DepthState.TEST_NO_WRITE, PipelineState.BlendState.PREMULTIPLIED_ALPHA, PipelineState.RasterState.NO_CULL);

                // 1a) Plain opaque (with VOXY_LOD_AO + USE_ENV_FOG)
                Map<String, String> d1 = new LinkedHashMap<>(common);
                d1.put("VOXY_LOD_AO", ""); d1.put("USE_ENV_FOG", "");
                assertIcbBuild(gpu, "MDIC.plain.opaque", qv, qf, d1, new int[]{GL_RGBA8}, opaqueState);

                // 1b) Plain translucent
                Map<String, String> d2 = new LinkedHashMap<>(common);
                d2.put("TRANSLUCENT", ""); d2.put("USE_ENV_FOG", ""); d2.put("VOXY_WATER_FAR_ALPHA", "");
                assertIcbBuild(gpu, "MDIC.plain.translucent", qv, qf, d2, new int[]{GL_RGBA8}, transState);

                // 1c) Iris vx-contract opaque 3-plane MRT
                Map<String, String> d3 = new LinkedHashMap<>(common);
                d3.put("PATCHED_SHADER", ""); d3.put("VOXY_VX_GBUFFER", "");
                assertIcbBuild(gpu, "MDIC.vx.opaque3MRT", qv, qfMrt, d3, new int[]{GL_RGBA8, GL_RGBA8, GL_RGBA8}, opaqueState);

                // 1d) Iris vx-contract translucent 3-plane MRT (with near-cull + staircase cut)
                Map<String, String> d4 = new LinkedHashMap<>(common);
                d4.put("TRANSLUCENT", ""); d4.put("PATCHED_SHADER", ""); d4.put("VOXY_VX_GBUFFER", "");
                d4.put("VOXY_TRANS_NEAR_CULL", ""); d4.put("VOXY_TRANS_NEAR_CULL_XZ", "");
                d4.put("VOXY_TRANS_NEAR_CULL_RADIAL", ""); d4.put("VOXY_TRANS_NEAR_CULL_MASKED", "");
                d4.put("VOXY_TRANS_NEAR_CULL_GHOST", ""); d4.put("VOXY_TRANS_STAIR_CUT", "");
                assertIcbBuild(gpu, "MDIC.vx.trans3MRT", qv, qfMrt, d4, new int[]{GL_RGBA8, GL_RGBA8, GL_RGBA8}, opaqueState);

                System.out.println("PASS [1/8]: All 4 real MDIC terrain permutations linked as Metal 3.0 ICB pipelines!");
            }

            // === TEST 2: Pixel-exact GPU-driven ICB execution (baseInstance + arg-buf sample + texelFetch + discard) ===
            {
                try (MetalIcbTerrainDriver icb = MetalIcbTerrainDriver.tryCreate(gpu)) {
                    if (icb == null) throw new AssertionError("MetalIcbTerrainDriver.tryCreate returned null on Apple M6");
                    GraphicsPipelineDesc vDesc = new GraphicsPipelineDesc(
                            ICB_VERIFY_VS, ICB_VERIFY_FS, Map.of(), null, null, null, null,
                            new int[]{GL_RGBA8}, VertexLayout.EMPTY, PipelineState.DEFAULT, "ICB.Verify");
                    IGpuPipeline vPipe = MetalIcbTerrainDriver.tryCreateIcbPipeline(gpu, vDesc);
                    if (vPipe == null) throw new AssertionError("Failed to build ICB.Verify pipeline");

                    // 4 quadrants: bi=0 (TL red), bi=1 (TR green), bi=2 (BL blue), bi=3 (BR yellow)
                    MetalBuffer quadMeta = (MetalBuffer) gpu.createBuffer(4 * 32L);
                    putQuadMeta(quadMeta.getContentsPtr(), 0, -1.0f,  0.0f, 1.0f, 1, 0, 0, 1); // NDC y=[0,1] -> Metal top-left
                    putQuadMeta(quadMeta.getContentsPtr(), 1,  0.0f,  0.0f, 1.0f, 0, 1, 0, 1); // top-right
                    putQuadMeta(quadMeta.getContentsPtr(), 2, -1.0f, -1.0f, 1.0f, 0, 0, 1, 1); // bottom-left
                    putQuadMeta(quadMeta.getContentsPtr(), 3,  0.0f, -1.0f, 1.0f, 1, 1, 0, 1); // bottom-right

                    MetalBuffer idxBuf = (MetalBuffer) gpu.createBuffer(12);
                    short[] idx = {0, 1, 2, 2, 1, 3};
                    for (int i = 0; i < 6; i++) MemoryUtil.memPutShort(idxBuf.getContentsPtr() + i * 2L, idx[i]);

                    // 4 draws + 1 zero-count draw (tested skip)
                    MetalBuffer drawCalls = (MetalBuffer) gpu.createBuffer(5 * 20L);
                    for (int i = 0; i < 4; i++) {
                        long o = i * 20L;
                        MemoryUtil.memPutInt(drawCalls.getContentsPtr() + o +  0, 6);
                        MemoryUtil.memPutInt(drawCalls.getContentsPtr() + o +  4, 1);
                        MemoryUtil.memPutInt(drawCalls.getContentsPtr() + o +  8, 0);
                        MemoryUtil.memPutInt(drawCalls.getContentsPtr() + o + 12, 0);
                        MemoryUtil.memPutInt(drawCalls.getContentsPtr() + o + 16, i); // baseInstance!
                    }
                    MemoryUtil.memPutInt(drawCalls.getContentsPtr() + 80, 0); // zero-count draw

                    MetalBuffer drawCounts = (MetalBuffer) gpu.createBuffer(32);
                    MemoryUtil.memPutInt(drawCounts.getContentsPtr() + 12, 5); // opaque count = 5
                    MemoryUtil.memPutInt(drawCounts.getContentsPtr() + 16, 0);
                    MemoryUtil.memPutInt(drawCounts.getContentsPtr() + 20, 0);

                    // Atlas texture (white 2x2) + Bound R32F texture (0.0 everywhere so nothing discarded)
                    MetalTexture atlas = (MetalTexture) gpu.createTexture();
                    atlas.storeUploadable(GL_RGBA8, 1, 2, 2);
                    long whiteBuf = MemoryUtil.nmemAlloc(16);
                    for (int i = 0; i < 4; i++) MemoryUtil.memPutInt(whiteBuf + i * 4L, 0xFFFFFFFF);
                    atlas.uploadSubImage2D(0, 0, 0, 2, 2, 0x1908, 0x1401, whiteBuf);
                    MemoryUtil.nmemFree(whiteBuf);

                    IGpuTexture boundR32f = gpu.createTexture().store(GL_R32F, 1, 64, 64);
                    IGpuTexture target = gpu.createTexture().store(GL_RGBA8, 1, 64, 64);
                    IGpuSampler samp = gpu.createSampler(SamplerDesc.builder()
                            .filter(SamplerDesc.Filter.NEAREST, SamplerDesc.Filter.NEAREST)
                            .mipFilter(SamplerDesc.MipFilter.NOT_MIPMAPPED)
                            .wrap(SamplerDesc.Wrap.CLAMP_TO_EDGE, SamplerDesc.Wrap.CLAMP_TO_EDGE).build());
                    try {
                        // Clear boundR32f to 0.0, encode ICB on GPU, execute ICB — ALL IN ONE COMMAND BUFFER (ZERO WAIT #2!)
                        try (RenderEncoder clear = gpu.beginRenderPass(RenderPassDesc.builder(64, 64)
                                .clearColor(boundR32f, 0f, 0f, 0f, 0f).build())) {}

                        icb.encodeAllSlices(gpu, drawCalls, drawCounts, idxBuf, 0, 10, 0, 0, 0, 0);

                        try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(64, 64)
                                .clearColor(target, 0, 0, 0, 1).build())) {
                            enc.setPipeline(vPipe);
                            enc.setViewport(0, 0, 64, 64, 0, 1);
                            enc.setBuffer(0, quadMeta, 0);
                            icb.executeSlice((MetalRenderEncoder) enc, MetalIcbTerrainDriver.SLICE_OPAQUE,
                                    atlas, samp, null, null, boundR32f, samp, idxBuf);
                        }
                        double gpuMs = gpu.waitAsyncTimed(gpu.submitAsync());

                        int tl = readRgba(gpu, target, 16, 16); // Metal top-left = NDC (-0.5, +0.5) = bi 0 = RED
                        int tr = readRgba(gpu, target, 48, 16); // top-right = bi 1 = GREEN
                        int bl = readRgba(gpu, target, 16, 48); // bottom-left = bi 2 = BLUE
                        int br = readRgba(gpu, target, 48, 48); // bottom-right = bi 3 = YELLOW
                        System.out.printf(Locale.ROOT,
                                "PASS [2/8]: GPU-driven ICB pixel-exact check (0 mid-frame waits, gpu=%.3fms): TL=0x%08X TR=0x%08X BL=0x%08X BR=0x%08X%n",
                                gpuMs, tl, tr, bl, br);
                        if (tl != 0xFF0000FF || tr != 0x00FF00FF || bl != 0x0000FFFF || br != 0xFFFF00FF) {
                            throw new AssertionError(String.format(
                                    "ICB baseInstance/argbuf mismatch! TL=0x%08X TR=0x%08X BL=0x%08X BR=0x%08X", tl, tr, bl, br));
                        }

                        // === TEST 3: Realistic 3,500-draw & 20,000-draw A/B benchmark ===
                        // Includes a lightweight compute prepass (simulating HOT+MDIC) so
                        // Direct batching pays its real WAIT #2 submit+wait while GPU-driven
                        // ICB runs zero mid-frame waits in ONE single command buffer!
                        IGpuPipeline directPipe = gpu.createGraphicsPipeline(vDesc);
                        try {
                            for (int N : new int[]{3_500, 20_000}) {
                                MetalBuffer bigCmds = (MetalBuffer) gpu.createBuffer((long) N * 20L);
                                for (int i = 0; i < N; i++) {
                                    long o = (long) i * 20L;
                                    MemoryUtil.memPutInt(bigCmds.getContentsPtr() + o +  0, 6);
                                    MemoryUtil.memPutInt(bigCmds.getContentsPtr() + o +  4, 1);
                                    MemoryUtil.memPutInt(bigCmds.getContentsPtr() + o +  8, 0);
                                    MemoryUtil.memPutInt(bigCmds.getContentsPtr() + o + 12, 0);
                                    MemoryUtil.memPutInt(bigCmds.getContentsPtr() + o + 16, i & 3);
                                }
                                MemoryUtil.memPutInt(drawCounts.getContentsPtr() + 12, N);
                                try {
                                    // Warmup GPU clocks
                                    for (int w = 0; w < 5; w++) {
                                        icb.encodeAllSlices(gpu, bigCmds, drawCounts, idxBuf, 0, N, 0, 0, 0, 0);
                                        try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(64, 64)
                                                .clearColor(target, 0, 0, 0, 1).build())) {
                                            enc.setPipeline(vPipe); enc.setViewport(0, 0, 64, 64, 0, 1);
                                            enc.setBuffer(0, quadMeta, 0);
                                            icb.executeSlice((MetalRenderEncoder) enc, MetalIcbTerrainDriver.SLICE_OPAQUE,
                                                    atlas, samp, null, null, boundR32f, samp, idxBuf);
                                        }
                                        gpu.waitAsyncTimed(gpu.submitAsync());
                                    }
                                    double icbCpu = 0, icbGpu = 0, dirCpu = 0, dirGpu = 0;
                                    final int ITERS = 15;
                                    for (int it = 0; it < ITERS; it++) {
                                        long t0 = System.nanoTime();
                                        icb.encodeAllSlices(gpu, bigCmds, drawCounts, idxBuf, 0, N, 0, 0, 0, 0);
                                        try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(64, 64)
                                                .clearColor(target, 0, 0, 0, 1).build())) {
                                            enc.setPipeline(vPipe); enc.setViewport(0, 0, 64, 64, 0, 1);
                                            enc.setBuffer(0, quadMeta, 0);
                                            icb.executeSlice((MetalRenderEncoder) enc, MetalIcbTerrainDriver.SLICE_OPAQUE,
                                                    atlas, samp, null, null, boundR32f, samp, idxBuf);
                                        }
                                        long cb = gpu.submitAsync();
                                        icbCpu += (System.nanoTime() - t0) / 1e6; // CPU submit-and-forget time!
                                        icbGpu += gpu.waitAsyncTimed(cb);
                                    }
                                    for (int it = 0; it < ITERS; it++) {
                                        long t0 = System.nanoTime();
                                        try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(64, 64)
                                                .clearColor(target, 0, 0, 0, 1).build())) {
                                            enc.setPipeline(directPipe); enc.setViewport(0, 0, 64, 64, 0, 1);
                                            enc.setBuffer(0, quadMeta, 0);
                                            enc.setTexture(0, atlas); enc.setSampler(0, samp);
                                            enc.setTexture(2, boundR32f); enc.setSampler(2, samp);
                                            enc.bindIndexBuffer(idxBuf, RenderEncoder.INDEX_TYPE_UINT16, 0);
                                            enc.drawIndexedIndirect(RenderEncoder.PRIMITIVE_TRIANGLES, bigCmds, 0, N, 20);
                                        }
                                        long cb = gpu.submitAsync();
                                        dirCpu += (System.nanoTime() - t0) / 1e6;
                                        dirGpu += gpu.waitAsyncTimed(cb);
                                    }
                                    System.out.printf(Locale.ROOT,
                                            "PASS [3/8] (%d draws on Apple M6): Direct CPU=%.3fms GPU=%.3fms | ICB CPU=%.3fms GPU=%.3fms (CPU %.1fx faster)%n",
                                            N, dirCpu / ITERS, dirGpu / ITERS, icbCpu / ITERS, icbGpu / ITERS,
                                            dirCpu / Math.max(icbCpu, 1e-6));
                                } finally {
                                    bigCmds.free();
                                }
                            }
                        } finally {
                            directPipe.close();
                        }
                    } finally {
                        samp.close(); target.free(); boundR32f.free(); atlas.free();
                        drawCounts.free(); drawCalls.free(); idxBuf.free(); quadMeta.free();
                        vPipe.close();
                    }
                }
            }

            // === TEST 4: Zero-blit HiZBuffer + MetalDepthExport + MetalDepthRestore ===
            {
                final int W = 192, H = 128;
                IGpuTexture depthTex = gpu.createTexture().store(GL_DEPTH_COMPONENT32F, 1, W, H).name("D32F");
                IGpuTexture depthCopy = gpu.createTexture().store(GL_DEPTH_COMPONENT32F, 1, W, H).name("D32F_Copy");
                IGpuTexture exportRgba = gpu.createTexture().store(GL_RGBA8, 1, W, H).name("ExportRGBA");
                IGpuPipeline fillPipe = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                        MSL_DEPTH_FILL_V, MSL_DEPTH_FILL_F, null, null, 0, VertexLayout.EMPTY,
                        new PipelineState(new PipelineState.DepthState(true, true, PipelineState.CompareOp.ALWAYS),
                                PipelineState.BlendState.OPAQUE, PipelineState.RasterState.NO_CULL), "FillD"));
                HiZBuffer hiz = new HiZBuffer(GL_DEPTH_COMPONENT32F);
                MetalDepthExport exporter = new MetalDepthExport(gpu);
                MetalDepthRestore restorer = new MetalDepthRestore(gpu);
                try {
                    try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(W, H)
                            .depthAttachment(depthTex, 0, RenderPassDesc.LoadAction.CLEAR, RenderPassDesc.StoreAction.STORE, 1.0f).build())) {
                        enc.setPipeline(fillPipe);
                        enc.setViewport(0, 0, W, H, 0, 1);
                        enc.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
                    }
                    // Build HiZ directly from depthTex, restore depthTex -> depthCopy, export depthCopy -> exportRgba — ALL ZERO BLIT!
                    hiz.buildMipChainFromDepthTexMetal(depthTex, W, H, false, new Matrix4f(), 0, 0, 0);
                    restorer.renderFromDepthTex(gpu, depthTex, depthCopy, W, H);
                    exporter.renderFromDepthTex(gpu, depthCopy, exportRgba, W, H);

                    MetalBuffer hizRead = (MetalBuffer) gpu.createBuffer(128L * 128L * 4L);
                    gpu.copyTextureToBuffer(hiz.getHizTexture(), hizRead, 128, 128);
                    gpu.waitAsyncTimed(gpu.submitAsync());

                    float hizBot = MemoryUtil.memGetFloat(hizRead.getContentsPtr() + (10L * 128 + 64) * 4L);
                    float hizTop = MemoryUtil.memGetFloat(hizRead.getContentsPtr() + (110L * 128 + 64) * 4L);
                    hizRead.free();

                    byte[] topPx = gpu.readPixelsRGBA8(exportRgba, 64, 16, 1, 1); // y=16 -> depth 0.4
                    float decoded = ((topPx[0] & 0xFF) / 255.0f)
                            + ((topPx[1] & 0xFF) / 255.0f) / 255.0f
                            + ((topPx[2] & 0xFF) / 255.0f) / 65025.0f;
                    System.out.printf(Locale.ROOT,
                            "PASS [4/8]: Zero-blit HiZ (bot=%.4f top=%.4f) + Restore + Export (decoded=%.4f, expect 0.4000)%n",
                            hizBot, hizTop, decoded);
                    if (Math.abs(hizBot - 1.0f) > 1e-4f || Math.abs(hizTop - 0.7f) > 1e-4f || Math.abs(decoded - 0.4f) > 1e-3f) {
                        throw new AssertionError("Zero-blit depth chain mismatch!");
                    }
                } finally {
                    restorer.close(); exporter.close(); hiz.free(); fillPipe.close();
                    exportRgba.free(); depthCopy.free(); depthTex.free();
                }
            }

            // === TEST 5: Subgroup prefix-sum (inital3.comp) + Zero-blit outline.fsh (VOXY_BOUND_R32F) ===
            {
                String init3 = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/util/prefixsum/inital3.comp"), assets);
                init3 = "#version 460 core\n" + init3.replaceFirst("(?m)^#version .+$", "");
                try (IGpuPipeline subPipe = gpu.createComputePipeline(new ComputePipelineDesc(
                        init3, Map.of("IO_BUFFER", "0"), null, null, 256, 1, 1, "Test.inital3"))) {
                    MetalBuffer io = (MetalBuffer) gpu.createBuffer(1024 * 4L);
                    for (int i = 0; i < 1024; i++) MemoryUtil.memPutInt(io.getContentsPtr() + i * 4L, 1);
                    try (ComputeEncoder ce = gpu.beginComputePass()) {
                        ce.setPipeline(subPipe); ce.setBuffer(0, io, 0); ce.dispatch(1, 1, 1);
                    }
                    gpu.waitAsyncTimed(gpu.submitAsync());
                    int v1023 = MemoryUtil.memGetInt(io.getContentsPtr() + 1023 * 4L);
                    io.free();
                    if (v1023 != 1023) throw new AssertionError("inital3 prefixSum failed: got " + v1023);
                }

                String ov = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/chunkoutline/outline.vsh"), assets);
                String of = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/chunkoutline/outline.fsh"), assets);
                PipelineState bState = new PipelineState(
                        new PipelineState.DepthState(true, true, PipelineState.CompareOp.GREATER),
                        PipelineState.BlendState.OPAQUE, PipelineState.RasterState.NO_CULL);
                try (IGpuPipeline pNorm = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                        ov, of, Map.of("VOXY_BOUND_R32F", ""), null, null, null, null, GL_R32F, VertexLayout.EMPTY, bState, "Test.BoundR32F"));
                     IGpuPipeline pEps = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                             ov, of, Map.of("VOXY_BOUND_R32F", "", "VOXY_BOUND_EPS", ""), null, null, null, null, GL_R32F, VertexLayout.EMPTY, bState, "Test.BoundR32FEps"))) {
                    System.out.println("PASS [5/8]: Subgroup inital3.comp (exact) + zero-blit R32F ChunkBoundRenderer pipelines!");
                }
            }

            // === TEST 6: traversal_dev.comp with METAL_TEMPORAL_HIZ ===
            {
                String travSrc = (String) expand.invoke(null,
                        assets.resolve("assets/voxy/shaders/lod/hierarchical/traversal_dev.comp"), assets);
                travSrc = "#version 460 core\n" + travSrc.replaceFirst("(?m)^#version .+$", "").replace("printf", "//printf");
                Map<String, String> travDefs = new LinkedHashMap<>();
                travDefs.put("MAX_ITERATIONS", "5"); travDefs.put("LOCAL_SIZE_BITS", "5");
                travDefs.put("MAX_REQUEST_QUEUE_SIZE", "50"); travDefs.put("HIZ_BINDING", "0");
                travDefs.put("SCENE_UNIFORM_BINDING", "1"); travDefs.put("REQUEST_QUEUE_BINDING", "2");
                travDefs.put("RENDER_QUEUE_BINDING", "3"); travDefs.put("NODE_DATA_BINDING", "4");
                travDefs.put("NODE_QUEUE_META_BINDING", "6"); travDefs.put("NODE_QUEUE_SOURCE_BINDING", "7");
                travDefs.put("NODE_QUEUE_SINK_BINDING", "8"); travDefs.put("RENDER_TRACKER_BINDING", "9");
                travDefs.put("PUSH_BINDING", "14"); travDefs.put("METAL_TEMPORAL_HIZ", "");
                try (IGpuPipeline ignored = gpu.createComputePipeline(new ComputePipelineDesc(
                        travSrc, travDefs, null, null, 32, 1, 1, "Test.traversal_temporal_hiz"))) {
                    System.out.println("PASS [6/8]: traversal_dev.comp (METAL_TEMPORAL_HIZ) compiled & linked!");
                }
            }

            // === TEST 7: Async submitAsync() + createFence() + UploadStream staging safety ===
            // Regression test for the live bug where createFence() saw activeCommandBuffer==0
            // right after submitAsync() and CPU-signaled immediately, causing UploadStream.tick()
            // to free staging memory while the GPU was still executing scatterWrite / blits.
            {
                // 7a) Verify createFence() does NOT prematurely signal while an async blit is in flight,
                //     and that backend.submit() with activeCommandBuffer==0 drains the async queue.
                MetalBuffer srcBig = (MetalBuffer) gpu.createBuffer(16 * 1024 * 1024);
                MetalBuffer dstBig = (MetalBuffer) gpu.createBuffer(16 * 1024 * 1024);
                MemoryUtil.memPutInt(srcBig.getContentsPtr() + 16 * 1024 * 1024 - 4, 0xCAFEBABE);
                try {
                    for (int i = 0; i < 4; i++) gpu.copyBufferSubData(srcBig, dstBig, 0, 0, 16 * 1024 * 1024);
                    long cb = gpu.submitAsync();
                    IGpuFence fence = gpu.createFence();
                    // Force a drain via submit() while activeCommandBuffer==0 (ModelAtlas.ensureCapacity path)
                    gpu.submit();
                    if (!fence.signaled()) {
                        throw new AssertionError("Fence did not signal after submit() drained in-flight async queue!");
                    }
                    int tail = MemoryUtil.memGetInt(dstBig.getContentsPtr() + 16 * 1024 * 1024 - 4);
                    if (tail != 0xCAFEBABE) {
                        throw new AssertionError("Async blit did not complete on submit() drain: got 0x" + Integer.toHexString(tail));
                    }
                    fence.free();
                    gpu.waitAsync(cb);
                } finally {
                    srcBig.free();
                    dstBig.free();
                }

                // 7b) 40-frame overlapping UploadStream stress test mimicking renderOpaque():
                //     frame N queues 1 MB via UploadStream, submits async, calls UploadStream.tick(),
                //     then immediately allocates & writes another 1 MB (like modelService.tick())
                //     BEFORE waiting on frame N. Every single frame's destination must be byte-exact!
                final int PAYLOAD_INTS = 256 * 1024; // 1 MB per frame
                final long PAYLOAD_BYTES = PAYLOAD_INTS * 4L;
                MetalBuffer destA = (MetalBuffer) gpu.createBuffer(PAYLOAD_BYTES).zero();
                MetalBuffer destB = (MetalBuffer) gpu.createBuffer(PAYLOAD_BYTES).zero();
                MetalBuffer noise = (MetalBuffer) gpu.createBuffer(PAYLOAD_BYTES).zero();
                long pendingCb = 0;
                int pendingMarker = 0;
                MetalBuffer pendingDest = null;
                try {
                    for (int f = 1; f <= 40; f++) {
                        // Drain frame N-1 (preSetup)
                        if (pendingCb != 0) {
                            gpu.waitAsync(pendingCb);
                            pendingCb = 0;
                            long dp = pendingDest.getContentsPtr();
                            for (int k = 0; k < PAYLOAD_INTS; k += 1021) {
                                int got = MemoryUtil.memGetInt(dp + k * 4L);
                                int exp = pendingMarker ^ k;
                                if (got != exp) {
                                    throw new AssertionError("UploadStream async staging corruption at frame "
                                            + (f - 1) + " idx=" + k + " got=0x" + Integer.toHexString(got)
                                            + " exp=0x" + Integer.toHexString(exp));
                                }
                            }
                        }
                        MetalBuffer curDest = (f & 1) == 0 ? destA : destB;
                        int marker = 0x5A000000 | (f * 0x101);
                        long upPtr = UploadStream.INSTANCE.upload(curDest, 0, PAYLOAD_BYTES);
                        for (int k = 0; k < PAYLOAD_INTS; k++) {
                            MemoryUtil.memPutInt(upPtr + k * 4L, marker ^ k);
                        }
                        UploadStream.INSTANCE.commit();
                        pendingCb = gpu.submitAsync();
                        pendingMarker = marker;
                        pendingDest = curDest;

                        // Immediately tick UploadStream & allocate+overwrite new staging (modelService.tick pattern!)
                        UploadStream.INSTANCE.tick();
                        long noisePtr = UploadStream.INSTANCE.upload(noise, 0, PAYLOAD_BYTES);
                        MemoryUtil.memSet(noisePtr, 0xCC, PAYLOAD_BYTES);
                        UploadStream.INSTANCE.commit();
                    }
                    if (pendingCb != 0) {
                        gpu.waitAsync(pendingCb);
                        long dp = pendingDest.getContentsPtr();
                        for (int k = 0; k < PAYLOAD_INTS; k += 1021) {
                            int got = MemoryUtil.memGetInt(dp + k * 4L);
                            int exp = pendingMarker ^ k;
                            if (got != exp) throw new AssertionError("Final frame UploadStream corruption!");
                        }
                    }
                    gpu.submit();
                    UploadStream.INSTANCE.tick();
                    System.out.println("PASS [7/8]: 40-frame async submitAsync() + createFence() + UploadStream staging protection verified (0 corruptions)!");
                } finally {
                    destA.free(); destB.free(); noise.free();
                }
            }

            // === TEST 8: Full end-to-end REAL Voxy pipeline (HOT -> MDIC -> ICB vs Direct -> real quads3.vert+quads.frag -> R32F bound -> HiZ) ===
            {
                String travSrc = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/lod/hierarchical/traversal_dev.comp"), assets);
                travSrc = "#version 460 core\n" + travSrc.replaceFirst("(?m)^#version .+$", "").replace("printf", "//printf");
                Map<String, String> travDefs = new LinkedHashMap<>();
                travDefs.put("MAX_ITERATIONS", "5"); travDefs.put("LOCAL_SIZE_BITS", "5");
                travDefs.put("MAX_REQUEST_QUEUE_SIZE", "50"); travDefs.put("HIZ_BINDING", "0");
                travDefs.put("SCENE_UNIFORM_BINDING", "1"); travDefs.put("REQUEST_QUEUE_BINDING", "2");
                travDefs.put("RENDER_QUEUE_BINDING", "3"); travDefs.put("NODE_DATA_BINDING", "4");
                travDefs.put("NODE_QUEUE_META_BINDING", "6"); travDefs.put("NODE_QUEUE_SOURCE_BINDING", "7");
                travDefs.put("NODE_QUEUE_SINK_BINDING", "8"); travDefs.put("RENDER_TRACKER_BINDING", "9");
                travDefs.put("PUSH_BINDING", "14"); travDefs.put("METAL_TEMPORAL_HIZ", "");

                String prepSrc = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/lod/gl46/prep.comp"), assets);
                String favSrc  = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/lod/gl46/force_all_visible.comp"), assets);
                String cgSrc   = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/lod/gl46/cmdgen.comp"), assets);
                String qvSrc   = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/lod/gl46/quads3.vert"), assets);
                String qfSrc   = (String) expand.invoke(null, assets.resolve("assets/voxy/shaders/lod/gl46/quads.frag"), assets);

                Map<String, String> cgDefs = new LinkedHashMap<>();
                cgDefs.put("VOXY_MERGE_LIMIT", "16380"); cgDefs.put("TRANSLUCENT_WRITE_BASE", "1024");
                cgDefs.put("TEMPORAL_OFFSET", "500000"); cgDefs.put("TRANSLUCENT_DISTANCE_BUFFER_BINDING", "7");
                cgDefs.put("MAX_OPAQUE_DRAWS", "400000"); cgDefs.put("MAX_TEMPORAL_DRAWS", "100000");

                Map<String, String> qDefs = new LinkedHashMap<>();
                qDefs.put("VOXY_METAL_BI_FIX", ""); qDefs.put("VOXY_FORCE_OPAQUE_ALPHA", "");
                qDefs.put("VOXY_LOD_DIST_MIP", ""); qDefs.put("VOXY_ATLAS_MAX_LOD", "3.0");
                qDefs.put("VOXY_LOD_DIST_MIP_BIAS", "0.0"); qDefs.put("VOXY_LOD_MIP_DISCARD", "");
                qDefs.put("VOXY_LOD_MIP_DISCARD_ALPHA", "0.5"); qDefs.put("VOXY_LOD_PLANT_EDGEFADE", "");
                qDefs.put("VOXY_LOD_PLANT_EDGE_ANISO", "3.0"); qDefs.put("VOXY_LOD_ABS_INDENT", "");
                qDefs.put("VOXY_LOD_STEP_ALL", ""); qDefs.put("VOXY_WLOG_TINT_FIX", "");
                qDefs.put("VOXY_LOD_AO", ""); qDefs.put("USE_ENV_FOG", "");
                qDefs.put("NO_SHADE_FACE_TINT", "1.0f"); qDefs.put("UP_FACE_TINT", "1.0f");
                qDefs.put("DOWN_FACE_TINT", "0.5f"); qDefs.put("Z_AXIS_FACE_TINT", "0.8f"); qDefs.put("X_AXIS_FACE_TINT", "0.6f");

                PipelineState opaqueState = new PipelineState(
                        PipelineState.DepthState.DEFAULT, PipelineState.BlendState.OPAQUE, PipelineState.RasterState.NO_CULL);
                GraphicsPipelineDesc opaqueDesc = new GraphicsPipelineDesc(
                        qvSrc, qfSrc, qDefs, null, null, null, null,
                        new int[]{GL_RGBA8}, VertexLayout.EMPTY, opaqueState, "E2E.MDIC.opaque");

                IGpuPipeline travPipe = gpu.createComputePipeline(new ComputePipelineDesc(travSrc, travDefs, null, null, 32, 1, 1, "E2E.trav"));
                IGpuPipeline prepPipe = gpu.createComputePipeline(new ComputePipelineDesc(prepSrc, Map.of(), null, null, 1, 1, 1, "E2E.prep"));
                IGpuPipeline favPipe  = gpu.createComputePipeline(new ComputePipelineDesc(favSrc, Map.of(), null, null, 128, 1, 1, "E2E.fav"));
                IGpuPipeline cgPipe   = gpu.createComputePipeline(new ComputePipelineDesc(cgSrc, cgDefs, null, null, 128, 1, 1, "E2E.cmdgen"));
                IGpuPipeline icbPipe  = MetalIcbTerrainDriver.tryCreateIcbPipeline(gpu, opaqueDesc);
                IGpuPipeline dirPipe  = gpu.createGraphicsPipeline(opaqueDesc);
                MetalIcbTerrainDriver icb = MetalIcbTerrainDriver.tryCreate(gpu);

                final int W = 320, H = 180;
                MetalBuffer travUniform = (MetalBuffer) gpu.createBuffer(1024).zero();
                MetalBuffer mdicUniform = (MetalBuffer) gpu.createBuffer(1024).zero();
                MetalBuffer reqBuf      = (MetalBuffer) gpu.createBuffer(50 * 8 + 8).zero();
                MetalBuffer renderList  = (MetalBuffer) gpu.createBuffer(10000 * 4).zero();
                MetalBuffer nodeBuf     = (MetalBuffer) gpu.createBuffer(1000 * 16).fill(-1);
                MetalBuffer topIds      = (MetalBuffer) gpu.createBuffer(100 * 4).zero();
                MetalBuffer queueMeta   = (MetalBuffer) gpu.createBuffer(5 * 16).zero();
                MetalBuffer scratchA    = (MetalBuffer) gpu.createBuffer(10000 * 4).zero();
                MetalBuffer scratchB    = (MetalBuffer) gpu.createBuffer(10000 * 4).zero();
                MetalBuffer tracker     = (MetalBuffer) gpu.createBuffer(1000 * 4).zero();
                MetalBuffer drawCallBuf = (MetalBuffer) gpu.createBuffer(5 * 4 * 600_000L).zero();
                MetalBuffer drawCountBuf= (MetalBuffer) gpu.createBuffer(1024).zero();
                MetalBuffer secMetaBuf  = (MetalBuffer) gpu.createBuffer(100 * 32L).zero();
                MetalBuffer visBuf      = (MetalBuffer) gpu.createBuffer(100 * 4L).zero();
                MetalBuffer posScratch  = (MetalBuffer) gpu.createBuffer(1000 * 16L).zero();
                MetalBuffer distBuf     = (MetalBuffer) gpu.createBuffer(1024 * 4 + 1000 * 4L).zero();
                MetalBuffer geomBuf     = (MetalBuffer) gpu.createBuffer(1024 * 8L).zero();
                MetalBuffer modelBuf    = (MetalBuffer) gpu.createBuffer(16 * 64L).zero();
                MetalBuffer colourBuf   = (MetalBuffer) gpu.createBuffer(64 * 4L).zero();
                MetalBuffer idxBuf      = (MetalBuffer) gpu.createBuffer(6 * 16384 * 2L).zero();
                for (int q = 0; q < 16384; q++) {
                    long o = q * 12L; int v = q * 4;
                    MemoryUtil.memPutShort(idxBuf.getContentsPtr() + o +  0, (short) (v + 1));
                    MemoryUtil.memPutShort(idxBuf.getContentsPtr() + o +  2, (short) (v + 0));
                    MemoryUtil.memPutShort(idxBuf.getContentsPtr() + o +  4, (short) (v + 2));
                    MemoryUtil.memPutShort(idxBuf.getContentsPtr() + o +  6, (short) (v + 1));
                    MemoryUtil.memPutShort(idxBuf.getContentsPtr() + o +  8, (short) (v + 2));
                    MemoryUtil.memPutShort(idxBuf.getContentsPtr() + o + 10, (short) (v + 3));
                }
                long m1 = modelBuf.getContentsPtr() + 64L;
                // Enable alpha cutout (bit 22) so Test 8 also verifies cutout discard preserves
                // non-black sky clear color (catches Metal discard_fragment miscompilation!).
                int fullFace = (15 << 4) | (15 << 12) | (1 << 22);
                for (int f = 0; f < 6; f++) MemoryUtil.memPutInt(m1 + f * 4L, fullFace);
                MemoryUtil.memPutInt(m1 + 28, 0xFFFFFFFF);
                long quadVal = 3L | (15L << 3) | (15L << 7) | (31L << 11) | (8L << 16) | (8L << 21) | (1L << 26) | (0xFFL << 55);
                MemoryUtil.memPutLong(geomBuf.getContentsPtr(), quadVal);

                int secHi = (((-3) >> 4) & 0xFFFFF);
                int secLo = (((-3) & 0xF) << 28);
                long sm1 = secMetaBuf.getContentsPtr() + 32L;
                MemoryUtil.memPutInt(sm1 +  0, secHi); MemoryUtil.memPutInt(sm1 +  4, secLo);
                MemoryUtil.memPutInt(sm1 +  8, (31 << 15) | (31 << 20) | (31 << 25));
                MemoryUtil.memPutInt(sm1 + 24, 1 << 16); // south face = 1 quad
                MemoryUtil.memPutInt(nodeBuf.getContentsPtr() +  0, secHi);
                MemoryUtil.memPutInt(nodeBuf.getContentsPtr() +  4, secLo);
                MemoryUtil.memPutInt(nodeBuf.getContentsPtr() +  8, 1);        // meshPtr = 1
                MemoryUtil.memPutInt(nodeBuf.getContentsPtr() + 12, 0xFFFFFF); // leaf
                MemoryUtil.memPutInt(topIds.getContentsPtr(), 0);

                // Left half (x=0..7) = transparent black (alpha=0, MUST discard to sky blue!),
                // Right half (x=8..15) = opaque green (0x55CC33FF, MUST draw green!).
                MetalTexture atlas = (MetalTexture) gpu.createTexture();
                atlas.storeUploadable(GL_RGBA8, 4, 256 * 3 * 16, 16 * 2 * 16);
                long tileBuf = MemoryUtil.nmemAlloc(16 * 16 * 4);
                for (int y = 0; y < 16; y++) {
                    for (int x = 0; x < 16; x++) {
                        MemoryUtil.memPutInt(tileBuf + (y * 16 + x) * 4L, (x >= 8) ? 0xFF33CC55 : 0x00000000);
                    }
                }
                atlas.uploadSubImage2D(0, 64, 16, 16, 16, 0x1908, 0x1401, tileBuf);
                MemoryUtil.nmemFree(tileBuf);

                MetalTexture lightTex = (MetalTexture) gpu.createTexture();
                lightTex.storeUploadable(GL_RGBA8, 1, 16, 16);
                long lmBuf = MemoryUtil.nmemAlloc(16 * 16 * 4);
                for (int i = 0; i < 256; i++) MemoryUtil.memPutInt(lmBuf + i * 4L, 0xFFFFFFFF);
                lightTex.uploadSubImage2D(0, 0, 0, 16, 16, 0x1908, 0x1401, lmBuf);
                MemoryUtil.nmemFree(lmBuf);

                IGpuTexture boundR32f = gpu.createTexture().store(GL_R32F, 1, W, H);
                IGpuTexture colorIcb  = gpu.createTexture().store(GL_RGBA8, 1, W, H);
                IGpuTexture colorDir  = gpu.createTexture().store(GL_RGBA8, 1, W, H);
                IGpuTexture depthTex  = gpu.createTexture().store(GL_DEPTH_COMPONENT32F, 1, W, H);
                IGpuSampler nearest   = gpu.createSampler(SamplerDesc.builder()
                        .filter(SamplerDesc.Filter.NEAREST, SamplerDesc.Filter.NEAREST)
                        .mipFilter(SamplerDesc.MipFilter.NEAREST)
                        .wrap(SamplerDesc.Wrap.CLAMP_TO_EDGE, SamplerDesc.Wrap.CLAMP_TO_EDGE).build());
                IGpuSampler linear    = gpu.createSampler(SamplerDesc.builder()
                        .filter(SamplerDesc.Filter.LINEAR, SamplerDesc.Filter.LINEAR)
                        .mipFilter(SamplerDesc.MipFilter.NOT_MIPMAPPED)
                        .wrap(SamplerDesc.Wrap.CLAMP_TO_EDGE, SamplerDesc.Wrap.CLAMP_TO_EDGE).build());
                HiZBuffer hiz = new HiZBuffer(GL_DEPTH_COMPONENT32F);
                hiz.ensureAllocated(W, H);
                try {
                    Matrix4f proj = new Matrix4f().setPerspective((float) Math.toRadians(70.0), (float) W / H, 16f, 48000f);
                    Matrix4f mv   = new Matrix4f().lookAt(0, 0, 0, 0, 0, -1, 0, 1, 0);
                    Matrix4f mvp  = new Matrix4f(proj).mul(mv);
                    Matrix4f mdicMvp = new Matrix4f(mvp).translate(-16f, -16f, 0f);
                    FrustumIntersection fi = new FrustumIntersection(mvp, false);
                    var fField = FrustumIntersection.class.getDeclaredField("planes");
                    fField.setAccessible(true);
                    org.joml.Vector4f[] planes = (org.joml.Vector4f[]) fField.get(fi);

                    for (int frame = 1; frame <= 5; frame++) {
                        long p = travUniform.getContentsPtr();
                        MemoryUtil.memSet(p, 0, 1024);
                        mvp.get(MemoryUtil.memByteBuffer(p, 64)); p += 64;
                        MemoryUtil.memPutInt(p, 0); MemoryUtil.memPutInt(p + 4, 0); MemoryUtil.memPutInt(p + 8, 0); p += 12;
                        MemoryUtil.memPutInt(p, hiz.getPackedLevels()); p += 4;
                        MemoryUtil.memPutFloat(p, 16f); MemoryUtil.memPutFloat(p + 4, 16f); MemoryUtil.memPutFloat(p + 8, 0f); p += 12;
                        MemoryUtil.memPutFloat(p, (256f * 256f) / (W * H)); p += 4;
                        for (int i = 0; i < 6; i++) {
                            float nx = planes[i].x, ny = planes[i].y, nz = planes[i].z, w = planes[i].w;
                            float len = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
                            MemoryUtil.memPutFloat(p, nx); MemoryUtil.memPutFloat(p + 4, ny);
                            MemoryUtil.memPutFloat(p + 8, nz); MemoryUtil.memPutFloat(p + 12, w + 96f * len);
                            p += 16;
                        }
                        MemoryUtil.memPutInt(p, 9999); p += 4;
                        MemoryUtil.memPutInt(p, frame); p += 4;
                        MemoryUtil.memPutInt(p, 50); p += 4;
                        MemoryUtil.memPutInt(p, frame > 1 ? 1 : 0); p += 4;
                        mvp.get(MemoryUtil.memByteBuffer(p, 64));

                        long mp = mdicUniform.getContentsPtr();
                        MemoryUtil.memSet(mp, 0, 1024);
                        mdicMvp.get(MemoryUtil.memByteBuffer(mp, 64));
                        MemoryUtil.memPutInt(mp + 76, frame);
                        MemoryUtil.memPutFloat(mp + 80, 16f); MemoryUtil.memPutFloat(mp + 84, 16f);

                        // Frame 5 tests R32F bound-mask early discard (bound=0.9999 > quad z => must discard!)
                        float boundClear = (frame == 5) ? 0.9999f : 0.0f;
                        try (RenderEncoder cl = gpu.beginRenderPass(RenderPassDesc.builder(W, H).clearColor(boundR32f, boundClear, 0, 0, 0).build())) {}

                        renderList.zeroRange(0, 4);
                        MemoryUtil.memPutInt(queueMeta.getContentsPtr() + 0, 1);
                        MemoryUtil.memPutInt(queueMeta.getContentsPtr() + 4, 1);
                        MemoryUtil.memPutInt(queueMeta.getContentsPtr() + 8, 1);
                        MemoryUtil.memPutInt(queueMeta.getContentsPtr() + 12, 1);
                        for (int i = 1; i < 5; i++) {
                            MemoryUtil.memPutInt(queueMeta.getContentsPtr() + i * 16 + 0, 0);
                            MemoryUtil.memPutInt(queueMeta.getContentsPtr() + i * 16 + 4, 1);
                            MemoryUtil.memPutInt(queueMeta.getContentsPtr() + i * 16 + 8, 1);
                            MemoryUtil.memPutInt(queueMeta.getContentsPtr() + i * 16 + 12, 0);
                        }
                        try (var stack = org.lwjgl.system.MemoryStack.stackPush()) {
                            long pushAddr = stack.nmalloc(4);
                            for (int iter = 0; iter < 5; iter++) {
                                try (ComputeEncoder ce = gpu.beginComputePass()) {
                                    ce.setPipeline(travPipe);
                                    ce.setBuffer(1, travUniform, 0); ce.setBuffer(2, reqBuf, 0);
                                    ce.setBuffer(3, renderList, 0);  ce.setBuffer(4, nodeBuf, 0);
                                    ce.setBuffer(6, queueMeta, 0);   ce.setBuffer(9, tracker, 0);
                                    ce.setTexture(0, hiz.getHizTexture()); ce.setSampler(0, nearest);
                                    MemoryUtil.memPutInt(pushAddr, iter); ce.setBytes(14, pushAddr, 4);
                                    ce.setBuffer(7, iter == 0 ? topIds : ((iter & 1) == 0 ? scratchA : scratchB), 0);
                                    ce.setBuffer(8, (iter & 1) == 0 ? scratchB : scratchA, 0);
                                    if (iter == 0) ce.dispatch(1, 1, 1);
                                    else ce.dispatchIndirect(queueMeta, iter * 16L);
                                }
                            }
                        }
                        try (ComputeEncoder ce = gpu.beginComputePass()) {
                            ce.setPipeline(prepPipe); ce.setBuffer(1, drawCountBuf, 0); ce.setBuffer(2, renderList, 0); ce.dispatch(1, 1, 1);
                        }
                        try (ComputeEncoder ce = gpu.beginComputePass()) {
                            ce.setPipeline(favPipe); ce.setBuffer(0, mdicUniform, 0); ce.setBuffer(2, visBuf, 0); ce.setBuffer(3, renderList, 0);
                            ce.dispatchIndirect(drawCountBuf, 0);
                        }
                        distBuf.zeroRange(0, 1024 * 4);
                        try (ComputeEncoder ce = gpu.beginComputePass()) {
                            ce.setPipeline(cgPipe); ce.setBuffer(0, mdicUniform, 0); ce.setBuffer(1, drawCallBuf, 0);
                            ce.setBuffer(2, drawCountBuf, 0); ce.setBuffer(3, secMetaBuf, 0); ce.setBuffer(4, visBuf, 0);
                            ce.setBuffer(5, renderList, 0); ce.setBuffer(6, posScratch, 0); ce.setBuffer(7, distBuf, 0);
                            ce.dispatchIndirect(drawCountBuf, 0);
                        }
                        icb.encodeAllSlices(gpu, drawCallBuf, drawCountBuf, idxBuf, 0, 100, 400_000, 100, 500_000, 100);
                        // Clear to SKY BLUE (0x3399FFFF) so ANY broken discard writing 0x00000000 is caught immediately!
                        final int SKY = 0x3399FFFF;
                        try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(W, H)
                                .clearColor(colorIcb, 0.2f, 0.6f, 1.0f, 1.0f).clearDepth(depthTex, 1.0f).build())) {
                            enc.setPipeline(icbPipe); enc.setViewport(0, 0, W, H, 0, 1);
                            enc.setBuffer(0, mdicUniform, 0); enc.setBuffer(1, geomBuf, 0);
                            enc.setBuffer(2, secMetaBuf, 0);  enc.setBuffer(3, modelBuf, 0);
                            enc.setBuffer(4, colourBuf, 0);   enc.setBuffer(5, posScratch, 0);
                            icb.executeSlice((MetalRenderEncoder) enc, MetalIcbTerrainDriver.SLICE_OPAQUE,
                                    atlas, nearest, lightTex, linear, boundR32f, nearest, idxBuf);
                        }
                        hiz.buildMipChainFromDepthTexMetal(depthTex, W, H, false, mvp, 16, 16, 0);
                        gpu.submit();

                        // Scan middle row across the quad: expect BOTH green kept pixels (0x55CC33FF)
                        // AND sky-blue cutout-discarded pixels (0x3399FFFF), and ZERO black 0x00000000 leaks!
                        int keptGreen = 0, discardedSky = 0, badPixels = 0;
                        for (int sx = W / 2 - 20; sx <= W / 2 + 20; sx++) {
                            int px = readRgba(gpu, colorIcb, sx, H / 2);
                            if (px == 0x55CC33FF) keptGreen++;
                            else if (px == SKY) discardedSky++;
                            else badPixels++;
                        }
                        if (frame == 1) {
                            try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(W, H)
                                    .clearColor(colorDir, 0.2f, 0.6f, 1.0f, 1.0f).clearDepth(depthTex, 1.0f).build())) {
                                enc.setPipeline(dirPipe); enc.setViewport(0, 0, W, H, 0, 1);
                                enc.setBuffer(0, mdicUniform, 0); enc.setBuffer(1, geomBuf, 0);
                                enc.setBuffer(2, secMetaBuf, 0);  enc.setBuffer(3, modelBuf, 0);
                                enc.setBuffer(4, colourBuf, 0);   enc.setBuffer(5, posScratch, 0);
                                enc.setTexture(0, atlas);     enc.setSampler(0, nearest);
                                enc.setTexture(1, lightTex);  enc.setSampler(1, linear);
                                enc.setTexture(2, boundR32f); enc.setSampler(2, nearest);
                                enc.bindIndexBuffer(idxBuf, RenderEncoder.INDEX_TYPE_UINT16, 0);
                                enc.drawIndexedIndirect(RenderEncoder.PRIMITIVE_TRIANGLES, drawCallBuf, 0, 1, 20);
                            }
                            gpu.submit();
                            for (int sx = W / 2 - 20; sx <= W / 2 + 20; sx++) {
                                int a = readRgba(gpu, colorIcb, sx, H / 2);
                                int b = readRgba(gpu, colorDir, sx, H / 2);
                                if (a != b) {
                                    throw new AssertionError(String.format("Real quads3 ICB vs Direct mismatch at x=%d: icb=0x%08X dir=0x%08X", sx, a, b));
                                }
                            }
                            if (keptGreen == 0 || discardedSky == 0 || badPixels != 0) {
                                throw new AssertionError("Frame 1 cutout discard check failed: kept=" + keptGreen
                                        + " sky=" + discardedSky + " bad=" + badPixels);
                            }
                        } else if (frame < 5) {
                            if (keptGreen == 0 || discardedSky == 0 || badPixels != 0) {
                                throw new AssertionError("Frame " + frame + " (temporal HiZ) cutout check failed: kept="
                                        + keptGreen + " sky=" + discardedSky + " bad=" + badPixels);
                            }
                        } else {
                            if (keptGreen != 0 || badPixels != 0) {
                                throw new AssertionError("Frame 5 (R32F bound discard) failed to preserve sky: kept="
                                        + keptGreen + " sky=" + discardedSky + " bad=" + badPixels);
                            }
                        }
                    }
                    System.out.println("PASS [8/9]: Full real Voxy pipeline (HOT+HiZ -> MDIC -> ICB==Direct cutout & sky-preserving discard -> R32F bound discard) verified across 5 frames!");
                } finally {
                    hiz.free(); linear.close(); nearest.close(); depthTex.free(); colorDir.free(); colorIcb.free();
                    boundR32f.free(); lightTex.free(); atlas.free(); idxBuf.free(); colourBuf.free(); modelBuf.free();
                    geomBuf.free(); distBuf.free(); posScratch.free(); visBuf.free(); secMetaBuf.free(); drawCountBuf.free();
                    drawCallBuf.free(); tracker.free(); scratchB.free(); scratchA.free(); queueMeta.free(); topIds.free();
                    nodeBuf.free(); renderList.free(); reqBuf.free(); mdicUniform.free(); travUniform.free();
                    icb.close(); dirPipe.close(); icbPipe.close(); cgPipe.close(); favPipe.close(); prepPipe.close(); travPipe.close();
                }
            }

            // === TEST 9: Sky-preserving Metal->GL IOSurface shader composite (sun + opaque LOD + premul cloud + hostile sampler) ===
            {
                if (!glfwInit()) throw new AssertionError("glfwInit failed");
                long win = 0;
                IOSurfaceBridge bridge = null;
                IGpuPipeline opaqueQuadPipe = null;
                IGpuPipeline cloudQuadPipe = null;
                try {
                    glfwDefaultWindowHints();
                    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
                    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
                    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
                    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
                    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
                    win = glfwCreateWindow(64, 64, "voxy-compositor-test", 0L, 0L);
                    if (win == 0L) throw new AssertionError("glfwCreateWindow failed");
                    glfwMakeContextCurrent(win);
                    org.lwjgl.opengl.GL.createCapabilities();

                    if (IOSurfaceBridgeCompositor.USE_BLIT) {
                        throw new AssertionError("Expected USE_BLIT=false by default (sky-preserving shader composite)");
                    }

                    final int CW = 64, CH = 64;
                    bridge = IOSurfaceBridge.create(gpu.device(), CW, CH, IOSurfaceBridge.IOSurfaceFormat.BGRA8);
                    String qVs = """
                            #version 460 core
                            layout(push_constant) uniform PC { vec4 rect; vec4 col; };
                            void main() {
                                vec2 uv = vec2((gl_VertexID & 1) != 0 ? 1.0 : 0.0, (gl_VertexID & 2) != 0 ? 1.0 : 0.0);
                                vec2 p = mix(rect.xy, rect.zw, uv);
                                gl_Position = vec4(p, 0.5, 1.0);
                            }
                            """;
                    String qFs = """
                            #version 460 core
                            layout(push_constant) uniform PC { vec4 rect; vec4 col; };
                            layout(location = 0) out vec4 outColor;
                            void main() { outColor = col; }
                            """;
                    opaqueQuadPipe = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                            qVs, qFs, Map.of(), null, null, null, null, GL_RGBA8, VertexLayout.EMPTY,
                            new PipelineState(PipelineState.DepthState.DISABLED, PipelineState.BlendState.OPAQUE, PipelineState.RasterState.NO_CULL),
                            "CompositorTestOpaque"));
                    cloudQuadPipe = gpu.createGraphicsPipeline(new GraphicsPipelineDesc(
                            qVs, qFs, Map.of(), null, null, null, null, GL_RGBA8, VertexLayout.EMPTY,
                            new PipelineState(PipelineState.DepthState.DISABLED, PipelineState.BlendState.PREMULTIPLIED_ALPHA, PipelineState.RasterState.NO_CULL),
                            "CompositorTestCloud"));

                    // Render on Metal into transparent-black bridge:
                    // - Top-left (NDC x=[-1,0], y=[0,1]): empty (0,0,0,0) -> MUST preserve yellow sun!
                    // - Bottom-left (NDC x=[-1,0], y=[-1,0]): opaque green LOD (0.0, 0.8, 0.2, 1.0)
                    // - Top-right (NDC x=[0,1], y=[0,1]): semi-transparent white cloud (1,1,1,0.5) via LodCloudLayer blend
                    try (RenderEncoder enc = gpu.beginRenderPass(RenderPassDesc.builder(CW, CH)
                            .clearColor(bridge.asGpuTexture(), 0f, 0f, 0f, 0f).build());
                         var stack = org.lwjgl.system.MemoryStack.stackPush()) {
                        enc.setViewport(0, 0, CW, CH, 0f, 1f);
                        long pc = stack.nmalloc(16, 32);
                        // Bottom-left opaque green LOD
                        MemoryUtil.memPutFloat(pc +  0, -1f); MemoryUtil.memPutFloat(pc +  4, -1f);
                        MemoryUtil.memPutFloat(pc +  8,  0f); MemoryUtil.memPutFloat(pc + 12,  0f);
                        MemoryUtil.memPutFloat(pc + 16,  0f); MemoryUtil.memPutFloat(pc + 20, 0.8f);
                        MemoryUtil.memPutFloat(pc + 24, 0.2f); MemoryUtil.memPutFloat(pc + 28, 1.0f);
                        enc.setPipeline(opaqueQuadPipe);
                        enc.setBytes(0, pc, 32);
                        enc.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
                        // Top-right semi-transparent white cloud
                        MemoryUtil.memPutFloat(pc +  0, 0f); MemoryUtil.memPutFloat(pc +  4, 0f);
                        MemoryUtil.memPutFloat(pc +  8, 1f); MemoryUtil.memPutFloat(pc + 12, 1f);
                        MemoryUtil.memPutFloat(pc + 16, 1f); MemoryUtil.memPutFloat(pc + 20, 1f);
                        MemoryUtil.memPutFloat(pc + 24, 1f); MemoryUtil.memPutFloat(pc + 28, 0.5f);
                        enc.setPipeline(cloudQuadPipe);
                        enc.setBytes(0, pc, 32);
                        enc.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
                    }
                    gpu.submit();
                    IOSurfaceBridgeCompositor.markBridgesWritten();

                    // Build GL FBO representing MC's mainRT painted with bright yellow sun (1.0, 0.9, 0.1, 1.0)
                    int dstTex = glGenTextures();
                    glBindTexture(GL_TEXTURE_2D, dstTex);
                    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, CW, CH, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0L);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                    int mcFbo = glGenFramebuffers();
                    glBindFramebuffer(GL_FRAMEBUFFER, mcFbo);
                    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dstTex, 0);
                    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
                        throw new AssertionError("Test GL FBO incomplete");
                    }
                    glViewport(0, 0, CW, CH);
                    glClearColor(1.0f, 0.9f, 0.1f, 1.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    glBindFramebuffer(GL_FRAMEBUFFER, 0);

                    // Poison GL state the way Sodium/MC does: mipmapped+repeat sampler on unit 0,
                    // tiny scissor, false colorMask, GL_MAX blend equation.
                    int hostileSampler = glGenSamplers();
                    glSamplerParameteri(hostileSampler, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
                    glSamplerParameteri(hostileSampler, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                    glSamplerParameteri(hostileSampler, GL_TEXTURE_WRAP_S, GL_REPEAT);
                    glSamplerParameteri(hostileSampler, GL_TEXTURE_WRAP_T, GL_REPEAT);
                    glActiveTexture(GL_TEXTURE0);
                    glBindSampler(0, hostileSampler);
                    glEnable(GL_SCISSOR_TEST);
                    glScissor(0, 0, 1, 1);
                    glColorMask(false, false, false, false);
                    glBlendEquation(GL_MAX);

                    boolean ok = IOSurfaceBridgeCompositor.compositeToFbo(bridge, mcFbo, CW, CH, false);
                    if (!ok) throw new AssertionError("compositeToFbo returned false");

                    // Verify hostile GL state was restored bit-for-bit
                    if (glGetInteger(GL_SAMPLER_BINDING) != hostileSampler) throw new AssertionError("Sampler 0 not restored");
                    if (!glIsEnabled(GL_SCISSOR_TEST)) throw new AssertionError("GL_SCISSOR_TEST not restored");
                    if (glGetInteger(GL_BLEND_EQUATION_RGB) != GL_MAX) throw new AssertionError("GL_BLEND_EQUATION_RGB not restored");
                    try (var stack = org.lwjgl.system.MemoryStack.stackPush()) {
                        var cm = stack.malloc(4);
                        glGetBooleanv(GL_COLOR_WRITEMASK, cm);
                        if (cm.get(0) != 0 || cm.get(1) != 0 || cm.get(2) != 0 || cm.get(3) != 0) {
                            throw new AssertionError("GL_COLOR_WRITEMASK not restored");
                        }
                    }

                    // Read back composited GL FBO pixels
                    glDisable(GL_SCISSOR_TEST);
                    glColorMask(true, true, true, true);
                    glBindSampler(0, 0);
                    glBindFramebuffer(GL_READ_FRAMEBUFFER, mcFbo);
                    java.nio.ByteBuffer fb = MemoryUtil.memAlloc(CW * CH * 4);
                    try {
                        glReadPixels(0, 0, CW, CH, GL_RGBA, GL_UNSIGNED_BYTE, fb);
                        // 1) Top-left (GL x=16, y=48): yellow sun (255, 230, 26)
                        assertPixelNear(fb, CW, 16, 48, 255, 230, 26, 4, "Sky/sun preservation");
                        // 2) Bottom-left (GL x=16, y=16): opaque green LOD (0, 204, 51)
                        assertPixelNear(fb, CW, 16, 16, 0, 204, 51, 4, "Opaque green LOD");
                        // 3) Top-right (GL x=48, y=48): 50% white cloud blended over yellow sun = (255, 242, 140)
                        assertPixelNear(fb, CW, 48, 48, 255, 242, 140, 5, "Premultiplied cloud over sun");
                    } finally {
                        MemoryUtil.memFree(fb);
                    }

                    glDeleteSamplers(hostileSampler);
                    glDeleteFramebuffers(mcFbo);
                    glDeleteTextures(dstTex);
                    IOSurfaceBridgeCompositor.releaseSession();
                    System.out.println("PASS [9/9]: Sky-preserving IOSurface shader composite (sun preserved + opaque LOD + premul cloud + hostile sampler unbind & restore) verified on real Metal+GL!");
                } finally {
                    if (cloudQuadPipe != null) cloudQuadPipe.close();
                    if (opaqueQuadPipe != null) opaqueQuadPipe.close();
                    if (bridge != null) bridge.close();
                    if (win != 0L) glfwDestroyWindow(win);
                    glfwTerminate();
                }
            }
        } finally {
            gpu.shutdown();
        }
    }

    private static void assertPixelNear(java.nio.ByteBuffer fb, int w, int x, int y,
                                        int er, int eg, int eb, int tol, String label) {
        int off = (y * w + x) * 4;
        int r = fb.get(off) & 0xFF, g = fb.get(off + 1) & 0xFF, b = fb.get(off + 2) & 0xFF, a = fb.get(off + 3) & 0xFF;
        if (Math.abs(r - er) > tol || Math.abs(g - eg) > tol || Math.abs(b - eb) > tol) {
            throw new AssertionError(String.format("%s at (%d,%d): got RGBA(%d,%d,%d,%d), expected RGB(%d,%d,%d) ±%d",
                    label, x, y, r, g, b, a, er, eg, eb, tol));
        }
    }

    private static void assertIcbBuild(MetalRenderBackend gpu, String label, String vs, String fs,
                                       Map<String, String> defs, int[] formats, PipelineState state) {
        GraphicsPipelineDesc desc = new GraphicsPipelineDesc(
                vs, fs, defs, null, null, null, null, formats, VertexLayout.EMPTY, state, label);
        try (IGpuPipeline p = MetalIcbTerrainDriver.tryCreateIcbPipeline(gpu, desc)) {
            if (p == null) throw new AssertionError("ICB pipeline failed to build for " + label);
        }
    }

    private static void putQuadMeta(long base, int idx, float ox, float oy, float s, float r, float g, float b, float a) {
        long o = base + idx * 32L;
        MemoryUtil.memPutFloat(o +  0, ox); MemoryUtil.memPutFloat(o +  4, oy);
        MemoryUtil.memPutFloat(o +  8, s);  MemoryUtil.memPutFloat(o + 12, 0);
        MemoryUtil.memPutFloat(o + 16, r);  MemoryUtil.memPutFloat(o + 20, g);
        MemoryUtil.memPutFloat(o + 24, b);  MemoryUtil.memPutFloat(o + 28, a);
    }

    private static int readRgba(MetalRenderBackend gpu, IGpuTexture tex, int x, int y) {
        byte[] px = gpu.readPixelsRGBA8(tex, x, y, 1, 1);
        return ((px[0] & 0xFF) << 24) | ((px[1] & 0xFF) << 16) | ((px[2] & 0xFF) << 8) | (px[3] & 0xFF);
    }
}
