package me.cortex.voxy.client.core.metal;

import me.cortex.voxy.client.core.gpu.ComputeEncoder;
import me.cortex.voxy.client.core.gpu.ComputePipelineDesc;
import me.cortex.voxy.client.core.gpu.GraphicsPipelineDesc;
import me.cortex.voxy.client.core.gpu.IGpuBuffer;
import me.cortex.voxy.client.core.gpu.IGpuPipeline;
import me.cortex.voxy.client.core.gpu.IGpuSampler;
import me.cortex.voxy.client.core.gpu.IGpuTexture;
import me.cortex.voxy.client.core.gpu.shader.RuntimeShaderCompiler;
import me.cortex.voxy.common.Logger;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * GPU-driven Metal 3.0 Indirect Command Buffer (ICB) driver for MDIC terrain.
 *
 * Eliminates BOTH WAIT #2 (the mid-frame submit() between buildDrawCalls and
 * renderTerrainMetal) AND the CPU draw loop:
 *  1) Rewrites SPIRV-Cross vertex/fragment MSL direct [[texture(n)]]/[[sampler(n)]]
 *     parameters into a Metal 3.0 argument buffer struct at [[buffer(15)]], which
 *     makes quads3.vert + quads.frag (including discard_fragment & dfdx) 100% valid
 *     with supportIndirectCommandBuffers = YES on Apple Silicon (macOS 13+).
 *  2) Runs a 2-pass GPU compute encoder immediately after buildDrawCalls (in the
 *     same command buffer — zero CPU stall):
 *       - Pass A (1 thread): reads drawCountCallBuffer[3/4/5], writes clamped
 *         MTLIndirectCommandBufferExecutionRange structs and indirect dispatch sizes.
 *       - Pass B (separate compute encoder): dispatchIndirect encodes only the
 *         live draws (with native baseInstance) into the MTLIndirectCommandBuffer.
 *  3) renderOpaqueMetal / renderTemporalMetal / renderTranslucentMetal each issue
 *     ONE executeCommandsInBuffer call with inline 64-byte texture resource IDs.
 *
 * Kill switch: VOXY_METAL_ICB=0 reverts to native direct-draw batching.
 */
public final class MetalIcbTerrainDriver implements AutoCloseable {

    public static final boolean ENABLED = !"0".equals(System.getenv("VOXY_METAL_ICB"));

    public static final int SLICE_OPAQUE = 0;
    public static final int SLICE_TRANSLUCENT = 1;
    public static final int SLICE_TEMPORAL = 2;

    public static final int TEX_ARG_BUFFER_BINDING = 15;
    private static final int MAX_TEX_SLOTS = 4;

    // Capacities per slice inside the single shared ICB.
    // With cmdgen draw merging (~2.6 draws/visible section), 65k opaque covers
    // ~25,000 simultaneously visible sections (well past RD=10).
    public static final int OPAQUE_CAP = 65_536;
    public static final int TRANS_CAP  = 16_384;
    public static final int TEMP_CAP   = 16_384;
    public static final int TOTAL_CAP  = OPAQUE_CAP + TRANS_CAP + TEMP_CAP;

    private static final int OPAQUE_BASE = 0;
    private static final int TRANS_BASE  = OPAQUE_CAP;
    private static final int TEMP_BASE   = OPAQUE_CAP + TRANS_CAP;

    // Offsets inside metaBuf (128 bytes):
    //   0..47:  3 x MTLDispatchThreadgroupsIndirectArguments (16-byte stride)
    //   48..71: 3 x MTLIndirectCommandBufferExecutionRange   (8-byte stride)
    private static final long DISPATCH_OFF_OPAQUE = 0;
    private static final long DISPATCH_OFF_TRANS  = 16;
    private static final long DISPATCH_OFF_TEMP   = 32;
    private static final long EXEC_OFF_OPAQUE     = 48;
    private static final long EXEC_OFF_TRANS      = 56;
    private static final long EXEC_OFF_TEMP       = 64;

    private static final String TEX_ARG_STRUCT_MSL = """
            struct VoxyIcbTexArgs {
                texture2d<float> tex0 [[id(0)]];
                texture2d<float> tex1 [[id(1)]];
                texture2d<float> tex2 [[id(2)]];
                texture2d<float> tex3 [[id(3)]];
                sampler samp0 [[id(4)]];
                sampler samp1 [[id(5)]];
                sampler samp2 [[id(6)]];
                sampler samp3 [[id(7)]];
            };
            """;

    // Pass A (1 thread): reads drawCountCallBuffer[3/4/5] and writes both the
    // indirect compute dispatch sizes for Pass B and the ICB execution ranges.
    private static final String MSL_PREP_ICB = """
            #include <metal_stdlib>
            using namespace metal;

            struct PrepParams {
                uint opaqueMax;
                uint transMax;
                uint tempMax;
                uint transBase;
                uint tempBase;
                uint pad0;
                uint pad1;
                uint pad2;
            };

            struct DispatchArgs {
                uint x;
                uint y;
                uint z;
                uint pad;
            };

            struct ExecRange {
                uint location;
                uint length;
            };

            struct MetaBuf {
                DispatchArgs dispatch[3];
                ExecRange exec[3];
            };

            kernel void main0(
                    constant PrepParams& p [[buffer(0)]],
                    const device uint* drawCounts [[buffer(1)]],
                    device MetaBuf& meta [[buffer(2)]]) {
                uint o = min(drawCounts[3], p.opaqueMax);
                uint t = min(drawCounts[4], p.transMax);
                uint m = min(drawCounts[5], p.tempMax);

                meta.dispatch[0] = { (o + 127u) >> 7u, 1u, 1u, 0u };
                meta.dispatch[1] = { (t + 127u) >> 7u, 1u, 1u, 0u };
                meta.dispatch[2] = { (m + 127u) >> 7u, 1u, 1u, 0u };

                meta.exec[0] = { 0u, o };
                meta.exec[1] = { p.transBase, t };
                meta.exec[2] = { p.tempBase, m };
            }
            """;

    // Pass B (128 threads/group, indirect): encodes only the live draws for a
    // slice directly into the MTLIndirectCommandBuffer with native baseInstance.
    private static final String MSL_ENCODE_ICB = """
            #include <metal_stdlib>
            using namespace metal;

            struct DrawCmd {
                uint count;
                uint instanceCount;
                uint firstIndex;
                int  baseVertex;
                uint baseInstance;
            };

            struct EncodeArgs {
                command_buffer icb;
                const device uint16_t* indexBuf;
                uint drawOffset;
                uint sliceBase;
                uint countWordIdx;
                uint maxDraws;
            };

            kernel void main0(
                    constant EncodeArgs& args [[buffer(0)]],
                    const device DrawCmd* drawCalls [[buffer(1)]],
                    const device uint* drawCounts [[buffer(2)]],
                    uint gid [[thread_position_in_grid]]) {
                uint actual = min(drawCounts[args.countWordIdx], args.maxDraws);
                if (gid >= actual) return;

                DrawCmd c = drawCalls[args.drawOffset + gid];
                render_command rcmd(args.icb, args.sliceBase + gid);
                if (c.count == 0u || c.instanceCount == 0u) {
                    rcmd.reset();
                } else {
                    rcmd.draw_indexed_primitives(
                            primitive_type::triangle,
                            c.count,
                            args.indexBuf + c.firstIndex,
                            c.instanceCount,
                            c.baseVertex,
                            c.baseInstance);
                }
            }
            """;

    private static final Pattern TEX_PARAM_PATTERN = Pattern.compile(
            "^texture2d<float>\\s+(\\w+)\\s*\\[\\[texture\\((\\d+)\\)\\]\\]$");
    private static final Pattern SAMP_PARAM_PATTERN = Pattern.compile(
            "^sampler\\s+(\\w+)\\s*\\[\\[sampler\\((\\d+)\\)\\]\\]$");

    private final long icbHandle;
    private final long icbGpuId;
    private final IGpuPipeline prepPipeline;
    private final IGpuPipeline encodePipeline;
    private final IGpuBuffer metaBuf;
    private boolean closed;

    private MetalIcbTerrainDriver(MetalRenderBackend backend) {
        int cmdTypes = MetalNative.MTLIndirectCommandTypeDrawIndexed;
        int opts = MetalNative.MTLIndirectCommandBufferOptionInheritPipelineState
                | MetalNative.MTLIndirectCommandBufferOptionInheritBuffers
                | 0x4; // Private storage: GPU-only encode + execute, no CPU cache snooping
        this.icbHandle = MetalNative.mtlDeviceNewIndirectCommandBuffer(
                backend.device(), cmdTypes, TOTAL_CAP, opts);
        if (this.icbHandle == 0) {
            throw new RuntimeException("Failed to allocate MDIC MTLIndirectCommandBuffer (" + TOTAL_CAP + " cmds)");
        }
        MetalNative.mtlSetLabel(this.icbHandle, "Voxy.MDIC.ICB");
        this.icbGpuId = MetalNative.mtlIndirectCommandBufferGetGpuResourceId(this.icbHandle);
        if (this.icbGpuId == 0) {
            MetalNative.mtlRelease(this.icbHandle);
            throw new RuntimeException("MTLIndirectCommandBuffer.gpuResourceID unavailable (requires macOS 13+)");
        }
        this.prepPipeline = backend.createComputePipeline(new ComputePipelineDesc(
                null, null, MSL_PREP_ICB, null, 1, 1, 1, "MDIC.icbPrep"));
        this.encodePipeline = backend.createComputePipeline(new ComputePipelineDesc(
                null, null, MSL_ENCODE_ICB, null, 128, 1, 1, "MDIC.icbEncode"));
        this.metaBuf = backend.createBuffer(128);
    }

    /**
     * Attempts to create the GPU-driven ICB driver. Returns null on failure
     * (e.g., VOXY_METAL_ICB=0 or macOS < 13) so callers fall back cleanly.
     */
    public static MetalIcbTerrainDriver tryCreate(MetalRenderBackend backend) {
        if (!ENABLED) {
            Logger.info("[Metal-ICB] GPU-driven ICB OFF (VOXY_METAL_ICB=0)");
            return null;
        }
        try {
            return new MetalIcbTerrainDriver(backend);
        } catch (Throwable t) {
            Logger.warn("[Metal-ICB] Failed to initialize GPU-driven ICB, falling back to direct draw batching: " + t.getMessage());
            return null;
        }
    }

    /**
     * Compiles GLSL -> MSL, rewrites direct texture/sampler parameters into the
     * Metal 3.0 argument buffer struct at [[buffer(15)]], and links the pipeline
     * with {@code supportIndirectCommandBuffers = YES}. Returns null if any step
     * fails so callers can fall back to the non-ICB pipeline cleanly.
     */
    public static IGpuPipeline tryCreateIcbPipeline(MetalRenderBackend backend, GraphicsPipelineDesc desc) {
        try {
            Map<String, String> icbDefs = new LinkedHashMap<>(desc.defines);
            icbDefs.put("VOXY_METAL_ICB", "");

            var vertRes = RuntimeShaderCompiler.compile(
                    desc.vertexGlsl, RuntimeShaderCompiler.Stage.VERTEX, icbDefs,
                    RuntimeShaderCompiler.Target.METAL_MSL);
            var fragRes = RuntimeShaderCompiler.compile(
                    desc.fragmentGlsl, RuntimeShaderCompiler.Stage.FRAGMENT, icbDefs,
                    RuntimeShaderCompiler.Target.METAL_MSL);

            String vertMsl = rewriteMslForIcb(vertRes.mslSource());
            String fragMsl = rewriteMslForIcb(fragRes.mslSource());
            if (vertMsl == null || fragMsl == null) {
                Logger.warn("[Metal-ICB] Could not rewrite MSL textures into argument buffer for " + desc.label);
                return null;
            }
            GraphicsPipelineDesc icbDesc = new GraphicsPipelineDesc(
                    null, null, null,
                    vertMsl, fragMsl, null, null,
                    desc.colorAttachmentFormats,
                    desc.vertexLayout,
                    desc.state,
                    desc.label + ".ICB")
                    .withIndirectCommandBufferUsage(true);
            return backend.createGraphicsPipeline(icbDesc);
        } catch (Throwable t) {
            Logger.warn("[Metal-ICB] ICB pipeline build failed for " + desc.label + ": " + t.getMessage());
            return null;
        }
    }

    /**
     * Rewrites SPIRV-Cross generated vertex/fragment MSL so direct
     * {@code [[texture(n)]]} / {@code [[sampler(n)]]} parameters on {@code main0}
     * come from {@code constant VoxyIcbTexArgs& _voxyTexArgs [[buffer(15)]]}.
     */
    public static String rewriteMslForIcb(String msl) {
        if (!msl.contains("[[texture(") && !msl.contains("[[sampler(")) {
            return msl;
        }
        int entryIdx = msl.indexOf(" main0(");
        if (entryIdx < 0) return null;
        int lparen = msl.indexOf('(', entryIdx);
        if (lparen < 0) return null;
        // Find matching ')' for main0's parameter list (no nested parens except [[...]] attributes).
        int depth = 0;
        int rparen = -1;
        for (int i = lparen; i < msl.length(); i++) {
            char c = msl.charAt(i);
            if (c == '(') depth++;
            else if (c == ')') {
                depth--;
                if (depth == 0) {
                    rparen = i;
                    break;
                }
            }
        }
        if (rparen < 0) return null;

        String rawParams = msl.substring(lparen + 1, rparen);
        String[] parts = rawParams.split(",");
        List<String> kept = new ArrayList<>(parts.length + 1);
        Map<String, String> replacements = new LinkedHashMap<>();

        for (String raw : parts) {
            String p = raw.trim();
            if (p.isEmpty()) continue;
            Matcher tm = TEX_PARAM_PATTERN.matcher(p);
            if (tm.matches()) {
                String name = tm.group(1);
                int slot = Integer.parseInt(tm.group(2));
                if (slot < 0 || slot >= MAX_TEX_SLOTS) return null;
                replacements.put(name, "_voxyTexArgs.tex" + slot);
                continue;
            }
            Matcher sm = SAMP_PARAM_PATTERN.matcher(p);
            if (sm.matches()) {
                String name = sm.group(1);
                int slot = Integer.parseInt(sm.group(2));
                if (slot < 0 || slot >= MAX_TEX_SLOTS) return null;
                replacements.put(name, "_voxyTexArgs.samp" + slot);
                continue;
            }
            kept.add(p);
        }

        if (replacements.isEmpty()) {
            return (!msl.contains("[[texture(") && !msl.contains("[[sampler(")) ? msl : null;
        }
        kept.add("constant VoxyIcbTexArgs& _voxyTexArgs [[buffer(" + TEX_ARG_BUFFER_BINDING + ")]]");

        String prefix = msl.substring(0, lparen + 1);
        String body = msl.substring(rparen);
        for (var e : replacements.entrySet()) {
            body = body.replaceAll("\\b" + Pattern.quote(e.getKey()) + "\\b", e.getValue());
        }

        String usingMarker = "using namespace metal;";
        int usingPos = prefix.indexOf(usingMarker);
        if (usingPos < 0) return null;
        int insertPos = usingPos + usingMarker.length();
        String rewritten = prefix.substring(0, insertPos) + "\n\n" + TEX_ARG_STRUCT_MSL
                + prefix.substring(insertPos) + String.join(", ", kept) + body;

        // Defensive check: ensure zero direct texture/sampler entry bindings remain.
        if (rewritten.contains("[[texture(") || rewritten.contains("[[sampler(")) {
            return null;
        }
        return rewritten;
    }

    /**
     * Encodes opaque, translucent, and temporal draw slices directly on the GPU
     * immediately after MDIC's compute prepasses (same command buffer — no submit/wait!).
     */
    public void encodeAllSlices(MetalRenderBackend backend,
                                IGpuBuffer drawCallBuf,
                                IGpuBuffer drawCountBuf,
                                IGpuBuffer indexBuf,
                                int opaqueOffsetCmds, int opaqueMax,
                                int transOffsetCmds,  int transMax,
                                int tempOffsetCmds,   int tempMax) {
        int oMax = Math.max(0, Math.min(opaqueMax, OPAQUE_CAP));
        int tMax = Math.max(0, Math.min(transMax,  TRANS_CAP));
        int mMax = Math.max(0, Math.min(tempMax,   TEMP_CAP));

        // Pass A: 1-thread compute pass writes indirect dispatch args + ICB exec ranges.
        try (MemoryStack stack = MemoryStack.stackPush();
             ComputeEncoder ce = backend.beginComputePass()) {
            long pAddr = stack.nmalloc(32);
            MemoryUtil.memPutInt(pAddr +  0, oMax);
            MemoryUtil.memPutInt(pAddr +  4, tMax);
            MemoryUtil.memPutInt(pAddr +  8, mMax);
            MemoryUtil.memPutInt(pAddr + 12, TRANS_BASE);
            MemoryUtil.memPutInt(pAddr + 16, TEMP_BASE);
            MemoryUtil.memPutInt(pAddr + 20, 0);
            MemoryUtil.memPutInt(pAddr + 24, 0);
            MemoryUtil.memPutInt(pAddr + 28, 0);

            ce.setPipeline(this.prepPipeline);
            ce.setBytes(0, pAddr, 32);
            ce.setBuffer(1, drawCountBuf, 0);
            ce.setBuffer(2, this.metaBuf, 0);
            ce.dispatch(1, 1, 1);
        }

        // Pass B: SEPARATE compute encoder (Metal does not fence indirect dispatch args
        // within one encoder — see CLAUDE.md constraints).
        long idxHandle = ((MetalBuffer) indexBuf).handle();
        long idxGpuAddr = MetalNative.mtlBufferGetGpuAddress(idxHandle);

        try (MemoryStack stack = MemoryStack.stackPush();
             ComputeEncoder ce = backend.beginComputePass()) {
            long ceHandle = ((MetalComputeEncoder) ce).handle();
            MetalNative.mtlComputeEncoderUseResource(ceHandle, this.icbHandle, MetalNative.MTLResourceUsageWrite);
            MetalNative.mtlComputeEncoderUseResource(ceHandle, idxHandle, MetalNative.MTLResourceUsageRead);

            ce.setPipeline(this.encodePipeline);
            ce.setBuffer(1, drawCallBuf, 0);
            ce.setBuffer(2, drawCountBuf, 0);

            long argAddr = stack.nmalloc(32);
            // Opaque slice
            if (oMax > 0) {
                putEncodeArgs(argAddr, this.icbGpuId, idxGpuAddr, opaqueOffsetCmds, OPAQUE_BASE, 3, oMax);
                ce.setBytes(0, argAddr, 32);
                ce.dispatchIndirect(this.metaBuf, DISPATCH_OFF_OPAQUE);
            }
            // Translucent slice
            if (tMax > 0) {
                putEncodeArgs(argAddr, this.icbGpuId, idxGpuAddr, transOffsetCmds, TRANS_BASE, 4, tMax);
                ce.setBytes(0, argAddr, 32);
                ce.dispatchIndirect(this.metaBuf, DISPATCH_OFF_TRANS);
            }
            // Temporal slice
            if (mMax > 0) {
                putEncodeArgs(argAddr, this.icbGpuId, idxGpuAddr, tempOffsetCmds, TEMP_BASE, 5, mMax);
                ce.setBytes(0, argAddr, 32);
                ce.dispatchIndirect(this.metaBuf, DISPATCH_OFF_TEMP);
            }
        }
    }

    private static void putEncodeArgs(long addr, long icbGpuId, long idxGpuAddr,
                                      int drawOffset, int sliceBase, int countWordIdx, int maxDraws) {
        MemoryUtil.memPutLong(addr + 0, icbGpuId);
        MemoryUtil.memPutLong(addr + 8, idxGpuAddr);
        MemoryUtil.memPutInt(addr + 16, drawOffset);
        MemoryUtil.memPutInt(addr + 20, sliceBase);
        MemoryUtil.memPutInt(addr + 24, countWordIdx);
        MemoryUtil.memPutInt(addr + 28, maxDraws);
    }

    /**
     * Executes a GPU-encoded slice inside an open render pass with ONE single
     * {@code executeCommandsInBuffer:indirectBuffer:} call.
     */
    public void executeSlice(MetalRenderEncoder encoder, int slice,
                             IGpuTexture tex0, IGpuSampler samp0,
                             IGpuTexture tex1, IGpuSampler samp1,
                             IGpuTexture tex2, IGpuSampler samp2,
                             IGpuBuffer indexBuf) {
        long encHandle = encoder.handle();
        int bothStages = MetalNative.MTLRenderStageVertex | MetalNative.MTLRenderStageFragment;

        long h0 = tex0 != null ? MetalHandleMap.getHandle(tex0.id()) : 0;
        long h1 = tex1 != null ? MetalHandleMap.getHandle(tex1.id()) : 0;
        long h2 = tex2 != null ? MetalHandleMap.getHandle(tex2.id()) : 0;
        long s0 = samp0 instanceof MetalSampler ms0 ? ms0.handle() : 0;
        long s1 = samp1 instanceof MetalSampler ms1 ? ms1.handle() : 0;
        long s2 = samp2 instanceof MetalSampler ms2 ? ms2.handle() : 0;
        long idxHandle = ((MetalBuffer) indexBuf).handle();

        // Populate the 64-byte Metal 3.0 argument buffer inline via setBytes(15).
        try (MemoryStack stack = MemoryStack.stackPush()) {
            long argAddr = stack.nmalloc(64);
            MemoryUtil.memPutLong(argAddr +  0, h0 != 0 ? MetalNative.mtlTextureGetGpuResourceId(h0) : 0L);
            MemoryUtil.memPutLong(argAddr +  8, h1 != 0 ? MetalNative.mtlTextureGetGpuResourceId(h1) : 0L);
            MemoryUtil.memPutLong(argAddr + 16, h2 != 0 ? MetalNative.mtlTextureGetGpuResourceId(h2) : 0L);
            MemoryUtil.memPutLong(argAddr + 24, 0L);
            MemoryUtil.memPutLong(argAddr + 32, s0 != 0 ? MetalNative.mtlSamplerGetGpuResourceId(s0) : 0L);
            MemoryUtil.memPutLong(argAddr + 40, s1 != 0 ? MetalNative.mtlSamplerGetGpuResourceId(s1) : 0L);
            MemoryUtil.memPutLong(argAddr + 48, s2 != 0 ? MetalNative.mtlSamplerGetGpuResourceId(s2) : 0L);
            MemoryUtil.memPutLong(argAddr + 56, 0L);
            encoder.setBytes(TEX_ARG_BUFFER_BINDING, argAddr, 64);
        }

        // Declare every indirect resource (textures, index buffer, ICB) live to the encoder.
        // Note: MTLSamplerState does not conform to MTLResource and must NOT be passed to useResource.
        int texUsage = MetalNative.MTLResourceUsageRead | MetalNative.MTLResourceUsageSample;
        if (h0 != 0) MetalNative.mtlRenderEncoderUseResource(encHandle, h0, texUsage, bothStages);
        if (h1 != 0) MetalNative.mtlRenderEncoderUseResource(encHandle, h1, texUsage, bothStages);
        if (h2 != 0) MetalNative.mtlRenderEncoderUseResource(encHandle, h2, texUsage, bothStages);
        MetalNative.mtlRenderEncoderUseResource(encHandle, idxHandle,
                MetalNative.MTLResourceUsageRead, MetalNative.MTLRenderStageVertex);
        MetalNative.mtlRenderEncoderUseResource(encHandle, this.icbHandle,
                MetalNative.MTLResourceUsageRead, bothStages);

        long execOff = switch (slice) {
            case SLICE_OPAQUE -> EXEC_OFF_OPAQUE;
            case SLICE_TRANSLUCENT -> EXEC_OFF_TRANS;
            case SLICE_TEMPORAL -> EXEC_OFF_TEMP;
            default -> throw new IllegalArgumentException("Invalid ICB slice: " + slice);
        };
        MetalNative.mtlRenderEncoderExecuteCommandsInBuffer(
                encHandle, this.icbHandle, ((MetalBuffer) this.metaBuf).handle(), execOff);
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        this.prepPipeline.close();
        this.encodePipeline.close();
        this.metaBuf.free();
        MetalNative.mtlRelease(this.icbHandle);
    }
}
