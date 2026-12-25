package me.cortex.voxy.client.core.rendering.util;

import me.cortex.voxy.client.core.gl.shader.ShaderLoader;
import me.cortex.voxy.client.core.gpu.BackendType;
import me.cortex.voxy.client.core.gpu.ComputeEncoder;
import me.cortex.voxy.client.core.gpu.ComputePipelineDesc;
import me.cortex.voxy.client.core.gpu.GraphicsPipelineDesc;
import me.cortex.voxy.client.core.gpu.IGpuBuffer;
import me.cortex.voxy.client.core.gpu.IGpuFramebuffer;
import me.cortex.voxy.client.core.gpu.IGpuPipeline;
import me.cortex.voxy.client.core.gpu.IGpuSampler;
import me.cortex.voxy.client.core.gpu.IGpuTexture;
import me.cortex.voxy.client.core.gpu.PipelineState;
import me.cortex.voxy.client.core.gpu.RenderBackend;
import me.cortex.voxy.client.core.gpu.RenderBackendFactory;
import me.cortex.voxy.client.core.gpu.RenderEncoder;
import me.cortex.voxy.client.core.gpu.RenderPassDesc;
import me.cortex.voxy.client.core.gpu.SamplerDesc;
import me.cortex.voxy.client.core.gpu.VertexLayout;
import org.joml.Matrix4f;
import org.lwjgl.system.MemoryUtil;

import java.util.HashMap;
import java.util.Map;

import static org.lwjgl.opengl.GL11C.GL_DEPTH_COMPONENT;
import static org.lwjgl.opengl.GL11C.GL_TEXTURE_2D;
import static org.lwjgl.opengl.GL30C.GL_DEPTH24_STENCIL8;
import static org.lwjgl.opengl.GL30C.GL_DEPTH_ATTACHMENT;
import static org.lwjgl.opengl.GL30C.GL_R32F;
import static org.lwjgl.opengl.GL12C.GL_TEXTURE_BASE_LEVEL;
import static org.lwjgl.opengl.GL12C.GL_TEXTURE_MAX_LEVEL;
import static me.cortex.voxy.client.core.gl.GLCompat.textureParameteri;

/**
 * Hierarchical-Z buffer — power-of-two depth pyramid sampled by the
 * traversal compute pass for occlusion culling.
 *
 * Build strategy (one per frame): for each mip level i in [0, levels), draw
 * a fullscreen quad with depth-test=ALWAYS into the depth attachment at
 * level i, sampling from the source depth at level (i-1). For i=0 the
 * source is the externally supplied depth texture (vanilla MC's depth
 * target); for i&gt;0 the source is this texture's own previous mip,
 * selected via GL_TEXTURE_BASE_LEVEL/MAX_LEVEL state mutation.
 *
 * M9 status: blit graphics pipeline now flows through the
 * {@link RenderBackend} encoder abstraction — per-mip render pass, draw
 * 4 vertices as TRIANGLE_STRIP (was TRIANGLE_FAN; blit.vsh re-ordered
 * to match). The remaining raw GL calls are
 * {@code glBindTextureUnit} for the source texture (external GL id —
 * no IGpuTexture available; caller side is not yet migrated) and the
 * BASE/MAX_LEVEL mutation that selects the source mip for sampling.
 * Both are sampling-state side effects that GL handles globally; on
 * Metal/Vulkan they will be replaced by per-mip
 * {@code IGpuTexture.createView(level, count)} (the M9 follow-up
 * tracked in M-SERIES-PORT-STATE).
 */
public class HiZBuffer {

    private final RenderBackend backend = RenderBackendFactory.get();
    private final boolean isMetal = this.backend.getType() != BackendType.OPENGL;
    private final IGpuPipeline blitPipeline;
    private final Map<String, IGpuPipeline> metalMip0Pipelines = new HashMap<>();
    private IGpuPipeline metalDownPipeline;
    private IGpuPipeline metalComputeMip0To4;
    private IGpuPipeline metalComputeDown4;
    private IGpuBuffer metalHizParamBuf;
    private final Matrix4f metalHizVP = new Matrix4f();
    private double metalHizCamX, metalHizCamY, metalHizCamZ;
    private int metalHizSrcW, metalHizSrcH;
    private boolean metalHizReady;

    /** Zero-blit native MSL compute HiZ (default ON on Metal; VOXY_HIZ_COMPUTE=0 falls back to render passes). */
    public static final boolean METAL_HIZ_COMPUTE = !"0".equals(System.getenv("VOXY_HIZ_COMPUTE"));

    // Reads Depth32Float directly via depth2d<float, access::read> (zero 8MB blit) and
    // builds mips 0..4 in a single 16x16 threadgroup dispatch with exact Y-flip + Z-remap.
    private static final String MSL_HIZ_MIP0_TO_4 = """
            #include <metal_stdlib>
            using namespace metal;

            struct HizParams {
                uint srcW;
                uint srcH;
                uint dstW;
                uint dstH;
                uint remapZ;
                uint numMips;
                uint baseMip;
                uint pad;
            };

            static inline float remapDepth(float d, uint remapZ) {
                if (remapZ != 0u) return d;
                return (d >= 0.999999f) ? 1.0f : (d * 0.5f + 0.5f);
            }

            kernel void main0(
                    depth2d<float, access::read> srcDepth [[texture(0)]],
                    texture2d<float, access::write> mip0 [[texture(1)]],
                    texture2d<float, access::write> mip1 [[texture(2)]],
                    texture2d<float, access::write> mip2 [[texture(3)]],
                    texture2d<float, access::write> mip3 [[texture(4)]],
                    texture2d<float, access::write> mip4 [[texture(5)]],
                    constant HizParams& p [[buffer(0)]],
                    uint2 gid [[thread_position_in_grid]],
                    uint2 lid [[thread_position_in_threadgroup]],
                    uint2 tgid [[threadgroup_position_in_grid]]) {
                threadgroup float s[16][16];

                float d = 0.0f;
                if (gid.x < p.dstW && gid.y < p.dstH) {
                    uint flipY = (p.dstH - 1u) - gid.y;
                    uint x0 = (gid.x * p.srcW) / p.dstW;
                    uint x1 = min(((gid.x + 1u) * p.srcW + p.dstW - 1u) / p.dstW, p.srcW);
                    uint y0 = (flipY * p.srcH) / p.dstH;
                    uint y1 = min(((flipY + 1u) * p.srcH + p.dstH - 1u) / p.dstH, p.srcH);
                    float maxD = 0.0f;
                    for (uint sy = y0; sy < y1; sy++) {
                        for (uint sx = x0; sx < x1; sx++) {
                            maxD = max(maxD, srcDepth.read(uint2(sx, sy)));
                        }
                    }
                    d = remapDepth(maxD, p.remapZ);
                    mip0.write(float4(d, 0.0f, 0.0f, 1.0f), gid);
                }
                s[lid.y][lid.x] = d;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (p.numMips > 1u && ((lid.x & 1u) == 0u) && ((lid.y & 1u) == 0u)) {
                    float m = max(max(s[lid.y][lid.x], s[lid.y][lid.x + 1u]),
                                  max(s[lid.y + 1u][lid.x], s[lid.y + 1u][lid.x + 1u]));
                    s[lid.y][lid.x] = m;
                    uint2 out = gid >> 1u;
                    if (out.x < max(p.dstW >> 1u, 1u) && out.y < max(p.dstH >> 1u, 1u)) {
                        mip1.write(float4(m, 0.0f, 0.0f, 1.0f), out);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (p.numMips > 2u && ((lid.x & 3u) == 0u) && ((lid.y & 3u) == 0u)) {
                    float m = max(max(s[lid.y][lid.x], s[lid.y][lid.x + 2u]),
                                  max(s[lid.y + 2u][lid.x], s[lid.y + 2u][lid.x + 2u]));
                    s[lid.y][lid.x] = m;
                    uint2 out = gid >> 2u;
                    if (out.x < max(p.dstW >> 2u, 1u) && out.y < max(p.dstH >> 2u, 1u)) {
                        mip2.write(float4(m, 0.0f, 0.0f, 1.0f), out);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (p.numMips > 3u && ((lid.x & 7u) == 0u) && ((lid.y & 7u) == 0u)) {
                    float m = max(max(s[lid.y][lid.x], s[lid.y][lid.x + 4u]),
                                  max(s[lid.y + 4u][lid.x], s[lid.y + 4u][lid.x + 4u]));
                    s[lid.y][lid.x] = m;
                    uint2 out = gid >> 3u;
                    if (out.x < max(p.dstW >> 3u, 1u) && out.y < max(p.dstH >> 3u, 1u)) {
                        mip3.write(float4(m, 0.0f, 0.0f, 1.0f), out);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (p.numMips > 4u && lid.x == 0u && lid.y == 0u) {
                    float m = max(max(s[0][0], s[0][8]), max(s[8][0], s[8][8]));
                    uint2 out = tgid;
                    if (out.x < max(p.dstW >> 4u, 1u) && out.y < max(p.dstH >> 4u, 1u)) {
                        mip4.write(float4(m, 0.0f, 0.0f, 1.0f), out);
                    }
                }
            }
            """;

    private static final String MSL_HIZ_DOWN_4 = """
            #include <metal_stdlib>
            using namespace metal;

            struct HizParams {
                uint srcW;
                uint srcH;
                uint dstW;
                uint dstH;
                uint remapZ;
                uint numMips;
                uint baseMip;
                uint pad;
            };

            kernel void main0(
                    texture2d<float, access::read> srcMip [[texture(0)]],
                    texture2d<float, access::write> out0 [[texture(1)]],
                    texture2d<float, access::write> out1 [[texture(2)]],
                    texture2d<float, access::write> out2 [[texture(3)]],
                    texture2d<float, access::write> out3 [[texture(4)]],
                    constant HizParams& p [[buffer(0)]],
                    uint2 gid [[thread_position_in_grid]],
                    uint2 lid [[thread_position_in_threadgroup]]) {
                threadgroup float s[16][16];
                uint inW = srcMip.get_width();
                uint inH = srcMip.get_height();
                uint2 c0 = min(gid * 2u, uint2(inW - 1u, inH - 1u));
                uint2 c1 = min(c0 + uint2(1u, 0u), uint2(inW - 1u, inH - 1u));
                uint2 c2 = min(c0 + uint2(0u, 1u), uint2(inW - 1u, inH - 1u));
                uint2 c3 = min(c0 + uint2(1u, 1u), uint2(inW - 1u, inH - 1u));
                float d0 = max(max(srcMip.read(c0).x, srcMip.read(c1).x),
                               max(srcMip.read(c2).x, srcMip.read(c3).x));
                uint w0 = max(inW >> 1u, 1u), h0 = max(inH >> 1u, 1u);
                if (gid.x < w0 && gid.y < h0 && p.baseMip < p.numMips) {
                    out0.write(float4(d0, 0.0f, 0.0f, 1.0f), gid);
                }
                s[lid.y][lid.x] = (gid.x < w0 && gid.y < h0) ? d0 : 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (p.baseMip + 1u < p.numMips && ((lid.x & 1u) == 0u) && ((lid.y & 1u) == 0u)) {
                    uint w1 = max(inW >> 2u, 1u), h1 = max(inH >> 2u, 1u);
                    uint2 o1 = gid >> 1u;
                    float m = max(max(s[lid.y][lid.x], s[lid.y][min(lid.x + 1u, 15u)]),
                                  max(s[min(lid.y + 1u, 15u)][lid.x], s[min(lid.y + 1u, 15u)][min(lid.x + 1u, 15u)]));
                    s[lid.y][lid.x] = m;
                    if (o1.x < w1 && o1.y < h1) out1.write(float4(m, 0.0f, 0.0f, 1.0f), o1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (p.baseMip + 2u < p.numMips && ((lid.x & 3u) == 0u) && ((lid.y & 3u) == 0u)) {
                    uint w2 = max(inW >> 3u, 1u), h2 = max(inH >> 3u, 1u);
                    uint2 o2 = gid >> 2u;
                    float m = max(max(s[lid.y][lid.x], s[lid.y][min(lid.x + 2u, 15u)]),
                                  max(s[min(lid.y + 2u, 15u)][lid.x], s[min(lid.y + 2u, 15u)][min(lid.x + 2u, 15u)]));
                    s[lid.y][lid.x] = m;
                    if (o2.x < w2 && o2.y < h2) out2.write(float4(m, 0.0f, 0.0f, 1.0f), o2);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (p.baseMip + 3u < p.numMips && ((lid.x & 7u) == 0u) && ((lid.y & 7u) == 0u)) {
                    uint w3 = max(inW >> 4u, 1u), h3 = max(inH >> 4u, 1u);
                    uint2 o3 = gid >> 3u;
                    float m = max(max(s[lid.y][lid.x], s[lid.y][min(lid.x + 4u, 15u)]),
                                  max(s[min(lid.y + 4u, 15u)][lid.x], s[min(lid.y + 4u, 15u)][min(lid.x + 4u, 15u)]));
                    if (o3.x < w3 && o3.y < h3) out3.write(float4(m, 0.0f, 0.0f, 1.0f), o3);
                }
            }
            """;
    private final IGpuSampler sampler = this.backend.createSampler(SamplerDesc.builder()
            .filter(SamplerDesc.Filter.NEAREST, SamplerDesc.Filter.NEAREST)
            .mipFilter(SamplerDesc.MipFilter.NEAREST)
            .wrap(SamplerDesc.Wrap.CLAMP_TO_EDGE, SamplerDesc.Wrap.CLAMP_TO_EDGE)
            .label("hizBlitSampler")
            .build());

    private final IGpuFramebuffer fb = RenderBackendFactory.get().createFramebuffer().name("HiZ");
    private final int type;
    private IGpuTexture texture;
    private int levels;
    private int width;
    private int height;

    public HiZBuffer() {
        this(GL_DEPTH24_STENCIL8);
    }

    public HiZBuffer(int type) {
        // On Metal, depth-format textures read zeros when sampled through SPIRV-Cross
        // texture2d<float>. Store the HiZ pyramid as R32F color so HOT texelFetch reads
        // exact conservative depth values. OpenGL stays byte-identical.
        this.type = this.isMetal ? GL_R32F : type;
        if (this.isMetal) {
            this.blitPipeline = null;
        } else {
            // Depth-only pass: ALWAYS pass + write depth, no blend, no cull,
            // empty vertex layout (gl_VertexID-driven fullscreen quad).
            PipelineState state = new PipelineState(
                    new PipelineState.DepthState(true, true, PipelineState.CompareOp.ALWAYS),
                    PipelineState.BlendState.OPAQUE,
                    PipelineState.RasterState.NO_CULL);
            this.blitPipeline = this.backend.createGraphicsPipeline(new GraphicsPipelineDesc(
                    ShaderLoader.parse("voxy:hiz/blit.vsh"),
                    ShaderLoader.parse("voxy:hiz/blit.fsh"),
                    null,                       // no defines
                    null, null,                  // no MSL
                    null, null,                  // no SPIRV
                    0,                           // no color format — depth-only pass
                    VertexLayout.EMPTY,
                    state,
                    "HiZBuffer.blit"));
        }
    }

    private void alloc(int width, int height) {
        this.levels = (int) Math.ceil(Math.log(Math.max(width, height)) / Math.log(2));

        // A resize re-creates the parent texture, so any cached per-mip
        // self-views are now orphans — drop them before allocating fresh.
        freeSelfViews();
        this.metalHizReady = false;

        this.texture = this.backend.createTexture()
                .store(this.type, this.levels, width, height)
                .name("HiZ");

        this.width = width;
        this.height = height;

        if (!this.isMetal) {
            this.fb.bind(GL_DEPTH_ATTACHMENT, this.texture, 0).verify();
        }
    }

    /**
     * Ensure the HiZ texture is allocated for the given viewport size, but
     * do not populate it. Lets callers that can't (yet) build the mip chain
     * still bind the HiZ slot in HOT without dereferencing a null texture.
     * Used by the Metal path until cross-context depth-source binding lands;
     * a zero-initialized HiZ texture trivially passes the traversal's
     * "is occluded?" test for every section (no early reject — slower than
     * real occlusion, but functionally correct).
     */
    public void ensureAllocated(int width, int height) {
        int targetW = Integer.highestOneBit(width);
        int targetH = Integer.highestOneBit(height);
        if (this.texture == null || this.width != targetW || this.height != targetH) {
            if (this.texture != null) {
                this.texture.free();
                this.texture = null;
            }
            this.alloc(targetW, targetH);
            // Metal: a fresh MTLTexture's contents are UNDEFINED, and HOT's
            // unbuilt-pyramid guard (screenspace.glsl "pointSample <= 0.0")
            // depends on reading 0.0 — garbage > 0 would nondeterministically
            // cull sections. Clear every mip once per allocation. GL skips
            // this: it rebuilds the full pyramid each frame before sampling.
            if (this.backend.getType() != me.cortex.voxy.client.core.gpu.BackendType.OPENGL) {
                this.zeroFillPyramid();
            }
        }
    }

    /** Clears every mip of the pyramid to 0.0 via load-action-only passes. */
    private void zeroFillPyramid() {
        int cw = this.width;
        int ch = this.height;
        for (int i = 0; i < this.levels; i++) {
            RenderPassDesc.Builder b = RenderPassDesc.builder(cw, ch);
            if (this.isMetal) {
                b.addColorAttachment(this.texture, i,
                        RenderPassDesc.LoadAction.CLEAR,
                        RenderPassDesc.StoreAction.STORE,
                        0.0f, 0.0f, 0.0f, 0.0f);
            } else {
                b.depthAttachment(this.texture, i,
                        RenderPassDesc.LoadAction.CLEAR,
                        RenderPassDesc.StoreAction.STORE, 0.0f);
            }
            try (RenderEncoder ignored = this.backend.beginRenderPass(b.build())) {
                // no draws — the CLEAR load action does the fill
            }
            cw = Math.max(cw / 2, 1);
            ch = Math.max(ch / 2, 1);
        }
    }

    /**
     * Metal-only zero-blit compute HiZ builder: reads the opaque LOD pass's
     * {@code Depth32Float} texture directly via native MSL {@code depth2d<float, access::read>}
     * and generates the full R32F conservative-max mip pyramid in 2-3 compute
     * dispatches inside a single ComputeEncoder (no 8 MB texture→buffer blit,
     * no 10+ render passes).
     */
    public void buildMipChainFromDepthTexMetal(IGpuTexture srcDepth, int srcW, int srcH,
                                               boolean ndcRemap, Matrix4f vp,
                                               double camX, double camY, double camZ) {
        if (!this.isMetal || srcDepth == null || srcW <= 0 || srcH <= 0) return;
        this.ensureAllocated(srcW, srcH);

        if (this.selfViews == null || this.selfViews.length != this.levels) {
            freeSelfViews();
            this.selfViews = new IGpuTexture[this.levels];
        }
        for (int i = 0; i < this.levels; i++) {
            if (this.selfViews[i] == null) {
                this.selfViews[i] = this.texture.createView(i, 1);
            }
        }
        if (this.metalComputeMip0To4 == null) {
            this.metalComputeMip0To4 = this.backend.createComputePipeline(new ComputePipelineDesc(
                    null, null, MSL_HIZ_MIP0_TO_4, null, 16, 16, 1, "HiZBuffer.metalCompute0To4"));
            this.metalComputeDown4 = this.backend.createComputePipeline(new ComputePipelineDesc(
                    null, null, MSL_HIZ_DOWN_4, null, 16, 16, 1, "HiZBuffer.metalComputeDown4"));
        }
        // Pack up to 4 parameter blocks (32 bytes each, 256-byte aligned slots = 1024 bytes)
        // into a single Shared buffer so all dispatches see stable parameters in one command buffer.
        if (this.metalHizParamBuf == null) {
            this.metalHizParamBuf = this.backend.createBuffer(1024);
        }
        long basePtr = ((me.cortex.voxy.client.core.metal.MetalBuffer) this.metalHizParamBuf).getContentsPtr();
        int remapFlag = ndcRemap ? 1 : 0;
        writeHizParams(basePtr, srcW, srcH, this.width, this.height, remapFlag, this.levels, 0);

        try (ComputeEncoder ce = this.backend.beginComputePass()) {
            ce.setPipeline(this.metalComputeMip0To4);
            ce.setBuffer(0, this.metalHizParamBuf, 0);
            ce.setTexture(0, srcDepth);
            for (int m = 0; m < 5; m++) {
                ce.setTexture(1 + m, this.selfViews[Math.min(m, this.levels - 1)]);
            }
            ce.dispatch((this.width + 15) / 16, (this.height + 15) / 16, 1);

            int slot = 1;
            int nextMip = 5;
            while (nextMip < this.levels && slot < 4) {
                long slotOff = slot * 256L;
                writeHizParams(basePtr + slotOff, srcW, srcH, this.width, this.height, remapFlag, this.levels, nextMip);
                ce.barrier(ComputeEncoder.BARRIER_SHADER, ComputeEncoder.BARRIER_SHADER);
                ce.setPipeline(this.metalComputeDown4);
                ce.setBuffer(0, this.metalHizParamBuf, slotOff);
                ce.setTexture(0, this.selfViews[nextMip - 1]);
                for (int k = 0; k < 4; k++) {
                    ce.setTexture(1 + k, this.selfViews[Math.min(nextMip + k, this.levels - 1)]);
                }
                int outW = Math.max(this.width >> nextMip, 1);
                int outH = Math.max(this.height >> nextMip, 1);
                ce.dispatch((outW + 15) / 16, (outH + 15) / 16, 1);
                nextMip += 4;
                slot++;
            }
        }

        this.metalHizVP.set(vp);
        this.metalHizCamX = camX;
        this.metalHizCamY = camY;
        this.metalHizCamZ = camZ;
        this.metalHizSrcW = srcW;
        this.metalHizSrcH = srcH;
        this.metalHizReady = true;
    }

    private static void writeHizParams(long ptr, int srcW, int srcH, int dstW, int dstH,
                                       int remapZ, int numMips, int baseMip) {
        MemoryUtil.memPutInt(ptr + 0, srcW);
        MemoryUtil.memPutInt(ptr + 4, srcH);
        MemoryUtil.memPutInt(ptr + 8, dstW);
        MemoryUtil.memPutInt(ptr + 12, dstH);
        MemoryUtil.memPutInt(ptr + 16, remapZ);
        MemoryUtil.memPutInt(ptr + 20, numMips);
        MemoryUtil.memPutInt(ptr + 24, baseMip);
        MemoryUtil.memPutInt(ptr + 28, 0);
    }

    /**
     * Metal-only: builds the full R32F conservative-max HiZ mip pyramid from
     * a raw D32F buffer blitted from the opaque LOD pass's depth attachment.
     * Encodes into the active command buffer (no extra submit).
     */
    public void buildMipChainFromDepthBufferMetal(IGpuBuffer depthBuf, int srcW, int srcH,
                                                   boolean ndcRemap, Matrix4f vp,
                                                   double camX, double camY, double camZ) {
        if (!this.isMetal || depthBuf == null || srcW <= 0 || srcH <= 0) return;
        this.ensureAllocated(srcW, srcH);

        if (this.selfViews == null || this.selfViews.length != this.levels) {
            freeSelfViews();
            this.selfViews = new IGpuTexture[this.levels];
        }

        // Mip 0: read from depthBuf (SSBO) with exact Y-flip + Z-convention remap.
        IGpuPipeline mip0Pipe = this.metalMip0Pipeline(srcW, srcH, this.width, this.height, ndcRemap);
        try (RenderEncoder enc = this.backend.beginRenderPass(
                RenderPassDesc.builder(this.width, this.height)
                        .addColorAttachment(this.texture, 0,
                                RenderPassDesc.LoadAction.DONT_CARE,
                                RenderPassDesc.StoreAction.STORE,
                                1.0f, 0.0f, 0.0f, 0.0f)
                        .build())) {
            enc.setPipeline(mip0Pipe);
            enc.setBuffer(0, depthBuf, 0);
            enc.setViewport(0, 0, this.width, this.height, 0, 1);
            enc.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
        }

        // Mips 1..levels-1: 2x2 conservative max downsample from selfViews[i-1].
        if (this.metalDownPipeline == null) {
            this.metalDownPipeline = this.backend.createGraphicsPipeline(new GraphicsPipelineDesc(
                    ShaderLoader.parse("voxy:post/fullscreen2.vert"),
                    ShaderLoader.parse("voxy:hiz/metal_down.frag"),
                    null,
                    null, null,
                    null, null,
                    GL_R32F,
                    VertexLayout.EMPTY,
                    PipelineState.DEFAULT,
                    "HiZBuffer.metalDown"));
        }

        int cw = Math.max(this.width / 2, 1);
        int ch = Math.max(this.height / 2, 1);
        for (int i = 1; i < this.levels; i++) {
            if (this.selfViews[i - 1] == null) {
                this.selfViews[i - 1] = this.texture.createView(i - 1, 1);
            }
            try (RenderEncoder enc = this.backend.beginRenderPass(
                    RenderPassDesc.builder(cw, ch)
                            .addColorAttachment(this.texture, i,
                                    RenderPassDesc.LoadAction.DONT_CARE,
                                    RenderPassDesc.StoreAction.STORE,
                                    1.0f, 0.0f, 0.0f, 0.0f)
                            .build())) {
                enc.setPipeline(this.metalDownPipeline);
                enc.setTexture(0, this.selfViews[i - 1]);
                enc.setSampler(0, this.sampler);
                enc.setViewport(0, 0, cw, ch, 0, 1);
                enc.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
            }
            cw = Math.max(cw / 2, 1);
            ch = Math.max(ch / 2, 1);
        }

        this.metalHizVP.set(vp);
        this.metalHizCamX = camX;
        this.metalHizCamY = camY;
        this.metalHizCamZ = camZ;
        this.metalHizSrcW = srcW;
        this.metalHizSrcH = srcH;
        this.metalHizReady = true;
    }

    private IGpuPipeline metalMip0Pipeline(int srcW, int srcH, int dstW, int dstH, boolean ndcRemap) {
        String key = srcW + "x" + srcH + "->" + dstW + "x" + dstH + ":" + (ndcRemap ? 1 : 0);
        return this.metalMip0Pipelines.computeIfAbsent(key, k -> {
            Map<String, String> defs = Map.of(
                    "SRC_W", Integer.toString(srcW),
                    "SRC_H", Integer.toString(srcH),
                    "DST_W", Integer.toString(dstW),
                    "DST_H", Integer.toString(dstH),
                    "REMAP_Z", ndcRemap ? "1" : "0");
            return this.backend.createGraphicsPipeline(new GraphicsPipelineDesc(
                    ShaderLoader.parse("voxy:post/fullscreen2.vert"),
                    ShaderLoader.parse("voxy:hiz/metal_mip0.frag"),
                    defs,
                    null, null,
                    null, null,
                    GL_R32F,
                    VertexLayout.EMPTY,
                    PipelineState.DEFAULT,
                    "HiZBuffer.metalMip0@" + k));
        });
    }

    public void invalidateMetalHiz() {
        this.metalHizReady = false;
    }

    public boolean isMetalHizReady() { return this.metalHizReady; }
    public Matrix4f getMetalHizVP() { return this.metalHizVP; }
    public double getMetalHizCamX() { return this.metalHizCamX; }
    public double getMetalHizCamY() { return this.metalHizCamY; }
    public double getMetalHizCamZ() { return this.metalHizCamZ; }
    public int getMetalHizSrcW() { return this.metalHizSrcW; }
    public int getMetalHizSrcH() { return this.metalHizSrcH; }

    public void buildMipChain(int srcDepthTex, int width, int height) {
        this.ensureAllocated(width, height);

        // Pre-bind the external source texture to unit 0 (sampler slot 0). The
        // encoder won't call setTexture(0, ...) inside the pass, so this binding
        // persists across the draw. GL only — Metal/Vulkan replacement is the
        // per-mip createView API tracked in M-SERIES-PORT-STATE.
        org.lwjgl.opengl.GL45C.glBindTextureUnit(0, srcDepthTex);

        int cw = this.width;
        int ch = this.height;
        for (int i = 0; i < this.levels; i++) {
            try (RenderEncoder encoder = this.backend.beginRenderPass(
                    RenderPassDesc.builder(cw, ch)
                            .depthAttachment(this.texture, i,
                                    RenderPassDesc.LoadAction.DONT_CARE,
                                    RenderPassDesc.StoreAction.STORE, 1.0f)
                            .build())) {
                encoder.setPipeline(this.blitPipeline);
                encoder.setSampler(0, this.sampler);
                encoder.setViewport(0, 0, cw, ch, 0, 1);
                encoder.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
            }

            cw = Math.max(cw / 2, 1);
            ch = Math.max(ch / 2, 1);

            // After drawing mip i, restrict the texture's sampling range so the
            // next pass reads from level i. GL_TEXTURE_BASE_LEVEL affects
            // sampling only, not FBO attachment (which uses an explicit level),
            // so this is safe even though we'll attach level i+1 next.
            textureParameteri(this.texture.id(), GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, i);
            textureParameteri(this.texture.id(), GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, i);
            if (i == 0) {
                // Switch from external source to self.
                org.lwjgl.opengl.GL45C.glBindTextureUnit(0, this.texture.id());
            }
        }

        // Restore the full sampling range so traversal samples the whole pyramid.
        textureParameteri(this.texture.id(), GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
        textureParameteri(this.texture.id(), GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 1000);

        // The encoder's close() rebinds FBO 0 and ends the pass.
        // Restore the viewport for the caller's outer pass.
        org.lwjgl.opengl.GL11C.glViewport(0, 0, width, height);
    }

    /**
     * M13 chunk 3: cross-backend mip-chain build that takes the source depth
     * as an {@link IGpuTexture} and binds it via the encoder's
     * {@link RenderEncoder#setTexture}, avoiding the raw GL
     * {@code glBindTextureUnit} from the int-handle overload. Used on Metal,
     * where the source depth is a Shared-storage mirror of MC's depth (see
     * {@link DepthMirror}). The pyramid is the same {@link #texture} the GL
     * path writes to, so HOT samples a populated pyramid either way.
     *
     * <p>Per-mip view dance: textureGather in {@code hiz/blit.fsh} samples
     * at LOD 0, so for mips 1+ we wrap the pyramid texture in a single-mip
     * view targeting level i-1 before binding. Views are cached by level so
     * we don't burn a JNI allocation per frame. The external source (mip 0
     * input) is bound as-is.
     *
     * <p>The blit pipeline + sampler + RenderPassDesc shape are unchanged —
     * only the source-bind path differs.
     */
    public void buildMipChain(IGpuTexture srcDepth, int width, int height) {
        this.ensureAllocated(width, height);

        // Lazy-cache one self-view per level so the per-frame allocator stays
        // quiet. The array is sized to `levels` so view[i] feeds mip i+1.
        if (this.selfViews == null || this.selfViews.length != this.levels) {
            freeSelfViews();
            this.selfViews = new IGpuTexture[this.levels];
        }

        int cw = this.width;
        int ch = this.height;
        IGpuTexture currentSource = srcDepth;
        for (int i = 0; i < this.levels; i++) {
            try (RenderEncoder encoder = this.backend.beginRenderPass(
                    RenderPassDesc.builder(cw, ch)
                            .depthAttachment(this.texture, i,
                                    RenderPassDesc.LoadAction.DONT_CARE,
                                    RenderPassDesc.StoreAction.STORE, 1.0f)
                            .build())) {
                encoder.setPipeline(this.blitPipeline);
                encoder.setTexture(0, currentSource);
                encoder.setSampler(0, this.sampler);
                encoder.setViewport(0, 0, cw, ch, 0, 1);
                encoder.draw(RenderEncoder.PRIMITIVE_TRIANGLE_STRIP, 0, 4, 1, 0);
            }

            cw = Math.max(cw / 2, 1);
            ch = Math.max(ch / 2, 1);

            // Next pass reads from this iteration's just-written mip. Use a
            // cached per-mip view so textureGather samples LOD 0 of that
            // view — i.e. mip i of the parent pyramid.
            if (i + 1 < this.levels) {
                if (this.selfViews[i] == null) {
                    this.selfViews[i] = this.texture.createView(i, 1);
                }
                currentSource = this.selfViews[i];
            }
        }
    }

    /**
     * Cached single-mip views of the HiZ pyramid texture, indexed by parent
     * mip level. Populated lazily by the Metal mip-chain build; held until
     * {@link #free} or a re-alloc clears them. Sized to {@code levels} but
     * only entries 0..levels-2 are ever populated (the last mip needs no
     * self-source view because the build stops).
     */
    private IGpuTexture[] selfViews;

    private void freeSelfViews() {
        if (this.selfViews == null) return;
        for (int i = 0; i < this.selfViews.length; i++) {
            if (this.selfViews[i] != null) {
                this.selfViews[i].free();
                this.selfViews[i] = null;
            }
        }
        this.selfViews = null;
    }

    public void free() {
        freeSelfViews();
        this.fb.free();
        if (this.texture != null) {
            this.texture.free();
            this.texture = null;
        }
        this.sampler.close();
        if (this.blitPipeline != null) this.blitPipeline.close();
        if (this.metalDownPipeline != null) {
            this.metalDownPipeline.close();
            this.metalDownPipeline = null;
        }
        if (this.metalComputeMip0To4 != null) {
            this.metalComputeMip0To4.close();
            this.metalComputeMip0To4 = null;
        }
        if (this.metalComputeDown4 != null) {
            this.metalComputeDown4.close();
            this.metalComputeDown4 = null;
        }
        if (this.metalHizParamBuf != null) {
            this.metalHizParamBuf.free();
            this.metalHizParamBuf = null;
        }
        this.metalMip0Pipelines.values().forEach(IGpuPipeline::close);
        this.metalMip0Pipelines.clear();
        this.metalHizReady = false;
    }

    public int getHizTextureId() {
        return this.texture.id();
    }

    /** Backend-agnostic accessor used by callers migrated onto the encoder API. */
    public IGpuTexture getHizTexture() {
        return this.texture;
    }

    public int getPackedLevels() {
        return (this.width << 16) | this.height;
    }

    // Suppressed-but-still-referenced field aliases so callers that reach in
    // continue to compile after the API tightened. GL_DEPTH_COMPONENT is the
    // sampler swizzle target depth textures still default to; left as a
    // documented constant.
    @SuppressWarnings("unused")
    private static final int LEGACY_DEPTH_FORMAT_HINT = GL_DEPTH_COMPONENT;
}
