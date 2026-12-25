#version 460

// Metal HiZ mip 0 builder: reads raw D32F floats blitted from metalDepthTex
// (top-left origin) into an R32F color mip 0 oriented to match screenspace.glsl
// (bottom-left origin: y=0 is NDC -1, y=DST_H-1 is NDC +1). Takes the conservative
// max depth across all source pixels covered by each mip-0 texel so any sky or
// vanilla chunk-bound pixel (1.0) prevents false occlusion.
layout(std430, binding = 0) readonly buffer DepthData {
    float depths[];
};

layout(location = 0) out vec4 outDepth;

void main() {
    ivec2 dst = ivec2(gl_FragCoord.xy);
    int flipY = (DST_H - 1) - dst.y;

    int x0 = (dst.x * SRC_W) / DST_W;
    int x1 = min(SRC_W - 1, ((dst.x + 1) * SRC_W) / DST_W);
    int y0 = (flipY * SRC_H) / DST_H;
    int y1 = min(SRC_H - 1, ((flipY + 1) * SRC_H) / DST_H);

    float maxD = 0.0;
    for (int sy = y0; sy <= y1; sy++) {
        int rowOff = sy * SRC_W;
        for (int sx = x0; sx <= x1; sx++) {
            float d = depths[rowOff + sx];
            #if REMAP_Z == 0
            // Metal depth holds GL NDC z directly in [0,1]; screenspace.glsl
            // tests against 0.5*z + 0.5 in [0.5, 1.0].
            d = (d >= 0.999999) ? 1.0 : (d * 0.5 + 0.5);
            #else
            d = (d >= 0.999999) ? 1.0 : d;
            #endif
            maxD = max(maxD, d);
        }
    }
    outDepth = vec4(maxD, 0.0, 0.0, 1.0);
}
