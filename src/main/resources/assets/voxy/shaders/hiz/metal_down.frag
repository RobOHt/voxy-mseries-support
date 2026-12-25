#version 460

// Metal HiZ downsample pass: conservative 2x2 max reduction from mip i-1 to mip i.
// Uses texelFetch on a single-mip R32F view (no textureGather, no bvec mix UB).
layout(binding = 0) uniform sampler2D prevMip;

layout(location = 0) out vec4 outDepth;

void main() {
    ivec2 dst = ivec2(gl_FragCoord.xy);
    ivec2 prevSize = textureSize(prevMip, 0);
    ivec2 maxCoord = prevSize - ivec2(1);
    ivec2 base = dst * 2;

    float d00 = texelFetch(prevMip, clamp(base + ivec2(0, 0), ivec2(0), maxCoord), 0).r;
    float d10 = texelFetch(prevMip, clamp(base + ivec2(1, 0), ivec2(0), maxCoord), 0).r;
    float d01 = texelFetch(prevMip, clamp(base + ivec2(0, 1), ivec2(0), maxCoord), 0).r;
    float d11 = texelFetch(prevMip, clamp(base + ivec2(1, 1), ivec2(0), maxCoord), 0).r;

    float res = max(max(d00, d10), max(d01, d11));
    outDepth = vec4(res, 0.0, 0.0, 1.0);
}
