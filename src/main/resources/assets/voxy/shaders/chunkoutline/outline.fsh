#version 430 core
#ifdef VOXY_BOUND_R32F
// Metal zero-blit bound mask: writes the winning GREATER depth straight into
// an R32F Private texture so quads.frag can texelFetch it via the 2D texture
// cache without an 8 MB depth->SSBO blit or storing depth to RAM.
layout(location = 0) out float outBoundDepth;
#endif
#ifdef VOXY_BOUND_EPS
// Trans-only coverage epsilon (see ChunkBoundRenderer): a depth that wins
// the GREATER accumulate against the 0.0 clear (arming the trans near-cull's
// `bound > 0` coverage test) but loses to any opaque-section AABB depth and
// sits below every real LOD fragment's window z — so the opaque depth-bound
// test never discards the LOD seafloor behind a translucent-only section.
// 1e-5 comfortably exceeds DEPTH24's quantum (~6e-8). Writing gl_FragDepth
// forgoes early-Z; the epsilon set is a handful of ocean-surface sections.
void main() {
    gl_FragDepth = 1.0e-5;
#ifdef VOXY_BOUND_R32F
    outBoundDepth = 1.0e-5;
#endif
}
#else
layout(early_fragment_tests) in;

void main() {
#ifdef VOXY_BOUND_R32F
    outBoundDepth = gl_FragCoord.z;
#endif
}
#endif
