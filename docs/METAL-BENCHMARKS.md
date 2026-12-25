# Apple Silicon Metal Performance Benchmarks

This fork of [`srjefers/voxy-mseries-support`](https://github.com/srjefers/voxy-mseries-support) (branched from `dev` @ `c9707bd`, which itself ports [`MCRcortex/voxy`](https://github.com/MCRcortex/voxy) to Apple Silicon) overhauls the Metal rendering pipeline to eliminate synchronous CPU↔GPU stalls, remove per-frame depth copies, enable temporal HiZ occlusion culling, and offload terrain draw submission to GPU-driven Metal 3.0 Indirect Command Buffers (ICBs).

Every optimization is gated to the Metal backend (the OpenGL 4.6 path on Windows/Linux is untouched) and ships with an environment-variable kill switch so every change can be A/B tested independently.

---

## Test Hardware & Environment

- **Machine:** Mac mini, **Apple M6** (12-core CPU / 12-core GPU, 32 GB unified memory)
- **OS:** macOS 27.3.1 (`aarch64`)
- **Metal target:** MSL 3.0 pinned (macOS 13+ floor)
- **JDK:** OpenJDK 21 (`aarch64`)
- **Baseline:** `srjefers/voxy-mseries-support` `dev` @ `c9707bd` (`0.2.8-beta-metal.1`)
- **Resolution:** `1920×1080`

---

## 1. Controlled Apple M6 Hardware A/B Benchmarks

Measured with `./gradlew benchMetalFork --console=plain` (see [`MetalForkBenchmark.java`](../src/test/java/me/cortex/voxy/client/core/interop/MetalForkBenchmark.java)). Every GPU A/B pair runs **interleaved inside the same iteration loop** after GPU clock stabilization to eliminate Apple Silicon DVFS clock-scaling skew, and fragment passes verify pixel output and bound-mask discard correctness.

### Summary Table (`1920×1080`, Apple M6)

| Benchmark / Subsystem | Baseline (`c9707bd`) | This Fork (Default) | Speedup / Savings |
|---|---:|---:|---|
| **Terrain Draw Submission — 3,500 draws** *(CPU incl. WAIT #2)* | `0.255 ms` (`0.148 ms` draw) | `0.017 ms` (**0 waits**) | **14.8× faster CPU** (**8.6×** draw-only) |
| **Terrain Draw Submission — 10,000 draws** *(CPU incl. WAIT #2)* | `0.539 ms` (`0.403 ms` draw) | `0.027 ms` (**0 waits**) | **19.8× faster CPU** (**14.8×** draw-only) |
| **Terrain Draw Submission — 20,000 draws** *(CPU incl. WAIT #2)* | `0.936 ms` (`0.787 ms` draw) | `0.035 ms` (**0 waits**) | **27.0× faster CPU** (**22.7×** draw-only) |
| **Mid-Frame `waitUntilCompleted` Stalls** | `3 / frame` | **`0 / frame`** plain (`1 / frame` Iris) | **−100% mid-frame stalls** (plain) |
| **End-to-End Frame Pipelining** *(HOT+MDIC + 3,500 draws + HiZ + 5.0 ms Sodium/GL)* | `6.65 ms` (`150.3 FPS`) | `5.02 ms` (`199.3 FPS`) | **1.33× faster** (full Metal↔GL overlap) |
| **Chunk-Bound Depth Mask (`1920×1080`)** | `0.145 ms` (`8.3 MB` blit) | `0.071 ms` (**`0 MB` blit**) | **2.05× faster GPU**, **−8.3 MB/frame** |
| **Real `quads.frag` Shading** *(6× overdraw, 50% Sodium-occluded)* — **LOD 0 (AO on)** | `1.579 ms` (`1.525 ms` @ 1×) | `1.316 ms` (`1.404 ms` @ 4×) | **1.20× faster GPU** (**1.16×** at 1× MSAA, **1.12×** at 4× MSAA) |
| **Real `quads.frag` Shading** *(6× overdraw, 50% Sodium-occluded)* — **LOD 1+ (default)** | `1.579 ms` (`1.525 ms` @ 1×) | `1.002 ms` | **1.58× faster GPU** (**1.52×** at 1× MSAA) |
| **Iris Depth Restore + Export (`1920×1080`)** | `0.135 ms` (`16.6 MB` blits) | `0.059 ms` (**`0 MB` blit**) | **2.27× faster GPU**, **−16.6 MB/frame** |
| **HiZ Occlusion Pyramid (`1920×1080`, 10-mip `R32F`)** | *Not built on Metal (0% culling)*; render-pass fallback `0.049 ms` CPU / `0.204 ms` GPU + `8.3 MB` blit | `0.003 ms` CPU / `0.192 ms` GPU (**`0 MB` blit**) | **14.4× faster CPU** vs render-pass fallback, **−8.3 MB/frame** blit, **real HiZ occlusion culling ON** |
| **MDIC Prefix Sum Compute** | `0.0011 ms` (`simple.comp`) | `0.0007 ms` (`inital3.comp` SIMD) | **1.53× faster GPU** |
| **Per-Frame Depth Copy Bandwidth (`1920×1080`)** | `8.3 MB/frame` (plain) / `24.9 MB/frame` (Iris) | **`0 MB/frame`** (plain & Iris) | **−100% depth blits** |

> **Notes on methodology & trade-offs:**
> - **True upstream `quads.frag` comparison:** The `1.579 ms` / `1.525 ms` baseline ran the exact `c9707bd` `quads.frag` shader (where chunk-bound discard happens after `atlasFaceGrid()` + `blockModelAtlas` sampling) interleaved against this fork's rewritten `quads.frag` (early chunk-bound discard before atlas sampling + hoisted `atlasFaceGrid()` + `R32F` texture fetch). Even at identical **4× MSAA** (`1.579 ms → 1.404 ms`), this fork is **1.12× faster** on LOD 0 and **1.58× faster** on LOD 1+ at default settings.
> - **ICB GPU header trade-off:** GPU-driven Metal 3.0 ICB cuts render-thread CPU draw submission by **8.6×–27×** and removes `WAIT #2`, unlocking full async pipelining (`0` mid-frame waits). On synthetic 2-triangle-per-draw workloads, Metal's ICB command execution adds per-draw GPU header overhead relative to CPU-baked direct draws; in real Minecraft scenes where `cmdgen` merges up to 16,380 quads per draw, eliminating the mid-frame stall and CPU loop dominates. Set `VOXY_METAL_ICB=0` to A/B test our optimized native direct-draw batching fallback (`baseInstance` dedup + zero-skip + direct `drawIndexedPrimitives`).

---

## 2. Live Minecraft 1.21.11 Gameplay Measurements (Apple M6)

Recorded on the same Apple M6 Mac mini during active multiplayer gameplay (Fabric 1.21.11, Sodium 0.8.1 at Render Distance 9, `1920×1080`, plain mode / shaders off, excluding unfocused ~30 FPS idle frames, from Voxy's `[Metal-LayerB]` 600-frame telemetry windows):

| Gameplay Scenario | Upstream `c9707bd` | This Fork (`n = 448` windows, ~150k frames) | Improvement |
|---|---:|---:|---|
| **Overall active gameplay** | `44.5–54.5 FPS` median (`63.5–72.5 FPS` peak) | **`73.2 FPS` median** (`76.0 FPS` mean, `94.5 FPS` p90, **`98.9 FPS` peak**) | **+34% to +64% median FPS** (**+36% to +56%** peak) |
| **Apples-to-apples `2,500–6,000` draw scenes** *(~4,500–4,900 median draws)* | `47.3–54.5 FPS` median | **`72.7 FPS` median** (`n = 217`, peak **`97.7 FPS`**) | **+33% to +54% FPS** at matched draw counts |
| **Heavy `>6,000` draw scenes** *(up to 11k–19k draws)* | `41.7 FPS` median (`18.3 FPS` worst-case) | **`64.5 FPS` median** (`n = 100`, peak **`75.7 FPS`**) | **+55% median FPS** |

---

## 3. Architectural Changes Driving These Gains

1. **Zero Mid-Frame Sync Stalls (`3 → 0` plain, `3 → 1` Iris):**
   - **Async double-buffered HOT readback** (`HierarchicalOcclusionTraverser`) removes `WAIT #1` so HOT traversal and all MDIC compute passes run back-to-back in one command buffer.
   - **GPU-driven Metal 3.0 ICB** (`MetalIcbTerrainDriver`, `voxy_metal_icb.mm`, `quads3.vert`) rewrites terrain texture/sampler bindings into a 64-byte Metal 3.0 argument buffer (`[[buffer(15)]]`), encodes live draws on GPU into a Private `MTLIndirectCommandBuffer` with native `[[base_instance]]`, and executes each slice with a single `executeCommandsInBuffer` call — removing `WAIT #2` and the CPU draw loop.
   - **Async double-buffered IOSurface bridge + `MTLSharedEvent` fence tracking** (`AbstractRenderPipeline`, `IOSurfaceBridgeCompositor`, `MetalRenderBackend`) removes `WAIT #3` in plain mode so Metal LOD rendering executes concurrently with Sodium/OpenGL while protecting `UploadStream` staging buffers from premature reuse.
2. **Zero-Blit Temporal HiZ Occlusion Culling (`HiZBuffer`, `traversal_dev.comp`, `screenspace.glsl`):**
   - Builds a conservative-max 10-mip `R32F` HiZ pyramid directly from `Depth32Float` in 2 native MSL compute dispatches (`depth2d<float, access::read>`, `0 MB` blit) and reprojects nodes against the previous camera with a 1-texel conservative silhouette guard so terrain behind mountains/hills is culled without popping during camera turns.
3. **Zero-Blit `R32F` Chunk-Bound Mask & `quads.frag` Early Reject (`ChunkBoundRenderer`, `outline.fsh`, `quads.frag`):**
   - Writes winning `GREATER` depths directly to a Private Morton-tiled `R32F` texture with `Depth StoreAction = DONT_CARE` (eliminating `8.3 MB/frame` depth→SSBO blits and linear SSBO cache thrash).
   - Moves chunk-bound rejection in `quads.frag` **before** `modf`/`log2`/`blockModelAtlas` sampling, hoists `atlasFaceGrid()`, restores `gl_HelperInvocation` early-exit breaks (preventing an Apple M6 Metal 3.0 `discard_fragment()` miscompilation on distant cutout vegetation), and defaults `VOXY_LOD_AO_LEVELS` to `0` (full corner AO at LOD 0 along the Sodium border, fast path for distant LOD 1+).
4. **Zero-Blit Iris Depth Export/Restore & Apple Silicon SIMD Prefix Sum:**
   - `MetalDepthRestore` and `MetalDepthExport` read `Depth32Float` directly via `depth2d<float, access::read>` (`−16.6 MB/frame` of blits in shader-pack mode).
   - `MDICSectionRenderer` enables Apple Silicon SIMD-group prefix sum (`inital3.comp`).
5. **Config & Stability Improvements:**
   - `MetalLodMsaa` defaults to `1×` (restorable with `VOXY_LOD_MSAA=4`); `VxContractInjector` defaults the 12-step screen-space LOD shadow raymarch off (`VOXY_VX_LOD_LONG_SHADOWS=1` restores).
   - `VoxyConfigMenu` allows render distance down to `32` chunks (`section_render_distance >= 1`) and `sub_division_size` up to `512` without resetting to `64`/`63`, and caps bake warmup hitches (`2 ms`).
   - `LightMapHelper` fixes the shader hot-reload crash (`Unknown Metal handle ID`) by validating handles via `MetalHandleMap.hasId()`.

---

## 4. Environment Variable Kill Switches

Every optimization can be toggled independently at launch:

| Environment Variable | Default | Effect when overridden |
|---|---|---|
| `VOXY_METAL_ICB=0` | `1` (ON) | Disables Metal 3.0 ICB; falls back to native direct-draw batching |
| `VOXY_METAL_DIRECT_DRAW=0` | `1` (ON) | Inside `VOXY_METAL_ICB=0`, reverts to `c9707bd`'s indirect-draw native batch |
| `VOXY_HOT_ASYNC_READBACK=0` | `1` (ON) | Reverts HOT request readback to synchronous (`WAIT #1`) |
| `VOXY_BRIDGE_ASYNC=0` | `1` (ON) | Reverts IOSurface bridge to synchronous (`WAIT #3`) |
| `VOXY_HIZ=0` | `1` (ON) | Disables temporal HiZ occlusion culling on Metal |
| `VOXY_HIZ_COMPUTE=0` | `1` (ON) | Uses render-pass HiZ fallback instead of zero-blit MSL compute |
| `VOXY_METAL_BOUND_SSBO=1` | `0` (R32F) | Reverts chunk-bound mask from zero-blit `R32F` texture to 8 MB SSBO blit |
| `VOXY_DEPTH_DIRECT_TEX=0` | `1` (ON) | Reverts Iris depth restore/export to 16.6 MB buffer blits |
| `VOXY_METAL_SUBGROUP_PREFIX=0` | `1` (ON) | Reverts MDIC prefix sum from SIMD `inital3.comp` to `simple.comp` |
| `VOXY_LOD_AO_LEVELS=2` | `0` (LOD 0 only) | Restores occupancy-table AO on coarser LOD 1–2 sections |
| `VOXY_LOD_MSAA=4` | `1` (OFF) | Re-enables 4× memoryless MSAA on the plain LOD pass |
| `VOXY_VX_LOD_LONG_SHADOWS=1` | `0` (OFF) | Re-enables 12-step screen-space LOD shadow raymarch with Iris shader packs |

---

## 5. Reproduce on Your Own Mac

```bash
export JAVA_HOME="$(/usr/libexec/java_home -v 21 --failfast)"

# Run the controlled hardware A/B benchmark suite on your Apple Silicon GPU:
./gradlew benchMetalFork --console=plain

# Compare against c9707bd's exact indirect-draw batching & literal c9707bd quads.frag:
git show c9707bd:src/main/resources/assets/voxy/shaders/lod/gl46/quads.frag > /tmp/c9707bd_quads.frag
VOXY_BENCH_UPSTREAM_QUADS_FRAG=/tmp/c9707bd_quads.frag VOXY_METAL_DIRECT_DRAW=0 \
  ./gradlew benchMetalFork --console=plain
rm -f /tmp/c9707bd_quads.frag

# Run the full Metal correctness & regression suite:
./gradlew build testShaderCompiler testMetalTriangle testMetalCompute testMetalIcb \
  testMetalMsaa testIOSurfaceBridge testMetalPerf testTerrainCommands testAsyncLoading --console=plain
bash scripts/testing/check-mixin-optional-refs.sh
```
