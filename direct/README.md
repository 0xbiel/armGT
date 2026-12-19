# armGT Direct

The native Metal renderer can run a second, experimental shader compiler on its background workers. For a supported draw it decodes GCN, verifies the vertex fetch and fragment inputs, generates AIR, then uses the installed Metal tools to assemble and link a library. The renderer still creates and validates the Metal pipeline. A cached pipeline saves compilation work but each draw must supply its current descriptors, vertices and indices.

## Trying both shader stages

The current AIR target requires macOS 27.2 or later and a compatible Metal toolchain. Use the native renderer with asynchronous shaders. Add these variables to the environment of a single test launch.

```sh
export ARMGT_METAL_ASYNC_SHADERS=1
export ARMGT_DIRECT_SHADERS=1
export ARMGT_DIRECT_VERTEX=1
export ARMGT_DIRECT_VERTEX_CACHE=1
export ARMGT_DIRECT_COMBINE_STAGES=1
export ARMGT_DIRECT_TRACE=1
```

With only the fragment option enabled, the ordinary compiler still produces the vertex stage. With both stages enabled, a worker can assemble a new vertex and fragment pair together. A vertex cache hit lets the worker build just the new fragment. If combining fails, the worker tries separate libraries. Unsupported shaders and failed draw checks retain the ordinary compiler path.

The vertex cache is scoped to the current renderer and device. It holds up to 192 entries and shares the 256 MiB shader input budget with the pipeline cache. This budget covers charged shader inputs. Metal objects, native tool processes and renderer allocations also use memory.

With vertex caching and stage combining enabled, `ARMGT_DIRECT_REUSE_PAIR_FRAGMENT=1` keeps the fragment function from each successful joint library. On a vertex cache hit, a worker can reuse a ready fragment on the same device if the SHA-256 digest of its complete AIR matches. The worker pins the library while building and reflecting the new pipeline. A miss goes straight to standalone fragment assembly.

`ARMGT_DIRECT_RECYCLE_VERTEX=1` allows idle vertex functions to leave the cache. With `ARMGT_DIRECT_RECYCLE_PIPELINES=1`, the same policy applies to the 768 pipeline slots. A reader checks for enough releasable space and a worker rechecks before evicting the least recently used idle entries. In-flight builds, waiters and acquired results keep their slots. Already verified programs retain their own Metal objects. Check `evicted`, `rejected` and `declined_before_queue` at shutdown and watch the combined process footprint separately.

## Testing Direct without a fallback

Build the separate diagnostic renderer from the repository root. Keeping it in its own directory preserves the normal launcher and renderer.

```sh
cmake -S . -B build/direct-only -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DARMGT_ENABLE_SHADGT_ARM64=OFF \
  -DARMGT_BUILD_SHADGT_RENDERER=OFF -DARMGT_BUILD_TESTS=OFF \
  -DARMGT_SPIRV_ROOT="$(brew --prefix)"
cmake --build build/direct-only --target armgt-direct-only --parallel 4
```

For a manual test, use `--daemon-bin build/direct-only/direct-only/armgt-daemon --no-shader-cache --async-shaders` with the native launcher, a staged game and an isolated copy of the test save. Leave host controls enabled. The build omits both shadGT targets. Shared Metal backend utilities still link SPIRV-Tools and SPIRV-Cross. There is no guest GCN-to-SPIR-V compiler callback in this executable.

The startup line `[armgt-direct-only] vertex=AIR fragment=AIR legacy_compiler=absent legacy_cache=off unsupported=skip` identifies this renderer. Vertex and fragment programs use Direct AIR. Supported guest compute programs use a separate Direct GCN-to-Metal source compiler. Unsupported passes are skipped and may leave the display incomplete or frozen.

Set `ARMGT_TRACE_LIVE_PERF=1` and `ARMGT_DIRECT_TRACE=1` for a breakdown. `encoded` counts raster draws sent to Metal, `blocked` counts draw-time validation failures, and `missing` includes shader jobs still in progress. The depth, geometry and patch counters identify other omitted draws. `cs_encoded` and `compute_missing` describe guest compute work. Verify `spirv_compiles=0` and check the display trace after shutdown. Submitted flips and encoded draws alone cannot establish a frame rate.

The optional `ARMGT_DIRECT_PASS_PROBE` and `ARMGT_DIRECT_COMPUTE_PROBE` variables name new, empty private directories for bounded diagnostic captures. These contain guest shader words. Keep them local and outside version control.

To compare a raster probe with an existing shadGT archive offline, run `python3 scripts/armgt_reference_join.py --probe "$probe" --archive "reference=$cache"` from the project root. Repeat `--archive NAME=PATH` for another local cache or `--pass-id N` to select passes. Each JSON line reports stage digests, captured state and candidate records. `stages` means both programs matched independently. `pipeline` also matches an archived pair on the projected color and topology fields. `context` adds the shader context recorded in a race plan. Check `mismatches` for differences. These records cannot prove identical live resources or pixels.

### Checking a black display

Set `ARMGT_DIRECT_SIGNAL=1` in the Direct-only renderer to check the actual native source before presentation. Metal reports three asynchronous counts on a grid of up to 128 × 72 points for the first four frames and every 120th frame thereafter. `nonblack` counts positive RGB values and `lit` requires a channel of at least 1/32. Small features can fall between the points. No image is stored. A missing or skipped sample is inconclusive. Compare the counts with the actual display and `armgt-native-shown` timestamps.

With tracing enabled, `armgt-direct-screen-work` separates attempted and encoded display draws from vertex and image failures. It groups by fragment program length, so different programs can share a row. `depth_unavailable` counts early rejections when a required depth attachment is absent. A matching address still requires full validation of the live attachment. `copies_exhausted` and `bytes_exhausted` count rejected attempts within the frame's shared upload budget.

`ARMGT_DIRECT_PASS_STATS=1` adds per-window summaries for offscreen work and failed image reads. `armgt-direct-target` reports up to eight frequent render states for each outcome. `armgt-direct-source` includes the dimensions and ownership checks for rejected inputs. Each group holds up to 256 rows. Overflow counts omitted events. A state can represent several shaders. `armgt-direct-depth-unavailable` identifies the first 16 distinct missing depth shapes and their binding slots. These counters do not require shader dumps.

`armgt-direct-scene-missing` ranks missing full-resolution draw states by draw count. `armgt-direct-scene-inputs` ranks them by submitted elements (count times instances, not pixel coverage or elapsed time). `armgt-direct-owner-miss` identifies missing source slots and reports whether a render target at the same base appeared earlier in the reporting interval. These address matches are clues, not ownership proofs. A source rejected as `cpu-*` would conflict with another reader or writer even when the range has no recorded GPU writes.

With the signal probe also enabled, `armgt-direct-composite-signal` samples up to four inputs to the observed 539-word and 573-word display programs. These can include the one-texel control and the 64³ color lookup table. The first four samples and every 120th sample are counted independently for each program. Match signal and candidate rows by `ps_words`, `seq` and `slot`. A successful draw queues the check for the end of its render pass. `armgt-direct-composite-end` includes other draws sharing that pass. The probe never splits a pass or saves an image. Treat a missing sample as unknown. An illuminated input alone does not establish that the scene is correct.

`armgt-direct-composite-candidate` summarizes earlier large raster targets at the same base in the reporting interval. The columns count missing pipelines, blocked bindings and encoded draws. The last three values identify pixel program resource settings in that order. This narrows the search for missing inputs. Aliasing, compute writes and intervening copies can change the actual source.

`armgt-direct-composite-producer` lists recent draws to the sampled target, including the attachment index and any failed input. With the private pass probe enabled, a nonzero `pass_id` identifies the recorded vertex and fragment pair. IDs 1–384 use at most 4 MiB of shader code. A separate 192 KiB covers 16 early render-target variants. The last 16 slots share 256 KiB for selected late composite and quad-operation samples after the ordinary list fills.

`armgt-direct-upstream` follows a blocked input back through at most five earlier raster targets among the last 64 candidates in the current display interval. A level match takes precedence over a chain-base match. The probe logs no guest addresses. These links help locate missing producers but cannot prove ownership.

These experimental switches accept `1`. Use them only with a separate test renderer and compare equivalent scenes.

| Switch | Scope |
| --- | --- |
| `ARMGT_DIRECT_LINES` | Lowers a verified two-vertex export, geometry and copy program sequence into triangles. Rechecks the original fetch and live inputs for every draw. |
| `ARMGT_DIRECT_VERTEX_EMPTY` | Accepts a verified empty vertex input and checks the descriptor again when binding. |
| `ARMGT_DIRECT_VERTEX_GUARDED` and `ARMGT_DIRECT_VERTEX_PAIRED` | Check optional vertex attributes against both stages' control flow and current uniform data. An indirect pixel flag also requires a completed load of all four consecutive descriptor words from the same table and matching evidence from the immutable upload. |
| `ARMGT_DIRECT_IMAGE_RETRY` | Allows bounded retries after a changed descriptor or two reads interrupted by writes. Rechecks a stable, CPU-owned descriptor before queuing work. |
| `ARMGT_DIRECT_PIXEL_BORDER` | Supports a transparent border for the verified pixel-coordinate sampler profiles, including single-channel masks with white RGB and red as alpha. |
| `ARMGT_DIRECT_PIXEL_ARRAY` | Allows the verified unnormalized nearest edge sample of layer zero in a packed HDR array. Other layer and sampler combinations still require separate support. |
| `ARMGT_DIRECT_PIXEL_REPEAT` | Wraps pixel coordinates in AIR for one verified nearest 2D RG11B10 tap. Repeat and edge sampling use distinct pipeline variants selected from the current image and sampler. |
| `ARMGT_DIRECT_UI_CENTER` | Supports specific single-sample UI passes. A stale multisample setting on the six-vertex ramp requires an explicit single-sample raster mode and fully fused interpolation. |
| `ARMGT_DIRECT_RGB_POLYGON` | Allows the matching RGB-only polygon write while preserving destination alpha. |
| `ARMGT_DIRECT_SMALL_READS` | Allows 16,384 small copies within 8 MiB per frame. Reserves a quarter of both budgets for display draws. |
| `ARMGT_DIRECT_COLOR_SOURCE` with `ARMGT_DIRECT_DENSE_RANGES` | Samples an exact single-mip GPU color attachment. Feedback reads require a separate snapshot. |
| `ARMGT_DIRECT_COLOR_REGION` | Allows a same-origin crop after checking the format, pitch, tiling and coverage of the source. |
| `ARMGT_DIRECT_RETAINED_COLOR` | Accepts a previous frame's color when the same producer still owns the whole sampled range. Recreates cropped views to avoid recycled copies. |
| `ARMGT_DIRECT_REBOUND_COLOR` | Accepts a complete current write over an older layout only after checking archive order, producer state and texture identity. Padding remains owned by the earlier pass. |
| `ARMGT_DIRECT_REBOUND_COMPUTE` with `ARMGT_DIRECT_REBOUND_COLOR` | Applies the same ordering checks to superseded compute textures. Active compute writers and pending publication still block the color read. |
| `ARMGT_DIRECT_MIP_VIEW` | Samples one selected GPU mip at its decoded byte offset, including per-level layout changes. A plain 2D descriptor stays 2D when the instruction supplies an extra array coordinate. Real arrays use separate checks. |
| `ARMGT_DIRECT_COMPUTE_SOURCE` | Samples one fully GPU-owned compute output with an exact single-level 2D layout. Verifies the writer again after command-buffer splits. See `gpu_compute`. |
| `ARMGT_DIRECT_INLINE_COLOR` | Allows an ordered conversion from a tracked compute writer in the same command buffer without a CPU wait. |
| `ARMGT_DIRECT_CPU_COLOR_SEED` | Allows a complete CPU load in its original command and mapping epoch if no later write overlaps it. |
| `ARMGT_DIRECT_BGRA_COLOR`, `ARMGT_DIRECT_BGR10_COLOR` | Permit verified channel mappings of 8-bit and packed 10-bit color views. |
| `ARMGT_DIRECT_ARCHIVED_COLOR` | Allows a complete, ordered archived color source. Rechecks the newest overlapping owner before sampling. |
| `ARMGT_DIRECT_ARRAY_COLOR` | Snapshots a verified six-layer attachment for feedback and checks all layers again across command splits. |
| `ARMGT_DIRECT_FLOAT_TARGETS` | Links one, two or four contiguous floating-point outputs. Checks write masks, channel order and physical formats at link and pipeline lookup. Requires unblended writes. |
| `ARMGT_DIRECT_MIP_CHAIN` with `ARMGT_DIRECT_MIP_VIEW` | Assembles a verified 2D mip chain from complete levels, including at least one current GPU owner. The limit is 12 levels and 16 MiB per chain. |
| `ARMGT_DIRECT_CPU_MIP_TARGET` with `ARMGT_DIRECT_MIP_CHAIN` | Takes a detached snapshot of an entirely CPU-backed RGBA8 chain before writing a single exact child mip. |
| `ARMGT_DIRECT_COMPUTE_ACE` | Orders a verified texture read after its submitted asynchronous compute writer using that writer's Metal event. `armgt-direct-ace` reports pending reads and GPU waits. |
| `ARMGT_DIRECT_COMPUTE_CUBE` | Builds the verified first six faces of a cube array across nine levels. Requires cube-array and prefix support and valid ownership for every face. |
| `ARMGT_DIRECT_DEPTH_EXPORT`, `ARMGT_DIRECT_DEPTH_ONLY` and `ARMGT_DIRECT_ARRAY_TARGETS` | Enable specific depth exports and verified layered attachments. A slice view must preserve the layers outside its range. |
| `ARMGT_DIRECT_RASTER_DEPTH` | Handles compatible depth-only passes that use raster depth without a fragment depth export. See `z_raster`. |
| `ARMGT_DIRECT_SPARSE_DEPTH_TARGET` | Supports a sparse D16 depth write with disabled color writes and a verified inactive color declaration. |
| `ARMGT_DIRECT_HTILE_ARRAY` | Restores depth slices in a four-layer D32 array only from verified clear metadata. |
| `ARMGT_DIRECT_FLOAT_DEPTH`, `ARMGT_DIRECT_READONLY_DEPTH` | Support a float view of an exact depth producer. Read-only target feedback uses a separate GPU copy and requires mip-view support. |
| `ARMGT_DIRECT_SINGLE_COLOR_SLICE` with `ARMGT_DIRECT_ARRAY_TARGETS` | Selects the first physical slice of a verified six-slice color view with no vertex layer export. Requires initialized contents. See `color_slices`. |
| `ARMGT_DIRECT_EQAA` | Renders and resolves the verified RGBA8 profile with two stored fragments for four guest coverage samples. This does not establish exact PS4 sample positions. |
| `ARMGT_DIRECT_EQAA_BLEND`, `ARMGT_DIRECT_EQAA_DEPTH` | Add verified dual-source blending and masked-color depth passes. Cropped color views must match the exact padded storage, depth and stencil dimensions. |
| `ARMGT_DIRECT_DEFER_EMPTY_RESOLVE` | Defers a resolve when the source has no native samples and all destination and metadata ownership checks pass. |
| `ARMGT_DIRECT_COMPUTE_COVERAGE`, `ARMGT_DIRECT_COMPUTE_DEPTH` and `ARMGT_DIRECT_COMPUTE_FILTER` | Enable individually recognized compute kernels for coverage, depth and filtered mip processing. |
| `ARMGT_DIRECT_COMPUTE_REDUCTION` | Uses a verified 8 × 8 workgroup reduction for the packed 1920 × 1080 to 480 × 270 HDR filter. Requires safe math. |
| `ARMGT_DIRECT_COMPUTE_DEPTH_COVERAGE` with `ARMGT_DIRECT_COMPUTE_DEPTH` | Skips initialization only for a proven complete depth conversion. Partial coverage still requires the previous contents. |
| `ARMGT_DIRECT_COMPUTE_MIP_TAIL` | Enables the verified shared-memory filter for the last six levels of a mip chain. |
| `ARMGT_DIRECT_COMPUTE_CUBE_COPY`, `ARMGT_DIRECT_COMPUTE_CUBE_FILTER` | Allow the recognized six-face copy and 32-tap cube filter. Supported reflection atlases include 205 cubes at 64² and 137 at 128². Padding is not an extra cube. A partial update still needs a current source for all other visible faces and mips. The filter requires safe math and cube-array support. |
| `ARMGT_DIRECT_VOLUME_SEED`, `ARMGT_DIRECT_VOLUME_LIGHT`, `ARMGT_DIRECT_VOLUME_FILTER` | Enable the supported packed 3D preparation, lighting and filtering kernels with safe math. The lighting variant with shadows enabled still requires separate support. |
| `ARMGT_DIRECT_COMPUTE_VOLUME` with `ARMGT_DIRECT_VOLUME_ARCHIVE` | Allows a complete 3D compute write to supply sampled texels when earlier layouts still own the tile padding or invalidated depth slices still occupy the frame index. Live depth and stencil writes block sampling. A later overlapping writer invalidates the proof. |

`cs_layers` counts the supported single-layer compute bindings taken from array storage. `armgt-direct-seed` separates same-command-buffer conversions (`inline`) from earlier producers (`ordered`) and rejected attempts.

## Checking a run

Check the renderer log. The startup message confirms configuration. For evidence of actual use, look for the following events.

| Event | Meaning |
| --- | --- |
| `armgt-direct-tools` | The assembler and linker ran for a pair or an individual stage. Their times overlap. |
| `armgt-direct-fragment-cache` | An exact fragment match avoided standalone assembly. `same_vertex=0` means the library belongs to another vertex entry. |
| `armgt-direct-build` | A pipeline build completed. Check the `ready` field. |
| `armgt-direct-encoded` | A draw reached Metal encoding. Both `vertex=1` and `fragment=1` identify a native pair. The first occurrence of each combination is logged. |
| `armgt-direct-decline` | A sampled reason a candidate could not use Direct. These lines are rate limited. |

For a triangle gather, `lanes=1` denotes a verified R8 material ID and `lanes=3` denotes three byte channels. The fragment shader reads the same submitted triangle and vertex data as the vertex stage. Other channels on the same parameter can still use perspective interpolation. A missing descriptor, incompatible format or out-of-range index disqualifies that draw.

In the Direct-only path, mixed P0 and interpolated channels can instead share a second, flat output from the vertex stage. This requires first-vertex triangle lists and a free auxiliary slot. Static scalar spills can select different memory sources across a uniform branch only if every path defines the restored lane. A descriptor saved in fixed lanes retains its root and dword offset even when all scalar register pairs are in use. The original memory load, save and restore must be unconditional, and the source pointer must still be intact at the load.

Vertex level-zero texture samples require a proven 2D, 2D-array or cube shape. Vertex depth comparisons accept only single-channel level-zero reads from a proven 2D depth surface; the runtime must still resolve its current GPU producer. Changing the shape invalidates the specialization, and changing the source still requires fresh binding checks.

A retry after descriptor churn can snapshot image shapes and vertex format selectors for a background compile. This requires proven, CPU-readable descriptor ranges. The snapshot does not grant access to a texture or a vertex buffer: the encoded draw must still match and bind its own live descriptors.

Sparse shadow comparisons require a zero-initialized status, a completed image read, and a fallback selected only by the fault bit. The compiler tracks the original data and status separately through both branch arms and loops. A later write clears an untrusted word only when its EXEC mask covers all lanes sampled. A branch that bypasses the overwrite, clobbers the saved mask, or leaks either untrusted word still fails.

The standard race warmup lists do not currently store Direct pipelines. Build counts alone cannot establish frame rate, visual parity or a smooth first lap. Measure displayed frames and skipped draws over the actual race.

## Testing without a game

```sh
cmake -S direct -B build/direct-tests -DCMAKE_BUILD_TYPE=Release -DARMGT_DIRECT_ENABLE_GPU_TEST=ON
cmake --build build/direct-tests --parallel 3
ctest --test-dir build/direct-tests --output-on-failure
```

The full native build also provides `test_arm64_direct_raster`. It submits synthetic PM4 commands, compares pixels, changes descriptors in place and checks the ordinary recovery path. A skipped GPU test provides no pixel validation.
