# Reading armGT Compare telemetry

Use the [workload format](FORMAT.md) to replay the same inputs in fresh processes. Keep the device, runtime options, Metal validation settings and number of iterations the same. Start with the output comparison and the work counts. Skipping a draw can save time while breaking every later pass that samples its output.

## What replay measures

Only builds with `ARMGT_BUILD_COMPARE=1` expose these hooks. A headless replay starts an iteration with `BeginCompareSample()` after the runner has reset guest memory and queues. PM4 graphics state and GDS are reset. Compiled profiles and Metal pipelines persist across iterations.

During replay, a cold miss runs the existing capture and build functions synchronously. A successful Direct candidate must still match the live selectors and pass the same binding guards. Strict Direct has no ordinary compiler or fallback. Hybrid may accept an ordinary program after a Direct decline. The synchronous schedule gives reproducible coverage, so its cold build times do not predict the live asynchronous queue's stall time.

The first iteration in each process is `cold`. The system Metal compiler cache may already be warm. `metrics` averages the measured iterations, excluding explicit warmups. `passes`, `details` and `submissions` describe the last measured iteration. For a multi-iteration run, `cold_passes`, `cold_details` and `cold_submissions` retain the first iteration's breakdown.

## Finding a missing draw

1. Compare `draws_submitted`, `draws_encoded`, `draws_skipped`, `compute_encoded` and `compute_skipped`. Check the status and issues as well. A PM4 decode failure can occur before any draw is counted.
2. Locate an unselected or skipped row. Align graphics rows by the zero-based `first_draw` and `draws_submitted` range, or compute by `dispatch`. The renderers can group the same guest draws differently. An explicit `category` comes from the submission during which the work was processed. Deferred work can cross submission boundaries.
3. Check `kind`, `route`, `stage` and `reason`. A successful hybrid fallback may retain evidence of a Direct decline. `site` is a backend source line from that build. `failed_slot` appears when the failing image request identified a slot. For an early strict rejection, replay tries to recover the shader from CPU-readable guest memory after submission. A missing mapping, changed mapping generation, later write to those bytes, expired write history or unreadable shader leaves that identity null. This check never initiates GPU readback.
4. Compare `vs`, `ps` and `cs`. Each populated identity is the lowercase SHA-256 digest of the guest GCN instruction words in little-endian order. Replay calculates the digests after submission timing ends. A digest identifies code only. Check the programmed color and depth state, vertex inputs and specialization independently.
5. Inspect `bindings` for the reflected stage, descriptor set and binding, Metal argument slot, kind, access and bound state. Raster bindings include the guest draw ordinal. Texture dimensions, layers, mip count and numeric Metal pixel format describe the live view. A buffer's `bytes` describes its Metal view, which may include padding. Different lowering strategies can add helper arguments or remap slots. Empty binding lists alone do not prove an image was absent.

When available, `texture_view` numbers distinct Metal resource IDs in order of observation within one iteration. This distinguishes views that have the same dimensions, format and argument slot. View ordinals can differ between implementations. Establish resource contents with explicit workload outputs, since the same view can be updated or point into shared storage.

Graphics counts start with decoded, nonempty guest draws. A successfully handled guest fast-clear elimination or resolve counts once and is also reported under `details.attachment_ops`. A clear standing in for a missing program does not satisfy its original draw. Compute totals use the backend's encoded dispatch counter and explicit strict declines. A zero-sized dispatch or an empty kernel can do no work. Check rejection and queue status before interpreting either total.

## Timing boundaries

All durations are milliseconds. Most timers measure elapsed time and can include waits. Several intervals nest, so summing the columns double-counts work.

| Field | Scope |
|---|---|
| `cpu_submit_ms`, `submit_wall_ms` | Submitting thread CPU time and elapsed time inside the runner's submission calls |
| `wall_ms` | Replay steps, synchronization, output readback and measurement collection |
| `selection_ms` | Graphics depth-stride preparation, lookup, selection and any synchronous builds made during selection. A row owns this time only when it covers the complete selection span |
| `compile_attempts` | Guest program capture or compilation attempts. An early preflight rejection can end one before Metal sees it |
| `translate_ms` | Graphics compiler callback or Direct capture, including validation and linking |
| `pipeline_ms` | Direct immutable build and Metal graphics pipeline creation or acquisition |
| `compute_compile_ms` | Guest compute miss handling, including translation, reflection and Metal pipeline preparation |
| `compile_ms` | Sum of the three build timers, including failed attempts. It excludes unrelated renderer initialization and builtin pipeline work |
| `cpu_pass_ms` | Elapsed time in the selected graphics batch encoder or guest dispatch handler. Graphics selection precedes this interval. A batch that precomputes later geometry or tessellation can pay for that preparation |
| `vertex_ms`, `depth_ms` | Raster geometry and Direct vertex capture, and the depth/stencil section of full target preparation. Fast target reuse may bypass that section |
| `texture_ms` | Live image preparation in Direct sample capture, ordinary raster texture lookup and materialization, and compute image binding. A reused stage can bypass these steps |
| `direct_images_ms`, `bindings_ms` | The Direct sample capture portion of `texture_ms`, and raster stage snapshot preparation. The latter includes buffers, textures, samplers and binding reuse |
| `raster_encode_ms` | Raster pass setup and draw encoding through the encoder handoff. A worker can finish after the handoff |
| `compute_wait_ms`, `sync_ms`, `readback_ms` | Backend compute waits, explicit synchronization and output flushes, and guest output materialization |
| `peak_bytes` | Process lifetime peak physical footprint. Metal compiler service memory is outside this value |

### GPU timing

`details.command_buffers` holds the Metal command buffers observed during guest raster and compute encoding. Each row's `command_buffers` contains zero-based indices into this list. A buffer can contain multiple guest operations, internal copies and waits. The duration is Metal's `GPUEndTime - GPUStartTime`. Separate output-download commands are outside this scope.

Workload `gpu_ms` merges intervals across queues so overlapping time counts once. `gfx_ace_overlap_ms` is the intersection of those queue lifetimes. Neither value measures shader ALU occupancy. A pass has a GPU time only if all of its observed buffers belong exclusively to that row and have valid timestamps. Shared or unavailable timing is null. Use an isolated workload for an individual shader benchmark.

The recorder limits an iteration to 16,384 pass rows, 65,536 bindings and 8,192 command buffers. Crossing a limit or observing a failed GPU command marks the sample incomplete. A matching image with incomplete coverage is insufficient for a passing comparison.
