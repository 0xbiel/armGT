# Native race measurements

For stable 30 FPS the display needs a distinct frame about every 33.33 ms. At 60 FPS the interval is 16.67 ms. The race clock also needs to keep up with elapsed time. A run can exceed 30 FPS on average while missing either target.

## Opt-in raster pipeline preparation

The default is `--race-prewarm off`. For a repeatable comparison, keep the same native binary, renderer, resolution, driving aids, camera, layout, time of day, weather and grid. The driver supplies the profile name. Use One-Make for a fixed 20-car Subaru field. GT7 can vary the opponents when rival selection is Random.

Add these arguments to the native launcher with a writable shader cache. Use a fresh signal path for each process.

```sh
--async-shaders --width 1920 --height 1080 --metalfx off \
--race-prewarm record --race-phase-file "$run/phase" \
--race-profile 'CUSA24769-v171-spa-2-laps-afternoon-r08-x1-20x-WRX-STI-Type-S-2014-intermediate-P10-rolling'
```

| Mode | Work during loading | Writes a profile at the finish |
|---|---|---|
| `off` | Normal async path | No |
| `record` | Normal async path with observation | Yes |
| `current` | Prioritize immutable shader jobs and look for alternate image types in the stage cache | No |
| `replay` | Current load plus the saved pipeline selection | No |
| `auto` | Current load plus the saved selection when available | Yes |

The driver atomically replaces the signal file with a single word at each transition. Write `loading` when accepting Go Race, optionally `grid` at the race menu, then `countdown` before the start sequence, `racing` at GO and `complete` only after a confirmed finish. Leave each marker in place until the next transition. The daemon reports transitions in `[armgt-race]`. Wait for its completion summary before shutdown. Aborting before the finish leaves the previous profile intact.

The recorder counts encoded guest raster pipelines, including depth-only draws. It uses both stage identities, vertex orientation, all color attachment formats and blend states, depth, stencil, topology and sample count. The launcher includes the stage and renderer digests, OS release and resolution in the profile key. The local version 2 profile stores descriptions, specialization identities and a checksum. It contains no guest addresses or shader source.

At the finish the renderer selects up to 256 exact pipelines. The queue alternates between the most frequently drawn pipelines first used after the countdown and those whose shader jobs repeatedly deferred draws. Up to 96 entries come from total draw counts and up to 128 from repeated misses. A pipeline that qualifies on both lists only occupies one slot. This puts both kinds of work near the front even if loading ends early.

For worker-encoded batches the recorder takes the draw count before the worker takes ownership of the draw list. Profiles recorded before this change can undercount these draws. Completing another race in record or automatic mode refreshes the rankings.

The remaining slots rotate among first uses before GO, in the first 35 seconds, from 35 to 100 seconds and later in the race. Build time and draw count rank candidates within each group. Each selected pair needs persistent shader stages. Incomplete races leave the last completed profile intact.

During loading, the async compiler offers newly built materials before their first draw. Grid draws can supply candidates from pipelines already in memory. Some materials switch a texture from a 2D array to a single 2D image later on the track. A worker looks for a compiled variant with matching code, resource registers, formats and runtime inputs. It keeps the vertex stage and render layout, checks the translated shader words and submits the variant as a candidate. The original guest descriptors stay unchanged. This works without a race profile when both variants exist in the stage cache.

The combined limit is 768 prepared pipelines per load, including up to 256 from the saved plan. A separate 128 MiB limit covers restored shader words. Multiple layouts can reference a single immutable shader module. The budget counts its storage once and keeps it alive for all users.

Up to two background workers alternate between the saved plan and current materials. They briefly yield to live compiles before the grid, share an isolated function cache and stop taking work at countdown or after 45 seconds. The renderer can collect a batch completed on the grid during the countdown. The workers analyze texture sampling and verify how the shader selects cube layers before publishing a restored program. Layouts that share shader words also share those checks. Each draw still checks its live bindings. A storage match can reuse the proof, otherwise the cache compares the full shader code. Missing, stale, incomplete and unsupported entries take the existing compile path.

Use the `[armgt-race]` summary to distinguish these counts.

| Counter | Meaning |
|---|---|
| `prepared` | Metal pipelines ready during loading. The replay and current lines count separate sets. |
| `merged` | Verified shader programs made available to the render thread. Several layouts can use one program. |
| `taken` | Pipelines handed to the live cache. A handoff can still go unused. |
| `hits` | Prepared pipelines used by encoded draws, grouped by the first time each was used. |
| `current-used` | Encoded pipelines predicted from materials seen during this load. |
| `restored-used` | Encoded pipelines that used a restored program. This overlaps the other use counts. |

Use separate evidence for missing draws, visible materials and display timing. Count each displayed game frame once from GO to the last reliable race clock sample. Measure the first visible countdown number independently of the earlier signal that stops background preparation.

### Native pipeline archives

With `record`, `replay` or `auto`, add `--race-archive-mib 40` to opt in. This adds a separate 1–64 MiB allowance to the GCN and MSL stage budget. Zero disables the archive. One file, `armgt-race-v1.metalarc`, holds the latest successful selection in the user directory. The race profiles for other conditions remain usable.

The renderer retains final descriptors locally during learning, up to 4,096 live builds plus the bounded ready pool. After the finish it asks Metal to serialize only the selected descriptors. If the result is too large it retries with a shorter prefix up to twice. Leave space for a temporary file during serialization. Replacement is atomic. An interrupted or unsuccessful write leaves the previous file available.

On the next matching load, the workers check the file type, owner, size, profile key and SHA-256 tag before asking Metal to open it. Copy the file with its extended attributes to retain the tag. A missing tag, changed build or incompatible driver falls back to the original recipe path. An archive hit still requires the regular reflected layout and live bound resources. Compare `archive loaded`, `hits` and `misses` with `prepared` and the number of skipped draws. A binary hit speeds up creation of the pipeline state only.

### Offline Metal libraries

Use `--race-library-trace` with prewarm enabled to log up to 8,192 function-cache loads, their source digests, elapsed time and whether Metal loaded an existing library. Finish the race and wait for the completion summary. With the game closed, build a selection under a fresh directory.

~~~sh
python3 scripts/precompile_metal_libraries.py "$cache" \
    --race-log "$run/daemon.log" --budget-mib 86 --jobs 2 --output-cache "$next"
~~~

Repeat `--race-log` to combine completed runs. Compute pipelines prepared from offline libraries can bypass the request trace, so the tool gives compute stages in the cache first priority. A missing compute kernel can stall a dispatch. Remaining space goes to graphics libraries ranked by observed cost, with race requests weighted above menu requests across both laps. Check the renderer’s `[armgt-msl-warm]` count on the next launch.

The tool verifies the source digest before building and uses safe math. It keeps the old cache untouched and refuses to replace an existing library directory. The output contains `armgt_metallib_31_safe_v1` only. Keep the matching stage files and race profile alongside that folder for replay. A missing or incompatible library follows the normal source compilation path. Keep game-derived caches local.

For manual play, set `ARMGT_RACE_LIBRARY_TRACE=1` in the renderer environment. After closing the game, use the session log to add missing libraries to the same cache. This covers menus, incomplete races and later track sections. It does not mark a race complete or change any race profile.

~~~sh
python3 scripts/precompile_metal_libraries.py "$cache" \
    --session-log "$session/daemon.log" --budget-mib 160 --jobs 2
~~~

The session budget includes the libraries already on disk. Existing files are preserved even when the folder is over budget. Each new library is linked into place only after compilation. A repeated session can reuse it when the source digest and math mode match. Live pipeline creation and input validation still run.

### Opt-in Metal experiments

Except where noted, these renderer environment settings default to off. Validate them separately before drawing conclusions about race performance.

| Setting | Scope and fallback |
|---|---|
| `ARMGT_METAL_LOOP_BOUNDS=1` | On a selected fragment stage, check how many bytes an open-ended buffer and a scalar pointer can read for counts zero through eight. Each needs its own proof. Bounds are local to the loaded stage. Larger counts, missing data or failed proofs keep the original mapping. |
| `ARMGT_GPU_SPLIT_REDUCTIONS=1` | Lower a recognized single-workgroup reduction into two ordered dispatches. Use the original kernel until both pipelines and all resource checks are ready. |
| `ARMGT_METAL_MERGE_COLOR_CLEAR=1` | Let the first full clear of an eligible, single-slice Rg11b10Float color target initialize recycled storage. Keep the render-pass boundary and every clear needed for preservation or aliasing. |
| `ARMGT_METAL_PIXEL_SAMPLERS=1` | Use pixel-coordinate sampling only on matching pipelines and samplers. A mismatch keeps the normal sampling path. |
| `ARMGT_METAL_SAMPLED_PRT_DEPTH=0` | On by default. Zero restores the old fallback for a partially resident D16 texture, which draws distant scenery as if it were in shadow. Otherwise shaders compare against the mapped tiles, unmapped tiles read as zero and a matching retained GPU image can supply a private depth copy. Only a single uncropped 2D slice up to 128 MiB is eligible. |

Use `ARMGT_PROFILE_DEPTH_SAMPLERS=1` to check a run. In each `[armgt-depth-samples]` interval, `snapshots` counts sampled depth resolutions served through the texture cache, including hits. `uploads` and `upload_us` show how many needed fresh data and how long those uploads took. Check `fallback` separately. Inspect the same road, cars and scenery at several distances before calling a shadow defect fixed.

For asynchronous shaders, `[armgt-shader-admission]` distinguishes requests waiting on a pending key from requests blocked by the per-family or total queue limit. `repeated_full` counts repeated requests within `queue_full`. At high load, up to 16 of 96 slots are reserved for short checks of new requests. A check can finish without a new compile (`pressure_hits`) or defer work for another attempt (`pressure_retries`). `displaced` counts inactive warm jobs removed to admit sustained demand. These are queue events. Use the display trace to measure missed frames.

## CPU time per frame

Set `ARMGT_TRACE_FRAME_CPU=1` in the renderer environment for a diagnostic run. The daemon emits one `[armgt-frame-cpu]` line per pair of consecutive frame boundaries on the same thread. Use the same uptime timestamps as the native display trace.

~~~sh
python3 scripts/score_renderer_cpu.py "$run/daemon.log" --start-ns "$go" --end-ns "$finish"
~~~

The scorer includes only complete renderer intervals and reports gaps in the sampling window. `thread_cpu` measures CPU time on the submitting thread. `process_cpu` includes the renderer's other threads and may exceed the interval. The game and separate Metal compiler services run in other processes. `off_cpu` includes scheduling delays and blocked time. Timers for selection, raster, compute, compilation and presentation measure elapsed time and can overlap. Use them to locate slow work and a sampling profile to identify the functions consuming CPU.

Keep the native display score separate. The renderer can submit a frame that never reaches the display. Changes that move work to workers should be checked against process CPU, distinct displayed frames, guest clock rate, skipped draws and the full race's worst intervals.

Use `thread_cpu_under_15ms` and `thread_cpu_percent_under_15ms` to check the submitting thread against a strict 15 ms budget. A frame costing exactly 15 ms is outside that budget. For frame pacing, `frame_percent_at_most_16_66ms` in the display score includes intervals of exactly 16.66 ms. Report both counts with denominators because the traces measure different events.

Three experimental renderer options reduce repeated buffer and texture checks. All default to off.

- `ARMGT_RASTER_UMA_SPANS=1` reuses a clean part of a shared memory mapping for nearby graphics buffers. Mapping, write, command and pass changes invalidate the span. Each binding still checks pending fences. Disjoint reads keep separate hazard coverage.
- `ARMGT_RASTER_REUSE_DEPTH=1` allows a cached depth view in a raster binding plan. New passes must find a current producer, matching slices and a live typed view. Depth uploads, feedback, cropped views and pending HTILE restoration use the general path.
- `ARMGT_RASTER_REUSE_NULL=1` allows a verified null buffer in that plan. It requires a distinct, clear validity bit, an auxiliary binding and the same zero buffer as the general path. Descriptors are still resolved for each new pass and when they change. A null-to-live transition must pass specialization checks again.

### Measuring CPU and GPU overlap

The renderer can prepare a later command buffer while the GPU executes an earlier one. Separate Metal queues also allow graphics to overlap with independent ACE work. To quantify overlap, clip all command intervals to the same host clock boundaries as the CPU sample and take their union. Summing individual command durations double counts simultaneous work. A command buffer's frame number alone does not establish when it executed.

R202 recorded two short bursts at renderer frames 8930–8939 and 9043–9052. The middle eight intervals of each burst avoid incomplete edge data. These are local observations from an instrumented run.

| Mean per interval, ms | First burst | Second burst |
|---|---:|---:|
| Elapsed | 32.65 | 31.01 |
| Submitting thread on CPU | 26.37 | 24.27 |
| Recorded GPU command coverage | 19.08 | 19.40 |
| Minimum simultaneous CPU and GPU time | 12.81 | 12.66 |
| Graphics and inline compute overlapping ACE | 1.30 | 2.51 |
| Coverage from commands issued before the interval | 0.18 | 0.18 |

About 37 of 65 issue timestamps per interval occurred during an earlier command's execution. For an interval of duration D, CPU time C and GPU coverage G, at least max(0, C + G − D) elapsed with both active. GPU timestamps include dependency waits and exclude work outside the recorded streams. Gaps alone cannot show whether another app was running or which dependency prevented submission. A 60 Hz frame has 16.67 ms available for both sides working concurrently.

## Wet Spa with one model and two laps

The three completed runs used the same T246 arm64 renderer and stage246 runtime, native 1920 × 1080 direct Metal, full screen with Game Mode, R08 at 1× and 20 WRX STI Type S ’14 cars. The player started tenth on intermediates. Each run had a fresh process and test save. R203 learned a plan from both laps. R204 and R205 began from identical copies of six cache files and 2,515 Metal libraries. The OS driver cache, opponent names, driving line and the duration of the laps can vary. The longer first lap in R205 included a slow recovery at the last chicane.

| Run | Preparation | Seconds to first visible 3 | Seconds to GO | Skipped draws | Frames with skips | MSL compiles | PSO builds |
|---|---|---:|---:|---:|---:|---:|---:|
| R204 | Off | (29.869, 30.462] | 33.243 | 155,204 | 1,498 | 1,111 | 1,238 |
| R205 | Replay and current load | (30.474, 30.979] | 33.728 | 5,637 | 911 | 391 | 541 |

The countdown brackets run from the last capture without a number to the first capture with 3. Draws and compilation jobs cover GO to the last reliable race clock sample. Two additional PSO jobs were in flight at GO in R204. The raster backlog at countdown fell from 84 jobs to zero. R205 prepared 253 saved pipelines and 432 from the current load. Of the 622 restored pipelines used, 370 came from the current load. Across both sources, 330 hits were for pipelines first used late in the race.

| Run | Shown | Seconds | FPS | p50 ms | p95 ms | p99 ms | Max ms | >16.67 ms | >33.33 ms | >50 ms | >100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R203 current load only | 20,059 | 558.480 | 35.92 | 27.16 | 35.23 | 42.31 | 80.31 | 20,037 | 1,819 | 57 | 0 |
| R204 off | 19,664 | 554.977 | 35.43 | 27.51 | 36.12 | 43.77 | 84.95 | 19,646 | 2,178 | 55 | 0 |
| R205 replay and current load | 19,764 | 582.352 | 33.94 | 28.99 | 36.95 | 43.99 | 64.57 | 19,743 | 2,991 | 65 | 0 |

**Visual checks.** R204 showed dark doors and a missing stretch of road. The corresponding R205 captures showed the road surface, the painted car and its lights. From seconds 90 to 132, skipped draws fell from 144,013 to 952. R205 still had a rejected raster submission around 210 seconds after a texture descriptor disagreed with its specialization. Captures cannot certify continuous visibility. The sky stripe was absent in both runs after fixing the border sampling of array-backed guest cubemaps. Face-edge clamping still lacks adjacent-face filtering.

**Performance.** Replay remained opt-in. The average fell by 1.49 FPS and intervals above 33.33 ms increased. R204 and R205 sustained 99.89% and 99.87% game-clock speed with combined peaks of 8.71 and 8.97 GB. Neither reached stable 60 FPS. The submitting thread averaged 22.80 and 23.00 ms of CPU per renderer interval. In R205, p50, p95 and p99 were 22.53, 29.30 and 33.76 ms. Only 15 of 19,765 intervals used at most 2 ms. Renderer process CPU averaged 43.58 ms across cores. Mean elapsed times were 13.13 ms for raster preparation and encoding, 4.47 ms for compute, 3.60 ms for selection and 0.08 ms for presentation. These timers can include waits. Separate process samples for the game averaged about 102 ms across cores per displayed frame.

## December 14, 2026, Spa-Francorchamps with 20 cars

These development runs used the PS4 game `CUSA24769` v1.71, the WRX STI Type S ’14, two laps, R08 rain and 1× time. The M3 Pro ran the native arm64 game process and shadGT renderer with Metal, full screen and Game Mode active. Both the render source and the Metal drawable measured 1920 × 1080 throughout each interval. MetalFX and interpolation were off. Each run used a fresh process, a separate test save and a warm shader cache. The texture cache budget was 1,024 MiB.

| Run | Change under test | Shown frames | Wall time | FPS | Seconds below 30 | Worst second | p99 | Longest gap | Clock speed | Peak GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R159 | Asynchronous pipeline preparation | 17,484 | 571.05 s | 30.62 | 218 / 571 | 22 | 55.56 ms | 116.67 ms | 97.57% | 9.05 |
| R161 | NEON depth conversion | 18,094 | 584.93 s | 30.93 | 212 / 584 | 22 | 50.00 ms | 77.78 ms | 96.75% | 8.90 |
| R162 | Retry after changed shader descriptors | 18,694 | 581.32 s | 32.16 | 136 / 581 | 20 | 50.00 ms | 94.44 ms | 98.37% | 8.93 |
| R163 | Prioritize frequently requested shaders | 18,099 | 567.00 s | 31.92 | 138 / 566 | 22 | 50.00 ms | 100.00 ms | 98.41% | 8.98 |
| R168 | Alternate early texture readback on and off | 16,800 | 558.38 s | 30.09 | 243 / 558 | 19 | 55.56 ms | 105.56 ms | 98.58% | 9.53 |
| R169 | Read back one texture layer and back off on repeated CPU writes | 17,298 | 554.76 s | 31.18 | 205 / 554 | 21 | 50.00 ms | 105.56 ms | 99.61% | 8.94 |
| R170 | Verify the readback path with 383 additional cached shader variants | 17,968 | 558.81 s | 32.15 | 154 / 558 | 23 | 50.00 ms | 111.11 ms | 99.66% | 9.03 |
| R171 | Alternate two sizes of the GPU write history table | 17,036 | 559.70 s | 30.44 | 202 / 559 | 22 | 50.00 ms | 88.89 ms | 99.54% | 9.27 |
| R172 | Skip disjoint mixed textures and empty depth metadata | 18,341 | 562.90 s | 32.58 | 120 / 562 | 23 | 50.00 ms | 83.33 ms | 99.76% | 8.98 |
| R173 | Reuse contiguous compute slices and reduce GPU write tracking work | 18,439 | 564.13 s | 32.69 | 97 / 564 | 23 | 50.00 ms | 183.33 ms | 99.76% | 9.13 |
| R174 | Leave room for compute shaders in the source cache | 17,757 | 562.86 s | 31.55 | 165 / 562 | 21 | 50.00 ms | 116.67 ms | 99.74% | 9.54 |
| R175 | Load small offscreen targets while indexed meshes compile | 18,805 | 565.77 s | 33.24 | 106 / 565 | 21 | 50.00 ms | 77.78 ms | 99.78% | 8.81 |
| R176 | Reuse the binding layout for read-only buffer stages | 17,984 | 570.27 s | 31.54 | 157 / 570 | 21 | 50.00 ms | 77.78 ms | 99.47% | 9.19 |
| R177 | Validate 3D texture bounds and alternate early reads of small images | 18,747 | 560.47 s | 33.45 | 95 / 560 | 23 | 44.44 ms | 83.33 ms | 99.78% | 8.85 |
| R178 | Index watched pages and compare renderer wait intervals | 18,178 | 552.65 s | 32.89 | 90 / 552 | 22 | 50.00 ms | 100.00 ms | 99.79% | 8.99 |
| R179 | Compact the graphics cache and compare shader lookup table sizes | 17,960 | 567.44 s | 31.65 | 157 / 567 | 23 | 50.00 ms | 105.56 ms | 99.75% | 9.26 |
| R180 | Reserve four shader queue slots for repeat requests | 18,249 | 560.69 s | 32.55 | 101 / 560 | 23 | 50.00 ms | 72.22 ms | 99.75% | 9.11 |
| R181 | Allow command submission during memory transfers | 19,011 | 574.58 s | 33.09 | 117 / 574 | 22 | 50.00 ms | 194.45 ms | 99.71% | 9.13 |
| R182 | Prepare new compute shaders from saved source at startup | 18,249 | 564.13 s | 32.35 | 126 / 564 | 23 | 50.00 ms | 105.56 ms | 99.79% | 8.98 |
| R183 | Compare shader specialization caches with 8,192 and 512 entries | 19,449 | 589.30 s | 33.00 | 96 / 589 | 23 | 44.44 ms | 105.56 ms | 99.80% | 9.12 |
| R184 | Allow a short audio margin after an underrun and compare scalar buffer lookups | 18,611 | 574.11 s | 32.42 | 145 / 574 | 24 | 50.00 ms | 94.44 ms | 99.76% | 8.72 |
| R185 | Run asynchronous shader compilation at background priority | 18,734 | 556.50 s | 33.66 | 71 / 556 | 23 | 44.44 ms | 94.44 ms | 99.86% | 8.84 |
| R186 | Keep the shader reader at default priority and prepare Metal pipelines in the background | 18,357 | 549.23 s | 33.42 | 79 / 549 | 26 | 44.44 ms | 83.33 ms | 99.89% | 8.97 |
| R187 | Let new specializations use completed raster pipelines immediately | 16,767 | 562.83 s | 29.79 | 256 / 562 | 15 | 55.56 ms | 222.22 ms | 99.29% | 8.87 |
| R188 | Link translated functions and vector helpers in guest address order | 19,561 | 560.71 s | 34.89 | 52 / 560 | 26 | 43.11 ms | 87.41 ms | 99.94% | 8.94 |
| R189 | Repeat with the standard runtime and trace GPU waits and texture uploads | 19,485 | 568.14 s | 34.30 | 69 / 568 | 26 | 43.32 ms | 97.36 ms | 99.90% | 8.77 |

The results screens confirmed two completed laps and a field of 20. No full second reached 60 FPS. The controller used steering and braking assists. The car sometimes hit a barrier and R162 needed a steering intervention. Other cars, contacts, thermal conditions and shader misses varied across runs. Differences between rows include that variation.

The road briefly disappeared in R162 while shaders compiled. The sampled early frames in R163 showed the road, though some cars still appeared black until their pipelines finished. The longest gap in R163 measured 100.0005 ms and counts as one gap strictly over 100 ms. R161 and R162 had no gaps over that threshold.

R168 exposed missing road surfaces early in the race. R169 had a visible road in the early samples and at the final chicane, but some cars and trackside objects were still missing shading. The race timer lost 2.19 seconds over the two laps. The renderer recorded 1,083,733 independent ACE dispatches with no ACE failures or rejected submissions across the session. This counter includes menus. Use Metal command-buffer start and end times to measure how much graphics and compute work actually overlapped.

R170 completed lap one at 31.49 FPS and lap two at 32.84 FPS. Its one gap over 100 ms came on lap one. The HUD timer fell 1.90 seconds behind. At the start, the track surface was visible, but some cars appeared black and parts of the scenery were missing. The extra shader variants were captured during R169 and added to a separate copy of the cache. A two-second sample of the game process ran late in lap two.

R171 switched between two tracking tables every 17.5 seconds while updating both. After the first minute, we paired seconds with similar draw counts per frame in bins of 100. We kept samples with a performance core clock of at least 4 GHz and a GPU clock of at least 1.32 GHz. Across 170 seconds per configuration, the larger table reduced mean renderer CPU time from 27.27 to 26.67 ms per frame. Displayed FPS rose from 30.57 to 31.10 in those samples. The two configurations saw different parts of the track.

R172 had no gaps over 100 ms. R173 had one, 43 seconds into the race. The frame included 118 ms of compute pipeline preparation. The same compute shader had also compiled during R163. A full on-disk shader cache prevented it from joining the 196 kernels prepared at startup. We subsequently reserved up to 1 MiB inside the existing source cache budget for late compute kernels. The first encounter can still block.

In both runs the road disappeared temporarily on lap one during asynchronous graphics compilation. R173 showed the road at the corresponding point on lap two. The lap averages were 32.15 and 33.25 FPS. The displayed frame count excludes one skipped presentation. Across three 10-frame samples the GPU executed graphics and asynchronous compute simultaneously for an average of 1.6 to 2.1 ms per frame in each sample.

R174 paused for 116.67 ms near the first corner. Synchronous fragment compilation accounted for 72.6 ms. R175 preserved the target load and allowed the mesh shader to compile in the background. It deferred 1,417 draws this way. No gap exceeded 100 ms during the two laps, but 226 gaps exceeded 50 ms. The HUD clock lost 1.24 seconds. The road still disappeared briefly on lap one around 103 seconds. The averages vary with scene complexity, CPU clocks and cache contents, so the change in average FPS alone does not isolate the effect of the new path.

R176 rejected one raster submission 308.5 seconds into the race. An optional fragment texture slot described a volume 6,291 texels deep. The renderer now checks all three extents against the 2,048 limit before decoding optional volume textures. Tests cover the failing descriptor and the boundary on each axis.

R177 completed both laps with Game Mode active throughout. The HUD clock lost 1.23 seconds. There were 158 gaps over 50 ms and none over 100 ms. The renderer recorded 1,178,237 independent ACE dispatches, zero ACE failures and zero rejected submissions. Five submitted drawables had no presentation timestamp and were excluded. The experiment alternated early readback of small textures every 48 frames. Across 123 pairs with similar clocks and draw counts, enabling it reduced frame time by only 0.006 ms, with an estimated 95% margin of 0.215 ms. We removed that path. The existing first-layer readback for texture arrays remains enabled.

R178 finished with a 1.17-second clock deficit. The largest presentation gap was 100.000417 ms. During that gap the renderer spent about 67 ms waiting for the next submission. No compilation time was recorded on that frame. In 109 pairs of blocks, shortening the renderer's busy wait timeout from 250 to 64 microseconds increased the average number of sleeps per frame from 19 to 48. Frame time changed by −0.12 ± 0.24 ms. The default remains 250 microseconds. The track was visible at 101, 105 and 110 seconds on lap one. Missing shading on cars and scenery during the start remains an issue.

R179 used a separate copy of the graphics cache. We kept 3,249 of 4,581 records used by recent runs, leaving 46 MiB for new entries. That space filled in the first two minutes. The road was missing in samples between 12 and 42 seconds, then visible at 53 seconds. In paired tests a smaller table for shader resource lookups saved about 0.14 ms per frame during shader selection. The change in total frame time was −0.13 ± 0.25 ms, so the default stayed at 2,048 sets.

R180 reserved four of the existing 96 queue positions for shaders requested at least four times in 60 ms. No additional jobs or guest pointers were kept outside the queue. The road was missing at 0.78 seconds and visible in samples from 3.85 seconds onward. Some cars still appeared dark during loading. Cache contents and opponents changed between runs, so the measurements do not isolate the effect of the queue policy.

R180 had 192 gaps over 50 ms and none over 100 ms. The race clock lost 1.41 seconds. The renderer recorded 1,141,821 independent ACE dispatches with no ACE failures. It rejected a graphics submission about 402 seconds into the race. An inactive texture slot described 5,825 cubes, requiring 34,950 faces. The regression test covers the 2,048-layer limit, including counts that overflow the descriptor when converted to a 2D array.

R181 alternated the bridge locking policy every 48 frames in an ABBA sequence. Across 122 pairs at similar clock speeds and draw counts, allowing command submission during memory transfers cut mean time waiting to submit compute work from 1.21 to 0.20 ms per frame. The mean frame time difference was +0.03 ± 0.21 ms. Two presentations were skipped. About 51 seconds into lap one a new compute shader took 129.5 ms to compile during the only gap above 100 ms. This time the source cache had room for the shader.

R182 used a signed release build with an extra HUD readback for the test driver. At startup the renderer prepared 196 offline kernels and the additional kernel from R181's saved source in 0.32 seconds. The longest gap from seconds 45 to 57 was 66.67 ms. The only gap over 100 ms started 463.56 seconds into the race. No presentations were skipped. The clock fell 1.17 seconds behind. The renderer reported 1,154,548 independent ACE dispatches, no ACE failures and no rejected submissions.

The road was still missing at 12 seconds and visible by 23 seconds. Some cars were still dark at 40 seconds. During the timed interval, the audio mixer reported 49 underruns in roughly five-second reporting windows. Of those, 42 were in the first 100 seconds. Frame gaps and audio underruns are separate measurements.

R183 alternated cache sizes in 48-frame blocks. The 135 matched pairs showed no clear change in frame time. The smaller table saves about 2.3 MiB per thread in the low-memory build. The test kept both tables allocated. The worst gap occurred at 464.4 seconds. The renderer spent about 79 ms of the interval waiting for work. The road appeared by 19.2 seconds but disappeared briefly again near 31 seconds.

In R184, 147,024 sampled scalar buffer lookups agreed with the callback. Alternating the two lookups showed no measurable frame-time improvement. The game clock lost 1.36 seconds. All 1,168,994 independent ACE dispatches completed without a reported failure. The road was missing at 6.7 seconds and visible at 12.2 seconds. The 30-second trace around the previous stall at 464 seconds contained no gap longer than 50.01 ms.

After an audio underrun the mixer can now queue up to 512 more frames, or 10.67 ms at 48 kHz. The median observed queue grew from 15.09 ms to 15.96 ms. The mixer reported 13 underruns over the race, including eight in the first 100 seconds. R181, R182 and R183 recorded 104, 49 and 63 respectively. The races have different grids and shader loads, so the counts alone cannot isolate the effect of the change.

R185 used the same test build as R184 with `ARMGT_ASYNC_COMPILE_QOS=background`. The first 100 seconds went from 28.64 to 32.90 FPS, with five seconds below 30 compared with 72. In the reporting windows covering roughly the first 35 seconds, the renderer skipped about 1,059 draws per frame waiting for shaders, compared with 733 in R184. The road was still missing at 33 seconds and visible at 41 seconds. This limits the comparison. Lap two averaged 34.00 FPS. The race clock lost 0.80 seconds, the mixer reported four underruns and the renderer reported zero rejected submissions or failed ACE dispatches.

R186 finished both laps without a gap over 100 ms. The race clock fell 0.58 s behind and the mixer reported one underrun. The first two requests associated with the missing road at the start waited about 1.49 s behind other pipeline builds. Both had matching pipelines from earlier in the grid sequence. The road appeared between 3.47 and 3.59 s. The renderer spent 55 and 44 ms encoding raster work during the two longest frames. Game reads overlapped at most 0.5 ms of either interval.

R187 kept the normal shader selection and resource checks. An asynchronous shader reader could finish as soon as it found a matching completed pipeline. The road was present when the race clock started, although some opponents briefly appeared black. Skipped draws fell from about 899 to 709 per frame over the opening 35 s. The first lap averaged 31.82 FPS, the second 27.76. Game Mode stayed active, but the GPU clock fell below 1,150 MHz for about 224 s. At 335 s the renderer was waiting for a Metal command buffer to finish before binding a guest buffer. This was the only gap over 100 ms. No synchronous shader compilation was recorded on that frame. The clock fell 3.99 s behind and the mixer reported two underruns.

R188 completed the first lap at 34.96 FPS and the second at 34.82 FPS. The longest stretch with at least 30 distinct frames in every full second lasted 124 s. There were 83 gaps over 50 ms, none over 100 ms and no mixer underruns. The road was visible from the start. Some opponents and parts of the scenery were dark while shaders loaded. The GPU stayed near 1,378 MHz, so comparing R187 and R188 directly would overstate the effect of code layout.

Sorting by the full guest address reduced the number of linker branch islands from 1,523,679 to 5,741. All 2,888,005 checked dispatch pointers still targeted the intended labels. During a short sample of running threads, R186 had 558 of 7,915 samples in branch islands. R188 had none in 11,529. Scene complexity and the shader scheduling change also differed between these runs.

R189 used the launcher's shader worker priorities. It recorded 61 gaps over 50 ms, none over 100 ms and one audio underrun. The race clock lost 0.59 s. The longest gap included two drawables with the same presentation time. In the sampled frames, uploading one 4096 × 4096 BC7 texture took more than 11 ms on each lap. In both cases the total time for texture uploads exceeded 22 ms. The largest individual wait on a pending GPU fence was 6.64 ms.

### How to compare runs

* When several Metal callbacks have exactly the same presentation timestamp, count one display update. The scorer reports the extra callbacks in `same_timestamp_drawables` and checks resolution and latency for every drawable.
* Use `scripts/score_shown_frames.py --require-resolution 1920x1080 --start-ns START --end-ns END TRACE`. Start at the last zero on the race clock. Stop at the last readable finish time. Keep the start, loading, results and replay screens outside the sample. The trace must resolve the Metal presentation callbacks. Count each displayed game flip once. Measure the worst second and the number of complete one-second intervals below target separately.
* Compare the increase in the HUD race timer with host time between the same two observations. The clock ran about nine seconds behind over R163. Do not infer game speed from FPS or a requested refresh rate.
* The launcher sampled the game, renderer, launcher and Metal compiler services together. The guard used `--memory-limit-mib 10490 --memory-limit-only --min-free-space-mib 28611` for an approximately 11 GB ceiling and a 30 GB disk reserve. Peak GB in the table is the largest combined sample in decimal units. Brief peaks between samples may be higher.

## December 13, 2026, windowed runs

The earlier development runs finished races on two circuits. Every full second of the intervals below was below 60 distinct frames per second.

### Test conditions

* The host was an Apple M3 Pro with 18 GB of unified memory. Both processes were native arm64. The renderer used the shadGT compiler bridge and Metal. The game's render source and the actual Metal drawable were both 1920 × 1080. MetalFX and frame interpolation were off.
* The PS4 game was GT7 `CUSA24769` v1.71. The player car was a WRX STI Type S ’14. The tests used the chase camera, automated controller input and the game's steering and braking assists. There were contacts with the barriers. The car remained in the race. These runs used a window and did not depend on Game Mode.
* The launcher sampled the game, renderer, launcher and current user's Metal compiler processes. It stopped tests at 8,500 MiB combined, on elevated memory pressure or on 256 MiB of swap growth. The completed runs had zero swap growth. The guard checks samples and cannot guarantee an instantaneous maximum between checks.

### Distinct frames shown

| Race and interval | Wall time | Frames | FPS | Median | 99th percentile | Longest gap | Skipped drawables |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blue Moon Bay, 12 cars, 768 MiB texture cache | 295.28 s | 10,190 | 34.51 | 27.78 ms | 55.56 ms | 1,294 ms | 4 |
| Blue Moon Bay, same run, later interval | 180.77 s | 6,574 | 36.37 | 27.78 ms | 38.89 ms | 589 ms | 1 |
| Blue Moon Bay, 12 cars, texture reuse and mapping checks | 305.55 s | 10,249 | 33.54 | 27.78 ms | 55.56 ms | 1,256 ms | 3 |
| Blue Moon Bay, same run, final interval | 180.83 s | 6,484 | 35.86 | 27.78 ms | 44.45 ms | 206 ms | 0 |
| Blue Moon Bay, 12 cars, 672 MiB texture cache | 311.54 s | 9,217 | 29.59 | 27.78 ms | 138.89 ms | 1,639 ms | 10 |
| Blue Moon Bay, 2 cars, 640 MiB texture cache | 348.89 s | 8,091 | 23.19 | 27.78 ms | 172.22 ms | 306 ms | 1 |
| Blue Moon Bay, 12 cars, dry, after scheduling changes | 304.97 s | 10,451 | 34.27 | 27.78 ms | 50.00 ms | 1,422 ms | 1 |
| Blue Moon Bay, same run, later interval | 180.76 s | 6,577 | 36.38 | 27.78 ms | 38.89 ms | 150 ms | 0 |
| Blue Moon Bay, 12 cars, dry, shader compaction | 310.74 s | 10,795 | 34.74 | 27.78 ms | 55.56 ms | 1,394 ms | 3 |
| Blue Moon Bay, same run, final interval | 180.78 s | 6,820 | 37.73 | 27.78 ms | 38.89 ms | 250 ms | 0 |
| Blue Moon Bay, 12 cars, dry, long interval | 370.74 s | 11,823 | 31.89 | 27.78 ms | 61.11 ms | 1,911 ms | 6 |
| Blue Moon Bay, same run, later interval | 181.33 s | 6,267 | 34.56 | 27.78 ms | 44.45 ms | 994 ms | 0 |
| Spa-Francorchamps, 2 cars, R08 torrential rain, long interval | 577.71 s | 14,394 | 24.92 | 38.89 ms | 105.56 ms | 1,494 ms | 2 |
| Spa, same run, first lap interval | 180.68 s | 4,573 | 25.31 | 33.33 ms | 100.00 ms | 544 ms | 0 |
| Spa, same run, second lap interval | 180.66 s | 4,879 | 27.01 | 33.33 ms | 72.22 ms | 444 ms | 0 |
| Spa, 2 cars, R08, dynamic texture fix, long interval | 551.47 s | 15,109 | 27.40 | 33.33 ms | 83.33 ms | 811 ms | 1 |
| Spa, same run, first lap interval | 180.67 s | 5,036 | 27.88 | 33.33 ms | 83.33 ms | 389 ms | 0 |
| Spa, same run, second lap interval | 180.67 s | 5,171 | 28.62 | 33.33 ms | 66.67 ms | 394 ms | 0 |
| Spa, 2 cars, R08, smaller shared memory views | 544.37 s | 14,540 | 26.71 | 33.33 ms | 94.44 ms | 483 ms | 1 |
| Spa, same run, second lap interval | 180.70 s | 5,141 | 28.45 | 33.33 ms | 72.22 ms | 328 ms | 0 |
| Spa, 2 cars, R08, bounded compute reads, stopped on lap 2 | 510.22 s | 14,089 | 27.61 | 33.33 ms | 94.45 ms | 10,739 ms | 1 |
| Spa, same run, first lap interval | 180.75 s | 5,336 | 29.52 | 33.33 ms | 83.33 ms | 311 ms | 0 |
| Spa, 2 cars, R08, shader compaction, stopped on lap 1 | 149.39 s | 3,736 | 25.01 | 33.33 ms | 100.00 ms | 11,622 ms | 1 |
| Spa, same run, last interval before the stop | 104.32 s | 3,033 | 29.07 | 33.33 ms | 72.22 ms | 261 ms | 0 |

These intervals overlap. Each starts after driving begins and ends before the finish screen. The long intervals include stalls during play. The game clock can advance more slowly than wall time. No scored interval included a blank or reused frame or a duplicate game flip. The scorer uses Metal presentation timestamps. See [Measure a race](../README.md#measure-a-race).

### Pauses during shader compaction tests

The scorer counts gaps between consecutive, distinct presented game frames. The 100 ms total includes each qualifying gap in full. An interval starting after a long pause can look much smoother than the race as a whole.

| Interval | Gaps over 100 ms | Time in those gaps | Gaps over 1 s |
|---|---:|---:|---:|
| Blue Moon Bay including countdown | 56 | 37.56 s | 5 |
| Blue Moon Bay from race clock 0:00.333 | 47 | 16.98 s | 2 |
| Blue Moon Bay final 180.78 s sample | 4 | 0.56 s | 0 |
| Spa from race clock 0:02.716 | 40 | 20.03 s | 1 |
| Spa final 104.32 s before the stop | 15 | 2.34 s | 0 |

The WRX finished the dry race 10th in 5:01.391. The countdown included a 16.11 s freeze, with Metal source compilation active for 9.08 s. The combined peak was 7.91 GB. All 251,916 ACE batches completed without a reported failure.

The Spa run reached a combined peak of 7.96 GB. The launcher stopped on macOS memory pressure during lap one. The early 11.62 s pause included new fragment shader builds. Neither test grew swap. Different opponent cars, profiling settings and clock speeds limit comparisons across runs.

### Results and limitations

The texture reuse test finished 11th of 12 at Blue Moon Bay in 5:01.892 with a combined peak of 7.82 GB. A 12.78-second gap during the rolling start preceded the driving interval. Over 198 matched groups of draws, the smaller command buffers reduced average idle time by 0.58 ms and increased CPU work by 0.35 ms after trimming outliers. The average change in total frame time was a reduction of 0.25 ms after trimming and 0.10 ms before trimming.

The bounded compute test at Spa timed driving from 0:02.800 until macOS reported elevated memory pressure on lap two. The guard stopped the game at a combined 7.98 GB, after an 8.13 GB peak and zero swap growth. The longest gap included 10.60 seconds of shader compilation. In a separate 179.41-second interval within the same race, the GPU held between 1,375 and 1,379 MHz and delivered 29.20 FPS.

The 640 MiB test finished second of two in 4:59.854 with a combined peak of 7.33 GB. Near the grandstands the renderer repeatedly uploaded textures and fell to 5 distinct frames in the slowest second. The field size, cache budget, compiler worker count and shader bounds changed across runs, so the FPS difference cannot be attributed to one change. All 4,513 samples of one compute buffer used 728 bytes, and all 217 samples of another used 4 bytes. The renderer submitted 197,421 ACE batches with zero reported failures. The previous attempt at 624 MiB stopped under system memory pressure about 16 seconds into driving and is excluded from the table.

The 768 MiB texture cache run finished 11th of 12 in 4:59.867. The timed interval ran from about 10 seconds into lap one to 1:08 on lap four. Peak combined memory reached 8.06 GB. Two long gaps during race setup lasted 13.60 s and 16.47 s. The renderer recorded 251,771 ACE batches, 19 sampler warnings, two image decoding warnings, three skipped format or type warnings and zero missing bindings during draws. Waiting longer before parking the raster worker saved about 432 notifications per frame across 190 matched groups. The change in frame time was inconclusive and the regular build retains the original wait.

The 672 MiB run finished 11th in 5:04.399 with 7.98 GB peak memory. Across the corresponding three-minute intervals, binding resources took 6.52 ms per frame at 672 MiB and 2.01 ms at 768 MiB. The larger texture cache run also used a 48 MiB limit on prepared SPIR-V, least-recently-used eviction, a validated read page for shader table walks and three compiler workers. The smaller cache run used a 24 MiB limit with full eviction and two workers. Treat the results as comparisons of complete configurations. An earlier 768 MiB test stopped on lap three at elevated system memory pressure despite a peak of only 7.96 GB.

The run after the scheduling changes finished four laps in 5:16.538, 12th of 12, with a combined peak of 8.05 GB. It used the shorter graphics interval when ACE also had work, independent checks for unchanged shader stages and a fix for GPU completions arriving just before the bridge went to sleep. In 205 matched groups the shorter sleep timeout tested during this run saved about 0.17 ms of idle time and added 0.17 ms of CPU time per frame. The regular timeout remains 250 µs when work is in flight. The GPU clock averaged 1,378 MHz over the later interval.

The earlier Blue Moon Bay run finished four laps in 5:48.715, 12th of 12, with a combined peak of 7.97 GB. That build alternated between copying and borrowing identical shader bindings for measurement. Borrowing showed no reliable speedup. It is absent from the regular build. Opponents, contact with barriers and compilation stalls varied between runs, so the difference in FPS cannot be attributed to one change.

The first Spa run finished two laps in 9:24.704, second of two, with a combined peak of 8.71 GB. An earlier 20-car wet test stopped at the memory guard before the race clock started. The two-car result cannot predict a full wet grid.

The second Spa result used the new texture table, a raster worker and a cache of read-only shared memory mappings. It finished second in 9:08.567 with a combined peak of 8.37 GB. Timing started at 0:07.568 on the race clock and ended at 4:24.371 on lap two. Measuring from the countdown through that same end point gave 26.69 FPS over 576.19 seconds, including an 11.09-second stall. A test of two address lookup methods during the race found no measurable speedup from changing the hash alone.

The smaller-view experiment finished second in 9:14.932 and peaked at 8.16 GB. The long interval ran from 0:27 on the race clock to 9:06. The countdown had an additional 11.13-second stall. The renderer created about 34 new shared memory views per frame with a 544 MiB budget and 512 KiB windows. We kept the 640 MiB budget and 1 MiB windows for further tests. In the same race, submitting work after 8 passes or 128 draws saved about 0.72 ms per frame compared with 24 passes or 384 draws. This estimate uses 302 matched groups of four 12-frame blocks, omits the first two frames per block and trims 5% of each tail.

The renderer recorded zero submission rejections and zero ACE failures in these completed sessions. Two post-tessellation shaders that previously failed in rain compiled during the Spa runs. The GPU timing trace shows graphics and asynchronous compute executing at the same time for part of each frame. Successful completion does not prove PS4 timing or pixel accuracy. Audio and persistence of saves were outside these measurements.

The 5:16.538 dry run produced 15 sampler warnings and two image decoding warnings, with no missing bindings at draw time. The first Spa run used a null image or default sampler 221 times. A subsequent diagnostic run traced 282 missing bindings to a domain shader that selects a texture from a table. With the fix, all 31 entries in that table were valid in 14 of 14 samples and the missing binding count was zero. The renderer still logged 28 sampler warnings and two image format warnings during shader preparation.
