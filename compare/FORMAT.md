# armGT Compare workload v1

A private directory holds `workload.json` and `data.bin`. The latter contains only the input bytes referenced by the manifest. Offsets and sizes are in bytes. Integers are unsigned JSON numbers unless indicated. Commands and typed resources use little endian. Unreferenced regions start at zero. A workload is reproducible only if all required input bytes, state and synchronization are represented.

```json
{
  "version": 1,
  "name": "triangle",
  "origin": "synthetic",
  "complete": true,
  "issues": [],
  "regions": [{"address": 65536, "size": 32768}],
  "steps": [
    {"op":"write", "address":65536, "offset":0, "size":256},
    {"op":"gfx", "offset":256, "size":64},
    {"op":"sync"}
  ],
  "outputs": [
    {"name":"color", "kind":"color", "address":81920, "size":4096,
     "format":"rgba8", "width":32, "height":32, "depth":1, "row_bytes":128}
  ]
}
```

This example shows the structure only. It does not contain executable command data. The allowed origins are `synthetic`, `captured` and `derived`. A derived workload substitutes at least one resource or input. Preserve `complete=false` and list the reasons if state or input bytes are unknown. Never report such a case as a passing comparison.

Use nonoverlapping 16 KiB aligned regions, within the 40-bit address space, covering every input, command pointer and output. Each region has its own independent backing. Replay rejects alias-dependent workloads that cannot use this representation. Limit aggregate mapped bytes to 512 MiB, input data to 512 MiB, output bytes to 64 MiB, manifest to 16 MiB, regions to 4096, steps to 65536 and outputs to 64. Use plain names of 1–64 ASCII letters, numbers, underscores or hyphens. Output names are unique. Never place captures in source control.

## Steps in submission order

* `write` copies a range from `data.bin` to a mapped guest address. It carries `address`, `offset` and `size`. Later writes must participate in normal invalidation.
* `gfx` submits a draw command buffer at `offset`, `size`, with optional `address` for the original GPU pointer and optional `ccb_offset`, `ccb_size` for the constant command buffer.
* `asc` submits a compute command buffer at `offset`, `size`, with `queue` in 1–56 and optional `address` for the original GPU pointer.
* `done` calls SubmitDone. `sync` calls SynchronizeGuestMemory.
* Optional `category` on submissions is a human label, never inferred from shader length. Unlabelled work remains unclassified.

## Outputs and measurement

An output is a contiguous observed range after the final step. `kind` is one of `color`, `depth`, `compute`, `buffer` or `texture`. `format` is one of `bytes`, `rgba8`, `bgra8`, `rgba16f`, `rgba32f`, `r32f`, `r16f`, `r16u` or `r32u`. Typed outputs are linear images. Supply width and height, with depth defaulting to 1 and row_bytes to the tightly packed stride. Use `bytes` for raw tiled storage without a verified linear view. Never count tiled bytes as pixels.

Each runner writes `<name>.bin` for each output and one `result.json` into an empty output directory. Its fields include `version` (1), `mode`, `status` (`ok`, `incomplete`, `unsupported` or `error`), `issues` (array of strings), `metrics` (object) and optional `passes` (array of objects). Use finite numbers or null. Report actual `draws_submitted`, `draws_encoded`, `draws_skipped`, `compute_encoded`, `compute_skipped`, `compile_ms`, `gpu_ms`, `cpu_submit_ms`, `wall_ms`, `peak_bytes` and `iterations` where available. Record the measurement scope including cold builds and warmed samples separately. Mark unavailable measurements null. The comparator checks output availability and sizes independently of status. An image match alone cannot validate missing work.
