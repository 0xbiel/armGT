# armGT Compare capture

The recorder saves one bounded GPU workload for offline replay. Development
builds enable it with `-DARMGT_BUILD_COMPARE=ON`. It stays idle until explicitly
armed. It never drives the game. Keep all recordings private and out of Git.

## Extract a case from an existing workload

Use the reference runner with one iteration and no warmup. In this example
`BIN` contains both runners, `SRC` holds a complete workload and `OUT` is an
existing private directory outside the checkout. Use fresh output names.

```sh
"$BIN/armgt-compare-replay" --mode legacy --workload "$SRC" \
  --output "$OUT/source-result" --capture-output "$OUT/slice" \
  --capture-stage raster --capture-draw 0 --capture-count 1
"$BIN/armgt-compare-replay" --mode legacy --workload "$OUT/slice" \
  --output "$OUT/reference-result"
"$BIN/armgt-compare-direct" --mode direct --workload "$OUT/slice" \
  --output "$OUT/direct-result"
```

For one compute dispatch use `--capture-stage compute`. The draw number
then counts dispatches across graphics and asynchronous compute queues in
execution order. The runners clear inherited recording settings. Only an
explicit legacy extraction accepts these flags. Synthetic and derived inputs
keep their origin. An incomplete source cannot be extracted.

## Select live work

Set the following environment variables on a Compare-enabled daemon for one
session. The reference renderer can discover resources for arbitrary verified
raster and compute programs. A strict Direct daemon can capture the specific
color lookup kernel described below independently.

| Variable prefixed by `ARMGT_COMPARE_CAPTURE_` | Meaning |
| --- | --- |
| `DIR` | Required absolute path for a new directory. Its parent must exist. Use private storage outside Git or ignored `armGT/local/`. |
| `FRAME` | Earliest presentation count at which to look for matching work. Zero arms immediately. Omit for a manual trigger. |
| `STAGE` | `raster` by default, or `compute`. |
| `DRAW` | Matching draws or dispatches to skip after arming. Defaults to zero. |
| `COUNT` | One to 64 consecutive raster draws from the match. Compute allows one. Defaults to one. |
| `WIDTH`, `HEIGHT` | Optional raster target dimensions in pixels. |
| `PS_WORDS`, `PS_HASH` | Optional fragment program word count and hexadecimal OrbShdr hash. |
| `CS_WORDS`, `CS_HASH` | Optional compute program word count and hexadecimal OrbShdr hash. |
| `CS_SHA256` | Optional lowercase SHA-256 of compute instructions, excluding metadata. |
| `BYTES` | Resource input budget in bytes. Default and maximum are 64 MiB. |

For a manual trigger, wait for the log message announcing the recorder.
Create a new, empty, owner-controlled regular file at `<DIR>.trigger` next
to the requested directory. The recorder checks once per presentation.
The marker must be absent at startup. The recorder does not delete it.
All filters must match the first selected operation. A missing match leaves
no recording. A stale trigger or an existing destination prevents recording.

### Direct color lookup kernel

Use these selectors on a Direct-only development session to record the
64 × 64 × 64 RGBA16F writer, including when its compiler rejects the pass.
Use a new absolute `DIR` and choose a trigger as above.

```sh
export ARMGT_COMPARE_CAPTURE_STAGE=compute
export ARMGT_COMPARE_CAPTURE_CS_WORDS=2469
export ARMGT_COMPARE_CAPTURE_CS_SHA256=977fca0d6ab63915d53f1c8c55358795c26f6dda7ec7add27355d0692350c0ed
```

The recorder verifies the full instruction digest, dispatch geometry, image
shape and scalar descriptor. It retains only the 176 bytes accessed through
V#8 and the 2 MiB prior volume, including for modes that skip every store.
The existing `ARMGT_DIRECT_LIVERPOOL_RAW=1` option permits Liverpool high-word
padding for this proven scalar descriptor. A short hash alone cannot enable
this resource path. The recorder does not install any fallback compiler.

## What a successful capture proves

The [workload format](FORMAT.md) records the programmed state at the selected
work. The recorder preserves a self-contained graphics command buffer when a
fresh PM4 decoder reproduces every selected operation. Otherwise it constructs
a new PM4 stream from retained registers and checks the decoded state again.
See `capture.commands` for `original` or `reconstructed`. Queue zero identifies
graphics. Positive queue numbers preserve the asynchronous compute queue.

Earlier draws in the same pending batch may feed the selected result.
They are included and counted in `capture.leading_draws` within the 64-draw
limit. Earlier submissions are represented by synchronized inputs. The slice
does not reproduce whole-frame scheduling or measure queue overlap.

Only referenced resources, commands and shader records go into `data.bin`.
Region alignment in the manifest reserves virtual space. Adjacent guest
memory stays private. The recorder checks GPU ownership, unique mappings
and data stability. It reserves 25 GB on the startup disk and caps original
commands at 4 MiB. It publishes the manifest after the data file.

Check `complete` and `issues` before using a case. Unsupported bindings, stale
or aliased inputs, failed state verification, excess budgets and selections
crossing a submission or poll boundary produce incomplete diagnostics. A case
with no valid output may be unsuitable for replay. A complete capture alone
does not establish rendering correctness. Check skipped work and compare both
runners' observed outputs. Tiled storage is compared as bytes.

Capture can synchronize GPU work and repeat reference resource analysis.
Collect performance numbers in a separate replay with recording disabled.
Run `python3 -B compare/capture_test.py "$BIN"` to exercise extraction and
byte-for-byte replay using only authored fixtures.
