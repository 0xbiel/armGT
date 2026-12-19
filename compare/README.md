# armGT Compare

armGT Compare replays bounded GPU workloads in isolated offline processes to compare output pixels, work counts, shader attribution, and timings across armGT's development backends.

> **Important:** `shadGT` is an offline development reference, never a proof of console accuracy. Agreement between Direct and legacy cannot establish console accuracy, and skipped or missing work is never scored as a performance win.

Keep all captures, derived workloads, reports, and Compare stores private and outside Git (or inside the gitignored `local/` directory).

## Documentation

- [Workload format (`FORMAT.md`)](FORMAT.md) — `workload.json` and `data.bin` layout, submission steps, typed/raw outputs, and `result.json` contract.
- [Capture guide (`CAPTURE.md`)](CAPTURE.md) — extracting bounded slices from existing workloads or arming live capture via `ARMGT_COMPARE_CAPTURE_*`.
- [Telemetry guide (`TELEMETRY.md`)](TELEMETRY.md) — pass attribution, finding missing draws, timing boundaries, and GPU interval rules.

## Building

Compare is disabled by default. Configure with `-DARMGT_BUILD_COMPARE=ON`:

```sh
cmake -S . -B build -DARMGT_BUILD_COMPARE=ON -DARMGT_BUILD_TESTS=ON
cmake --build build --target armgt-compare-direct armgt-compare-replay
```

- `armgt-compare-direct` is compiled with `ARMGT_COMPARE_DIRECT_ONLY=1` and has no link dependency on the reference recompiler (`shadGT`), even in mixed builds.
- `armgt-compare-replay` links the reference recompiler and runs `legacy` and `hybrid` modes (omitted if the reference compiler is unavailable).

## CLI (`scripts/armgt_compare.py`)

Run the orchestrator with `python3 -B scripts/armgt_compare.py <subcommand>`.

### Replay modes

Pass `--mode` to `run` or `retest`:

| Mode | Worker binary | Behavior |
| --- | --- | --- |
| `compare` *(default)* | `armgt-compare-replay` + `armgt-compare-direct` | Replays the same workload in separate `legacy` and `direct` processes, checks outputs and work counts, and writes `report.json` + `report.md`. |
| `direct` | `armgt-compare-direct` | Isolated strict Direct inspection (no cross-renderer comparison; checks blank/non-finite/invalid outputs and skipped work). |
| `legacy` | `armgt-compare-replay` | Reference renderer inspection. Rejects `--feature` Direct flags. |
| `hybrid` | `armgt-compare-replay` | Direct with reference fallback inspection. Accepts `--feature` Direct flags. |

Example comparison run:

```sh
python3 -B scripts/armgt_compare.py run \
  --build build \
  --workload /path/to/private/workload \
  --output /path/to/private/report \
  --mode compare --warmup 1 --iterations 3 \
  --feature ARMGT_DIRECT_LIVERPOOL_RAW=1
```

Key options for `run` / `retest`: `--warmup`, `--iterations`, `--timeout`, `--feature ARMGT_DIRECT_FLAG=0|1`, `--atol`, `--rtol`, `--max-ulp`, and optional `--store`.

For a rejected compute replay, pass `--feature ARMGT_DIRECT_TRACE=1` to the Direct worker and inspect its stderr for a bounded diagnostic. Leave tracing off for matched timing runs.

### Subcommands

- **Replay & reporting:**
  - `run` — replay one workload, verify outputs/work counts, write `report.json` and `report.md`, and optionally record into `--store`.
  - `retest` — restore and replay all (or selected `--case`) workloads in `--store`.
  - `report` — read a stored run report (`--store`, `--run`).
- **Workloads:**
  - `fixture` — generate an authored synthetic workload into `--output`.
  - `lut` — derive the 64³ color-table compute workload from a shader file (`--shader`, `--value`, `--output`).
- **Diagnostics:**
  - `diagnose` — parse a sampled renderer log (`--log`) and write `diagnosis.json` and `diagnosis.md` ranking rejections, missing compute kernels, and composite producer chains.
- **Local store queries (`--store`):**
  - `ingest` — catalog captured shader stages (`--probe`, `--label`, optional `--archive NAME=DIR`).
  - `summary` — show stored shader, object, and run totals.
  - `cases` — list replayable workloads and their latest status.
  - `runs` — list recorded runs (optionally filtered by `--case`).
  - `restore` — materialize an exact stored workload (`--case`, `--output`) with SHA-256 verification.
  - `shaders` — query stored shader fingerprints (`--stage`, `--sha256`).
  - `passes` — query the captured pass index (`--label`, `--kind`, `--phase`, `--status`, `--sha256`).

## Running the test suite

When configured with `-DARMGT_BUILD_COMPARE=ON -DARMGT_BUILD_TESTS=ON`, [`CMakeLists.txt`](CMakeLists.txt) registers both portable Python tests and Metal replay tests:

```sh
# Run all Compare CTests (portable + Metal when armgt-compare-replay is built)
ctest --test-dir build --output-on-failure -R '^armgt_(compare|reference_join)'

# Run only the portable Python tests directly (no build or GPU required)
python3 -B -m unittest \
  tests/test_armgt_compare.py \
  tests/test_armgt_compare_pixels.py \
  tests/test_armgt_compare_fixtures.py \
  tests/test_armgt_compare_lut.py \
  tests/test_armgt_compare_store.py \
  tests/test_armgt_compare_diagnose.py \
  tests/test_armgt_reference_join.py
```

The Metal CTests (`armgt_compare_capture_test`, `armgt_compare_replay_validation_test`, `armgt_compare_telemetry_test`, `armgt_compare_metal`) run serially with `MTL_DEBUG_LAYER=1` and exit `77` (CTest skip) if the 25 GB startup disk reserve would be breached.
