# Ahead-of-time compilation for Apple Silicon

The GT7 launcher executes a thin arm64 Mach-O built from the supplied PS4 ELF files. Rellume lifts startup functions into LLVM IR at build time. Clang and LLVM produce the executable's arm64 instructions. The stage also contains relocated ELF segments used as data. The host maps these pages without execute permission. Calls to PS4 libraries use their module-qualified import identities.

## Quick setup

If `armgt-game`, `image-*.bin` and `runtime/` already exist, use the [launcher guide](../README.md) instead of rebuilding. For CUSA24769 v1.71, install Xcode and Homebrew, then run from the project root:

```sh
brew install cmake python meson ninja llvm freetype
bash macos/prepare-stage.sh "/path/to/Game/elf"
```

If there is no `elf` folder yet, it is made from the `eboot.bin` and `sce_module/*.prx` of a decrypted dump in `Game`. `game_elf.py` does this and never decrypts anything. This does not unpack a ZIP or PKG. The helper uses LLVM 22 or 23 (`LLVM_PREFIX` selects the installation), builds patched Rellume, prepares fallback fonts and compiles the full stage with two jobs by default. `CMAKE_BUILD_PARALLEL_LEVEL` sets the job count. The first run needs network access. Without `ARMGT_SHADGT_DIR` the helper fetches a pinned shadGT **runtime** checkout, not a graphics compiler for main.

Choose `local/native-cpu-tools/aot-stage` as **Native stage**. Keep the checkout and `Game/elf` available for on-demand compilation. The helper accepts an optional second argument for an unused absolute output path. Never publish the stage, game, local dependencies or caches.

## Manual compiler setup (advanced)

The example below builds a minimal startup stage, not the full game. For graphics and font services, use the helper above, which sets up the shadGT sources and generated font inputs.

The verified compiler uses LLVM 22.1.4 and Rellume commit `62a32d40154ef4735c2ee230ee090c12375e695b`. Apply `rellume-high-byte.patch`, `rellume-count-zeros.patch`, `rellume-vex-compare.patch`, `rellume-bextr.patch`, and `rellume-report-unsupported.patch` from this directory in that order and build Rellume with x86-64 input enabled. Point CMake at that build's library and the Rellume headers.

```sh
cmake -S . -B local/native-cpu-build -DARMGT_CPU_ONLY=ON \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_DIR=/path/to/llvm/lib/cmake/llvm \
  -DRELLUME_INCLUDE_DIR=/path/to/rellume/include \
  -DRELLUME_LIBRARY=/path/to/librellume.dylib
cmake --build local/native-cpu-build --target armgt-recompile
python3 -m venv local/native-cpu-tools/venv
local/native-cpu-tools/venv/bin/pip install -r cpu-arm64/requirements.txt
local/native-cpu-tools/venv/bin/python cpu-arm64/stage_aot.py /path/to/elf \
  local/native-cpu-tools/aot-stage \
  --compiler local/native-cpu-build/cpu-arm64/armgt-recompile \
  --entry eboot.bin+0x33499a0
```

Use a fresh staging directory for each build and pass `--stage DIRECTORY` to the launcher to select it. The extra entry above is an indirect allocator callback observed in GT7 CUSA24769 v1.71. Other versions need their own indirect targets. Keep stages private alongside the source dump.

The compiler scans the entry points, initializer tables, and their immediate callees before applying the speculative discovery limit. Use `--entry-file` to include addresses observed in an earlier startup run, with the most recent addresses at the end. Independent batches of functions compile in parallel during staging. Use `--jobs` to set the concurrency. The executable calls compiled functions by their original addresses. A missing function or service stops startup and identifies the target. The launcher holds the session lock and enforces a wall-clock limit, including time spent inside compiled loops.

Pass `--all-functions` to stage every function described by the ELF unwind tables (whole-program staging, about 2.9 million entry points for v1.71). Discovery also follows switch jump tables whose bounds check sits in a predecessor block. With `RELLUME_REPORT_UNSUPPORTED=1`, the compiler prints each instruction Rellume cannot lift.

Pass `--object-cache DIRECTORY` to reuse compiled CPU objects across stages. Rellume object keys include the original ELF, entry addresses, and the compiler and its loaded libraries. Vector object keys include the generated source, Clang, compiler flags, and preprocessed headers.

## Instructions Rellume does not lift

Rellume ends a block at an instruction it cannot lift. The stager lowers each such instruction to a native function (`aot_vectors.py`, `aot_vex_generic.py`, `aot_x87.py`) that the dispatcher calls before resuming at the next instruction. The lowerings cover AVX1 and F16C, BMI1, CRC32, SSE4a, CMPXCHG16B, XGETBV, traps, and x87.

x87 registers live in `ThreadState::x87` as raw 80-bit values (`aot_x87_state.hpp`). Loads, stores, exchanges, integer conversions, FPREM/FPREM1, and the four basic operations are exact and honour the rounding and precision controls. Transcendental operations (FSIN, FPATAN, FYL2X, ...) round their argument to double. The SSE4.2 string compares (`pcmp*str*`) are not lowered yet.

`tests/test_vex_difftest.py` runs GT7's exact instruction bytes in an x86-64 reference process under Rosetta (test tooling only) and compares every GPR, flag, YMM register, x87 register, and memory byte with the lowering:

```sh
arch -arm64 local/native-cpu-tools/venv/bin/python tests/test_vex_difftest.py local/instructions.txt --cases 24
```

Rosetta deviates from the hardware in a few places. The test checks those cases against exact arithmetic instead: FPREM1 with large exponent gaps, FYL2XP1 with tiny arguments, the tag word of FNSTENV, the rounding of FLDPI-style constants, and the flags of PTEST/VTEST.

## Joined functions

The stage compiles a guest function as many small native functions: one per run of ordinary instructions and one per vector instruction Rellume does not lift. They pass registers through `ThreadState`, so most of a hot loop is loads and stores. `fuse_stage.py` joins the pieces of the functions in `hot-functions-1.71.inc`:

```bash
python cpu-arm64/fuse_stage.py /path/to/stage /path/to/Game/elf --compiler /path/to/armgt-fuse
python cpu-arm64/fuse_stage.py /path/to/stage --undo
```

`fuse.cpp` builds one LLVM function from the same lifted pieces and C++ lowerings, keeps registers in local variables, and saves only what changed when control leaves. Guest memory accesses keep their order and barriers. Joined functions call each other natively. If a callee does not come back to its return address, or the host stack runs low, control returns to `Runtime::run`. Functions the runtime replaces itself are left alone.

The original entry points become a single `ret`, so every caller reaches the joined code through the dispatcher. The original executable stays in the stage as `armgt-game.unfused`.

`tests/test_fused.py` runs each joined function and its separate pieces from the same random registers and memory and compares the results. Run it after changing `fuse.cpp`, `guest_lift.hpp` or a lowering.

## PS4 services

Imports resolve to native services in `aot_startup.cpp` (kernel memory, threads, synchronization, libc string functions, sysmodule) and to the services registered by name in `aot_service*.cpp` (files, time, user service, app content, NetCtl, random). `gen_service_nids.py` regenerates `aot_service_nids.inc`, which maps import NIDs to those names. It hashes each name and, with `--reference`, adds the NIDs that a shadPS4-style HLE source tree binds to the same function (for example `open` for `posix_open`). `--lookup` names NIDs, optionally from a symbol list given with `--names`.

```sh
python3 cpu-arm64/gen_service_nids.py --reference /path/to/shadPS4/src/core/libraries
python3 cpu-arm64/gen_service_nids.py --reference /path/to/libraries --names /path/to/ps4_names.txt --lookup -- NID...
```

Guest paths go through mount points: `/app0` and `/hostapp` are the game directory (recorded in the stage, or `--app0` for the launcher). `/download0`, `/savedata0`, `/temp0`, and `/data` are directories under `--guest-data`. `ARMGT_TRACE_FILES=1` logs each open.

After changing service or runtime sources, rebuild only the runtime of an existing stage:

```sh
local/native-cpu-tools/venv/bin/python cpu-arm64/relink_aot.py STAGE
```

With `ARMGT_STUB_UNKNOWN=1`, an unimplemented import returns 0 and is logged once instead of stopping startup. Use it to survey which services a boot needs, not as a substitute for them.

## Verified scope

The staged v1.71 executable initialized `libSceFios2.prx` and `libc.prx`, entered `eboot.bin`, and called GT7's allocator through its relocated callback table. Native runs with the shadGT-based Metal renderer on `main` reached the World Map and completed races at Blue Moon Bay and Special Stage Route X. The native stage uses Rellume and LLVM at build time and calls compiled arm64 functions at runtime. The Unicorn files in this checkout belong to the earlier CPU prototype.

The runtime reports seven logical guest CPUs. Default thread attributes use the same affinity mask (`0x7f`) as the current-thread query. This matters for software that derives its worker pool size by counting bits in the mask. Relink an existing stage after changing the runtime.

```sh
local/native-cpu-tools/venv/bin/python tests/test_aot_startup.py \
  local/native-cpu-build/cpu-arm64/armgt-recompile
ctest --test-dir local/native-cpu-build -R '^arm64_guest_cpu$' --output-on-failure
```

The startup test stages synthetic ELFs, checks every byte of an unaligned 256-bit copy across compiled functions, and changes a high-lane byte to ensure the initializer detects it. The CPU/Metal test runs a recompiled locked increment on two simultaneous native threads and waits for a Metal-written label from recompiled code.
