# armGT Direct

Experimental **Gran Turismo 7 (PS4) → Apple Silicon** port for macOS.
This branch translates supported PS4 shaders directly to Metal AIR. The game
and renderer run as native arm64 processes, without Wine or Rosetta.

## What works

The Direct renderer reaches a race at Suzuka. The HUD, circuit outlines and
parts of the cars render, but the road, sky and surrounding scenery can be
missing. Home lighting and the pre-race camera are also incomplete.

For the more complete shadGT-based renderer, use [`main`](https://github.com/0xbiel/armGT/tree/main).
The race results in this repository describe that renderer, not Direct.

[Direct compiler notes](direct/README.md) · [Renderer architecture](docs/ARCHITECTURE.md) · [Offline comparisons](compare/README.md)

## Build on Mac

Use an Apple Silicon Mac with Xcode, Python 3, CMake 3.24 or newer, and
Homebrew installations of SPIRV-Tools, SPIRV-Cross and glslang.
The Direct daemon builds without shadGT. Preparing a native game stage is a
separate step and still uses external dependencies.

```sh
cmake -S . -B build/direct -DCMAKE_BUILD_TYPE=Release \
  -DARMGT_SPIRV_ROOT="$(brew --prefix)"
cmake --build build/direct --target armgt-daemon --parallel 2
```

This builds the renderer only. Follow the [native CPU guide](cpu-arm64/README.md)
to prepare a game stage with LLVM and patched Rellume. Keep the stage and
all game data outside Git.

## Run with a prepared stage

From the repository root, replace the two example paths with your own:

```sh
python3 scripts/launch_gt7_armgt.py \
  --stage /path/to/arm64-stage \
  --app0 /path/to/game-data \
  --daemon-bin build/direct/daemon/armgt-daemon \
  --fullscreen --width 1920 --height 1080 --duration 0
```

The stage contains `armgt-game`; the game data directory contains `sce_sys`.
Close the game window or press Ctrl+C in the terminal to stop.

## Credits

Thanks to RyGT, Ryty, shadPS4 and shadGT for their work on PS4 compatibility.
The native CPU compiler uses Rellume and LLVM.

## Disclaimer

armGT is an independent interoperability and preservation project, not affiliated
with Sony Interactive Entertainment or Polyphony Digital. No games, firmware
or keys are included. Use your own legally obtained files.

## License

[GNU GPL v2 or later](LICENSE). See [third-party notices](NOTICE.md).
