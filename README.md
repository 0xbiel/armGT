# armGT

Experimental **Gran Turismo 7 (PS4) → Apple Silicon** port for macOS.
The game runs as a native arm64 executable. A separate Metal renderer uses
shadGT and SPIRV-Cross to translate PS4 shaders. Neither process needs Wine
or Rosetta.

## What works

Development builds of GT7 **CUSA24769 v1.71** have completed four laps at
Blue Moon Bay and two wet laps at Spa-Francorchamps. Some objects can appear
dark or late while shaders compile. Accurate rendering and a steady 60 FPS
throughout a race are still open goals.

[Race measurements](docs/NATIVE-RACING.md) · [Renderer architecture](docs/ARCHITECTURE.md) · [CPU compiler](cpu-arm64/README.md)

## Build on Mac

Use an Apple Silicon Mac with Xcode, Python 3, CMake 3.24 or newer, and
Homebrew installations of SPIRV-Tools, SPIRV-Cross and glslang.
Set `ARMGT_SHADGT_DIR` to a compatible shadGT checkout with its submodules
initialized. Development builds used revision
`f06e92de18c3409287349bba1175f428cb0ecf20`.

```sh
export ARMGT_SHADGT_DIR=/path/to/shadGT
cmake -S . -B build/main -DCMAKE_BUILD_TYPE=Release \
  -DARMGT_SPIRV_ROOT="$(brew --prefix)"
cmake --build build/main --target armgt-daemon --parallel 2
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
  --daemon-bin build/main/daemon/armgt-daemon \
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
