# Contributing to armGT

Start with [the build guide](README.md#build-the-app-and-renderer) and [architecture](docs/ARCHITECTURE.md). Target `main` for the launcher, CPU runtime and shadGT. Target `armgt-direct` for experimental Direct rendering.

## Report a problem

Include the armGT version, macOS version, Mac chip, renderer, game revision and shortest reproduction. For rendering issues, say whether it persists after shader preparation. For stalls, distinguish a responsive menu from a stopped game. Share only relevant, redacted log lines.

## Test a change

Run these from the repository root on Apple Silicon. They don't need a game or an update signing key.

```sh
mkdir -p build
python3 tests/test_runtime_update.py
xcrun swiftc -parse-as-library macos/{Session,ShaderCache,PackageImport,SessionTests}.swift -o build/session-tests
build/session-tests
bash macos/build.sh --launcher-only
```

Keep pull requests focused. Describe the failure, why the change addresses it, and what you tested. For performance claims, compare the same scene, resolution, HUD and cache state. Include frame times and note any visual regressions.

Never submit game data, stages, private paths, credentials, firmware, fonts, captures containing personal data or shader caches. Use synthetic fixtures. Credit third-party sources and check license compatibility. See [release checks](docs/RELEASING.md).
