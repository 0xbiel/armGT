# Publishing the macOS player

1. Increment both versions in `macos/Info.plist`. Keep the bundle ID, feed URL and trusted public key stable. Update the changelog and run [the tests](../CONTRIBUTIONS.md).
2. Use the [Sparkle 2.11.0 distribution](https://github.com/sparkle-project/Sparkle/releases/download/2.11.0/Sparkle-2.11.0.tar.xz). Check SHA-256 `34940e60a4f8a0b1c3bcbb8a6ecc15a0708b55d0b667e9a3bfc732df354bb89e` before extracting. Set `ARMGT_SPARKLE_DIR` to the directory containing `Sparkle.framework` and `bin`. The authorized maintainer needs the existing `org.armgt.player` signing key in Keychain. Never commit or distribute the private key.
3. Follow the [build guide](../README.md#build-the-app-and-renderer) with Sparkle enabled. Build a matching Direct renderer separately. Use absolute paths to both original renderer bundles, not copies already inside a release.
4. From the repository root, with `VERSION`, `MAIN_RENDERER` and `DIRECT_RENDERER` set, run:

```sh
python3 -m venv build/dmg-env
source build/dmg-env/bin/activate
python3 -m pip install dmgbuild==2.0.0 pillow==13.0.0
TMPDIR=/private/tmp bash macos/release.sh "$VERSION" "$PWD/build/armGT.app" \
  "$MAIN_RENDERER" "$DIRECT_RENDERER" "$PWD/dist/$VERSION"
python3 scripts/check_source_release.py HEAD
```

5. Mount the DMG read-only. Check the Applications link, artwork, both helpers and `codesign --verify --deep --strict` on the app. Compare it with the extracted update ZIP. Smoke-test using an isolated data folder. The Sparkle signature authenticates updates; it is not Apple notarization.
6. Add the matching renderer source archives and generate `shasum -a 256 *.zip *.dmg *.tar.gz appcast.xml > SHA256SUMS.txt` in the output directory. Review every file for redistribution rights and private data. Tag the reviewed commit and upload all six assets to the same GitHub release. Do not edit the signed XML or recompress the ZIP. Verify the latest release feed and download checksums after publishing.

## Profile-guided renderer

The published shadGT renderer uses a profile recorded during a race. In testing it ran about 27% fewer instructions per frame on the submission thread. Builds without a profile work the same way but use more CPU.

1. Configure a separate build with `-DARMGT_PGO_RECORD=/absolute/folder` and build `armgt-daemon`.
2. Play through the home map, a race menu and at least a minute of racing with that daemon. Close the game normally so the profile is written.
3. Run `xcrun llvm-profdata merge -o race.profdata /absolute/folder/*.profraw`.
4. Set `ARMGT_PGO_PROFILE` to the absolute path of `race.profdata` before running `macos/build.sh`.

Use the same checkout path and Xcode version for both builds. Functions that changed since recording lose their profile, so record again after large renderer changes. Keep the profile outside the repository.
