![armGT — Apple Silicon / Metal](docs/armgt-banner.svg)

<p align="center"><a href="https://github.com/0xbiel/armGT/releases/latest"><b>Download for Mac</b></a> · <a href="#screenshots">Screenshots</a> · <a href="#install">Install</a> · <a href="#build-your-native-stage">Prepare a stage</a> · <a href="CONTRIBUTIONS.md">Contribute</a> · <a href="CHANGELOG.md">What's new</a></p>

Run your own copy of Gran Turismo 7 (PS4, **CUSA24769 v1.71**) on an Apple Silicon Mac. The native arm64 game process and Metal renderer run without Wine or Rosetta.

**Start here for gameplay.** This branch uses shadGT and SPIRV-Cross to translate shaders for Metal. Development builds completed four laps at Blue Moon Bay and two wet laps at Spa. Objects may appear late or dark during shader compilation. A steady 60 FPS is not guaranteed.

[Race measurements](docs/NATIVE-RACING.md) · [Architecture](docs/ARCHITECTURE.md) · [Experimental Direct branch](https://github.com/0xbiel/armGT/tree/armgt-direct)

## Screenshots

**World Map** | **Garage · Nissan GT-R ’17**
:---: | :---:
[![World Map with the Café selected](https://raw.githubusercontent.com/0xbiel/armGT/891ee20d44163544958fb4acbf6609bb548060db/world-map.jpg)](https://raw.githubusercontent.com/0xbiel/armGT/891ee20d44163544958fb4acbf6609bb548060db/world-map.jpg) | [![Brilliant White Pearl Nissan GT-R in the Garage](https://raw.githubusercontent.com/0xbiel/armGT/891ee20d44163544958fb4acbf6609bb548060db/garage.jpg)](https://raw.githubusercontent.com/0xbiel/armGT/891ee20d44163544958fb4acbf6609bb548060db/garage.jpg)
**GT Auto · Car Customization** | **Suzuka · Final lap**
[![Nissan GT-R in GT Auto with Wheels selected](https://raw.githubusercontent.com/0xbiel/armGT/891ee20d44163544958fb4acbf6609bb548060db/gt-auto.jpg)](https://raw.githubusercontent.com/0xbiel/armGT/891ee20d44163544958fb4acbf6609bb548060db/gt-auto.jpg) | [![Side by side on the main straight at Suzuka](https://raw.githubusercontent.com/0xbiel/armGT/891ee20d44163544958fb4acbf6609bb548060db/suzuka-final-lap.jpg)](https://raw.githubusercontent.com/0xbiel/armGT/891ee20d44163544958fb4acbf6609bb548060db/suzuka-final-lap.jpg)

Select a screenshot to open it at 1920 × 1080. The Suzuka recording includes the Metal HUD on an M3 Pro.

## Install

1. On an Apple Silicon Mac running macOS 14 or later, download the **.dmg** from [the latest release](https://github.com/0xbiel/armGT/releases/latest). Quit the old launcher if you’re upgrading.
2. Open the disk image, drag **armGT** to **Applications**, then eject the image. Both renderers live inside the app. No sibling folders are needed.
3. Open **armGT** from Applications. The app is ad-hoc signed, not notarized. Verify the download against the release’s `SHA256SUMS.txt` before deciding whether to allow it in **System Settings → Privacy & Security**.

**Already on 0.3.4 or later?** With the game stopped, choose **armGT → Check for Updates…**. The launcher checks GitHub Releases and verifies the signed feed and update ZIP. This updates the app, not your game. Local builds without Sparkle omit this command.

## First launch

Choose **shadGT** for gameplay. The download does not include game files, a native stage, firmware, PS4 fonts, keys or package tools.

| Choose | What to select |
| --- | --- |
| Game folder | Your **extracted game**, the parent of `sce_sys/param.sfo`, with the rest of the game data. Not a ZIP. To start from a `.pkg`, see [Install from your own package](#install-from-your-own-package). |
| Native stage | A matching folder containing `armgt-game`, `image-*.bin` and `runtime/libarmgt_runtime.dylib`. [Make one below](#build-your-native-stage) if needed. |
| shadGT renderer | Selected automatically in the release. For a source build, choose `build/main/daemon/armGT Renderer.app`. |

In **Game files**, drop the extracted game folder or its `sce_sys/param.sfo` file to import it in place. The original files stay where they are. Switch renderers in **Overview** or **Graphics**.

Use only trusted builds: the stage and renderer execute native code. Press **Play**. The app remembers your choices. Use **Stop** or close the game window to finish.

### Updating an existing stage

With armGT 0.3.4 or newer, keep **Game files → Advanced → Update runtime on Play** on. When you install a newer launcher, press **Play** to apply its bundled runtime to a compatible stage. This is offline: it links only the new host code with your stage’s `runtime/obj/font_data.o`. It does not recompile the game or change saves, shaders, or image files. No compiler checkout is needed for updates.

Updates need macOS 14.4+, Xcode command line tools, Homebrew FreeType, and a writable stage. If the stage is incompatible or linking fails, the launcher keeps the old runtime. Check the `[armGT runtime]` line in `session.log`. To roll back, turn off automatic updates, close the game, and restore `runtime/libarmgt_runtime.dylib.previous` as `runtime/libarmgt_runtime.dylib`.

**Do I need a PS4 system folder?** No full firmware folder or separate PS4 fonts are required for this setup. armGT includes open Noto Sans fonts as a fallback. Optional fonts and system modules can be selected under **Game files → Advanced**. They are **not** the game’s own `sce_module/*.prx`, which you need when building a stage. armGT itself includes no package tool or keys.

### Install from your own package

If you dumped the game from your own console as a `.pkg`, the launcher can extract it with a package tool you supply:

1. Build or download [LibOrbisPkg](https://github.com/maxton/LibOrbisPkg)'s `PkgTool.Core` with the `pkg_list` and `pkg_extract_resumable` verbs. It needs the .NET runtime.
2. In **Game files → Install from package**, choose `PkgTool.Core`. Enter the passcode only if your package needs one.
3. Click **Install Game…**, choose the base `.pkg`, then a destination drive with room for the whole game. Then click **Apply Update…** with the v1.71 update `.pkg`. You can also drop a `.pkg` onto the page.

Interrupted installs resume where they stopped. An update is extracted next to the game folder first and then replaces the older files, so the base game stays usable if it's interrupted. Packages that need console-bound keys can't be opened by `PkgTool.Core`.

## Build the app and renderer

Use a native Apple Silicon Terminal, Xcode, Homebrew with FreeType (`brew install freetype`), CMake 3.24+ and Python 3.10+. The launcher itself targets macOS 14+. The renderer also needs the Homebrew SPIRV-Tools libraries at run time.

**Before building the renderer**, you need a compatible shadGT source checkout with its submodules. The tested development revision is `f06e92de18c3409287349bba1175f428cb0ecf20`. It is not bundled here. The public `ryty-gpu` checkout tested with this guide lacks required renderer sources. If you don’t have a compatible checkout, use an existing trusted renderer with `--launcher-only`, or build [Direct](https://github.com/0xbiel/armGT/tree/armgt-direct) instead.

```sh
git clone --branch main https://github.com/0xbiel/armGT.git armGT-main
cd armGT-main
brew install cmake python spirv-cross spirv-tools
export ARMGT_SHADGT_DIR="/absolute/path/to/compatible/shadGT"
bash macos/build.sh
open build/armGT.app
```

Already have a renderer? From the repository root run `bash macos/build.sh --launcher-only` instead. This builds just the launcher. If you move it, choose the renderer manually. The local build is ad-hoc signed, not notarized.

To package just the launcher and its matching source, run `bash macos/package.sh`. It creates `build/armGT-launcher.zip` and `build/armGT-launcher-source.zip` from a fixed file list. Neither ZIP includes a renderer, game, native stage, fonts, firmware, keys, saves or caches.

## Build your native stage

**Skip this if you have a matching stage.** The stage is your game’s own code, translated for Mac on your Mac. It needs `eboot.bin` and `sce_module` from a **decrypted** dump of your own copy, in the tested game version:

```text
Game/
  sce_sys/param.sfo
  eboot.bin
  sce_module/*.prx
  …other game files
```

**Build Stage** converts these files to ELF by itself and saves them in a new `elf` folder inside the game folder (about 110 MB). Your own files aren’t changed. If you already have an `elf` folder with `eboot.bin` and `sce_module/*.prx`, armGT uses that instead.

**Build Stage** also checks that your game is version 1.71. In `param.sfo`, an updated dump can show `01.00` as `APP_VER` and `01.71` as `VERSION`. That’s fine.

armGT can’t decrypt game files. If it says that a file is still encrypted, you need a decrypted dump from your own console. This also applies to files from **Install from package**.

1. Install Xcode command line tools with `xcode-select --install` and FreeType with `brew install freetype`.
2. In armGT, open **Game files** and choose your game folder.
3. Choose **Build Stage…** under **Native stage**. It takes 10 to 40 minutes and about 5 GB of free space. The result goes into the armGT data folder and is selected for you.

The first start takes longer than usual, because armGT compiles some missing code while the game runs.

### Build a stage from source

Developers can use a source checkout instead. Start in the repository root:

```sh
brew install meson ninja llvm freetype
bash macos/prepare-stage.sh "/path/to/Game/elf"
```

The helper downloads pinned CPU dependencies, builds the compiler and stages the game under `local/native-cpu-tools/aot-stage`. This is a long build. Use LLVM 22 or 23, allow space for temporary objects, and keep the checkout and stage private. Pass a **new absolute directory** as the second argument to stage elsewhere. Existing stages are never overwritten. armGT 0.3.13 and later compile missing code on demand by themselves. [CPU details and manual setup](cpu-arm64/README.md).

### Rebuild your stage after an update

Updating the app can’t change the game code that was compiled into your stage. When the [release notes](CHANGELOG.md) say a fix needs a rebuilt stage, as in 0.3.13:

1. Open **Game files** and choose **Rebuild Stage…** under **Native stage**. armGT translates your own game files again. It takes 10 to 40 minutes and about 5 GB of free space next to the stage.
2. When it’s done, armGT selects the new stage. Press **Play**. The first start takes longer than usual.

This needs Xcode command line tools and Homebrew FreeType, as runtime updates do, but no source checkout. Your old stage, saves and shaders stay as they are. Once the new stage works, you can delete the old one. **Cancel** removes the unfinished stage. If it fails, see `stage.log` in the data folder.

With a source checkout you can also run `git fetch --tags`, `git checkout v0.3.19` and `prepare-stage.sh` with a new folder as its second argument.

**If XProtect blocks compilation**, stop and keep macOS security protections enabled. Do not run any partial output. Save the alert and the matching XProtect event from Console. In a bug report, include the macOS version and build, armGT revision, LLVM version, last build phase, timestamp and the name of the blocked process or file if shown. Redact personal paths and leave out game files. A clean scan from another tool cannot establish that the alert is a false positive.

## Local accounts and split screen

Click your name in the sidebar, then select a profile or **New profile**. Use the arrow keys or a controller’s D-pad to move, Return or Cross to select, and Escape or Circle to cancel. **Play** starts the selected profile directly.

Edit the name, photo and flag under **Profile**, then choose **Save**. Names can use up to 16 printable ASCII characters. The picker lists the 78 countries and regions supported by GT7 1.71 in local World Circuits races. Older unsupported flags appear as **No flag**. The country next to a circuit identifies the track. The runtime also supplies your local username when the game requests it. These are offline profiles.

**Original** keeps the existing `saves/` folder. New accounts start with empty saves under `players/<UUID>/saves/` in the selected renderer’s data folder. Renaming a player keeps their save. Back up the entire renderer data folder to keep all profiles, including `players.json` and `driver.json`.

In armGT 0.3.10 and later, **Allow debug settings** is off for new profiles. Existing profiles keep their previous behavior. To change it, go to **Profile**, change the switch, choose **Save**, then launch with **Update runtime on Play** enabled. On supported GT7 1.71 stages, turning it off hides the Debug Settings tab in Options. From 0.3.11 it also skips the automatic starter fleet when the game creates a save. If you already received the cars, create a **New profile** with the switch off to start fresh. Your existing garage, credits and progress stay in place. Turning it on restores the stage’s own behavior.

To delete a local profile, stop the game and shader preparation. Right-click a profile in the list that opens from your name in the sidebar, or select **Delete Profile…** in the **…** menu on the **Profile** page. Confirm **Move to Trash** to remove the profile and all its saves. Deleting the active profile switches back to **Original**, which cannot be deleted.

For experimental local multiplayer in armGT 0.3.10 or later, choose **shadGT** and enable **Update runtime on Play**. Connect your controllers to macOS, then choose **Add Player 2** on the **Overview** page. Select the input first, then choose a second profile, **Guest** or **New profile**.

- Pick either controller for P2. P1 uses the other controller and can also use the Mac keyboard.
- Pick **Mac keyboard** for P2 to give P1 the first controller. **Mirror P1** lets one input drive both cars.
- **Overview → Players → Change** opens Player 2’s settings, where **Remove P2** returns to solo play and keeps both profiles. Older **Separate controls** configurations still send the keyboard and second controller to P2.

Use Left and Right to change controls and Up and Down to select a profile. Compatible light bars show blue for P1 and red for P2 when both pads are assigned. Identical models use macOS connection order. Motion and feedback are available on P1 only.

Choose split screen in the game if available. Only P1’s save is mounted. Switch the primary account before launch to play another career.

## Used Cars

In armGT 0.3.9 and later, **World Map → Used Cars** uses the stock included in GT7 1.71 when the sales summary is missing. Purchases use the active profile’s credits and save. This does not fetch a rotating online lineup. Set `ARMGT_LOCAL_SHOP=0` for the command-line launcher to disable the local fallback.

## Typing in the game

armGT 0.3.9 and later open a keyboard over supported single-line text fields. Type on the Mac and use **Return** to finish or **Esc** to cancel. You can switch between the Mac and a controller while editing.

| DualShock 4 | Action |
| --- | --- |
| D-pad and ✕ | Move and select a key |
| L1 | Switch case |
| □ or △ | Delete or insert a space |
| Options or ○ | Finish or cancel |

The keyboard needs the updated launcher, shadGT renderer and runtime. It skips password fields. Entering a name does not enable online services.

## LAN Battle · Experimental

In armGT 0.3.13 or later, open **LAN Battle** in the sidebar.

- **Host.** Choose the race, name the room and select **Open Room**. A second, hidden copy of GT7 runs the room on your Mac using about 4 GB of memory, so you can race too. Start and end races from the same page.
- **Join.** Rooms on your network appear by themselves. Select **Join**, then in GT7 open **Multiplayer → LAN Battle → Search Session**. You can also paste an invite.

Every Mac needs the same version. Use a trusted home network or private VPN. While **Show on this network** is on, anyone there can join. Racing between two separate Macs is still untested. [Full guide and known limitations](server/LAN.md)

## Play and troubleshoot

- The app starts fullscreen at **1920 × 1080** with the Metal HUD. In **Graphics**, choose the output resolution (up to 4K, or match your display), MetalFX upscaling (Spatial or Temporal) and experimental frame generation (macOS 26 or later). GT7 renders at 1920 × 1080, so larger outputs are filled in by the upscaler. Lower **Shader workers** if other apps slow down. The two numbers control separate worker pools.
- The app doesn’t impose the development memory cutoff, free-space reserve or shader-cache budget. Keep space available for swap, shaders and saves.
- **Graphics → Wait for shaders** is optional for shadGT. By default, the game keeps moving while shaders compile, which can briefly hide effects. Turn this on to wait for each shader before drawing. Loading a new scene or flashing the headlights for the first time may then cause a pause. You can turn it off again before the next launch.
- **Storage → Prepare Now** builds local Metal libraries and pipeline blocks from prior shadGT sessions. With automatic preparation on (the default), leave the launcher open after stopping the game. It validates existing libraries and builds missing ones. The first run may take minutes and requires Xcode’s Metal tools. **Cancel** keeps completed work; use **Prepare Now** to resume. Quitting the launcher skips or stops preparation. Only combinations encountered during earlier sessions can be prepared. New tracks, cars and lighting can still trigger compilation during play.
- The shadGT renderer records pipeline recipes as you play. The next preparation can use those recipes; zero pipeline blocks is normal before your first session with this build. During play, the renderer prioritizes recently requested materials and checks both prepared and ordinary pipeline archives. No game-derived cache is distributed.
- **Storage** shows how much space the game, native stage, shadGT shader cache and saves take. Choose **Clear Cache** and confirm while no session is running. This removes recognized shader and pipeline files from the app’s current data location, not saves, game files, logs or CPU code. Expect some stutter as shaders rebuild. Direct has no persistent shader cache.
- **Storage → Open shadGT data folder** opens this renderer’s saves and logs (`session.log`, `renderer.log`). The default is `~/Library/Application Support/armGT Player/main/`. Changing data location does not move existing saves.
- **Controllers.** DualShock 4 (tested) and DualSense work over Bluetooth or USB, including motion sensors (gyro steering, with tilt kept level by gravity), touchpad touches, rumble and the light bar. Other controllers that macOS recognizes work for buttons and sticks. The keyboard works too: arrows are the D-pad, WASD the left stick, Return ✕, Esc ○, Shift throttle and Option brake. With shadGT you can change every key under **Controls**, or choose **WASD driving** for W throttle, S brake and A/D steering. Motion, touches, rumble and the light bar need the 0.3.1 renderer and a native stage built from armGT 0.3.1 or later; older stages keep working without them.
- **Steering wheels.** armGT 0.3.15 and later support the Logitech G923 for PlayStation (tested) and G29 (untested), with force feedback. Connect the wheel over USB before pressing **Play** and keep **Update runtime on Play** enabled. The first launch prepares GT7’s own wheel driver from your game files. The Xbox version of the G923 is not supported.
- **Game language** on the **Profile** page follows your macOS language, or choose one yourself. GT7 asks for it at every start. Keep **Update runtime on Play** enabled.
- **PS4 Pro render resolution** under **Graphics** goes at up to 3200 × 1800. It’s experimental, slower and needs more memory. It works with shadGT and one player.
- If a renderer is missing, choose `armGT Renderer.app`, **not** `armGT.app`. If an external drive is missing, reconnect it before starting.

<details>
<summary>Run from Terminal instead of the app</summary>

Run from the checkout root. Adjust both paths. Add `--preflight` to check the native executable, renderer path and any requested resource limits without starting a game. It does not validate game content. Remove that flag to play; press Ctrl+C to stop.

```sh
python3 scripts/launch_gt7_armgt.py \
  --app0 "/path/to/Game" --stage "$PWD/local/native-cpu-tools/aot-stage" \
  --daemon-app "$PWD/build/main/daemon/armGT Renderer.app" \
  --guest-data "$HOME/Library/Application Support/armGT Player/main/saves" \
  --fullscreen --width 1920 --height 1080 --metal-hud --async-shaders --duration 0
```

For a bounded development run, append `--memory-limit-mib 10490 --memory-limit-only --min-free-space-mib 23842`. These flags are optional and aren’t used by the app.

</details>

## Credits

Thanks to RyGT, Ryty, shadPS4 and shadGT for their work on PS4 compatibility.
The native CPU compiler uses Rellume and LLVM.

## Disclaimer

armGT is an independent interoperability and preservation project, not affiliated
with Sony Interactive Entertainment or Polyphony Digital. No games, firmware
or keys are included. Use your own legally obtained files.

## License

[GNU GPL v2 or later](LICENSE). See [third-party notices](NOTICE.md).
