# armGT releases

## 0.3.12 · December 22, 2026

- shadGT races run faster. macOS was running part of the renderer’s main thread on efficiency cores, so it now asks for performance cores. The renderer also does less work per draw, and the published build is optimized with a profile recorded during a race.
- Fixed distant scenery and track being drawn as if in shadow, with a straight dark edge that moved with the car.
- New shaders compile faster. They declare only the texture functions they use, which gives Metal’s compiler much less to read.
- **Storage → Prepare Now** builds several pipelines at once, and its cache limit is now 4 GiB. The previous 1 GiB cache could fill up and stop saving new pipelines.
- Shortened a freeze as a race opens by building line pipelines in the background.
- Native runtime: GT7 1.71’s audio filter runs as native code. Other versions keep the original.

## 0.3.11 · December 21, 2026

- New profiles with **Allow Debug Settings** off skip the automatic starter fleet on supported GT7 1.71 stages. Existing saves keep their cars and credits.
- Try **Graphics → Wait for shaders** in shadGT if new effects flicker. Waiting can pause the game while new shaders compile. Background compilation remains the default.
- Native stage preparation reports build phases and progress, and warns about incomplete destinations. The XProtect report is still under investigation.

## 0.3.10 · December 21, 2026

- Fixed a shadGT compute queue stall that could leave a black screen after a race. The renderer now handles inactive output buffers consistently with the shader compiler.
- Choose **Add controller** in the sidebar to assign a second player a controller or the Mac keyboard. You can also mirror P1. Only P1’s save is loaded.
- The flag picker lists the 78 countries and regions supported by GT7 1.71. Older unsupported flags appear as **No flag**.

- Local profiles can be moved to Trash with their saves. The original profile is protected.
- New profiles default to hiding Debug Settings on supported GT7 1.71 stages. Existing profiles keep their current behavior.

## 0.3.9 · December 21, 2026

- **Experimental LAN Battle** lets players test GT7’s room discovery and entry with a private relay. It’s off by default. [Setup and known limitations](server/LAN.md)
- Switch local accounts from the sidebar, keep separate saves and choose a driver name and flag. Try two-player controls or type in supported game dialogs with a controller or Mac keyboard.
- Used Cars can use the stock included in GT7 1.71 when the sales summary is missing.

## 0.3.8 · December 20, 2026

- Car customization: speed up livery texture compression on Apple Silicon. The runtime checks for the supported GT7 1.71 encoder and uses the original code when it doesn't match.
- Existing compatible stages receive the optimization through **Update runtime on Play**. No stage rebuild is needed.

## 0.3.7 · December 20, 2026

- shadGT: keep compute counter updates and interrupts in order across batches. This fixed the idle screensaver freeze in local testing.
- Native runtime: return a display buffer to the game only after the renderer confirms the flip, rather than at submission.

## 0.3.6 · December 20, 2026

- Garage: skip draws that require unsupported graphics storage writes instead of discarding the whole frame. The affected effect may still be missing.
- shadGT: rebuild compute bindings from current descriptors on the last retry so two stale cached variants cannot keep alternating.
- Native runtime: continue batch cleanup across already released pages without unmapping unrelated host memory.

## 0.3.5 · December 20, 2026

- shadGT now draws to the common area of differently sized color targets instead of rejecting the whole frame. Larger targets retain pixels outside that area.
- The native runtime now wakes the requested guest thread instead of broadcasting a targeted signal to every waiter.

## 0.3.4 · December 20, 2026

- Drag a single app from the themed DMG to Applications. Both renderers are bundled.
- Check for signed launcher updates from the app menu or sidebar.
- Refresh compatible stage runtimes on Play without recompiling the game. The previous library is retained for rollback.
- New Works icon, transparent sidebar mark and blue/red circuit artwork.

[Previous releases](https://github.com/0xbiel/armGT/releases)
