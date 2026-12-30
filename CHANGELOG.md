# armGT releases

## 0.3.25 · December 31, 2026

- **Faster races in the rain.** GT7 uses a 79 MB texture for rain. It was too big for armGT to keep, so armGT copied it to the GPU about four times per frame. It now keeps it. A wet race in Tokyo with 20 cars averaged 22 FPS instead of 15 in its first 50 seconds on an M3 Pro. Needs shadGT.
- **Less input lag.** The smoother motion from 0.3.24 held frames back for about 14 ms. Now it’s 7 to 10 ms, and motion was just as even in test races. Needs shadGT.
- You don’t need to rebuild your stage.

## 0.3.24 · December 30, 2026

- **Smoother motion.** GT7 moves everything in steps of 1/60 second, but armGT showed each frame the moment it was ready. A frame that moved 17 ms could stay on screen for 37 ms, so races looked uneven even at a good frame rate. Frames now stay on screen for as long as the time they moved. This doesn’t raise the frame rate, and it adds about 10 ms before a frame appears. It’s off when **Frame generation** is on. Needs shadGT.
- **Fewer missing details.** GT7 leaves old data in texture slots that it doesn’t use. For one kind of it, armGT couldn’t prepare a shader and left out what it draws. It now treats that slot as empty. Needs shadGT.
- **Your own cars in the garage.** After you change a car in GT Auto, the garage and the bar at the top show a photo of it with its paint, wheels and parts, instead of the factory picture. Cars that you changed earlier get theirs the next time you change something on them there. Needs shadGT.
- **Pictures in the livery editor.** Saved liveries showed a black or garbled car. They now show the car as you painted it. Needs shadGT.
- You don’t need to rebuild your stage.

## 0.3.23 · December 30, 2026

- **The 3D trophies after an event no longer blink.** GT7 leaves old data in parts of memory that the trophy doesn’t use. armGT took it for real data and left the trophy out while it prepared yet another shader. It now draws the trophy with a finished shader until the new one is ready. The first time a trophy appears, it can still come up to 2 seconds late. Needs shadGT.
- **Fewer dropped images.** The same old data could also make armGT leave out everything that was drawn together with an object. Needs shadGT.
- You don’t need to rebuild your stage.

## 0.3.22 · December 29, 2026

- **Races work on M1 Macs.** armGT made GT7’s shadow maps in a way that needs an M2 or newer. On an M1, M1 Pro, M1 Max or M1 Ultra that could cause GPU errors, glitches, freezes and crashes when a race started. These Macs now get normal, full shadow maps. A player with an M1 Pro finished several races and license events with it. Needs shadGT.
- **A new launcher.** The **Overview** page shows if the game is ready, a large **Play** button, the main graphics settings, your players and how much space everything takes. It has a dark and a light look and follows your Mac.
- **Setup steps.** If something is missing, **Overview** shows what is done and what comes next.
- **Profile page.** Your name, photo, flag, game language and units are here now. Click your name in the sidebar to switch profiles and see when each one was last saved.
- **Storage** lists the size of the game, the native stage, the shader cache and your saves.
- **LAN Battle:** you can confirm your game files on that page. Before, you had to press **Play** once first.
- **Controls shows the default keys again.** With the default keys, every button said “Not set”.
- **Another try before an object goes missing.** When armGT finds a shader that causes GPU errors, it now first draws it from a copy of GT7’s memory. It only leaves the shader out if that fails too. Tested by imitating the errors. Needs shadGT.
- **renderer.log says more about GPU errors:** what the failing object was drawing, and whether the copy helped.
- You don’t need to rebuild your stage.

## 0.3.21 · December 28, 2026

- **Races no longer break for good after one unlucky moment.** If GT7 was just changing a shader’s data while armGT prepared that shader, armGT could save it incomplete. Every later race that needed it then stayed black or froze, even after a restart. armGT no longer saves such shaders, and it replaces the ones already saved. You don’t need to clear anything. Needs shadGT.
- **Better recovery from GPU errors.** After several errors macOS ignores everything armGT sends to the GPU. armGT now opens a new connection, finds the shader that causes the errors and leaves out only that one. renderer.log names it. GT7 also no longer waits forever for a signal that a failed GPU command should have sent. Tested by imitating the errors.

## 0.3.20 · December 28, 2026

- **Fewer long freezes, such as while a track loads.** Build Stage overlooked some of GT7’s code, about 1,500 small pieces. The game stopped to prepare each one the first time it needed it, which could take 25 seconds in a row. armGT now prepares them all together the first time you press Play, in about 15 seconds. Needs **Update runtime on Play**. You don’t need to rebuild your stage.
- **Miles or kilometers.** A new **Units** setting on the **Overview** page. GT7 chooses by its language, so English always got miles. Needs **Update runtime on Play**.
- **Weather Radar zooms in to 1 mile (1 km).** GT7 stops at 3 miles (5 km), which makes most tracks tiny.
- **A GPU error no longer freezes the game.** After one, armGT refused every image that was being drawn at that moment, and every later frame that needed them. The picture broke and the game stopped for good. It now keeps the images and carries on, so you may see something wrong for a moment. Tested by imitating the error, because it didn’t happen on an M3 Pro. Needs shadGT.
- **Fewer missing objects.** If a shader no longer fits its object once it’s ready, shadGT now leaves out that object for a moment, not everything drawn with it.

## 0.3.19 · December 28, 2026

- **Livery Editor: saving works.** It could sit at 0% for minutes, or freeze the game for good. GT7 draws a livery on the GPU and reads it back, but got old memory instead. A painted car that took over a minute to save now takes a few seconds, and the design you saved is the one you get back. Needs shadGT.
- **Liveries and paint stay on your car.** Leaving GT Auto failed with “Failed to save style data” (CE-210717) and dropped the changes. GT7 uploads a car’s look to its server and expects it back from there, so it could never work offline. armGT now keeps the look on your Mac and answers for it. Needs **Update runtime on Play**. Saving a named style with **Save Style** still doesn’t work offline, and menus still show the car in its original color.
- **A car’s livery no longer goes missing when it first loads.** GT7 paints it once, and armGT could skip that while a shader was still being prepared.
- **Decals land where you place them.** The first decal of a session went to the wrong side of the car, so it seemed to be missing.
- **Text you type stays visible** in GT7’s input fields, such as a design’s name.
- **Car numbers** can be typed in the Livery Editor’s Race Options.
- Known problems: livery thumbnails still show the car in black, and a car can sometimes be completely black after a restart. Suits and helmets are kept the same way as cars, but haven’t been tested.
- **Build Stage checks your game’s version first.** armGT needs GT7 1.71. With another version, such as 1.00, it now says so right away, instead of starting a long build that wouldn’t run.
- You don’t need to rebuild your stage.

## 0.3.18 · December 26, 2026

- **Build Stage no longer needs a prepared `elf` folder.** It converts `eboot.bin`, `sce_module` and GT7’s wheel driver from your own decrypted dump, and saves them in a new `elf` folder inside the game folder (about 110 MB). Your own files aren’t changed, and an `elf` folder you already have is still used as it is. armGT still can’t decrypt game files, but it now names the file that is encrypted or damaged.
- You don’t need to rebuild your stage.

## 0.3.17 · December 24, 2026

- **Fixed the crash when a Music Rally level loads.** GT7 links hundreds of drawing lists together there, and the renderer ran out of stack space following them. The first start of a level can stay black for a while, once, while some game code is prepared.
- **Game language.** A new setting on the **Overview** page. It follows your macOS language by default, so GT7 may now start in another language than before. Tested in French. Needs **Update runtime on Play**.
- **Fixed stripes and road images on walls and roads** at some tracks, such as Tokyo Expressway at night. GT7’s shaders blended a number that picks a reflection, so the wrong image was used. Needs shadGT. Affected shaders are built again, so the first visit to a track can show missing objects for a while.
- **Logitech G29.** Force feedback commands now use the size the G29 expects. They used the G923’s before. This has not been tested on a real G29. The G923 still works.
- **PS4 Pro graphics at 1800p** were about 10% faster at one test spot, and about 3% in normal races.
- **Cleaner app layout.** The profile, graphics and storage settings line up, and rarely used actions moved into a menu.
- You don’t need to rebuild your stage.

## 0.3.16 · December 24, 2026

- Fixed the picture freezing for good on the way into the menus or a race on macOS 14 and 15, while the sound kept playing. GT7 uses a texture setting that Metal only has from macOS 26, and shadGT refused every frame that used it. It now draws without that setting. Tested by imitating macOS 14 on a newer Mac, not on an older macOS. You don’t need to rebuild your stage.

## 0.3.15 · December 24, 2026

- **Logitech wheels.** The G923 for PlayStation works as a wheel in GT7: steering, pedals, buttons and force feedback, tested on a real one. The G29 uses the same support but is untested, and so are the clutch and unplugging the wheel while you play. Needs **Update runtime on Play** and Xcode command line tools. The first launch prepares GT7’s own wheel driver from your game files, which takes a few seconds. You don’t need to rebuild your stage.
- **PS4 Pro graphics (experimental).** **Graphics → PS4 Pro graphics** renders GT7 at 1080p, 1440p or 1800p with its PS4 Pro settings. Off by default, for shadGT with one player. On an M3 Pro, a race ran at about 39 FPS at 1440p and 31 FPS at 1800p, compared with 45–48 FPS at the standard 1080p. It also needs more memory. New objects can be black until their shaders are ready.
- **Change the keyboard controls.** The new **Controls** page can move every key. **Use WASD Driving** sets W for throttle, S for brake, and A and D for steering. The default keys stay the same. Needs shadGT.
- **Build Stage** now says which tools are missing, with the commands to install them. Before, a Mac without Apple’s command line tools only showed that the build failed.
- shadGT keeps frames that use certain clipping effects instead of dropping them, and one bad compute command no longer stops all the ones after it.

## 0.3.14 · December 23, 2026

- Fixed the first loading screen never finishing on an M2 Pro, and possibly on other M1 and M2 Macs. Metal can give complex shaders fewer threads there, and armGT now asks for the number the game needs. Tested by imitating the lower limit on an M3 Pro, not on an M2. You don’t need to rebuild your stage.
- Direct: about 110 features that were off by default are now on. Without them, menus could stay black. Direct also has shadGT’s fixes for stuck compute queues, dropped frames and distant shadows. It’s still experimental, slower than shadGT and has visual errors, so shadGT remains the recommended renderer.

## 0.3.13 · December 22, 2026

- **LAN Battle has its own page.** Choose the circuit, laps, damage, tire wear, fuel use and time of day, name the room, then **Open Room**. No Terminal or Python needed. It runs in the background without a window, picture or sound, so the host’s Mac can race too. Start and end races from the page, and set a memory limit for the room and your game together. Racing between two Macs is still untested.
- **Join rooms on your network with one click.** Open rooms appear under **LAN Battle → Join**, without an invite. Turn off **Show on this network** to require one. Every Mac needs this version.
- **Split screen is about twice as fast.** The game draws each view into a corner of a larger image and reads the whole image back. The renderer copied it through the CPU three times per frame, and now keeps it on the GPU.
- **Faster game code** is a new option under **Game files**. GT7's own code can use about 30% less CPU in races. The next Play builds it once from your own files. Turning it off restores the original code.
- **shadGT runs on macOS 14.** It no longer requires the macOS version it was built on. Direct still needs macOS 27.2.
- **Build your stage in the app.** **Game files → Build Stage…** translates your own game files without Terminal scripts or a source checkout. **Rebuild Stage…** makes a new one when a fix is in the game code, which an app update can’t replace, and keeps the old one. It needs Xcode command line tools and FreeType. The app now includes open Noto Sans fonts for this, so the download is larger.
- armGT compiles missing game code on demand without a source checkout.
- Vector and x87 code now keeps guest memory accesses in order, as integer code already did. Before, one GT7 thread could see another's "ready" signal before its data. This needs a **rebuilt stage**.
- Stages built with `prepare-stage.sh` no longer freeze on the way into a race when they use their own runtime. The script now applies a compute queue fix that only release builds had.
- The stage compiler no longer depends on a separate library, which XProtect reported as `failed on rPathCmd`.
- Fixed a crash in LAN Battle when GT7 catches one of its own errors, for example when a car joins during practice.
- Crash logs include the guest registers and nearby stack.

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
