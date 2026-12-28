// Build with Session.swift and ShaderCache.swift. Optional integration arguments: build-root, game, stage, checkout.
import Foundation
import Network

@main
struct SessionTests {
    static func testProfileRemoval(in root: URL) throws {
        let fm = FileManager.default
        let original = root.appendingPathComponent("saves")
        try fm.createDirectory(at: original, withIntermediateDirectories: true)
        try Data([7]).write(to: original.appendingPathComponent("keep"))
        var users = LocalPlayers()
        try users.add(in: root)
        let first = users.primary!
        let firstRoot = LocalPlayers.folder(first, in: root)
        let driver = try DriverProfile.read(from: firstRoot)
        try users.add(in: root, profile: DriverProfile(name: "Keep", debugSettings: true))
        let second = users.primary!
        users.select(first)
        users.secondary = .original
        users.mode = .independent
        try users.save(to: root)
        let before = users
        let saves = firstRoot.appendingPathComponent("saves")
        try fm.createSymbolicLink(at: saves, withDestinationURL: original)
        func mustReject() throws {
            do {
                try users.delete(first, expected: driver, in: root) { _ in fatalError("unexpected trash") }
                fatalError("unsafe deletion")
            } catch is LaunchError {}
        }
        try mustReject()
        try fm.removeItem(at: saves)
        try fm.createDirectory(at: saves, withIntermediateDirectories: false)
        try Data([9]).write(to: saves.appendingPathComponent("save"))
        let lock = try Session.lockSession()
        try mustReject()
        try lock.close()
        var changed = users
        changed.select(second)
        try changed.save(to: root)
        try mustReject()
        try before.save(to: root)
        do {
            try users.delete(first, expected: driver, in: root) { _ in throw CocoaError(.fileWriteNoPermission) }
            fatalError("ignored Trash failure")
        } catch is CocoaError {}
        let restored = try LocalPlayers.read(from: root)
        precondition(restored == before && users == before)
        let trash = root.appendingPathComponent("test-trash")
        try users.delete(first, expected: driver, in: root) { try fm.moveItem(at: $0, to: trash) }
        let reloaded = try LocalPlayers.read(from: root)
        precondition(reloaded == users && users.primary == nil && users.secondary == .guest)
        precondition(users.accounts == [second] && !fm.fileExists(atPath: firstRoot.path))
        let remaining = try users.profiles(in: root)
        precondition(remaining[second]?.name == "Keep")
        let moved = try Data(contentsOf: trash.appendingPathComponent("saves/save"))
        let kept = try Data(contentsOf: original.appendingPathComponent("keep"))
        precondition(moved == Data([9]) && kept == Data([7]))
        users.secondary = .account(second)
        try users.save(to: root)
        try users.delete(second, expected: remaining[second]!, in: root) {
            try fm.moveItem(at: $0, to: root.appendingPathComponent("other-trash"))
        }
        precondition(users.primary == nil && users.secondary == .guest && users.accounts.isEmpty)
    }

    static func main() async throws {
        // server/test_relay.py and test_runtime_lan.py drive the relay as a separate process.
        if CommandLine.arguments.dropFirst().first == "--relay" {
            let relay = LANRelay()
            print(try await relay.start(on: "127.0.0.1", port: 0))
            fflush(stdout)
            while true { try await Task.sleep(for: .seconds(3600)) }
        }
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appendingPathComponent("armGT test \(UUID().uuidString)")
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }
        func file(_ path: String, _ contents: String = "") throws {
            let url = tmp.appendingPathComponent(path)
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(contents.utf8).write(to: url)
            try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
        }
        let args = CommandLine.arguments
        precondition(args.count == 1 || args.count == 5)
        let integration = args.count == 5
        let build = integration ? args[1] : tmp.path
        let game = integration ? args[2] : tmp.path + "/game"
        let stage = integration ? args[3] : tmp.path + "/stage"
        let checkout = integration ? args[4] : tmp.path + "/repo"
        func session(_ mode: Renderer, _ binary: Renderer, tools: String = "", optional: String = "") -> Session {
            Session(game: game, stage: stage, daemon: build + "/\(binary.folder)/daemon/armGT Renderer.app",
                    fonts: optional, modules: optional, checkout: tools, renderer: mode, hud: mode == .main,
                    workers: 6, data: tmp.appendingPathComponent(mode.folder))
        }
        let driverSession = session(.main, .main)
        precondition(DriverProfile.regions.count == 78 && Set(DriverProfile.regions).count == 78)
        for code in DriverProfile.regions {
            let user = DriverProfile(country: code)
            precondition(user.valid && user.flag.count == 1 && DriverProfile.title(code) != code)
        }
        for code in ["PD", "SP", "UN", "AD", "AQ"] {
            precondition(!DriverProfile(country: code).valid)
        }
        for (languages, id) in [(["fr-FR"], 2), (["en-US"], 1), (["en-ES"], 18), (["es-ES"], 3), (["es-MX"], 20), (["pt-BR"], 17), (["pt-PT"], 7),
                                (["zh-Hant-TW"], 10), (["zh-HK"], 10), (["zh-Hans-CN"], 11), (["nn-NO"], 15), (["ca-ES", "es-ES"], 3), (["is-IS"], 1), ([], 1)] {
            precondition(GameLanguage.id(for: "", preferred: languages) == id, "\(languages)")
            precondition(GameLanguage.id(for: "de", preferred: languages) == 4)
            precondition(GameLanguage.id(for: "unknown", preferred: languages) == id)
        }
        precondition(GameLanguage.all.allSatisfy { (0...29).contains($0.id) && $0.title != $0.code } && Set(GameLanguage.all.map(\.id)).count == GameLanguage.all.count)
        var german = driverSession
        german.language = "de"
        precondition(german.environment["ARMGT_LANGUAGE"] == "4")
        for (unit, value) in [(SpeedUnit.game, nil), (.kilometres, "0"), (.miles, "1")] as [(SpeedUnit, String?)] {
            german.speedUnit = unit
            precondition(german.environment["ARMGT_SPEED_UNIT"] == value)
        }
        let oldDriver = #"{"name":"Legacy","country":"AD","debugSettings":false}"#
        try file("main/driver.json", oldDriver)
        let migrated = try DriverProfile.read(from: driverSession.data)
        precondition(migrated.name == "Legacy" && migrated.flag.isEmpty && !migrated.allowDebugSettings)
        precondition(driverSession.environment["ARMGT_USER_COUNTRY"] == nil)
        let untouched = try String(contentsOf: driverSession.data.appendingPathComponent("driver.json"), encoding: .utf8)
        precondition(untouched == oldDriver)
        let profile = DriverProfile(name: "Driver 7", country: "ES")
        precondition(profile.flag == "🇪🇸")
        precondition(!DriverProfile(name: " Driver").valid && !DriverProfile(name: "🚘").valid)
        precondition(!DriverProfile(name: String(repeating: "a", count: 17)).valid)
        try profile.save(to: driverSession.data)
        let loaded = try DriverProfile.read(from: driverSession.data)
        precondition(loaded == profile && driverSession.environment["ARMGT_USER_NAME"] == profile.name)
        precondition(session(.direct, .direct).environment["ARMGT_USER_NAME"] == nil)
        precondition(!fm.fileExists(atPath: driverSession.data.appendingPathComponent("saves").path))
        var network = driverSession
        let invite = "10.1.2.3:7891:" + String(repeating: "a7", count: 16)
        network.lan = PrivateLAN(enabled: true, invite: "ARMGT_LAN=" + invite)
        precondition(network.environment["ARMGT_LAN"] == invite)
        precondition(network.environment["ARMGT_LAN_SLOT"] == "auto")
        precondition(network.environment["ARMGT_LAN_HOST"] == nil)
        network.lan.host = true
        precondition(network.environment["ARMGT_LAN_HOST"] == "1" && network.environment["ARMGT_LAN_SLOT"] == "1")
        network.lan.enabled = false
        precondition(network.environment["ARMGT_LAN_HOST"] == nil)
        precondition(network.environment["ARMGT_LAN"] == nil)
        network.lan.enabled = true
        let relay = LANRelay()
        network.lan.invite = try await relay.start(on: "127.0.0.1", port: 0)
        precondition(network.lan.endpoint != nil && relay.players == 0)
        let there = await LANRelay.reachable(network.lan.endpoint!)
        precondition(there && relay.players == 0)
        relay.stop()
        if let network = LANRelay.addresses().first {  // the host's own game connects over loopback
            _ = try await relay.start(on: network.ip, port: 0)
            precondition(relay.invite.contains(network.ip) && relay.localInvite.contains("=127.0.0.1:"))
            // The firewall may hold the network address back until the player allows this app.
            let answered = await LANRelay.reachable(String(relay.localInvite.dropFirst("ARMGT_LAN=".count)))
            precondition(answered)
            relay.stop()
        }
        do { _ = try await relay.start(on: "8.8.8.8"); preconditionFailure("public address") } catch {}
        let code = String(repeating: "ab", count: 16)
        let announced = LANRoom(id: "x", host: "Driver", room: "Race 1", track: "spa", laps: 3, open: false, invite: "192.168.1.5:7891:" + code)
        precondition(LANRoom(id: "x", record: announced.record) == announced)
        precondition(announced.title == "Race 1" && announced.detail == "Driver · Circuit de Spa-Francorchamps, Full Course · 3 laps")
        precondition(LANRoom(id: "x", host: "Driver", invite: "").title == "Driver’s room")
        // Rooms come from other Macs. Public, loopback and broken addresses never reach the list.
        for bad in ["8.8.8.8:7891:" + code, "127.0.0.1:7891:" + code, "192.168.1.5:80:" + code, "192.168.1.5:7891:ab", ""] {
            precondition(LANRoom(id: "x", record: LANRoom(id: "x", invite: bad).record) == nil)
        }
        let odd = LANRoom(id: "x", record: NWTXTRecord(["v": "1", "invite": announced.invite, "room": "A\nB\u{202e}", "laps": "x"]))
        precondition(odd?.room == "AB" && odd?.laps == 0 && odd?.open == true)
        precondition(LANRoom(id: "x", record: NWTXTRecord(["v": "2", "invite": announced.invite])) == nil)
        precondition(LANRelay.addresses().allSatisfy { !$0.ip.hasPrefix("127.") })
        network.lan.invite = invite
        for bad in ["8.8.8.8", "192.168", "10..1.2.3", "172.32.0.1", "100.128.0.1"] {
            network.lan.invite = invite.replacingOccurrences(of: "10.1.2.3", with: bad)
            precondition(network.environment["ARMGT_LAN"] == nil)
        }
        var local = driverSession
        let original = local.data.appendingPathComponent("saves")
        let marker = original.appendingPathComponent("test-save")
        try fm.createDirectory(at: original, withIntermediateDirectories: true)
        try Data([7]).write(to: marker)
        try local.players.add(in: local.data)
        let newRoot = local.playerData
        let second = local.players.primary!
        precondition(local.environment["ARMGT_DEBUG_SETTINGS"] == "0")
        var enabled = try DriverProfile.read(from: newRoot)
        enabled.allowDebugSettings = true
        try enabled.save(to: newRoot)
        precondition(local.environment["ARMGT_DEBUG_SETTINGS"] == nil)
        enabled.allowDebugSettings = false
        try enabled.save(to: newRoot)
        precondition(local.environment["ARMGT_DEBUG_SETTINGS"] == "0")
        precondition(driverSession.environment["ARMGT_DEBUG_SETTINGS"] == nil)
        precondition(newRoot != local.data && !fm.fileExists(atPath: newRoot.appendingPathComponent("saves").path))
        try DriverProfile(name: "New", country: "JP").save(to: newRoot)
        local.players.mode = .independent
        local.players.secondary = .original
        try local.players.save(to: local.data)
        let restored = try LocalPlayers.read(from: local.data)
        precondition(restored == local.players)
        var switched = restored
        switched.select(nil)
        precondition(switched.primary == nil && switched.secondary == .account(second))
        switched.select(second)
        precondition(switched == restored)
        let legacy = try JSONDecoder().decode(DriverProfile.self, from: Data(#"{"name":"Driver 7","country":"ES"}"#.utf8))
        precondition(legacy == profile && legacy.allowDebugSettings)
        let portrait = DriverProfile(name: "Alex", country: "GB", photo: Data([1, 2, 3]), debugSettings: true)
        try switched.add(in: tmp.appendingPathComponent("portrait"), profile: portrait)
        let saved = try DriverProfile.read(from: LocalPlayers.folder(switched.primary, in: tmp.appendingPathComponent("portrait")))
        precondition(saved == portrait)
        try testProfileRemoval(in: tmp.appendingPathComponent("remove"))
        precondition(!DriverProfile(photo: Data(count: 262145)).valid)
        precondition(local.arguments.contains(newRoot.appendingPathComponent("saves").path))
        precondition(local.arguments.contains(local.data.appendingPathComponent("shaders").path))
        precondition(local.environment["ARMGT_USER_COUNTRY"] == "JP")
        precondition(local.environment["ARMGT_USER_COUNTRY_2"] == "ES")
        precondition(local.environment["ARMGT_USER_NAME"] == "New")
        precondition(local.environment["ARMGT_USER_NAME_2"] == profile.name)
        precondition(local.environment["ARMGT_LOCAL_PADS"] == "independent")
        precondition(local.environment["ARMGT_P2_INPUT"] == nil)
        for mode in [LocalPlayers.Mode.controller, .swapped, .keyboard] {
            try local.players.setPartner(.original, mode: mode)
            try local.players.save(to: local.data)
            let saved = try LocalPlayers.read(from: local.data)
            let json = try JSONSerialization.jsonObject(with: Data(contentsOf: local.data.appendingPathComponent("players.json"))) as! [String: Any]
            precondition(json["mode"] as? String == "independent" && json["secondInput"] as? String == mode.rawValue)
            precondition(saved == local.players && local.playerData == newRoot)
            precondition(local.environment["ARMGT_LOCAL_PADS"] == "independent")
            precondition(local.environment["ARMGT_P2_INPUT"] == mode.rawValue)
            precondition(local.environment["ARMGT_USER_COUNTRY_2"] == "ES")
            do { try local.players.setPartner(.account(second), mode: mode); fatalError("P1 duplicated") }
            catch is LaunchError {}
        }
        var pair = restored
        let partnerRoot = tmp.appendingPathComponent("two-player")
        try pair.add(in: partnerRoot, profile: DriverProfile(name: "New P2"), forPartner: .keyboard)
        precondition(pair.primary == second && pair.secondary == .account(pair.accounts.last!) && pair.mode == .keyboard)
        try pair.setPartner(.guest, mode: .solo)
        precondition(pair.primary == second && pair.secondary == .guest && pair.mode == .solo)
        local.players.primary = nil
        local.players.secondary = .account(second)
        local.players.mode = .mirror
        precondition(local.arguments.contains(original.path))
        precondition(local.environment["ARMGT_USER_NAME_2"] == "New")
        precondition(local.environment["ARMGT_LOCAL_PADS"] == "mirror" && local.environment["ARMGT_P2_INPUT"] == nil)
        var direct = session(.direct, .direct)
        direct.players = local.players
        precondition(direct.environment["ARMGT_LOCAL_PADS"] == nil)
        local.players.mode = .solo
        precondition(local.environment["ARMGT_USER_NAME_2"] == nil && local.environment["ARMGT_LOCAL_PADS"] == nil)
        local.players.primary = second
        do { try local.players.save(to: local.data); fatalError("duplicate account") } catch {}
        local.players.secondary = .guest
        let link = newRoot.appendingPathComponent("saves")
        try fm.createSymbolicLink(at: link, withDestinationURL: original)
        do { try local.players.save(to: local.data); fatalError("aliased saves") } catch {}
        try fm.removeItem(at: link)
        try fm.removeItem(at: newRoot.appendingPathComponent("driver.json"))
        do { try local.players.save(to: local.data); fatalError("missing driver") } catch {}
        let contents = try Data(contentsOf: marker)
        precondition(contents == Data([7]))
        try fm.removeItem(at: local.data.appendingPathComponent("players.json"))
        try fm.removeItem(at: marker)
        try DriverProfile(country: "ES").save(to: driverSession.data)
        precondition(driverSession.environment["ARMGT_USER_COUNTRY"] == "ES")
        precondition(driverSession.environment["ARMGT_USER_NAME"] == nil)
        try DriverProfile().save(to: driverSession.data)
        precondition(driverSession.environment["ARMGT_USER_COUNTRY"] == nil)
        precondition(driverSession.environment["ARMGT_USER_NAME"] == nil)
        if !integration {
            precondition(session(.main, .main).inputError != nil)
            try file("game/sce_sys/param.sfo")
            try file("game/elf/eboot.bin")
            try file("stage/armgt-game")
            try file("stage/runtime/libarmgt_runtime.dylib")
            try file("main/daemon/armGT Renderer.app/Contents/MacOS/armgt-daemon", "[armgt-shader-delay]")
            try file("direct/daemon/armGT Renderer.app/Contents/MacOS/armgt-daemon", "[armgt-direct-only]")
            precondition(session(.main, .main).inputError != nil) // Missing stage image.
            try file("stage/image-1-0.bin")
            try file("repo/local/native-cpu-tools/venv/bin/python")
            try file("repo/local/native-cpu-build/cpu-arm64/armgt-recompile")
            try file("repo/cpu-arm64/jit_one.py")
        }
        precondition(session(.main, .main, tools: tmp.path).inputError != nil)
        precondition(session(.main, .main, optional: tmp.path + "/offline").inputError != nil)
        let picked = try Session.gameFolder(from: URL(fileURLWithPath: game + "/sce_sys/param.sfo"))
        precondition(picked.path == game)
        do { _ = try Session.gameFolder(from: tmp.appendingPathComponent("GAME.PKG")); fatalError("accepted package") }
        catch let error as LaunchError { precondition(error.message.contains(".pkg")) }

        let cache = ShaderCache(root: tmp.appendingPathComponent("test data"))
        let empty = try cache.measure()
        precondition(empty.files == 0 && empty.bytes == 0)
        for path in ["main/saves/save.bin", "main/renderer.log", "main/jit/function.dylib", "direct/shaders/armgt_spirv_msl_v1.bin", "main/shaders/personal.bin"] {
            try file("test data/" + path, "keep")
        }
        let stores = ["armgt_gcn_stages_0a1bcdef.bin", "armgt_spirv_msl_v2.bin", "armgt_msl_warm_v1.bin",
                      "armgt_spirv_msl_v2.bin.idx", "armgt_gcn_stages_0a1bcdef.bin.idx",
                      "armgt_metal_pipeline_archives_v2/\(UUID().uuidString).bin", "armgt_pso_v1/block-12.metalarc",
                      "armgt_metallib_31_safe_v1/\(String(repeating: "b", count: 64)).metallib"]
        for name in stores { try file("test data/main/shaders/" + name, String(repeating: "x", count: 16384)) }
        let save = cache.root.appendingPathComponent("main/saves/save.bin")
        let linked = cache.directory.appendingPathComponent("armgt_spirv_msl_v1.bin")
        try fm.createSymbolicLink(at: linked, withDestinationURL: save)
        var progress = ShaderProgress()
        func event(_ count: Int) -> ShaderEvent {
            ShaderEvent(state: "preparing", message: "Working", total: 100, ready: count, compiled: count,
                        failed: 0, pipelines_total: 0, pipelines_ready: 0, pipelines_skipped: 0)
        }
        progress.update(event(10), now: 1)
        progress.update(event(50), now: 5)
        precondition(progress.fraction == 0.5 && progress.detail.contains("~5s"))
        progress.update(ShaderEvent(state: "preparing", message: "Pipelines", total: 100, ready: 100,
                                    compiled: 90, failed: 0, pipelines_total: 4, pipelines_ready: 2, pipelines_skipped: 1))
        precondition(progress.fraction == 0.75 && !progress.detail.contains("left"))
        precondition(progress.summary(status: 130, stopped: false).contains("cancelled"))
        let initial = try cache.measure()
        precondition(initial.libraries == 1 && initial.blocks == 1)
        precondition(initial.files == stores.count && initial.bytes > 0)
        let locks = fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Caches/armGT")
        try fm.createDirectory(at: locks, withIntermediateDirectories: true)
        let lock = open(locks.appendingPathComponent("launch.lock").path, O_WRONLY | O_CREAT | O_NOFOLLOW, 0o600)
        precondition(lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) == 0, "Run tests with armGT sessions closed")
        do { try cache.clear(); fatalError("cleared a running session’s files") } catch is LaunchError {}
        close(lock)
        let unchanged = try cache.measure()
        precondition(unchanged.files == stores.count)
        try cache.clear()
        let cleared = try cache.measure()
        precondition(cleared.files == 0 && cleared.bytes == 0)
        for path in ["main/saves/save.bin", "main/renderer.log", "main/jit/function.dylib", "direct/shaders/armgt_spirv_msl_v1.bin", "main/shaders/personal.bin"] {
            let value = try String(contentsOf: cache.root.appendingPathComponent(path), encoding: .utf8)
            precondition(value == "keep")
        }
        precondition(fm.fileExists(atPath: linked.path))
        let otherRoot = tmp.appendingPathComponent("other data")
        try fm.createSymbolicLink(at: otherRoot, withDestinationURL: cache.root)
        do { try ShaderCache(root: otherRoot).clear(); fatalError("followed symlink") } catch is LaunchError {}
        print("Import, shader size, session lock and selective cache clearing passed")
        // Package installs through a stand-in tool that speaks PkgTool.Core's output format.
        let fake = tmp.appendingPathComponent("fake-pkgtool")
        try Data(#"""
        #!/bin/bash
        verb=$1; shift
        if [[ $1 == --passcode ]]; then
          if [[ $2 != AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA ]]; then
            echo "System.Security.Cryptography.CryptographicException: Padding is invalid and cannot be removed."; exit 134
          fi
          shift 2
        fi
        pkg=$1; tag=$(basename "$pkg")
        [[ $tag == slow* ]] && sleep 5
        if [[ $verb == pkg_listentries ]]; then
          echo "Offset      Size      Flags      Index Enc? Name"
          i=0
          while IFS=$'\t' read -r size name; do
            if [[ $name == ENTRY:* ]]; then printf '0x1000      0x%X      00000000   %s          %s\n' "$size" "$i" "${name#ENTRY:}"; fi
            i=$((i+1))
          done < "$pkg"
          printf '0x2800      0x100     E0000000   99    3    IMAGE_KEY\n'
          exit 0
        fi
        if [[ $verb == pkg_extractentry ]]; then
          size=$(sed -n "$(( $2 + 1 ))p" "$pkg" | cut -f1)
          yes "$tag" | head -c "$size" > "$3"; exit 0
        fi
        total=0; n=0
        while IFS=$'\t' read -r size name; do
          [[ $name == ENTRY:* ]] && continue
          if [[ $verb == pkg_list ]]; then printf '%s\t%s\n' "$size" "$name"
          else
            rel=${name#/uroot/}; out="$2/$rel"
            if [[ -f $out && $(stat -f %z "$out") == "$size" ]]; then total=$((total+size)); continue; fi
            mkdir -p "$(dirname "$out")"
            yes "$tag" | head -c "$size" > "$out.partial"; mv "$out.partial" "$out"
            total=$((total+size)); printf 'PROGRESS\t%s\tTOTAL\t%s\n' "$total" "$name"
          fi
          n=$((n+1))
        done < "$pkg"
        [[ $verb == pkg_list ]] && printf 'TOTAL\t%s files\t%s bytes\n' "$n" "$(awk -F'\t' '$2 !~ /^ENTRY:/ {s+=$1} END{print s+0}' "$pkg")"
        exit 0
        """#.utf8).write(to: fake)
        try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: fake.path)
        // PROGRESS carries the running and total byte counts; fill in the total per package.
        func package(_ name: String, _ files: [(Int, String)]) throws -> URL {
            let url = tmp.appendingPathComponent("pkgs/" + name)
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(files.map { "\($0.0)\t\($0.1)\n" }.joined().utf8).write(to: url)
            let total = files.filter { !$0.1.hasPrefix("ENTRY:") }.reduce(0) { $0 + $1.0 }
            var script = try String(contentsOf: fake, encoding: .utf8)
            script = script.replacingOccurrences(of: "\\tTOTAL\\t", with: "\\t\(total)\\t")
            try Data(script.utf8).write(to: tmp.appendingPathComponent("tool-" + name))
            try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: tmp.appendingPathComponent("tool-" + name).path)
            return url
        }
        func importer(_ pkg: URL, _ code: String = "") -> PackageImport {
            PackageImport(tool: tmp.appendingPathComponent("tool-" + pkg.lastPathComponent), package: pkg, passcode: code)
        }
        precondition(PackageImport.toolError("") != nil && PackageImport.toolError(fake.path) == nil)
        precondition(PackageImport.passcodeError("") == nil && PackageImport.passcodeError(String(repeating: "A", count: 32)) == nil)
        precondition(PackageImport.passcodeError("short") != nil && PackageImport.passcodeError(String(repeating: "/", count: 32)) != nil)
        let baseFiles = [(10, "ENTRY:PARAM_SFO"), (100, "/uroot/eboot.bin"), (50, "/uroot/data/a.bin"), (0, "/uroot/data/empty.bin"), (7, "ENTRY:ICON0_PNG"), (5, "ENTRY:LICENSE_DAT")]
        let basePkg = try package("BASE.pkg", baseFiles)
        let listing = try await importer(basePkg).list()
        precondition(listing.game && listing.bytes == 167 && listing.entries.count == 3 && listing.sys.count == 2)
        let gameDir = tmp.appendingPathComponent("installed/BASE")
        try importer(basePkg).claim(gameDir)
        let seen = ProgressBox()
        try await importer(basePkg).extract(listing, into: gameDir) { seen.set($0) }
        precondition(seen.last.done == 150 && seen.last.total == 150 && seen.last.fraction == 1)
        precondition(PackageImport.size(gameDir.appendingPathComponent("sce_sys/param.sfo")) == 10)
        precondition(PackageImport.size(gameDir.appendingPathComponent("sce_sys/icon0.png")) == 7)
        precondition(PackageImport.remaining(listing, in: gameDir) == 0)
        let pickedGame = try Session.gameFolder(from: gameDir)
        precondition(pickedGame.path == gameDir.path)
        // An interrupted install resumes; another package can't take over the folder.
        try fm.removeItem(at: gameDir.appendingPathComponent("data/a.bin"))
        precondition(PackageImport.remaining(listing, in: gameDir) == 50)
        try importer(basePkg).claim(gameDir)
        try await importer(basePkg).extract(listing, into: gameDir) { _ in }
        precondition(PackageImport.remaining(listing, in: gameDir) == 0)
        let otherPkg = try package("OTHER.pkg", baseFiles)
        do { try importer(otherPkg).claim(gameDir); fatalError("mixed two packages") } catch is LaunchError {}
        // Updates replace same-size files, keep the rest and leave no staging folder behind.
        let updatePkg = try package("PATCH.pkg", [(12, "ENTRY:PARAM_SFO"), (100, "/uroot/eboot.bin")])
        let updateListing = try await importer(updatePkg).list()
        let staging = tmp.appendingPathComponent("installed/.BASE update PATCH")
        try importer(updatePkg).claim(staging)
        try await importer(updatePkg).extract(updateListing, into: staging) { _ in }
        try PackageImport.merge(updateListing, from: staging, into: gameDir)
        let eboot = try String(contentsOf: gameDir.appendingPathComponent("eboot.bin"), encoding: .utf8)
        precondition(eboot.hasPrefix("PATCH.pkg") && PackageImport.size(gameDir.appendingPathComponent("sce_sys/param.sfo")) == 12)
        precondition(PackageImport.size(gameDir.appendingPathComponent("data/a.bin")) == 50 && !fm.fileExists(atPath: staging.path))
        let addon = try package("ADDON.pkg", [(4, "/uroot/data/extra.bin")])
        let addonListing = try await importer(addon).list()
        precondition(!addonListing.game)
        // Unsafe paths, wrong passcodes and cancellation.
        let evil = try package("EVIL.pkg", [(1, "ENTRY:PARAM_SFO"), (1, "/uroot/../../escape")])
        do { _ = try await importer(evil).list(); fatalError("accepted unsafe path") } catch let e as LaunchError { precondition(e.message.contains("unsafe")) }
        do { _ = try await importer(basePkg, String(repeating: "B", count: 32)).list(); fatalError("wrong passcode") }
        catch let e as LaunchError { precondition(e.message.contains("decrypted")) }
        let unlocked = try await importer(basePkg, String(repeating: "A", count: 32)).list()
        precondition(unlocked.bytes == 167)
        let slow = try package("slow.pkg", baseFiles)
        let started = Date()
        let pending = Task { try await importer(slow).list() }
        try await Task.sleep(for: .milliseconds(300))
        pending.cancel()
        do { _ = try await pending.value; fatalError("not cancelled") } catch is CancellationError {}
        precondition(Date().timeIntervalSince(started) < 3, "cancel didn't stop the tool")
        print("Package listing, install, resume, update, passcode and cancel checks passed")
        // Trusting a renderer clears the download flag inside its bundle only.
        let bundle = tmp.appendingPathComponent("Downloaded Renderer.app")
        let inner = bundle.appendingPathComponent("Contents/MacOS/armgt-daemon")
        let neighbor = tmp.appendingPathComponent("neighbor.bin")
        try file("Downloaded Renderer.app/Contents/MacOS/armgt-daemon")
        try file("neighbor.bin")
        let flag = Array("0081;00000000;Safari;".utf8)
        for url in [bundle, inner, neighbor] {
            precondition(setxattr(url.path, "com.apple.quarantine", flag, flag.count, 0, 0) == 0)
        }
        Session.clearQuarantine(bundle.path)
        for url in [bundle, inner] { precondition(getxattr(url.path, "com.apple.quarantine", nil, 0, 0, 0) < 0) }
        precondition(getxattr(neighbor.path, "com.apple.quarantine", nil, 0, 0, 0) > 0)
        print("Quarantine clearing checks passed")
        // Graphics options reach the renderer as its own flags.
        precondition(GraphicsOptions().arguments == ["--fullscreen", "--width", "1920", "--height", "1080", "--metalfx", "off"])
        let fx = GraphicsOptions(width: 3840, height: 2160, upscaler: .temporal, frameGeneration: true).arguments
        precondition(fx.contains("3840") && fx.contains("2160") && fx.contains("temporal"))
        precondition(fx.contains("--metalfx-frame-interp") == GraphicsOptions.frameGenerationAvailable)
        precondition(OutputResolution.display.size(screenPixels: CGSize(width: 3456, height: 2234)) == (3456, 1944))
        precondition(OutputResolution.display.size(screenPixels: CGSize(width: 5120, height: 2160)) == (3840, 2160))
        precondition(OutputResolution.display.size(screenPixels: nil) == (1920, 1080))
        precondition(ProGraphics.off.environment.isEmpty && ProGraphics.allCases.map(\.rawValue) == [0, 1080, 1440, 1800])
        var pro = session(.main, .main, tools: checkout, optional: tmp.path)
        precondition(pro.environment["ARMGT_PS4_PRO"] == nil && pro.environment["ARMGT_PS4_PRO_LINES"] == nil)
        pro.graphics.pro = .qhdPlus
        precondition(pro.environment["ARMGT_PS4_PRO"] == "2" && pro.environment["ARMGT_PS4_PRO_LINES"] == "1800")
        pro.players.mode = .mirror
        precondition(!pro.usesProGraphics && pro.environment["ARMGT_PS4_PRO"] == nil)
        var proDirect = session(.direct, .direct, tools: checkout, optional: tmp.path)
        proDirect.graphics.pro = .qhd
        precondition(proDirect.environment["ARMGT_PS4_PRO"] == nil)
        print("Graphics option checks passed")
        let configured = session(.main, .main, tools: checkout, optional: tmp.path)
        precondition(configured.inputError == nil && configured.environment["ARMGT_JIT_SCRIPT"] == configured.jitScript)
        precondition(configured.arguments.contains("--fonts-dir") && configured.arguments.contains("--sys-modules-dir"))
        for mode in Renderer.allCases {
            let config = session(mode, mode)
            precondition(config.inputError == nil)
            var updating = config
            precondition(!updating.arguments.contains("--update-runtime"))
            updating.updateRuntime = true
            precondition(updating.arguments.contains("--update-runtime"))
            precondition(updating.arguments[updating.arguments.firstIndex(of: "--join-functions")! + 1] == "off")
            precondition(updating.environment["ARMGT_PROGRESS_FILE"] == nil)
            updating.joinFunctions = true
            let join = updating.arguments.firstIndex(of: "--join-functions")!
            precondition(updating.arguments[join + 1] == "on")
            precondition(updating.environment["ARMGT_PROGRESS_FILE"] == updating.progressFile.path)
            precondition(!config.arguments.contains("--join-functions"))
            var strict = config
            strict.waitForShaders = true
            precondition(strict.arguments.contains("--no-async-shaders") == (mode == .main))
            precondition(strict.arguments.contains("--async-shaders") == (mode == .direct))
            precondition(strict.environment["ARMGT_METAL_COMPILE_THREADS"] == "6")
            if mode == .main {
                for key in ["ARMGT_METAL_ASYNC_SHADER_THREADS", "ARMGT_ASYNC_VISIBLE_PRIORITY",
                            "ARMGT_ASYNC_COMPILE_QOS", "ARMGT_RASTER_DEMAND_COMPILE"] {
                    precondition(strict.environment[key] == nil)
                }
                precondition(strict.environment["ARMGT_LEARN_PIPELINES"] == "1")
                precondition(strict.arguments.contains("--user-dir"))
            }
            precondition(config.arguments.contains("--shared-memory-limit-mib") && config.arguments.contains("12397"))
            let server = LANServer(room: "Race 1", folder: tmp.appendingPathComponent("server"))
            let hosted = config.arguments(for: server)
            precondition(hosted.contains("--server") && hosted.contains("Race 1") && !hosted.contains("--fullscreen"))
            precondition(!hosted.contains(config.playerData.appendingPathComponent("saves").path))
            precondition(server.state == .starting && !server.visible)
            precondition(Track.all.count == 123 && Set(Track.all.map(\.id)).count == 123 && Track.all.allSatisfy { !$0.title.isEmpty })
            precondition(Track.name("suzuka_east") == "Suzuka Circuit, East Course" && Track.name("tsukuba") == "Tsukuba Circuit")
            // Rebuilding a stage
            do {
                let place = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
                defer { try? fm.removeItem(at: place) }
                let old = place.appendingPathComponent("stages/aot-stage"), tools = GameTools(resources: URL(fileURLWithPath: "/App/Contents/Resources"),
                    compiler: URL(fileURLWithPath: "/App/Contents/Helpers/armgt-recompile"), python: "/usr/bin/python3")
                try fm.createDirectory(at: old.appendingPathComponent("runtime"), withIntermediateDirectories: true)
                precondition(StageBuild.version(of: old.path) == 1 && StageBuild.version(of: "/nowhere") == 1)
                try Data("2\n".utf8).write(to: old.appendingPathComponent("runtime/armgt-code.txt"))
                precondition(StageBuild.version(of: old.path) == 2)
                let first = StageBuild.folder(beside: old.path, version: "0.3.13")
                precondition(first.lastPathComponent == "aot-stage-0.3.13" && first.deletingLastPathComponent().lastPathComponent == "stages")
                try fm.createDirectory(at: first, withIntermediateDirectories: true)
                let second = StageBuild.folder(beside: first.path, version: "0.3.13")
                precondition(second.lastPathComponent == "aot-stage-0.3.13 2")
                try fm.createDirectory(at: second, withIntermediateDirectories: true)
                precondition(StageBuild.folder(beside: second.path, version: "0.3.14").lastPathComponent == "aot-stage-0.3.14")
                let args = StageBuild.arguments(tools, stage: old.path, game: "/Game", folder: first, build: "18")
                precondition(args.prefix(4) == ["-E", "-s", "-B", "-u"] && args.contains("/Game/elf") && args.suffix(4) == ["--build", "18", "--old", old.path])
                precondition(!StageBuild.arguments(tools, stage: "", game: "/Game", folder: first, build: "18").contains("--old"))
                var build = StageBuild(now: 100)
                build.read("PROGRESS 500 Translating the game’s code…"); build.read("PROGRESS 400 Late"); build.read("[armGT stage] noise"); build.read("PROGRESS x y")
                precondition(build.permille == 500 && build.phase == "Late" && build.failure == nil && build.remaining(now: 700) == "About 10 minutes left")
                build.read("ERROR Not enough space"); precondition(build.failure == "Not enough space")
                precondition(StageBuild(now: 0).remaining(now: 60) == nil)
            }
            // Keyboard controls
            do {
                precondition(KeyMap(rawValue: KeyMap.standard.rawValue) == .standard && KeyMap(rawValue: KeyMap.wasd.rawValue) == .wasd && KeyMap.standard != .wasd)
                precondition(KeyMap.standard[.r2] == [20, 15, 56] && KeyMap.wasd[.r2] == [13] && KeyMap.wasd[.l2] == [1])
                for preset in [KeyMap.standard, .wasd] {
                    let codes = KeyMap.Action.allCases.flatMap { preset[$0] }
                    precondition(Set(codes).count == codes.count && codes.allSatisfy { KeyMap.usable($0) == $0 })
                }
                precondition(KeyMap(rawValue: "r2") == nil && KeyMap(rawValue: "r2=x") == nil && KeyMap(rawValue: "r2=128") == nil)
                var map = KeyMap.standard
                precondition(map.set(49, for: .r2) == .cross && map[.r2] == [49] && map[.cross] == [36, 76, 6, 40])
                precondition(map.set(49, for: .r2) == nil)
                map.clear(.r2); precondition(map[.r2].isEmpty)
                precondition(KeyMap.usable(60) == 56 && KeyMap.usable(55) == nil)
                var own = config
                precondition(own.environment["ARMGT_KEYS"] == nil)
                own.keys = KeyMap.wasd.rawValue
                precondition(own.environment["ARMGT_KEYS"] == (own.renderer == .main ? own.keys : nil))
            }
            // Tools the player has to install first
            do {
                let place = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
                defer { try? fm.removeItem(at: place) }
                let library = place.appendingPathComponent("libfreetype.dylib").path
                for bin in ["CLT/usr/bin", "Xcode/Toolchains/XcodeDefault.xctoolchain/usr/bin"] {
                    let folder = place.appendingPathComponent(bin)
                    try fm.createDirectory(at: folder, withIntermediateDirectories: true)
                    precondition(fm.createFile(atPath: folder.appendingPathComponent("clang++").path, contents: Data(), attributes: [.posixPermissions: 0o755]))
                }
                precondition(MissingTool.find(developer: nil, freeType: library) == [.commandLineTools, .freeType])
                precondition(MissingTool.find(developer: place.path, freeType: library) == [.commandLineTools, .freeType])
                try Data().write(to: URL(fileURLWithPath: library))
                precondition(MissingTool.find(developer: nil, freeType: library) == [.commandLineTools])
                for name in ["CLT", "Xcode"] { precondition(MissingTool.find(developer: place.appendingPathComponent(name).path, freeType: library).isEmpty) }
                precondition(MissingTool.message([.commandLineTools, .freeType]).contains("command line tools and FreeType first"))
            }
            print("Stage rebuild checks passed")
            precondition(LANServer.typed("  Café’s <Cup> — très long name") == "Cafe's Cup  tre" && LANServer.typed("%\n") == "")
            var race = RaceSetup(track: "spa", laps: 12, damage: .none, tireWear: 3, fuel: 0, hour: 9)
            precondition(race.valid && RaceSetup().valid)
            for line in [#"Track CourseLabel "spa""#, "Track Hour 9", "Race RaceLimitLaps 12", "Race EnableDamage false",
                         "Race ConsumeTire 3.0", "Race ConsumeFuel 0.0"] { precondition(race.lines.contains(line + "\n")) }
            race.track = "nowhere"; precondition(!race.valid)
            race.track = "spa"; race.laps = 0; precondition(!race.valid)
            precondition(LANServer.Phase(step: 140) == .preparing && LANServer.Phase(step: 141) == .practice &&
                         LANServer.Phase(step: 173) == .starting && LANServer.Phase(step: 182) == .racing)
            for room in ["armGT1", "Sunday Cup #2", "Tom's Room!", String(repeating: "x", count: 15)] { precondition(LANServer.valid(room)) }
            for room in ["", " Race", "Race ", "a%s", "Café", "armGT1\n", String(repeating: "x", count: 16)] { precondition(!LANServer.valid(room)) }
            precondition(SharedMemory.choices(physical: 19_327_352_832) == [11, 12, 13, 14, 15, 16, 0])
            precondition(SharedMemory.choices(physical: 8_589_934_592) == [11, 12, 13, 0] && SharedMemory.mib(0) == 0)
            let values = config.arguments
            precondition(values.contains("--async-shaders") && !values.contains("--no-async-shaders"))
            for flag in ["--stage-cache-mib", "--min-free-space-mib", "--memory-limit-mib", "--memory-limit-only"] {
                precondition(!values.contains(flag))
            }
            precondition(values.contains("--fullscreen") && values.contains("1920") && values.contains("1080"))
            precondition(values.contains(game) && values.contains(stage) && values.contains(config.daemon))
            precondition(values.contains("--no-shader-cache") == (mode == .direct))
            precondition(values.contains("--user-dir") == (mode == .main))
            precondition(values.contains("--metal-hud") == (mode == .main))
            precondition(!values.contains("--fonts-dir") && !values.contains("--sys-modules-dir"))
            precondition(config.environment["ARMGT_JIT_CACHE_DIR"]?.hasPrefix(config.data.path + "/jit/") == true)
            precondition(config.environment["ARMGT_JIT_PYTHON"] == "/usr/bin/false")
            var bundled = config
            bundled.tools = GameTools(resources: URL(fileURLWithPath: "/App/Contents/Resources"), compiler: URL(fileURLWithPath: "/App/Contents/Helpers/armgt-recompile"), python: "/usr/bin/python3")
            precondition(bundled.environment["ARMGT_JIT_SCRIPT"] == "/App/Contents/Resources/cpu/jit_one.py" && bundled.environment["PYTHONDONTWRITEBYTECODE"] == "1")
            precondition(bundled.environment["ARMGT_MODULE_SCRIPT"] == "/App/Contents/Resources/cpu/prx_module.py" && bundled.environment["ARMGT_MODULE_COMPILER"] == "/App/Contents/Helpers/armgt-recompile")
            precondition(bundled.environment["ARMGT_RECOMPILER"] == "/App/Contents/Helpers/armgt-recompile" && bundled.environment["ARMGT_JIT_PYTHON"] == "/usr/bin/python3")
            precondition(config.environment["ARMGT_METAL_COMPILE_THREADS"] == "6")
            precondition(config.environment["ARMGT_METAL_ASYNC_SHADER_THREADS"] == "6")
            for flag in ["ARMGT_LEARN_PIPELINES", "ARMGT_LIVE_CATALOG_ARCHIVE", "ARMGT_RASTER_DEMAND_COMPILE",
                         "ARMGT_ARCHIVE_BUDGETED", "ARMGT_ASYNC_VISIBLE_PRIORITY"] {
                precondition(config.environment[flag] == (mode == .main ? "1" : nil))
            }
            precondition(config.environment["ARMGT_RASTER_SHORT_JOBS"] == (mode == .main ? "3" : nil))
            let other = session(mode, mode == .main ? .direct : .main)
            do { try other.checkRenderer(); fatalError("accepted wrong renderer") } catch is LaunchError {}
            if mode == .direct {
                guard #available(macOS 27.2, *) else { continue }
            }
            try config.checkRenderer()
            if integration {
                let proc = Process()
                proc.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
                proc.arguments = ["-E", "-s", "-B", build + "/armGT.app/Contents/Resources/launch_gt7_armgt.py", "--preflight"] + values
                proc.environment = config.environment
                try proc.run()
                proc.waitUntilExit()
                precondition(proc.terminationStatus == 0)
            }
            print("\(mode.rawValue) session checks passed")
        }
    }
}

final class ProgressBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value = PackageImport.Progress()
    func set(_ p: PackageImport.Progress) { lock.withLock { value = p } }
    var last: PackageImport.Progress { lock.withLock { value } }
}
