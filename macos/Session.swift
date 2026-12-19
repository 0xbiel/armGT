import Foundation

enum Renderer: String, CaseIterable {
    case main = "shadGT"
    case direct = "Direct"
    var folder: String { self == .main ? "main" : "direct" }
}

struct Session {
    let game, stage, daemon, fonts, modules, checkout: String
    let renderer: Renderer
    let hud: Bool
    let workers: Int
    let data: URL
    static let fm = FileManager.default

    static func folder(_ path: String) -> Bool {
        var dir: ObjCBool = false
        return path.hasPrefix("/") && fm.fileExists(atPath: path, isDirectory: &dir) && dir.boolValue
    }

    static func executable(_ path: String) -> Bool {
        path.hasPrefix("/") && !folder(path) && fm.isExecutableFile(atPath: path)
    }

    /// Downloaded files carry macOS's quarantine flag. Once the player trusts the selected
    /// renderer, clear it there so Launch Services can start it without another prompt.
    static func clearQuarantine(_ path: String) {
        guard path.hasPrefix("/"), fm.fileExists(atPath: path) else { return }
        removexattr(path, "com.apple.quarantine", XATTR_NOFOLLOW)
        guard folder(path), let items = fm.enumerator(atPath: path) else { return }
        for case let item as String in items {
            removexattr(path + "/" + item, "com.apple.quarantine", XATTR_NOFOLLOW)
        }
    }

    var daemonBinary: String {
        daemon.hasSuffix(".app") ? daemon + "/Contents/MacOS/armgt-daemon" : daemon
    }

    var python: String { checkout + "/local/native-cpu-tools/venv/bin/python" }
    var jitScript: String { checkout + "/cpu-arm64/jit_one.py" }
    var compiler: String {
        let current = checkout + "/local/native-cpu-build/cpu-arm64/armgt-recompile"
        return Self.executable(current) ? current : checkout + "/local/native-cpu-tools/armgt-build/cpu-arm64/armgt-recompile"
    }

    static func readable(_ path: String) -> Bool {
        !folder(path) && fm.isReadableFile(atPath: path)
    }

    static func gameFolder(from input: URL) throws -> URL {
        let url = input.standardizedFileURL
        if url.pathExtension.lowercased() == "pkg" {
            throw LaunchError("This is a PS4 .pkg. Install it with Install Game under Game files, or choose the extracted folder containing sce_sys/param.sfo.")
        }
        var folder = url
        if folder.lastPathComponent == "param.sfo" { folder.deleteLastPathComponent() }
        if ["sce_sys", "elf"].contains(folder.lastPathComponent) { folder.deleteLastPathComponent() }
        guard Self.readable(folder.appendingPathComponent("sce_sys/param.sfo").path) else {
            throw LaunchError("Select your extracted game folder or its sce_sys/param.sfo file.")
        }
        return folder
    }

    var inputError: String? {
        guard Self.folder(game), Self.folder(game + "/sce_sys"), Self.readable(game + "/sce_sys/param.sfo") else {
            return "Choose the extracted game folder containing sce_sys/param.sfo."
        }
        guard Self.folder(stage), Self.executable(stage + "/armgt-game"),
              Self.readable(stage + "/runtime/libarmgt_runtime.dylib"),
              Self.readable(stage + "/image-1-0.bin") else {
            return "Choose a native stage with armgt-game, image files and runtime/."
        }
        guard Self.executable(daemonBinary), URL(fileURLWithPath: daemonBinary).lastPathComponent == "armgt-daemon" else {
            return "Choose the \(renderer.rawValue) renderer app or armgt-daemon executable."
        }
        if !checkout.isEmpty {
            guard Self.folder(checkout), Self.executable(python), Self.readable(jitScript), Self.executable(compiler) else {
                return "Choose the armGT source folder used to prepare the stage, or clear Compiler checkout."
            }
            guard Self.readable(game + "/elf/eboot.bin") else { return "On-demand compilation needs elf/eboot.bin inside the game folder." }
        }
        if !fonts.isEmpty && !Self.folder(fonts) { return "Reconnect or clear the optional fonts folder." }
        if !modules.isEmpty && !Self.folder(modules) { return "Reconnect or clear the optional modules folder." }
        return nil
    }

    func checkRenderer() throws {
        let bytes = try Data(contentsOf: URL(fileURLWithPath: daemonBinary), options: .mappedIfSafe)
        let direct = bytes.range(of: Data("[armgt-direct-only]".utf8)) != nil
        guard bytes.range(of: Data("[armgt-shader-delay]".utf8)) != nil || direct else {
            throw LaunchError("This does not look like a supported armGT renderer. Choose armGT Renderer.app from your build.")
        }
        if direct != (renderer == .direct) {
            throw LaunchError("This renderer doesn’t match \(renderer.rawValue). Switch renderer or choose the matching build.")
        }
        if direct {
            guard #available(macOS 27.2, *) else { throw LaunchError("Direct requires macOS 27.2 or newer.") }
        }
    }

    var arguments: [String] {
        var args = ["--stage", stage, "--app0", game, daemon.hasSuffix(".app") ? "--daemon-app" : "--daemon-bin", daemon,
                    "--guest-data", data.appendingPathComponent("saves").path,
                    "--daemon-log", data.appendingPathComponent("renderer.log").path,
                    "--fullscreen", "--width", "1920", "--height", "1080", "--metalfx", "off",
                    "--async-shaders", "--duration", "0", "--startup-timeout", "240"]
        if renderer == .main { args += ["--user-dir", data.appendingPathComponent("shaders").path] }
        else { args += ["--no-shader-cache"] }
        if hud { args += ["--metal-hud"] }
        if !fonts.isEmpty { args += ["--fonts-dir", fonts] }
        if !modules.isEmpty { args += ["--sys-modules-dir", modules] }
        return args
    }

    var environment: [String: String] {
        var env = ProcessInfo.processInfo.environment.filter { !$0.key.hasPrefix("ARMGT_") && !$0.key.hasPrefix("PYTHON") }
        env["ARMGT_METAL_COMPILE_THREADS"] = String(workers)
        env["ARMGT_METAL_ASYNC_SHADER_THREADS"] = String(workers)
        env["ARMGT_ASYNC_COMPILE_QOS"] = "utility"
        env["TMPDIR"] = data.appendingPathComponent("tmp").path
        // Keep newly compiled code out of the original stage. Separate builds by file identity.
        var info = stat()
        if stat(stage + "/armgt-game", &info) == 0 {
            let key = "\(info.st_dev)-\(info.st_ino)-\(info.st_mtimespec.tv_sec)-\(info.st_mtimespec.tv_nsec)"
            env["ARMGT_JIT_CACHE_DIR"] = data.appendingPathComponent("jit/" + key).path
        }
        // Never discover executable helpers by walking up from an unzipped app.
        if !checkout.isEmpty {
            env["ARMGT_JIT_PYTHON"] = python
            env["ARMGT_JIT_SCRIPT"] = jitScript
            env["ARMGT_RECOMPILER"] = compiler
        } else {
            // Disable the runtime's relative-path lookup in the writable data folder.
            env["ARMGT_JIT_PYTHON"] = "/usr/bin/false"
        }
        return env
    }
}

struct LaunchError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}
