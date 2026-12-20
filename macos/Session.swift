import Foundation

enum Renderer: String, CaseIterable {
    case main = "shadGT"
    case direct = "Direct"
    var folder: String { self == .main ? "main" : "direct" }
}

/// Pixel size of the image the renderer presents. GT7 draws at 1920 × 1080, so larger
/// sizes are filled by the upscaler (or plain scaling when upscaling is off).
enum OutputResolution: String, CaseIterable, Identifiable {
    case hd720 = "720p", hd1080 = "1080p", qhd = "1440p", uhd = "4K", display = "Display"
    var id: String { rawValue }
    var label: String {
        switch self {
        case .hd720: "1280 × 720"
        case .hd1080: "1920 × 1080"
        case .qhd: "2560 × 1440"
        case .uhd: "3840 × 2160"
        case .display: "Match display"
        }
    }
    /// `display` is the largest 16:9 size that fits the screen's pixels.
    func size(screenPixels: CGSize?) -> (width: Int, height: Int) {
        switch self {
        case .hd720: return (1280, 720)
        case .hd1080: return (1920, 1080)
        case .qhd: return (2560, 1440)
        case .uhd: return (3840, 2160)
        case .display:
            guard let px = screenPixels, px.width >= 640, px.height >= 360 else { return (1920, 1080) }
            let width = min(px.width, px.height * 16 / 9)
            let w = Int(width) & ~15
            return (w, w * 9 / 16 & ~1)
        }
    }
}

/// MetalFX modes; the raw values are the renderer's `--metalfx` arguments.
enum Upscaler: String, CaseIterable, Identifiable {
    case off, spatial, temporal
    var id: String { rawValue }
    var label: String {
        switch self {
        case .off: "Off"
        case .spatial: "MetalFX Spatial"
        case .temporal: "MetalFX Temporal"
        }
    }
}

struct GraphicsOptions: Equatable {
    var width = 1920, height = 1080
    var upscaler = Upscaler.off
    var frameGeneration = false

    static var frameGenerationAvailable: Bool {
        if #available(macOS 26.0, *) { return true }
        return false
    }

    var arguments: [String] {
        var args = ["--fullscreen", "--width", String(width), "--height", String(height), "--metalfx", upscaler.rawValue]
        if frameGeneration && Self.frameGenerationAvailable { args.append("--metalfx-frame-interp") }
        return args
    }

    var summary: String {
        var parts = ["\(width) × \(height)", "Fullscreen"]
        if upscaler != .off { parts.append(upscaler.label) }
        if frameGeneration && Self.frameGenerationAvailable { parts.append("Frame generation") }
        if parts.count == 2 { parts.append("Metal") }
        return parts.joined(separator: "   ·   ")
    }
}

struct Session {
    let game, stage, daemon, fonts, modules, checkout: String
    let renderer: Renderer
    let hud: Bool
    let workers: Int
    let data: URL
    var graphics = GraphicsOptions()
    var updateRuntime = false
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
                    "--async-shaders", "--duration", "0", "--startup-timeout", "240"] + graphics.arguments
        if renderer == .main { args += ["--user-dir", data.appendingPathComponent("shaders").path] }
        else { args += ["--no-shader-cache"] }
        if updateRuntime { args.append("--update-runtime") }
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
        if renderer == .main {
            // Record only pipelines actually drawn. Reuse prepared blocks on workers;
            // keep normal driver archives for compute, tessellation and new recipes.
            env["ARMGT_LEARN_PIPELINES"] = "1"
            env["ARMGT_LIVE_CATALOG_ARCHIVE"] = "1"
            env["ARMGT_ARCHIVE_BUDGETED"] = "1"
            env["ARMGT_RASTER_DEMAND_COMPILE"] = "1"
            env["ARMGT_RASTER_SHORT_JOBS"] = "3"
            env["ARMGT_ASYNC_VISIBLE_PRIORITY"] = "1"
            env["ARMGT_ASYNC_READER_QOS"] = "default"
        }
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
