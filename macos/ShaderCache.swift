import Foundation
import Darwin

/// The renderer's --user-dir is not disposable: remove only its known cache files.
struct ShaderCache {
    struct Usage {
        var bytes: Int64 = 0
        var files = 0
        var formatted: String { bytes == 0 ? "0 bytes" : ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file) }
    }

    let root: URL
    var directory: URL { root.appendingPathComponent("main/shaders") }
    private static let folders = ["armgt_metal_pipeline_archives_v2", "armgt_metallib_31_safe_v1", "armgt_pso_v1"]
    private static let stores: Set<String> = [
        "armgt_spirv_msl_v1.bin", "armgt_spirv_msl_v2.bin", "armgt_msl_warm_v1.bin",
        "armgt_metal_pipelines.bin", "armgt_raster_recipes_v1.bin", "armgt_fragment_alias_31_safe_v1.bin",
        "armgt-race-v1.metalarc", "armgt_spirv_msl_v1.bin.idx", "armgt_spirv_msl_v2.bin.idx"
    ]

    private static func recognized(_ name: String, in folder: String) -> Bool {
        switch folder {
        case "armgt_metal_pipeline_archives_v2":
            return name.hasSuffix(".bin") && UUID(uuidString: String(name.dropLast(4))) != nil
        case "armgt_metallib_31_safe_v1":
            return name.hasSuffix(".metallib") && name.count == 73 && name.prefix(64).allSatisfy(\.isHexDigit)
        case "armgt_pso_v1":
            return name.range(of: #"^block-[0-9]+\.metalarc$"#, options: .regularExpression) != nil
        default:
            return stores.contains(name)
                || name.range(of: #"^armgt_gcn_stages_[0-9a-f]{8}\.bin(\.idx)?$"#, options: .regularExpression) != nil
                || name.range(of: #"^armgt-race-[0-9a-f]{64}\.bin$"#, options: .regularExpression) != nil
        }
    }

    func measure() throws -> Usage { try scan(remove: false) }

    func clear() throws {
        // Same lock as the Python launcher, including sessions started from Terminal.
        let locks = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Caches/armGT")
        try FileManager.default.createDirectory(at: locks, withIntermediateDirectories: true)
        let fd = open(locks.appendingPathComponent("launch.lock").path, O_CREAT | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { throw LaunchError("Couldn’t open the session lock. Cache left unchanged.") }
        defer { close(fd) }
        guard flock(fd, LOCK_EX | LOCK_NB) == 0 else { throw LaunchError("Close the running armGT session before clearing the cache.") }
        _ = try scan(remove: true)
    }

    private func scan(remove: Bool) throws -> Usage {
        var usage = Usage()
        let flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW
        let unavailable = LaunchError("Can’t access the shader cache. Check the drive, folder permissions and links.")
        // Pin each directory. Never follow a link to a different folder or recursively delete a tree.
        func visit(_ parent: Int32, _ name: String, body: (Int32) throws -> Void) throws {
            let fd = openat(parent, name, flags)
            if fd < 0 && errno == ENOENT { return }
            guard fd >= 0 else { throw unavailable }
            defer { close(fd) }
            try body(fd)
        }
        func files(_ fd: Int32, in folder: String) throws {
            let copy = dup(fd)
            guard copy >= 0 else { throw unavailable }
            guard let stream = fdopendir(copy) else { close(copy); throw unavailable }
            defer { closedir(stream) }
            var matches: [String] = []
            while true {
                errno = 0
                guard let entry = readdir(stream) else {
                    if errno != 0 { throw unavailable }
                    break
                }
                let size = Int(entry.pointee.d_namlen)
                let name = withUnsafeBytes(of: entry.pointee.d_name) { String(decoding: $0.prefix(size), as: UTF8.self) }
                guard Self.recognized(name, in: folder) else { continue }
                var info = stat()
                if fstatat(fd, name, &info, AT_SYMLINK_NOFOLLOW) != 0 {
                    if errno == ENOENT { continue }
                    throw unavailable
                }
                guard info.st_mode & S_IFMT == S_IFREG else { continue }
                usage.files += 1
                usage.bytes += info.st_blocks * 512
                if remove { matches.append(name) }
            }
            for name in matches where unlinkat(fd, name, 0) != 0 && errno != ENOENT {
                throw LaunchError("Some cache files couldn’t be cleared. Check permissions and try again.")
            }
        }
        try visit(AT_FDCWD, root.path) { base in
            try visit(base, "main") { main in
                try visit(main, "shaders") { shaders in
                    // Check subfolders first so an unexpected link doesn't clear top-level stores.
                    for folder in Self.folders { try visit(shaders, folder) { try files($0, in: folder) } }
                    try files(shaders, in: "shaders")
                }
            }
        }
        return usage
    }
}
