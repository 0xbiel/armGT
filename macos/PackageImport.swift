import Foundation

/// Installs your own PS4 game package by running a package tool you provide
/// (LibOrbisPkg's PkgTool.Core). armGT ships no package tool, keys or game data.
struct PackageImport: Sendable {
    let tool: URL
    let package: URL
    let passcode: String

    struct Entry: Sendable { let size: Int64; let path: String }
    /// A package entry stored outside the file system, such as sce_sys/param.sfo.
    struct SysEntry: Sendable { let index: Int; let size: Int64; let path: String }
    struct Listing: Sendable {
        let entries: [Entry]
        var sys: [SysEntry] = []
        /// Every file the installed folder needs, including package entries.
        var all: [Entry] { entries + sys.map { Entry(size: $0.size, path: $0.path) } }
        var bytes: Int64 { all.reduce(0) { $0 + $1.size } }
        var game: Bool { all.contains { $0.path == "sce_sys/param.sfo" } }
    }
    /// Unencrypted entries copied into sce_sys. Only param.sfo is required.
    static let sysFiles = ["PARAM_SFO": "param.sfo", "ICON0_PNG": "icon0.png", "PIC0_PNG": "pic0.png", "PIC1_PNG": "pic1.png",
                           "SND0_AT9": "snd0.at9", "NPTITLE_DAT": "nptitle.dat", "NPBIND_DAT": "npbind.dat",
                           "SHAREPARAM_JSON": "shareparam.json", "CHANGEINFO__CHANGEINFO_XML": "changeinfo/changeinfo.xml"]

    /// Parses `pkg_listentries`: Offset Size Flags Index [Enc] Name, with hexadecimal sizes.
    static func parse(entries text: String, excluding files: Set<String>) -> [SysEntry] {
        var result: [SysEntry] = []
        for line in text.split(whereSeparator: \.isNewline) {
            let f = line.split(whereSeparator: \.isWhitespace)
            guard f.count == 5, f[1].hasPrefix("0x"), let size = Int64(f[1].dropFirst(2), radix: 16),
                  let index = Int(f[3]), let file = sysFiles[String(f[4])] else { continue }
            let path = "sce_sys/" + file
            if !files.contains(path) && !result.contains(where: { $0.path == path }) {
                result.append(SysEntry(index: index, size: size, path: path))
            }
        }
        return result
    }
    struct Progress: Sendable {
        var done: Int64 = 0, total: Int64 = 0
        var file = ""
        var fraction: Double { total > 0 ? min(1, Double(done) / Double(total)) : 0 }
    }

    static let marker = ".armgt-package"

    static func toolError(_ path: String) -> String? {
        if path.isEmpty { return "Choose your PkgTool.Core first." }
        guard Session.executable(path) else { return "The package tool is missing or isn’t executable." }
        return nil
    }

    /// PS4 passcodes are 32 characters. Leave empty for packages with a built-in key.
    static func passcodeError(_ code: String) -> String? {
        code.isEmpty || (code.count == 32 && code.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") })
            ? nil : "A passcode has exactly 32 letters, digits, - or _."
    }

    /// Paths inside the package, relative to the output folder exactly as the tool writes them.
    static func relative(_ name: String) -> String? {
        guard name.hasPrefix("/") else { return nil }
        let rel = name.hasPrefix("/uroot/") ? String(name.dropFirst(7)) : String(name.dropFirst())
        let parts = rel.split(separator: "/", omittingEmptySubsequences: false)
        guard !rel.isEmpty, !parts.contains(where: { $0.isEmpty || $0 == "." || $0 == ".." || $0.contains("\\") || $0.hasSuffix(".partial") })
        else { return nil }
        return rel
    }

    static func parse(listing text: String) throws -> Listing {
        var entries: [Entry] = []
        var total: Int64?
        for line in text.split(whereSeparator: \.isNewline) {
            let fields = line.split(separator: "\t", omittingEmptySubsequences: false)
            if fields.first == "TOTAL", fields.count == 3, fields[2].hasSuffix(" bytes") {
                total = Int64(fields[2].dropLast(6))
            } else if fields.count == 2, let size = Int64(fields[0]), size >= 0 {
                guard let rel = relative(String(fields[1])) else {
                    throw LaunchError("This package contains an unsafe file path and can’t be installed.")
                }
                entries.append(Entry(size: size, path: rel))
            }
        }
        let listing = Listing(entries: entries)
        guard let total, total == listing.bytes, !entries.isEmpty,
              Set(entries.map(\.path)).count == entries.count else {
            throw LaunchError("The package tool didn’t return a readable file list.")
        }
        return listing
    }

    /// Bytes still needed in `folder`, using the tool's own rule: a file of the right size is done.
    static func remaining(_ listing: Listing, in folder: URL) -> Int64 {
        listing.all.reduce(0) { sum, e in
            let size = (try? FileManager.default.attributesOfItem(atPath: folder.appendingPathComponent(e.path).path)[.size] as? NSNumber)?.int64Value
            return size == e.size ? sum : sum + e.size
        }
    }

    static func freeSpace(_ folder: URL) -> Int64? {
        var probe = folder
        while !FileManager.default.fileExists(atPath: probe.path) && probe.path != "/" { probe.deleteLastPathComponent() }
        let values = try? probe.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage
    }

    /// A folder may receive this package only if it's new, empty or an earlier attempt at the same package.
    func claim(_ folder: URL) throws {
        let fm = FileManager.default
        let stamp = "\(package.lastPathComponent)\n\(Self.size(package) ?? -1)\n"
        let mark = folder.appendingPathComponent(Self.marker)
        if fm.fileExists(atPath: folder.path) {
            let items = try fm.contentsOfDirectory(atPath: folder.path).filter { $0 != ".DS_Store" }
            if !items.isEmpty {
                guard (try? String(contentsOf: mark, encoding: .utf8)) == stamp else {
                    throw LaunchError("\(folder.lastPathComponent) already contains other files. Choose an empty location.")
                }
                return
            }
        }
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data(stamp.utf8).write(to: mark, options: .atomic)
    }

    static func size(_ url: URL) -> Int64? {
        (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value
    }

    // MARK: Running the tool

    private func process(_ verb: String, _ operands: [String], passcode use: Bool) -> Process {
        let proc = Process()
        proc.executableURL = tool
        proc.arguments = [verb] + (passcode.isEmpty || !use ? [] : ["--passcode", passcode]) + operands
        // A minimal environment: no launcher or account variables reach the tool.
        var env = ["HOME": NSHomeDirectory(), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                   "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1"]
        if let root = ProcessInfo.processInfo.environment["DOTNET_ROOT"] { env["DOTNET_ROOT"] = root }
        proc.environment = env
        proc.standardInput = FileHandle.nullDevice
        return proc
    }

    /// Runs one verb, delivering each output line. Cancelling the task stops the tool.
    private func run(_ verb: String, _ operands: [String], passcode use: Bool = true,
                     line: @escaping @Sendable (String) -> Void) async throws {
        let proc = process(verb, operands, passcode: use)
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        let exit = AsyncStream<Int32> { c in proc.terminationHandler = { c.yield($0.terminationStatus); c.finish() } }
        let tail = Tail()
        try proc.run()
        try await withTaskCancellationHandler {
            for try await text in pipe.fileHandleForReading.bytes.lines {
                tail.add(text)
                line(text)
            }
            var status: Int32 = -1
            for await s in exit { status = s }
            try Task.checkCancellation()
            guard status == 0 else { throw LaunchError(tail.failure(status)) }
        } onCancel: { proc.terminate() }
    }

    func list() async throws -> Listing {
        let text = Lines()
        try await run("pkg_list", [package.path]) { text.add($0) }
        var listing = try Self.parse(listing: text.joined)
        let table = Lines()
        try await run("pkg_listentries", [package.path], passcode: false) { table.add($0) }
        listing.sys = Self.parse(entries: table.joined, excluding: Set(listing.entries.map(\.path)))
        return listing
    }

    /// Extracts into `folder`, resuming an earlier attempt. Progress includes the file being written.
    func extract(_ listing: Listing, into folder: URL, progress: @escaping @Sendable (Progress) -> Void) async throws {
        let state = Tracker(listing: listing, folder: folder)
        progress(state.snapshot())
        let poll = Task.detached(priority: .utility) {
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(700))
                progress(state.snapshot())
            }
        }
        defer { poll.cancel() }
        try await run("pkg_extract_resumable", [package.path, folder.path]) { text in
            let f = text.split(separator: "\t", omittingEmptySubsequences: false)
            if f.count == 4, f[0] == "PROGRESS", let done = Int64(f[1]), let total = Int64(f[2]) {
                state.completed(String(f[3]), done: done, total: total)
                progress(state.snapshot())
            }
        }
        for e in listing.sys {
            let dst = folder.appendingPathComponent(e.path)
            if Self.size(dst) == e.size { continue }
            try FileManager.default.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
            let partial = URL(fileURLWithPath: dst.path + ".partial")
            try await run("pkg_extractentry", [package.path, String(e.index), partial.path]) { _ in }
            guard Self.size(partial) == e.size else {
                throw LaunchError("The package tool couldn’t read \(e.path) from this package.")
            }
            if FileManager.default.fileExists(atPath: dst.path) { try FileManager.default.removeItem(at: dst) }
            try FileManager.default.moveItem(at: partial, to: dst)
        }
        guard Self.remaining(listing, in: folder) == 0 else {
            throw LaunchError("Extraction finished, but some files are missing. Try again to resume.")
        }
        state.finish()
        progress(state.snapshot())
    }

    /// Moves an extracted update over the game, replacing older files. Nothing outside `game` changes.
    static func merge(_ listing: Listing, from staging: URL, into game: URL) throws {
        let fm = FileManager.default
        for e in listing.all {
            let src = staging.appendingPathComponent(e.path), dst = game.appendingPathComponent(e.path)
            guard size(src) == e.size else { throw LaunchError("The update is incomplete. Try again to resume.") }
            try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
            if fm.fileExists(atPath: dst.path) { _ = try fm.replaceItemAt(dst, withItemAt: src) }
            else { try fm.moveItem(at: src, to: dst) }
        }
        try fm.removeItem(at: staging)
    }
}

/// Thread-safe progress, including the partial size of the file currently being written.
private final class Tracker: @unchecked Sendable {
    private let lock = NSLock()
    private var pending: [PackageImport.Entry]
    private var progress = PackageImport.Progress()
    private let folder: URL

    init(listing: PackageImport.Listing, folder: URL) {
        self.folder = folder
        let fm = FileManager.default
        pending = listing.entries.filter {
            (try? fm.attributesOfItem(atPath: folder.appendingPathComponent($0.path).path)[.size] as? NSNumber)?.int64Value != $0.size
        }
        // The tool reports file-system bytes; the few small package entries follow at the end.
        let files = listing.entries.reduce(0) { $0 + $1.size }
        progress.total = files
        progress.done = files - pending.reduce(0) { $0 + $1.size }
        progress.file = pending.first?.path ?? ""
    }

    func completed(_ name: String, done: Int64, total: Int64) {
        lock.withLock {
            if let rel = PackageImport.relative(name), let i = pending.firstIndex(where: { $0.path == rel }) {
                pending.remove(at: i)
            }
            progress.done = done
            progress.total = total
            progress.file = pending.first?.path ?? ""
        }
    }

    func finish() { lock.withLock { pending = []; progress.done = progress.total; progress.file = "" } }

    func snapshot() -> PackageImport.Progress {
        let (current, base) = lock.withLock { (pending.first, progress) }
        guard let current else { return base }
        let partial = PackageImport.size(folder.appendingPathComponent(current.path + ".partial")) ?? 0
        var result = base
        result.done += min(max(partial, 0), current.size)
        return result
    }
}

private final class Lines: @unchecked Sendable {
    private let lock = NSLock()
    private var lines: [String] = []
    func add(_ line: String) { lock.withLock { lines.append(line) } }
    var joined: String { lock.withLock { lines.joined(separator: "\n") } }
}

/// The last few lines, to explain a failure without flooding the UI.
private final class Tail: @unchecked Sendable {
    private let lock = NSLock()
    private var lines: [String] = []
    func add(_ line: String) {
        guard !line.hasPrefix("PROGRESS\t") else { return }
        lock.withLock { lines.append(line); if lines.count > 40 { lines.removeFirst() } }
    }
    func failure(_ status: Int32) -> String {
        let text = lock.withLock { lines }
        let lower = text.joined(separator: "\n").lowercased()
        if lower.contains("passcode") || lower.contains("cryptographic") || lower.contains("padding") || lower.contains("invalid pfs") {
            return "The package couldn’t be decrypted. Check the passcode, or use a package from your own console dump."
        }
        if lower.contains("no space") { return "The destination drive is full." }
        let reason = text.first { $0.contains("Exception:") || $0.hasPrefix("Error") } ?? text.last ?? ""
        return "The package tool stopped (\(status)). " + reason.trimmingCharacters(in: .whitespaces)
    }
}
