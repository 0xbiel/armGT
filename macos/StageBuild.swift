import Foundation

/// The tools inside the app that turn a player's own game files into native code.
struct GameTools: Sendable {
    let resources: URL
    let compiler: URL
    let python: String

    var rebuild: String { resources.appendingPathComponent("cpu/rebuild_stage.py").path }
    var onDemand: String { resources.appendingPathComponent("cpu/jit_one.py").path }
    var moduleBuilder: String { resources.appendingPathComponent("cpu/prx_module.py").path }
    var font: String { resources.appendingPathComponent("fonts.o").path }
    var runtime: String { resources.appendingPathComponent("runtime.a").path }

    /// Nil when this copy of armGT was built without them.
    static let bundled: GameTools? = {
        guard let resources = Bundle.main.resourceURL, let python = Session.python3 else { return nil }
        let tools = GameTools(resources: resources,
                              compiler: resources.deletingLastPathComponent().appendingPathComponent("Helpers/armgt-recompile"), python: python)
        return Session.readable(tools.rebuild) && Session.readable(tools.onDemand) && Session.readable(tools.runtime) && Session.readable(tools.font)
            && Session.executable(tools.compiler.path) ? tools : nil
    }()
}

/// Something the player has to install before armGT can build a stage.
/// Checked in the app because the build script itself can’t start without Apple’s tools.
enum MissingTool: String, CaseIterable, Sendable {
    case commandLineTools, freeType

    static let freeTypeLibrary = "/opt/homebrew/lib/libfreetype.dylib"
    static let homebrew = "/opt/homebrew/bin/brew"

    var name: String { self == .commandLineTools ? "Apple’s command line tools" : "FreeType" }
    var command: String { self == .commandLineTools ? "xcode-select --install" : "brew install freetype" }

    /// `developer` is the folder xcode-select reports, or nil when there is none.
    static func find(developer: String?, freeType: String = freeTypeLibrary) -> [MissingTool] {
        let compilers = ["/usr/bin/clang++", "/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++"]
        let hasTools = developer.map { folder in compilers.contains { Session.executable(folder + $0) } } ?? false
        return (hasTools ? [] : [.commandLineTools]) + (Session.readable(freeType) ? [] : [.freeType])
    }

    /// Asks xcode-select rather than xcrun or clang, which can open Apple’s installer by themselves.
    static func find() -> [MissingTool] {
        let proc = Process(), pipe = Pipe()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/xcode-select")
        proc.arguments = ["-p"]
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = pipe
        proc.standardError = FileHandle.nullDevice
        guard (try? proc.run()) != nil else { return find(developer: nil) }
        let path = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        proc.waitUntilExit()
        return find(developer: proc.terminationStatus == 0 ? path.trimmingCharacters(in: .whitespacesAndNewlines) : nil)
    }

    static func message(_ missing: [MissingTool]) -> String {
        "The stage can’t be built yet. Install \(missing.map(\.name).joined(separator: " and ")) first. The commands are under Game files."
    }
}

/// Building a stage: the first one, or a new one beside the current one.
struct StageBuild: Sendable {
    /// Matches CODE_VERSION in cpu-arm64/stage_aot.py. Stages from before 0.3.13 have no version.
    static let codeVersion = 2

    private(set) var permille = 0
    private(set) var phase = "Checking your files…"
    private(set) var failure: String?
    private let started: TimeInterval

    init(now: TimeInterval = ProcessInfo.processInfo.systemUptime) { started = now }

    static func version(of stage: String) -> Int {
        let text = try? String(contentsOfFile: stage + "/runtime/armgt-code.txt", encoding: .utf8)
        return text.flatMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) } ?? 1
    }

    /// `aot-stage` becomes `aot-stage-0.3.13`, then `aot-stage-0.3.14`. An existing folder is never reused.
    static func folder(beside stage: String, version: String) -> URL {
        let old = URL(fileURLWithPath: stage).standardizedFileURL
        let name = old.lastPathComponent.replacingOccurrences(of: #"-\d+\.\d+\.\d+( \d+)?$"#, with: "", options: .regularExpression)
        let parent = old.deletingLastPathComponent()
        var candidate = parent.appendingPathComponent("\(name)-\(version)"), n = 2
        while FileManager.default.fileExists(atPath: candidate.path) {
            candidate = parent.appendingPathComponent("\(name)-\(version) \(n)")
            n += 1
        }
        return candidate
    }

    /// An empty stage means there is none yet.
    static func arguments(_ tools: GameTools, stage: String, game: String, folder: URL, build: String) -> [String] {
        ["-E", "-s", "-B", "-u", tools.rebuild, game + "/elf", folder.path, "--compiler", tools.compiler.path,
         "--runtime", tools.runtime, "--font", tools.font, "--build", build] + (stage.isEmpty ? [] : ["--old", stage])
    }

    mutating func read(_ line: String) {
        let part = line.split(separator: " ", maxSplits: 2).map(String.init)
        if part.count == 3, part[0] == "PROGRESS", let value = Int(part[1]) {
            permille = max(permille, min(1000, max(0, value)))
            phase = part[2]
        } else if line.hasPrefix("ERROR ") {
            failure = String(line.dropFirst(6))
        }
    }

    var fraction: Double { Double(permille) / 1000 }

    /// Only once enough is done for the estimate to mean something.
    func remaining(now: TimeInterval = ProcessInfo.processInfo.systemUptime) -> String? {
        guard permille >= 120, permille < 950 else { return nil }
        let minutes = Int(((now - started) * Double(1000 - permille) / Double(permille) / 60).rounded(.up))
        return minutes <= 1 ? "About a minute left" : "About \(minutes) minutes left"
    }
}
