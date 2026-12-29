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

/// GT7's own PS4 Pro graphics. The raw value is the number of lines the game draws.
enum ProGraphics: Int, CaseIterable, Identifiable {
    case off = 0, hd1080 = 1080, qhd = 1440, qhdPlus = 1800
    var id: Int { rawValue }
    var label: String { self == .off ? "Off" : "\(rawValue)p" }
    var environment: [String: String] {
        self == .off ? [:] : ["ARMGT_PS4_PRO": "2", "ARMGT_PS4_PRO_LINES": String(rawValue)]
    }
}

struct GraphicsOptions: Equatable {
    var width = 1920, height = 1080
    var pro = ProGraphics.off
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
        if pro != .off { parts.append("PS4 Pro \(pro.label)") }
        if upscaler != .off { parts.append(upscaler.label) }
        if frameGeneration && Self.frameGenerationAvailable { parts.append("Frame generation") }
        if parts.count == 2 { parts.append("Metal") }
        return parts.joined(separator: "   ·   ")
    }
}

/// The PS4 system languages that GT7 knows. GT7 has no saved setting: it asks the console at every start.
struct GameLanguage: Equatable {
    let code: String
    let id: Int

    static let all: [Self] = [
        ("ja", 0), ("en-US", 1), ("fr", 2), ("es-ES", 3), ("de", 4), ("it", 5), ("nl", 6), ("pt-PT", 7), ("ru", 8), ("ko", 9),
        ("zh-Hant", 10), ("zh-Hans", 11), ("fi", 12), ("sv", 13), ("da", 14), ("nb", 15), ("pl", 16), ("pt-BR", 17), ("en-GB", 18),
        ("tr", 19), ("es-419", 20), ("ar", 21), ("cs", 23), ("hu", 24), ("el", 25), ("th", 27),
    ].map { Self(code: $0.0, id: $0.1) }

    var title: String { Locale.current.localizedString(forIdentifier: code) ?? code }

    static func id(for choice: String, preferred: [String] = Locale.preferredLanguages) -> Int {
        all.first { $0.code == choice }?.id ?? preferred.lazy.compactMap(match).first ?? 1
    }

    private static func match(_ identifier: String) -> Int? {
        let language = Locale(identifier: identifier).language
        let region = language.region?.identifier ?? ""
        let code: String
        switch language.languageCode?.identifier {
        case "en": code = ["", "US", "CA", "PH"].contains(region) ? "en-US" : "en-GB"
        case "es": code = ["", "ES"].contains(region) ? "es-ES" : "es-419"
        case "pt": code = ["", "BR"].contains(region) ? "pt-BR" : "pt-PT"
        case "zh", "yue": code = language.maximalIdentifier.contains("Hant") ? "zh-Hant" : "zh-Hans"
        case "no", "nn": code = "nb"
        case let other: code = other ?? ""
        }
        return all.first { $0.code == code }?.id
    }
}

/// GT7 chooses miles or kilometers by its language: English gets miles.
enum SpeedUnit: String, CaseIterable {
    case game = "", kilometres = "0", miles = "1"

    var title: String {
        switch self {
        case .game: "Chosen by GT7"
        case .kilometres: "Kilometers"
        case .miles: "Miles"
        }
    }
}

struct DriverProfile: Codable, Equatable {
    var name = ""
    var country = ""
    var photo: Data?
    // Older profiles inherit the stage's behavior until the user opts out.
    var debugSettings: Bool?
    var allowDebugSettings: Bool {
        get { debugSettings ?? true }
        set { debugSettings = newValue }
    }

    // GT7 1.71's race flag table, excluding the special PD, SP and UN entries.
    // The full macOS region list includes flags the game replaces with UN.
    static let regions = """
        AE AR AT AU BE BG BH BO BR BY CA CH CL CN CO CR CY CZ DE DK
        EC ES FI FR GB GE GR GT HK HN HR HU ID IE IL IN IS IT JP KR
        KW LB LT LU LV MC MK MT MX MY NI NL NO NZ OM PA PE PH PL PT
        PY QA RO RU SA SE SG SI SK SV TH TR TW UA US UY VN ZA
        """.split(whereSeparator: \.isWhitespace).map(String.init)
        .sorted { title($0).localizedStandardCompare(title($1)) == .orderedAscending }

    static func title(_ code: String) -> String {
        Locale.current.localizedString(forRegionCode: code) ?? code
    }

    var flag: String {
        guard Self.regions.contains(country) else { return "" }
        return country.unicodeScalars.map { String(UnicodeScalar(127397 + $0.value)!) }.joined()
    }

    var valid: Bool {
        (photo?.count ?? 0) <= 256 * 1024 && name.utf8.count <= 16 && !name.hasPrefix(" ") && !name.hasSuffix(" ") &&
        name.utf8.allSatisfy { (32...126).contains($0) } &&
        (country.isEmpty || Self.regions.contains(country))
    }

    // One sidecar beside this renderer's saves, never inside a game mount.
    static func read(from data: URL) throws -> Self {
        let file = data.appendingPathComponent("driver.json")
        guard FileManager.default.fileExists(atPath: file.path) else { return Self() }
        var profile = try JSONDecoder().decode(Self.self, from: Data(contentsOf: file))
        // Keep old profiles playable without rewriting their sidecar on load.
        if !profile.country.isEmpty, !regions.contains(profile.country),
           Locale.Region.isoRegions.contains(where: { $0.identifier == profile.country }) {
            profile.country = ""
        }
        guard profile.valid else { throw LaunchError("Invalid local driver profile.") }
        return profile
    }

    func save(to data: URL) throws {
        guard valid else { throw LaunchError("Invalid local driver profile.") }
        try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
        try JSONEncoder().encode(self).write(to: data.appendingPathComponent("driver.json"), options: .atomic)
    }
}

struct LocalPlayers: Codable, Equatable {
    enum Mode: String, Codable {
        // "independent" preserves the original keyboard + second pad layout.
        case solo, independent, controller, swapped, keyboard, mirror

        var inputArgument: String? {
            switch self {
            case .controller, .swapped, .keyboard: rawValue
            default: nil
            }
        }
    }

    enum Partner: Codable, Hashable {
        case guest, original, account(UUID)
        init(_ id: UUID?) { self = id.map(Partner.account) ?? .original }
    }
    // A nil primary keeps the original save path.
    var accounts: [UUID] = []
    var primary: UUID?
    var secondary: Partner = .guest
    // Keep the 0.3.9 mode field readable by older launchers.
    private enum CodingKeys: String, CodingKey {
        case accounts, primary, secondary, savedMode = "mode", secondInput
    }
    private var savedMode: Mode = .solo
    private var secondInput: Mode?
    var mode: Mode {
        get { savedMode == .independent ? secondInput ?? .independent : savedMode }
        set {
            secondInput = newValue.inputArgument == nil ? nil : newValue
            savedMode = secondInput == nil ? newValue : .independent
        }
    }

    static func folder(_ id: UUID?, in root: URL) -> URL {
        guard let id else { return root }
        return root.appendingPathComponent("players").appendingPathComponent(id.uuidString)
    }

    static func checkPath(_ id: UUID?, in root: URL) throws {
        let folder = folder(id, in: root)
        var paths = [folder.appendingPathComponent("saves"), folder.appendingPathComponent("driver.json")]
        if id != nil { paths += [folder, folder.deletingLastPathComponent()] }
        for path in paths where (try? FileManager.default.destinationOfSymbolicLink(atPath: path.path)) != nil {
            throw LaunchError("Account folders and saves must not be symbolic links.")
        }
    }

    func profiles(in root: URL) throws -> [UUID?: DriverProfile] {
        guard secondInput == nil || (savedMode == .independent && secondInput?.inputArgument != nil),
              Set(accounts).count == accounts.count,
              primary.map(accounts.contains) ?? true, secondary != Partner(primary),
              secondary == .guest || secondary == .original || accounts.contains(where: { secondary == .account($0) }) else { throw LaunchError("Invalid local player selection.") }
        var result: [UUID?: DriverProfile] = [:]
        for id in [nil] + accounts.map(Optional.some) {
            try Self.checkPath(id, in: root)
            let folder = Self.folder(id, in: root)
            if id != nil && !Session.readable(folder.appendingPathComponent("driver.json").path) {
                throw LaunchError("A local account is missing. Reconnect its data folder before playing.")
            }
            result[id] = try DriverProfile.read(from: folder)
        }
        return result
    }

    static func read(from root: URL) throws -> Self {
        let file = root.appendingPathComponent("players.json")
        guard FileManager.default.fileExists(atPath: file.path) else { return Self() }
        return try JSONDecoder().decode(Self.self, from: Data(contentsOf: file))
    }

    func save(to root: URL) throws {
        _ = try profiles(in: root)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try JSONEncoder().encode(self).write(to: root.appendingPathComponent("players.json"), options: .atomic)
    }

    mutating func select(_ id: UUID?) {
        if Partner(id) == secondary { secondary = Partner(primary) }
        primary = id
    }

    mutating func setPartner(_ partner: Partner, mode: Mode) throws {
        guard mode == .solo || partner != Partner(primary) else {
            throw LaunchError("Choose a different profile for Player 2.")
        }
        secondary = mode == .solo ? .guest : partner
        self.mode = mode
    }

    mutating func add(in root: URL, profile: DriverProfile? = nil, forPartner: Mode? = nil) throws {
        let id = UUID()
        try Self.checkPath(id, in: root)
        var newProfile = profile ?? DriverProfile(name: "Player \(accounts.count + 2)")
        if newProfile.debugSettings == nil { newProfile.debugSettings = false }
        try newProfile.save(to: Self.folder(id, in: root))
        accounts.append(id)
        if let forPartner { try setPartner(.account(id), mode: forPartner) }
        else { primary = id }
    }

    // A UUID is required so the original profile can never be removed.
    mutating func delete(_ id: UUID, expected: DriverProfile, in root: URL,
                         trash: (URL) throws -> Void = { try FileManager.default.trashItem(at: $0, resultingItemURL: nil) }) throws {
        let lock = try Session.lockSession()
        defer { try? lock.close() }
        guard accounts.contains(id), try Self.read(from: root) == self,
              try profiles(in: root)[id] == expected else {
            throw LaunchError("Account data changed. Reopen the launcher before deleting this profile.")
        }
        var next = self
        next.accounts.removeAll { $0 == id }
        if next.primary == id { next.primary = nil }
        if next.secondary == .account(id) || next.secondary == Partner(next.primary) {
            next.secondary = .guest
        }
        // Commit the new list before moving anything. A failed write must
        // never leave the active profile pointing to missing saves.
        try next.save(to: root)
        do {
            try trash(Self.folder(id, in: root))
        } catch {
            try save(to: root)
            throw error
        }
        self = next
    }
}

/// Volatile settings. Never put a private invite in UserDefaults, the
/// command line, per-player sidecars or the session log.
struct PrivateLAN {
    var enabled = false
    var invite = ""
    var host = false
    /// The host takes seat 1. Other games take whichever seat is free when they start.
    var slot: String { host ? "1" : "auto" }

    var endpoint: String? {
        guard enabled else { return nil }
        var value = invite.trimmingCharacters(in: .whitespacesAndNewlines)
        if value.hasPrefix("ARMGT_LAN=") { value.removeFirst("ARMGT_LAN=".count) }
        let parts = value.split(separator: ":", omittingEmptySubsequences: false)
        guard parts.count == 3, let port = UInt16(parts[1]), port >= 1024, String(port) == parts[1],
              parts[2].utf8.count == 32, parts[2].allSatisfy({ $0.isASCII && $0.isHexDigit }) else { return nil }
        let ip = parts[0].split(separator: ".", omittingEmptySubsequences: false).compactMap { UInt8($0) }
        guard ip.count == 4, ip.map(String.init).joined(separator: ".") == parts[0],
              ip[0] == 10 || ip[0] == 127 || (ip[0] == 192 && ip[1] == 168) ||
              (ip[0] == 172 && (16...31).contains(ip[1])) ||
              (ip[0] == 100 && (64...127).contains(ip[1])) else { return nil }
        return value
    }
}

/// The race a server's room is created with. GT7 keeps it until the room closes.
struct RaceSetup: Codable, Equatable {
    enum Damage: String, Codable, CaseIterable { case none = "None", light = "Light", heavy = "Heavy" }
    var track = "oval_01"
    var laps = 5
    var damage = Damage.light
    var tireWear = 1
    var fuel = 1
    var hour = 14
    static func lapText(_ laps: Int) -> String { laps == 1 ? "1 lap" : "\(laps) laps" }
    static let lapRange = 1...200, wearRange = 0...50, fuelRange = 0...20, hourRange = 0...23

    var valid: Bool {
        Track.all.contains { $0.id == track } && Self.lapRange.contains(laps) && Self.wearRange.contains(tireWear) &&
            Self.fuelRange.contains(fuel) && Self.hourRange.contains(hour)
    }
    /// The changes to GT7's own setup, in the form aot_server.hpp reads.
    var lines: String {
        """
        Track CourseLabel "\(track)"
        Track Hour \(hour)
        Track Minute 0
        Race CompleteType "CompleteByLaps"
        Race RaceLimitLaps \(laps)
        Race EnableDamage \(damage != .none)
        Race BehaviorDamage "\(damage == .heavy ? "Strong" : "Weak")"
        Race ConsumeTire \(tireWear).0
        Race ConsumeFuel \(fuel).0

        """
    }
}

/// A LAN Battle server: GT7 without a window, picture or sound, next to the player's own game.
struct LANServer {
    var room = "armGT1"
    var race = RaceSetup()
    /// The server's own folder. It plays from a copy of the save, so it never writes to the player's.
    let folder: URL
    var control: URL { folder.appendingPathComponent("control") }
    var saves: URL { folder.appendingPathComponent("saves") }
    var log: URL { folder.appendingPathComponent("session.log") }

    /// The same rule as aot_room_name.hpp, which accepts the name in place of GT7's online check.
    static let nameLimit = 15
    private static let nameCharacters = Set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -_.,!?'&()#+:")
    static func valid(_ room: String) -> Bool {
        (1...nameLimit).contains(room.count) && room.allSatisfy(nameCharacters.contains) && room.first != " " && room.last != " "
    }
    /// What remains of a name while someone types it. Curly quotes become plain ones, and accents go.
    static func typed(_ text: String) -> String {
        let plain = text.replacingOccurrences(of: "’", with: "'").replacingOccurrences(of: "‘", with: "'")
            .folding(options: .diacriticInsensitive, locale: Locale(identifier: "en_US_POSIX"))
        return String(plain.filter(nameCharacters.contains).drop { $0 == " " }.prefix(nameLimit))
    }
    enum State: String {
        case starting, loading, opening, help, open
        var label: String {
            switch self {
            case .starting, .loading: "Starting GT7…"
            case .opening: "Opening the room…"
            case .help: "Open the room in the server window"
            case .open: "Room open"
            }
        }
    }
    var state: State {
        let text = try? String(contentsOf: control.appendingPathComponent("state"), encoding: .utf8)
        return State(rawValue: text?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "") ?? .starting
    }
    /// What GT7 is doing in the open room. The numbers are its own (aot_server.hpp).
    enum Phase { case preparing, practice, starting, racing
        init(step: Int) {
            switch step {
            case 141: self = .practice
            case 170...181: self = .starting
            case 182: self = .racing
            default: self = .preparing
            }
        }
        var label: String {
            switch self {
            case .preparing: "Preparing"
            case .practice: "Practice"
            case .starting: "Race starting"
            case .racing: "Race running"
            }
        }
    }
    var phase: Phase {
        let text = try? String(contentsOf: control.appendingPathComponent("step"), encoding: .utf8)
        return Phase(step: Int(text?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "") ?? 0)
    }
    enum Request: String { case race, cancel }
    /// Ask GT7 to start or end the race. It answers within a moment; the phase shows the result.
    func send(_ request: Request) async throws {
        let number = String(UInt64(Date().timeIntervalSince1970 * 1000))
        try Data("\(number) \(request.rawValue)\n".utf8).write(to: control.appendingPathComponent("command"), options: .atomic)
        for _ in 0..<50 {
            try await Task.sleep(for: .milliseconds(100))
            let reply = (try? String(contentsOf: control.appendingPathComponent("reply"), encoding: .utf8))?.split(whereSeparator: \.isWhitespace) ?? []
            guard reply.count == 2, reply[0] == number else { continue }
            if reply[1] == "ok" { return }
            throw LaunchError(reply[1] == "not-now" ? "GT7 can’t do that right now. Try again in a moment." : "GT7 didn’t accept that.")
        }
        throw LaunchError("The server didn’t answer.")
    }
    var visible: Bool {
        (try? String(contentsOf: control.appendingPathComponent("view"), encoding: .utf8))?.first == "0"
    }
    func show(_ visible: Bool) throws {
        try Data((visible ? "0\n" : state == .open ? "2\n" : "1\n").utf8)
            .write(to: control.appendingPathComponent("view"), options: .atomic)
    }
    func prepare(from player: URL) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: control, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        for old in ["state", "step"] { try? fm.removeItem(at: control.appendingPathComponent(old)) }
        try Data(race.lines.utf8).write(to: control.appendingPathComponent("race"), options: .atomic)
        if fm.fileExists(atPath: saves.path) { try fm.removeItem(at: saves) }
        let own = player.appendingPathComponent("saves")
        guard fm.fileExists(atPath: own.path) else {
            throw LaunchError("Play GT7 once before starting a server. It needs a save that has reached the map.")
        }
        try fm.copyItem(at: own, to: saves)
    }
}

/// Decimal gigabytes that a server and the player's game may use together. 0 means no limit.
enum SharedMemory {
    static let standard = 13
    static func choices(physical: UInt64 = ProcessInfo.processInfo.physicalMemory) -> [Int] {
        let most = max(standard, Int(physical / 1_000_000_000) - 3)
        return [11, 12, 13, 14, 15, 16, 20, 24, 32].filter { $0 <= most } + [0]
    }
    static func mib(_ gigabytes: Int) -> Int { gigabytes * 1_000_000_000 / 1_048_576 }
}

struct Session {
    let game, stage, daemon, fonts, modules, checkout: String
    let renderer: Renderer
    let hud: Bool
    let workers: Int
    let data: URL
    var graphics = GraphicsOptions()
    var updateRuntime = false
    var joinFunctions = false
    var players = LocalPlayers()
    var lan = PrivateLAN()
    var waitForShaders = false
    var sharedMemory = SharedMemory.standard
    /// Empty for the standard keys.
    var keys = ""
    /// A GameLanguage code, or empty to follow macOS.
    var language = ""
    var speedUnit = SpeedUnit.game
    /// Compiles code the stage is missing while the game runs. A chosen checkout takes its place.
    var tools: GameTools?
    var synchronousShaders: Bool { renderer == .main && waitForShaders }
    var playerData: URL { LocalPlayers.folder(players.primary, in: data) }
    static let fm = FileManager.default

    static func lockSession() throws -> FileHandle {
        // Same lock as the Python launcher, including sessions started from Terminal.
        let locks = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Caches/armGT")
        try FileManager.default.createDirectory(at: locks, withIntermediateDirectories: true)
        let fd = open(locks.appendingPathComponent("launch.lock").path, O_CREAT | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { throw LaunchError("Couldn’t open the session lock.") }
        guard flock(fd, LOCK_EX | LOCK_NB) == 0 else {
            close(fd)
            throw LaunchError("Another session or shader preparation is running.")
        }
        return FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    }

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

    /// Percent of the one-time game code step, written by the launch script while it runs.
    var progressFile: URL { data.appendingPathComponent("tmp/game-code-progress") }
    var python: String { checkout + "/local/native-cpu-tools/venv/bin/python" }
    var jitScript: String { checkout + "/cpu-arm64/jit_one.py" }
    var compiler: String {
        let current = checkout + "/local/native-cpu-build/cpu-arm64/armgt-recompile"
        return Self.executable(current) ? current : checkout + "/local/native-cpu-tools/armgt-build/cpu-arm64/armgt-recompile"
    }

    static var python3: String? { ["/opt/homebrew/bin/python3", "/usr/local/bin/python3", "/usr/bin/python3"].first(where: executable) }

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
            guard Self.readable(game + "/elf/eboot.bin") else { return "On-demand compilation needs elf/eboot.bin inside the game folder. Build Stage creates it." }
        }
        if !fonts.isEmpty && !Self.folder(fonts) { return "Reconnect or clear the optional fonts folder." }
        if !modules.isEmpty && !Self.folder(modules) { return "Reconnect or clear the optional modules folder." }
        return nil
    }

    func checkRenderer() throws {
        if lan.enabled && (renderer != .main || lan.endpoint == nil || players.mode != .solo) {
            throw LaunchError("Use shadGT, one player per Mac and a private relay invite for LAN Battle.")
        }
        let bytes = try Data(contentsOf: URL(fileURLWithPath: daemonBinary), options: .mappedIfSafe)
        if renderer == .main && players.mode != .solo {
            guard bytes.range(of: Data("ARMGT_LOCAL_PADS".utf8)) != nil else {
                throw LaunchError("Choose the bundled shadGT renderer for two players.")
            }
            if players.mode.inputArgument != nil && bytes.range(of: Data("ARMGT_P2_INPUT".utf8)) == nil {
                throw LaunchError("Use the updated bundled shadGT renderer for controller assignments.")
            }
            if !updateRuntime {
                let runtime = try Data(contentsOf: URL(fileURLWithPath: stage + "/runtime/libarmgt_runtime.dylib"), options: .mappedIfSafe)
                guard runtime.range(of: Data("ARMGT_LOCAL_PADS".utf8)) != nil else {
                    throw LaunchError("Enable Update runtime on Play for two players.")
                }
            }
        }
        if usesProGraphics {
            guard bytes.range(of: Data("[armgt-partial-scanout]".utf8)) != nil else {
                throw LaunchError("This renderer is too old for PS4 Pro graphics. Use the bundled renderer or turn the option off.")
            }
            if !updateRuntime {
                let runtime = try Data(contentsOf: URL(fileURLWithPath: stage + "/runtime/libarmgt_runtime.dylib"), options: .mappedIfSafe)
                guard runtime.range(of: Data("ARMGT_PS4_PRO_LINES".utf8)) != nil else {
                    throw LaunchError("Enable Update runtime on Play for PS4 Pro graphics.")
                }
            }
        }
        if usesOwnKeys && bytes.range(of: Data("ARMGT_KEYS".utf8)) == nil {
            throw LaunchError("This renderer is too old for your own keys. Use the bundled renderer, or reset the keys under Controls.")
        }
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

    /// Direct can't show these images, and split screen has its own image sizes.
    var usesProGraphics: Bool { graphics.pro != .off && renderer == .main && players.mode == .solo }
    /// Direct has the standard keys only.
    var usesOwnKeys: Bool { !keys.isEmpty && renderer == .main }

    var arguments: [String] {
        var args = ["--stage", stage, "--app0", game, daemon.hasSuffix(".app") ? "--daemon-app" : "--daemon-bin", daemon,
                    "--guest-data", playerData.appendingPathComponent("saves").path,
                    "--daemon-log", data.appendingPathComponent("renderer.log").path,
                    synchronousShaders ? "--no-async-shaders" : "--async-shaders", "--duration", "0", "--startup-timeout", "240"] + graphics.arguments
        if renderer == .main { args += ["--user-dir", data.appendingPathComponent("shaders").path] }
        else { args += ["--no-shader-cache"] }
        args += ["--shared-memory-limit-mib", String(SharedMemory.mib(sharedMemory))]
        return args + stageArguments + (hud ? ["--metal-hud"] : [])
    }

    func arguments(for server: LANServer) -> [String] {
        ["--stage", stage, "--app0", game, daemon.hasSuffix(".app") ? "--daemon-app" : "--daemon-bin", daemon,
         "--guest-data", server.saves.path, "--daemon-log", server.folder.appendingPathComponent("renderer.log").path,
         "--async-shaders", "--duration", "0", "--startup-timeout", "240", "--width", "1280", "--height", "720",
         "--user-dir", server.folder.appendingPathComponent("shaders").path,
         "--server", server.control.path, "--server-room", server.room] + stageArguments
    }

    private var stageArguments: [String] {
        var args: [String] = []
        if updateRuntime {
            args.append("--update-runtime")
            // Turning the option off also has to restore a stage that was joined before.
            args += ["--join-functions", joinFunctions ? "on" : "off"]
        }
        if !fonts.isEmpty { args += ["--fonts-dir", fonts] }
        if !modules.isEmpty { args += ["--sys-modules-dir", modules] }
        return args
    }

    var environment: [String: String] {
        var env = ProcessInfo.processInfo.environment.filter { !$0.key.hasPrefix("ARMGT_") && !$0.key.hasPrefix("PYTHON") }
        if let profile = try? DriverProfile.read(from: playerData) {
            if !profile.allowDebugSettings { env["ARMGT_DEBUG_SETTINGS"] = "0" }
            if !profile.name.isEmpty { env["ARMGT_USER_NAME"] = profile.name }
            if !profile.country.isEmpty { env["ARMGT_USER_COUNTRY"] = profile.country }
        }
        if renderer == .main && players.mode != .solo {
            env["ARMGT_LOCAL_PADS"] = players.mode == .mirror ? "mirror" : "independent"
            env["ARMGT_P2_INPUT"] = players.mode.inputArgument
            if players.secondary != .guest {
                let folder: URL
                if case .account(let id) = players.secondary { folder = LocalPlayers.folder(id, in: data) }
                else { folder = data }
                if let second = try? DriverProfile.read(from: folder) {
                    if !second.country.isEmpty { env["ARMGT_USER_COUNTRY_2"] = second.country }
                    env["ARMGT_USER_NAME_2"] = second.name.isEmpty ? "armGT" : second.name
                }
            }
        }
        if renderer == .main, players.mode == .solo, let endpoint = lan.endpoint {
            env["ARMGT_LAN"] = endpoint
            env["ARMGT_LAN_SLOT"] = lan.slot
            if lan.host { env["ARMGT_LAN_HOST"] = "1" }
        }
        env["ARMGT_LANGUAGE"] = String(GameLanguage.id(for: language))
        if speedUnit != .game { env["ARMGT_SPEED_UNIT"] = speedUnit.rawValue }
        if usesOwnKeys { env["ARMGT_KEYS"] = keys }
        if usesProGraphics { env.merge(graphics.pro.environment) { $1 } }
        env["ARMGT_METAL_COMPILE_THREADS"] = String(workers)
        if !synchronousShaders {
            env["ARMGT_METAL_ASYNC_SHADER_THREADS"] = String(workers)
            env["ARMGT_ASYNC_COMPILE_QOS"] = "utility"
        }
        if renderer == .main {
            // Record only pipelines actually drawn. Reuse prepared blocks on workers;
            // keep normal driver archives for compute, tessellation and new recipes.
            env["ARMGT_LEARN_PIPELINES"] = "1"
            env["ARMGT_LIVE_CATALOG_ARCHIVE"] = "1"
            env["ARMGT_ARCHIVE_BUDGETED"] = "1"
            if !synchronousShaders {
                env["ARMGT_RASTER_DEMAND_COMPILE"] = "1"
                env["ARMGT_RASTER_SHORT_JOBS"] = "3"
                env["ARMGT_ASYNC_VISIBLE_PRIORITY"] = "1"
                env["ARMGT_ASYNC_READER_QOS"] = "default"
            }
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
        } else if let tools {
            env["ARMGT_JIT_PYTHON"] = tools.python
            env["ARMGT_JIT_SCRIPT"] = tools.onDemand
            env["ARMGT_RECOMPILER"] = tools.compiler.path
            // The script runs from inside the signed app, which must not change.
            env["PYTHONDONTWRITEBYTECODE"] = "1"
        } else {
            // Disable the runtime's relative-path lookup in the writable data folder.
            env["ARMGT_JIT_PYTHON"] = "/usr/bin/false"
        }
        // The wheel driver's builder belongs to this app's runtime. An older source folder may not have it.
        if let tools {
            env["ARMGT_MODULE_PYTHON"] = tools.python
            env["ARMGT_MODULE_SCRIPT"] = tools.moduleBuilder
            env["ARMGT_MODULE_COMPILER"] = tools.compiler.path
        }
        if updateRuntime && joinFunctions { env["ARMGT_PROGRESS_FILE"] = progressFile.path }
        return env
    }
}

struct LaunchError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}
