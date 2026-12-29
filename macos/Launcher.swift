import SwiftUI
import AppKit
import GameController
import ImageIO
import UniformTypeIdentifiers
#if ARMGT_UPDATES
import Sparkle
#endif

@main
struct ArmGT: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var app
    var body: some Scene {
        Window("armGT", id: "launcher") { Launcher().environmentObject(app) }
            .windowStyle(.hiddenTitleBar)
            .defaultSize(width: 988, height: 680)
            .windowResizability(.contentMinSize)
            #if ARMGT_UPDATES
            .commands {
                CommandGroup(after: .appInfo) {
                    Button("Check for Updates…") { app.checkUpdates() }
                        .disabled(app.task != nil || app.installing != nil)
                }
            }
            #endif
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, ObservableObject {
    #if ARMGT_UPDATES
    private lazy var updates = SPUStandardUpdaterController(startingUpdater: true, updaterDelegate: nil, userDriverDelegate: nil)
    func checkUpdates() {
        guard task == nil, installing == nil else {
            notice = "Finish the current session before checking for updates."
            return
        }
        updates.checkForUpdates(nil)
    }
    #endif
    @Published var task: Process?
    @Published var notice: String?
    /// When the running game was started.
    @Published var playingSince: Date?
    @Published var stopping = false
    @Published var preparation: ShaderProgress?
    @Published var stageBuild: StageBuild?
    /// The LAN Battle relay this Mac is hosting. It lasts until Stop or until armGT quits.
    @Published var relay: LANRelay?

    func host(on address: String) async -> Bool {
        let next = LANRelay()
        do {
            _ = try await next.start(on: address)
            relay?.stop()
            relay = next
            notice = nil
            return true
        } catch {
            notice = error.localizedDescription
            return false
        }
    }
    func stopHosting() {
        stopServer()
        relay?.stop()
        relay = nil
    }
    @Published var server: Process?
    @Published var serverInfo: LANServer?
    @Published var serverState = LANServer.State.starting
    @Published var serverVisible = false
    @Published var serverPhase = LANServer.Phase.preparing
    @Published var serverAsked = false
    private var reopen: (Session, LANServer)?
    /// GT7 keeps a room's race until the room closes, so changing it opens a new one.
    func reopenServer(_ config: Session, _ info: LANServer) {
        guard server != nil else { return }
        reopen = (config, info)
        stopServer()
    }
    func ask(_ request: LANServer.Request) {
        guard let info = serverInfo, !serverAsked else { return }
        serverAsked = true
        Task { @MainActor in
            do { try await info.send(request); notice = nil } catch { notice = error.localizedDescription }
            serverAsked = false
        }
    }

    /// Runs GT7 as a hidden host, so people on this Mac can race in the room as well.
    func startServer(_ config: Session, _ info: LANServer) {
        guard server == nil, task == nil else { return }
        do {
            if let error = config.inputError { throw LaunchError(error) }
            guard LANServer.valid(info.room), info.race.valid else { throw LaunchError("Check the room name and race settings.") }
            try config.checkRenderer()
            try info.prepare(from: config.playerData)
            var environment = config.environment
            environment["ARMGT_USER_NAME"] = "Server"
            environment["ARMGT_PROGRESS_FILE"] = nil
            let proc = try launch(config, config.arguments(for: info), environment, log: info.log)
            proc.terminationHandler = { process in
                let status = process.terminationStatus
                Task { @MainActor in
                    let asked = self.serverStopping
                    self.server = nil
                    self.serverInfo = nil
                    self.serverStopping = false
                    let next = self.reopen
                    self.reopen = nil
                    if asked, !self.quitting, let next { return self.startServer(next.0, next.1) }
                    if !asked { self.notice = "The server closed (\(status)). Check server/session.log in the data folder." }
                    self.finishQuitting()
                }
            }
            try proc.run()
            server = proc
            serverInfo = info
            serverState = .starting
            serverVisible = false
            serverPhase = .preparing
            notice = nil
            Task { @MainActor in
                while server === proc {
                    serverState = info.state
                    serverVisible = info.visible
                    serverPhase = info.phase
                    try? await Task.sleep(for: .milliseconds(500))
                }
            }
        } catch { notice = error.localizedDescription }
    }
    private var serverStopping = false
    func stopServer() {
        guard let server, server.isRunning, !serverStopping else { return }
        serverStopping = true
        kill(server.processIdentifier, SIGINT)
    }
    func showServer(_ visible: Bool) {
        do { try serverInfo?.show(visible) } catch { notice = error.localizedDescription }
    }
    private func finishQuitting() {
        if quitting && task == nil && server == nil { NSApp.reply(toApplicationShouldTerminate: true) }
    }
    private func launch(_ config: Session, _ arguments: [String], _ environment: [String: String], log: URL) throws -> Process {
        guard let python = Session.python3,
              let script = Bundle.main.url(forResource: "launch_gt7_armgt", withExtension: "py") else {
            throw LaunchError("Install Python 3.10+ (brew install python) and check the launcher’s support files.")
        }
        let work = config.data.appendingPathComponent("tmp")
        try FileManager.default.createDirectory(at: work, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try Data().write(to: log, options: .atomic)
        let output = try FileHandle(forWritingTo: log)
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: python)
        proc.arguments = ["-E", "-s", "-B", "-u", script.path] + arguments
        proc.environment = environment
        proc.currentDirectoryURL = config.data
        proc.standardOutput = output
        proc.standardError = output
        proc.standardInput = FileHandle.nullDevice
        return proc
    }

    /// Builds a stage. A current one is only read, and stays beside the new one.
    func buildStage(_ config: Session, tools: GameTools, done: @escaping (String) -> Void) {
        guard task == nil else { return }
        do {
            let info = Bundle.main.infoDictionary
            guard let version = info?["CFBundleShortVersionString"] as? String, let build = info?["CFBundleVersion"] as? String else { return }
            let lock = try Session.lockSession()
            try FileManager.default.createDirectory(at: config.data, withIntermediateDirectories: true)
            let log = config.data.appendingPathComponent("stage.log")
            try Data().write(to: log, options: .atomic)
            let output = try FileHandle(forWritingTo: log)
            let first = config.stage.isEmpty
            let home = config.data.deletingLastPathComponent().appendingPathComponent("stages/aot-stage")
            if first { try FileManager.default.createDirectory(at: home.deletingLastPathComponent(), withIntermediateDirectories: true) }
            let folder = StageBuild.folder(beside: first ? home.path : config.stage, version: version)
            let proc = Process(), pipe = Pipe()
            proc.executableURL = URL(fileURLWithPath: tools.python)
            proc.arguments = StageBuild.arguments(tools, stage: config.stage, game: config.game, folder: folder, build: build)
            proc.environment = ProcessInfo.processInfo.environment.filter { !$0.key.hasPrefix("ARMGT_") && !$0.key.hasPrefix("PYTHON") }
            proc.currentDirectoryURL = config.data
            proc.standardInput = FileHandle.nullDevice
            proc.standardOutput = pipe
            proc.standardError = output
            try proc.run()
            task = proc
            stageBuild = StageBuild()
            notice = nil
            Task { @MainActor in
                do {
                    for try await line in pipe.fileHandleForReading.bytes.lines {
                        self.stageBuild?.read(line)
                        try? output.write(contentsOf: Data((line + "\n").utf8))
                    }
                } catch { if proc.isRunning { kill(proc.processIdentifier, SIGINT) } }
                await Task.detached { proc.waitUntilExit() }.value
                try? lock.close()
                try? output.close()
                if proc.terminationStatus == 0 {
                    done(folder.path)
                    self.notice = "Your new stage is ready and selected. The first start takes longer than usual." + (first ? "" : " The old one is still in \(URL(fileURLWithPath: config.stage).lastPathComponent), in case you need it.")
                } else if self.stopping {
                    self.notice = first ? "Stage build cancelled." : "Stage rebuild cancelled. Your current stage is unchanged."
                } else {
                    self.notice = (first ? "The stage wasn’t built. " : "The stage wasn’t rebuilt, and your current one is unchanged. ") + (self.stageBuild?.failure ?? "Check stage.log in the data folder.")
                }
                self.stageBuild = nil
                self.task = nil
                self.stopping = false
                self.finishQuitting()
            }
        } catch { notice = error.localizedDescription }
    }

    func prepare(_ config: Session) {
        guard task == nil, config.renderer == .main else { return }
        do {
            try config.checkRenderer()
            let cache = ShaderCache(root: config.data.deletingLastPathComponent())
            guard Session.folder(cache.directory.path) else { throw LaunchError("Play with shadGT first to record shaders.") }
            let lock = try Session.lockSession()
            let proc = Process(), pipe = Pipe()
            proc.executableURL = URL(fileURLWithPath: config.daemonBinary)
            proc.arguments = ["--prepare-shaders", "--user-dir", cache.directory.path]
            proc.currentDirectoryURL = config.data
            let tmp = config.data.appendingPathComponent("tmp")
            try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
            proc.environment = config.environment.filter { !$0.key.hasPrefix("ARMGT_LAN") }
            proc.qualityOfService = .utility
            proc.standardInput = FileHandle.nullDevice
            proc.standardOutput = pipe
            proc.standardError = FileHandle.nullDevice
            try proc.run()
            task = proc
            preparation = ShaderProgress()
            notice = nil
            Task { @MainActor in
                do {
                    for try await line in pipe.fileHandleForReading.bytes.lines {
                        if let event = try? JSONDecoder().decode(ShaderEvent.self, from: Data(line.utf8)) {
                            self.preparation?.update(event)
                        }
                    }
                } catch { if proc.isRunning { proc.terminate() } }
                await Task.detached { proc.waitUntilExit() }.value
                try? lock.close()
                self.notice = self.preparation?.summary(status: proc.terminationStatus, stopped: self.stopping)
                self.preparation = nil
                self.task = nil
                self.stopping = false
                self.finishQuitting()
            }
        } catch { notice = error.localizedDescription }
    }
    /// A running package installation. Cancelling it stops the package tool; it resumes next time.
    var installing: Task<Void, Never>?
    private var quitting = false
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        installing?.cancel()
        guard task != nil || server != nil else { return .terminateNow }
        quitting = true
        stopServer()
        stop()
        return .terminateLater
    }
    func stop() {
        guard let task, task.isRunning, !stopping else { return }
        stopping = true
        // Both the launcher and shader preparer reap their own children on SIGINT.
        kill(task.processIdentifier, SIGINT)
    }
    func play(_ config: Session, autoPrepare: Bool) {
        guard task == nil else { return }
        do {
            if let error = config.inputError { throw LaunchError(error) }
            guard try LocalPlayers.read(from: config.data) == config.players else {
                throw LaunchError("Local account selection changed. Reopen the launcher.")
            }
            _ = try config.players.profiles(in: config.data)
            try config.checkRenderer()
            var environment = config.environment
            if config.players.mode == .controller || config.players.mode == .swapped {
                let pads = GCController.controllers().filter { $0.extendedGamepad != nil }
                if pads.count >= 2 && pads[0].productCategory != pads[1].productCategory {
                    environment["ARMGT_P1_MODEL"] = pads[config.players.mode == .swapped ? 1 : 0].productCategory
                }
            }
            let proc = try launch(config, config.arguments, environment, log: config.data.appendingPathComponent("session.log"))
            proc.terminationHandler = { process in
                let status = process.terminationStatus
                Task { @MainActor in
                    self.task = nil
                    self.playingSince = nil
                    if self.stopping || status == 0 { self.notice = "Session closed." }
                    else if status == 75 { self.notice = "Game files became unavailable. Reconnect your drive and check session.log." }
                    else { self.notice = "Session ended (\(status)). Check session.log and renderer.log in the data folder." }
                    let finished = self.stopping || status == 0
                    self.stopping = false
                    if self.quitting { self.finishQuitting() }
                    else if finished && autoPrepare && config.renderer == .main { self.prepare(config) }
                }
            }
            try proc.run()
            task = proc
            playingSince = .now
            notice = nil
        } catch { notice = error.localizedDescription }
    }
}

struct Launcher: View {
    @EnvironmentObject var app: AppDelegate
    @AppStorage("game") var game = ""
    @AppStorage("stage") var stage = ""
    @AppStorage("renderer") var renderer = Renderer.main
    @AppStorage("mainPath") var mainPath = ""
    @AppStorage("directPath") var directPath = ""
    @AppStorage("fonts") var fonts = ""
    @AppStorage("modules") var modules = ""
    @State private var players = LocalPlayers()
    @State private var lan = PrivateLAN()
    @State private var lanMode = LANMode.off
    @State private var checkingLAN = false
    @AppStorage("announceRoom") private var announceRoom = true
    @State private var roomID = UUID().uuidString
    @AppStorage("sharedMemoryGB") private var sharedMemory = SharedMemory.standard
    @State private var profiles: [UUID?: DriverProfile] = [:]
    @State private var switching = false
    @State private var seat: SwitchUser.Seat?
    @State private var saves: [UUID?: Date] = [:]
    @State private var labels: [UUID?: String] = [:]
    @State private var driver = DriverProfile()
    @State private var lastSave: Date?
    @State private var driverFolder: URL?
    @State private var savedDriver = DriverProfile()
    @State private var deletingProfile: UUID?
    @AppStorage("dataRoot") var dataRoot = ""
    @AppStorage("hud") var hud = true
    @AppStorage("autoRuntimeUpdates") var autoRuntimeUpdates = true
    @AppStorage("fasterGameCode") var fasterGameCode = false
    @State var codeProgress: Int?
    @AppStorage("autoPrepareShaders") var autoPrepare = true
    @State private var confirmPreparation = false
    @AppStorage("waitForShaders") var waitForShaders = false
    @AppStorage("workers") var workers = 6
    @AppStorage("resolution") var resolution = OutputResolution.hd1080
    @AppStorage("upscaler") var upscaler = Upscaler.off
    @AppStorage("frameGeneration") var frameGeneration = false
    @AppStorage("keyMap") var keyMap = ""
    @AppStorage("gameLanguage") var gameLanguage = ""
    @AppStorage("speedUnit") var speedUnit = SpeedUnit.game
    @AppStorage("proGraphics") var proGraphics = ProGraphics.off
    @AppStorage("checkout") var checkout = ""
    @AppStorage("trustedPaths") var trustedPaths = Data()
    @State private var showTrust = false
    @State private var trustOnly = false
    enum Page: String, CaseIterable {
        case overview = "Overview", lan = "LAN Battle", profile = "Profile", graphics = "Graphics", controls = "Controls", files = "Game files", storage = "Storage"
        var symbol: String {
            switch self {
            case .overview: "square.grid.2x2"
            case .lan: "person.2.wave.2"
            case .profile: "person.crop.circle"
            case .files: "folder"
            case .graphics: "display"
            case .controls: "keyboard"
            case .storage: "internaldrive"
            }
        }
    }
    @State private var page = Page.overview
    @State private var validation: String? = "Checking your folders…"
    @State private var showGuide = false
    @State private var choosingRenderer = false
    @State private var openRequest = 0
    @State private var roomButton = RoomButton()
    @State private var showOptional = false
    @State private var showInstaller = false
    @State private var space: SpaceUse?
    @Environment(\.controlActiveState) private var windowState
    @State private var showClear = false
    @State private var clearing = false
    @State private var reading = false
    @State private var usage: ShaderCache.Usage?
    @State private var cacheMessage: String?
    @State private var dataFree: String?
    @State private var refreshID = 0
    @State private var validationID = 0
    @State private var importError: String?
    @AppStorage("pkgTool") var pkgTool = ""
    @State private var passcode = ""
    struct InstallJob { var title: String; var phase: String; var progress: PackageImport.Progress? }
    @State private var job: InstallJob?
    @State private var droppedPackage: URL?

    var root: URL {
        if !dataRoot.isEmpty { return URL(fileURLWithPath: dataRoot).appendingPathComponent("armGT Data") }
        return URL.applicationSupportDirectory.appendingPathComponent("armGT Player")
    }
    var screenPixels: CGSize? {
        NSScreen.main.map { CGSize(width: $0.frame.width * $0.backingScaleFactor, height: $0.frame.height * $0.backingScaleFactor) }
    }
    var upscalerDetail: String {
        switch upscaler {
        case .off: "armGT scales the image to the output resolution without sharpening it."
        case .spatial: "MetalFX sharpens each frame as it scales it. This uses little GPU time and doesn’t cause ghosting."
        case .temporal: "MetalFX combines several frames to smooth jagged edges. Fast movement can leave ghost trails."
        }
    }
    var graphicsOptions: GraphicsOptions {
        let size = resolution.size(screenPixels: screenPixels)
        return GraphicsOptions(width: size.width, height: size.height, pro: proAvailable ? proGraphics : .off,
                               upscaler: upscaler, frameGeneration: frameGeneration)
    }
    var proAvailable: Bool { renderer == .main && players.mode == .solo }
    var proDetail: String {
        if renderer != .main { return "PS4 Pro graphics need the shadGT renderer." }
        if players.mode != .solo { return "PS4 Pro graphics are available with one player." }
        switch proGraphics {
        case .off: return "GT7 uses its standard PS4 graphics at 1920 × 1080."
        case .hd1080: return "GT7 uses its PS4 Pro graphics at 1920 × 1080."
        case .qhd, .qhdPlus:
            let size = resolution.size(screenPixels: screenPixels)
            let detail = "GT7 uses its PS4 Pro graphics at \(proGraphics == .qhd ? "2560 × 1440" : "3200 × 1800"). This is slower than standard graphics and needs more memory."
            return size.height < proGraphics.rawValue
                ? detail + " Your output resolution is \(size.width) × \(size.height), so the image is scaled down to fit." : detail
        }
    }
    var hasGameCodeTools: Bool { Bundle.main.url(forResource: "fuse_stage", withExtension: "py", subdirectory: "cpu") != nil }
    var hasRuntimeUpdate: Bool { Bundle.main.url(forResource: "runtime", withExtension: "a") != nil }
    /// Without a server, this Mac's game is the host itself.
    private var playerLAN: PrivateLAN {
        var value = lan
        value.host = lanMode == .host && app.server == nil
        return value
    }
    var config: Session {
        Session(game: game, stage: stage, daemon: renderer == .main ? mainPath : directPath,
                fonts: fonts, modules: modules, checkout: checkout, renderer: renderer, hud: hud, workers: workers,
                data: root.appendingPathComponent(renderer.folder), graphics: graphicsOptions, updateRuntime: hasRuntimeUpdate && autoRuntimeUpdates, joinFunctions: fasterGameCode, players: players,
                lan: renderer == .main && players.mode == .solo ? playerLAN : PrivateLAN(), waitForShaders: waitForShaders, sharedMemory: sharedMemory, keys: keyMap, language: gameLanguage, speedUnit: speedUnit, tools: GameTools.bundled)
    }
    var launchPaths: [String] { [stage, config.daemon, checkout, dataRoot].filter { !$0.isEmpty } }
    var selection: Data { (try? JSONEncoder().encode(launchPaths)) ?? Data() }
    var busy: Bool { app.task != nil || clearing || job != nil || checkingLAN }
    var status: String {
        if checkingLAN { return "Connecting to LAN Battle…" }
        if app.preparation != nil { return app.stopping ? "Cancelling…" : "Preparing shaders…" }
        if let build = app.stageBuild { return app.stopping ? "Cancelling…" : "Building stage… \(build.permille / 10)%" }
        if app.task != nil {
            if app.stopping { return "Stopping…" }
            if let codeProgress { return "Preparing faster game code… \(codeProgress)%" }
            return "Session active"
        }
        if clearing { return "Clearing shader cache…" }
        if let job { return job.phase }
        if validation != nil { return validation == "Checking your folders…" ? "Checking setup…" : "Setup needed" }
        return "Ready to play"
    }
    private func trust() {
        trustedPaths = selection
        Session.clearQuarantine(config.daemon)
        Session.clearQuarantine(Bundle.main.bundlePath + "/Contents/Helpers/armgt-fuse")
        Session.clearQuarantine(Bundle.main.bundlePath + "/Contents/Resources/cpu")
    }
    func play(confirmed: Bool = false) {
        guard !busy, validation == nil else { return }
        guard dataRoot.isEmpty || Session.folder(dataRoot) else { app.notice = "Reconnect your data drive first."; return }
        guard driverFolder == config.data, driver == savedDriver else {
            app.notice = "Load or save your local account before playing."
            return
        }
        guard confirmed || trustedPaths == selection else { trustOnly = false; showTrust = true; return }
        if confirmed { trust() }
        guard config.lan.enabled else { return app.play(config, autoPrepare: autoPrepare) }
        // Without its relay the game would start with LAN Battle missing. Say so instead.
        guard let endpoint = config.lan.endpoint else {
            app.notice = lanMode == .host ? "Open your room first, or turn LAN Battle off." :
                "Choose a room on the LAN Battle page first, or turn LAN Battle off."
            return
        }
        guard app.server == nil || app.serverState == .open else {
            app.notice = "Your server is still opening its room. Press Play when it says Room open."
            return
        }
        checkingLAN = true
        Task {
            let found = await LANRelay.reachable(endpoint)
            checkingLAN = false
            if found { app.play(config, autoPrepare: autoPrepare) }
            else { app.notice = "Couldn’t reach the host. Check that they’re still hosting, that you’re on the same network or VPN, and that armGT is allowed under System Settings → Privacy & Security → Local Network." }
        }
    }
    func select(_ label: String, _ path: Binding<String>, file: Bool = false, importGame: Bool = false) {
        let panel = NSOpenPanel()
        panel.title = label
        panel.canChooseDirectories = !file
        panel.canChooseFiles = file || importGame
        panel.prompt = importGame ? "Import" : "Choose"
        if importGame { panel.message = "Select your extracted game folder or sce_sys/param.sfo. No files are copied." }
        if panel.runModal() == .OK, let url = panel.url {
            if importGame { useGame(url) } else { path.wrappedValue = url.path }
            app.notice = nil
            validationID += 1
        }
    }
    func useGame(_ url: URL) {
        guard !busy else { return }
        if url.pathExtension.lowercased() == "pkg" {
            if game.isEmpty { install(url, update: false) } else { droppedPackage = url }
            return
        }
        do { game = try Session.gameFolder(from: url).path; importError = nil }
        catch { importError = error.localizedDescription }
    }
    func choosePackage(update: Bool) {
        let panel = NSOpenPanel()
        panel.title = update ? "Choose an update package" : "Choose your game package"
        panel.message = update ? "The update is extracted next to your game, then replaces the older files."
                               : "Choose a .pkg from your own console. You’ll pick where to put the game next."
        panel.allowedContentTypes = [UTType(filenameExtension: "pkg") ?? .data]
        panel.canChooseDirectories = false
        if panel.runModal() == .OK, let url = panel.url { install(url, update: update) }
    }
    func chooseDestination(_ bytes: Int64) -> URL? {
        let panel = NSOpenPanel()
        panel.title = "Choose where to install the game"
        panel.message = "A new folder is created here. The game needs \(ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file))."
        panel.prompt = "Install Here"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        return panel.runModal() == .OK ? panel.url : nil
    }
    func install(_ package: URL, update: Bool) {
        guard !busy else { return }
        if let error = PackageImport.toolError(pkgTool) ?? PackageImport.passcodeError(passcode) {
            importError = error; page = .files; return
        }
        if update && !Session.folder(game) { importError = "Install or choose the base game before applying an update."; return }
        let tool = PackageImport(tool: URL(fileURLWithPath: pkgTool), package: package, passcode: passcode)
        let base = game
        job = InstallJob(title: package.lastPathComponent, phase: "Reading package…")
        app.installing = Task {
            defer { job = nil; app.installing = nil; validationID += 1 }
            do {
                let listing = try await tool.list()
                guard listing.game else {
                    throw LaunchError("This package has no sce_sys/param.sfo, so it isn’t a game or an update. Add-ons aren’t supported.")
                }
                let name = package.deletingPathExtension().lastPathComponent
                let target: URL
                if update {
                    let folder = URL(fileURLWithPath: base)
                    target = folder.deletingLastPathComponent().appendingPathComponent(".\(folder.lastPathComponent) update \(name)")
                } else {
                    guard let parent = chooseDestination(listing.bytes) else { return }
                    target = parent.appendingPathComponent(name)
                }
                try tool.claim(target)
                let needed = PackageImport.remaining(listing, in: target)
                if let free = PackageImport.freeSpace(target), free < needed + (512 << 20) {
                    let f = { ByteCountFormatter.string(fromByteCount: $0, countStyle: .file) }
                    throw LaunchError("Not enough space: \(f(needed)) needed, \(f(free)) available on that drive.")
                }
                job?.phase = update ? "Extracting update…" : "Extracting game…"
                try await tool.extract(listing, into: target) { progress in
                    Task { @MainActor in if job != nil { job?.progress = progress } }
                }
                if update {
                    job?.phase = "Applying update…"
                    try await Task.detached(priority: .userInitiated) {
                        try PackageImport.merge(listing, from: target, into: URL(fileURLWithPath: base))
                    }.value
                    app.notice = "Update installed into \(URL(fileURLWithPath: base).lastPathComponent)."
                } else {
                    game = try Session.gameFolder(from: target).path
                    app.notice = "Game installed in \(target.path). Extracted files stay there when you delete the .pkg."
                }
            } catch is CancellationError {
                app.notice = "Installation paused. Choose the same package again to resume where it stopped."
            } catch {
                importError = error.localizedDescription
            }
        }
    }
    func row(_ symbol: String, _ title: String, _ hint: String, _ value: Binding<String>, file: Bool = false, optional: Bool = false, importGame: Bool = false, about: String? = nil) -> some View {
        HStack(spacing: 12) {
            Image(systemName: symbol).font(.system(size: 15)).frame(width: 24).foregroundStyle(Brand.muted)
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 7) {
                    Text(title).font(.system(size: 13, weight: .medium))
                    if let about { Text(about).font(.system(size: 12)).foregroundStyle(Brand.muted).lineLimit(1) }
                }
                Text(value.wrappedValue.isEmpty ? hint : (value.wrappedValue as NSString).abbreviatingWithTildeInPath)
                    .lineLimit(1).truncationMode(.middle).font(.system(size: 12)).foregroundStyle(Brand.muted)
                    .help(value.wrappedValue.isEmpty ? hint : value.wrappedValue)
            }
            Spacer()
            if optional && !value.wrappedValue.isEmpty {
                Button("Reset") { value.wrappedValue = "" }.accessibilityLabel("Reset \(title)")
            }
            Button(value.wrappedValue.isEmpty ? (importGame ? "Import…" : "Choose…") : "Change…") {
                select(title, value, file: file, importGame: importGame)
            }.accessibilityLabel("Choose \(title)")
        }.frame(minHeight: 38)
    }
    func revealData() {
        do {
            if !dataRoot.isEmpty && !Session.folder(dataRoot) { throw LaunchError("Reconnect the data folder first.") }
            try FileManager.default.createDirectory(at: config.data, withIntermediateDirectories: true)
            NSWorkspace.shared.open(config.data)
        } catch { app.notice = error.localizedDescription }
    }
    func updateCache() async {
        let cache = ShaderCache(root: root)
        let volume = dataRoot.isEmpty ? NSHomeDirectory() : dataRoot
        reading = true
        let known = app.playingSince == nil ? nil : space, current = config
        let result = await Task.detached(priority: .utility) { () -> (ShaderCache.Usage?, SpaceUse?, String?) in
            do {
                let usage = try cache.measure()
                return (usage, try SpaceUse.measure(current, root: cache.root, volume: volume, shaders: usage.bytes, known: known), nil)
            } catch { return (nil, nil, error.localizedDescription) }
        }.value
        guard !Task.isCancelled, root == cache.root else { return }
        (usage, space, cacheMessage) = result
        dataFree = space.map { SpaceUse.text($0.free) }
        reading = false
    }
    func clearCache() {
        guard !busy, !reading, (usage?.files ?? 0) > 0 else { return }
        let cache = ShaderCache(root: root)
        clearing = true
        Task {
            let error = await Task.detached(priority: .utility) { () -> String? in
                do { try cache.clear(); return nil } catch { return error.localizedDescription }
            }.value
            clearing = false
            app.notice = error ?? "shadGT shader cache cleared. Shaders will rebuild as you play."
            refreshID += 1
        }
    }
    private var dashboard: some View {
        HStack(spacing: 0) {
            sidebar.frame(width: 212)
            VStack(spacing: 0) {
                if page != .overview {
                    toolbar
                    Divider().opacity(0.6)
                }
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        if let notice = app.notice { noticeBar(notice) }
                        if page != .overview, let problem = setupProblem, page != setupPage {
                            HStack(spacing: 10) {
                                Image(systemName: "exclamationmark.circle.fill").foregroundStyle(Brand.warning)
                                Text(problem).fixedSize(horizontal: false, vertical: true)
                                Spacer()
                                Button("Set Up") { page = setupPage }
                            }.font(.system(size: 13)).panel()
                        }
                        if busy, page == .graphics || page == .controls || page == .profile { LockNote(text: lockReason) }
                        switch page {
                        case .overview: overview
                        case .lan: lanPage
                        case .profile: profilePage
                        case .files: files
                        case .graphics: graphics
                        case .controls:
                            heading("Controls", "Changes apply the next time you press Play. Controllers and wheels aren’t affected.")
                            if renderer != .main {
                                Label("These keys need the shadGT renderer. Direct uses the default keys.", systemImage: "info.circle").font(.system(size: 13)).panel()
                            }
                            ControlsEditor(text: $keyMap).disabled(busy)
                        case .storage: storage
                        }
                    }.buttonStyle(QuietAction()).padding(.horizontal, 24).padding(.vertical, 20)
                    .frame(maxWidth: 900).frame(maxWidth: .infinity)
                    .dropDestination(for: URL.self) { urls, _ in
                        guard page == .files, !busy, urls.count == 1, let url = urls.first, url.isFileURL else { return false }
                        useGame(url); return true
                    }
                }.id(page)
            }
            .background(Brand.base).clipShape(RoundedRectangle(cornerRadius: Brand.Radius.window))
            .overlay(RoundedRectangle(cornerRadius: Brand.Radius.window).strokeBorder(Brand.border))
            .padding(8)
        }
        .task(id: app.task != nil) {
            codeProgress = nil
            while app.task != nil, !Task.isCancelled {
                codeProgress = (try? String(contentsOf: config.progressFile, encoding: .utf8)).flatMap { Int($0) }
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }
    private func noticeBar(_ notice: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Image(systemName: "info.circle").foregroundStyle(Brand.link)
            Text(notice).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            Spacer()
            Button { app.notice = nil } label: { Image(systemName: "xmark").frame(width: 20, height: 20).contentShape(Rectangle()) }
                .buttonStyle(.plain).foregroundStyle(Brand.muted).accessibilityLabel("Dismiss")
        }.font(.system(size: 13)).panel()
    }
    var body: some View {
        dashboard
        .frame(minWidth: 900, minHeight: 600)
        .ignoresSafeArea(.container, edges: .top).background(Brand.ink).tint(Brand.link)
        .onAppear {
            // A packaged app owns both helpers. Keep user-selected standalone builds.
            for choice in Renderer.allCases {
                let selected = choice == .main ? mainPath : directPath
                let helper = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/armGT-\(choice.folder).app")
                let sibling = Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("\(choice.folder)/daemon/armGT Renderer.app")
                let managed = selected.hasSuffix("/armGT.app/Contents/Helpers/armGT-\(choice.folder).app")
                let legacy = selected.hasSuffix("/\(choice.folder)/daemon/armGT Renderer.app") &&
                    Session.folder(URL(fileURLWithPath: selected).deletingLastPathComponent().deletingLastPathComponent()
                        .deletingLastPathComponent().appendingPathComponent("\(choice == .main ? "direct" : "main")/daemon/armGT Renderer.app").path)
                if Session.folder(helper.path) && (selected.isEmpty || managed || legacy || !Session.folder(selected)) {
                    if choice == .main { mainPath = helper.path } else { directPath = helper.path }
                } else if selected.isEmpty && Session.folder(sibling.path) {
                    if choice == .main { mainPath = sibling.path } else { directPath = sibling.path }
                }
            }
            if mainPath.isEmpty && !directPath.isEmpty { renderer = .direct }
        }
        .alert("Trust these programs?", isPresented: $showTrust) {
            Button("Cancel", role: .cancel) {}
            Button(trustOnly ? "Trust" : "Trust and Play") { if trustOnly { trust() } else { play(confirmed: true) } }
        } message: { Text("Only continue if you trust these locations. They can contain native code.\n\n" + launchPaths.joined(separator: "\n\n")) }
        .alert("Run the shadGT renderer?", isPresented: $confirmPreparation) {
            Button("Cancel", role: .cancel) {}
            Button("Prepare Shaders") { if !busy && renderer == .main { app.prepare(config) } }
        } message: { Text("Only run a renderer you trust. No game will start.\n\n" + mainPath) }
        .alert("Clear the shadGT shader cache?", isPresented: $showClear) {
            Button("Cancel", role: .cancel) {}
            Button("Clear Cache", role: .destructive) { clearCache() }
        } message: {
            Text("Remove \(usage?.formatted ?? "") of cached shaders and pipelines? Saves, logs and game files stay in place. The next session may stutter while shaders rebuild.")
        }
        .confirmationDialog("Install this package?", isPresented: Binding(get: { droppedPackage != nil }, set: { if !$0 { droppedPackage = nil } })) {
            Button("Apply as Update to Current Game") { if let url = droppedPackage { install(url, update: true) } }
            Button("Install as a New Game") { if let url = droppedPackage { install(url, update: false) } }
            Button("Cancel", role: .cancel) {}
        } message: { Text("Updates replace older files in your current game folder. A new game is extracted to a folder you choose.") }
        .alert("Game not imported", isPresented: Binding(get: { importError != nil }, set: { if !$0 { importError = nil } })) {
            Button("OK", role: .cancel) {}
        } message: { Text(importError ?? "") }
        .task(id: [config.playerData.path, String(app.task != nil)]) {
            let save = config.playerData.appendingPathComponent("saves/download0/gt7save.bin")
            lastSave = try? save.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate
        }
        .task(id: config.data) {
            let folder = config.data
            driverFolder = nil
            driver = DriverProfile()
            do {
                try loadPlayers(LocalPlayers.read(from: folder))
            } catch { app.notice = "Could not load accounts: " + error.localizedDescription }
        }
        .task(id: [game, stage, config.daemon, renderer.rawValue, dataRoot, fonts, modules, checkout, String(validationID)]) {
            validation = "Checking your folders…"
            let current = config, volume = dataRoot
            let result = await Task.detached { () -> String? in
                if !volume.isEmpty && !Session.folder(volume) { return "Reconnect your data drive or choose a new location." }
                return current.inputError
            }.value
            if !Task.isCancelled { validation = result }
        }
        .task(id: refreshID) { await updateCache() }
        .onChange(of: dataRoot) { usage = nil; cacheMessage = nil; dataFree = nil; space = nil; refreshID += 1 }
        .onChange(of: [game, stage]) { refreshID += 1 }
        .onChange(of: page) { if page == .storage && !clearing { refreshID += 1 } }
        .onChange(of: app.task == nil) { refreshID += 1 }
        .onReceive(Timer.publish(every: 20, on: .main, in: .common).autoconnect()) { _ in
            if app.task != nil && !reading && (page == .storage || page == .overview) { refreshID += 1 }
        }
        .onReceive(NSWorkspace.shared.notificationCenter.publisher(for: NSWorkspace.didMountNotification)) { _ in validationID += 1; refreshID += 1 }
        .onReceive(NSWorkspace.shared.notificationCenter.publisher(for: NSWorkspace.didUnmountNotification)) { _ in validationID += 1; refreshID += 1 }
        .sheet(isPresented: $showGuide) { guide }
        .onChange(of: announcement, initial: true) { _, room in app.relay?.announce(room) }
    }

    private var switchUserButton: some View {
        Button { showUsers(.first) } label: {
            HStack(spacing: 9) {
                portrait
                VStack(alignment: .leading, spacing: 2) {
                    Text(labels[players.primary] ?? "armGT").font(.system(size: 13, weight: .medium)).lineLimit(1)
                    Text(renderer == .main && players.mode != .solo ? "Split screen" : "Switch profile").font(.system(size: 11)).foregroundStyle(Brand.muted)
                }
                Spacer(minLength: 0)
                Image(systemName: "chevron.up.chevron.down").font(.caption).foregroundStyle(Brand.muted)
            }.padding(7).background(Brand.field, in: RoundedRectangle(cornerRadius: Brand.Radius.panel)).contentShape(Rectangle())
        }.buttonStyle(BareAction()).disabled(busy || driverFolder != config.data)
            .popover(isPresented: $switching, arrowEdge: .trailing) {
                SwitchUser(players: players, profiles: profiles, multiplayer: renderer == .main, start: seat, saves: saves, cancel: { switching = false }, remove: { id in
                    switching = false
                    deletingProfile = id
                }) { user, profile, mode in
                    switching = false
                    guard !busy else { return }
                    changePlayers { next in
                        if let profile { try next.add(in: config.data, profile: profile, forPartner: mode) }
                        else if let mode { try next.setPartner(user, mode: mode) }
                        else if case .account(let id) = user { next.select(id) }
                        else if user == .original { next.select(nil) }
                    }
                }
            }
        .alert("Delete “\(deletingProfile.flatMap { labels[$0] } ?? "armGT")”?", isPresented: Binding(
            get: { deletingProfile != nil }, set: { if !$0 { deletingProfile = nil } }
        ), presenting: deletingProfile) { id in
            Button("Cancel", role: .cancel) {}
            Button("Move to Trash", role: .destructive) { deleteProfile(id) }
        } message: { id in
            Text(id == players.primary
                 ? "This moves the profile, photo and all its saves to Trash and switches back to the original profile."
                 : "This moves the profile, photo and all its saves to Trash.")
        }
    }

    var sidebar: some View {
        VStack(alignment: .leading, spacing: 4) {
            Canvas { context, size in
                context.withCGContext { cg in
                    let scale = size.width / 81
                    cg.scaleBy(x: scale, y: scale)
                    cg.translateBy(x: 6.6, y: 0)
                    drawWorksMark(cg, lightInk: context.environment.colorScheme == .dark)
                }
            }
            .frame(width: 76, height: 39)
            .accessibilityLabel("armGT")
            .padding(.top, 48).padding(.bottom, 20).padding(.leading, 6)
            ForEach(Page.allCases, id: \.self) { item in
                Button { page = item } label: {
                    HStack(spacing: 10) {
                        Image(systemName: item.symbol).frame(width: 20).foregroundStyle(item == page ? Brand.link : Brand.muted)
                        Text(item.rawValue).font(.system(size: 14, weight: item == page ? .medium : .regular))
                        Spacer(minLength: 0)
                        if item == .lan, app.relay != nil { Badge(text: "Room", tint: Brand.ready) }
                        if item == setupPage, setupProblem != nil {
                            Image(systemName: "exclamationmark.circle.fill").font(.system(size: 13)).foregroundStyle(Brand.warning).accessibilityLabel("Setup needed")
                        }
                    }.padding(.horizontal, 10).frame(height: 35)
                        .background(item == page ? Brand.selection : .clear, in: RoundedRectangle(cornerRadius: Brand.Radius.control)).contentShape(Rectangle())
                }.buttonStyle(.plain).accessibilityAddTraits(page == item ? .isSelected : [])
            }
            Spacer(minLength: 12)
            VStack(alignment: .leading, spacing: 2) {
                #if ARMGT_UPDATES
                Button { app.checkUpdates() } label: { footer("Check for updates", "arrow.triangle.2.circlepath") }.disabled(busy)
                #endif
                Button { showGuide = true } label: { footer("Setup guide", "book") }
            }.buttonStyle(.plain)
            Divider().padding(.vertical, 6)
            switchUserButton
            Text("armGT \(Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "–")").foregroundStyle(Brand.muted).font(.system(size: 11))
                .padding(.leading, 8).padding(.top, 6).padding(.bottom, 14)
        }.padding(.horizontal, 12)
    }
    private func footer(_ title: String, _ symbol: String) -> some View {
        HStack(spacing: 10) {
            Image(systemName: symbol).frame(width: 20).foregroundStyle(Brand.muted)
            Text(title).font(.system(size: 13))
            Spacer(minLength: 0)
        }.padding(.horizontal, 10).frame(height: 30).contentShape(Rectangle())
    }

    /// Why the game can't start yet, once the folders have been checked.
    private var setupProblem: String? {
        guard app.task == nil, let validation, validation != "Checking your folders…" else { return nil }
        return validation
    }
    private var setupPage: Page { validation?.contains("data drive") == true ? .storage : .files }
    private var statusTint: Color { app.task != nil || busy ? Brand.link : setupProblem != nil ? Brand.warning : validation == nil ? Brand.ready : Brand.muted }
    private var statusSymbol: String {
        if app.playingSince != nil { return "flag.checkered.circle.fill" }
        if busy { return "clock.fill" }
        return setupProblem != nil ? "exclamationmark.circle.fill" : validation == nil ? "checkmark.circle.fill" : "ellipsis.circle.fill"
    }
    /// The running step, for the bar in the status card. Nil when its length isn't known.
    private var progress: Double? {
        if let codeProgress, app.playingSince != nil { return Double(codeProgress) / 100 }
        return app.preparation?.fraction ?? app.stageBuild?.fraction ?? job?.progress?.fraction
    }
    private var progressDetail: String? {
        if let preparation = app.preparation { return preparation.title + " · " + preparation.detail }
        if let build = app.stageBuild { return build.phase + (build.remaining().map { " · " + $0 } ?? "") }
        return job?.title
    }

    @ViewBuilder private func playButton(large: Bool) -> some View {
        let width: CGFloat? = large ? 200 : nil
        if app.task != nil {
            Button(role: .destructive) { app.stop() } label: {
                Label(app.preparation == nil && app.stageBuild == nil ? "Stop" : "Cancel", systemImage: "stop.fill").frame(width: width)
            }.buttonStyle(QuietAction(large: large)).disabled(app.stopping)
        } else if large && setupProblem != nil {
            Button { nextStep() } label: { Text(needsGame ? "Choose Game…" : "Finish Setup").frame(width: width) }
                .buttonStyle(PrimaryAction(large: true)).keyboardShortcut(.defaultAction)
        } else {
            Button { play() } label: { Label("Play", systemImage: "play.fill").frame(width: width) }
                .buttonStyle(PrimaryAction(large: large)).keyboardShortcut(.defaultAction).disabled(validation != nil || busy)
        }
    }
    var toolbar: some View {
        HStack(spacing: 8) {
            let confirm = page == .lan && lanMode != .off && validation == nil && !busy && trustedPaths != selection
            let unopened = page == .lan && lanMode == .host && app.relay == nil && app.task == nil && validation == nil && !busy
            Circle().fill(confirm || unopened ? Brand.warning : statusTint).frame(width: 7, height: 7)
            Text(confirm ? "Confirm your game files" : unopened ? "Your room isn’t open yet" : status).font(.system(size: 13, weight: .medium)).monospacedDigit()
            Spacer()
            if page == .lan && lanMode == .host && app.server == nil && app.task == nil && (confirm || unopened || roomButton.opening) {
                Button(roomButton.opening ? "Opening…" : "Open Room") { openRequest += 1 }.buttonStyle(PrimaryAction()).disabled(!roomButton.ready)
            } else if !confirm && !unopened { playButton(large: false) }
        }.padding(.horizontal, 24).frame(height: 48)
    }
    func heading(_ title: String, _ detail: String, symbol: String? = nil) -> some View { PageHeading(symbol: symbol ?? page.symbol, title: title, detail: detail) {} }

    private var hero: some View {
        HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 0) {
                Text("Gran Turismo 7").font(.system(size: 14, weight: .medium)).foregroundStyle(Brand.muted)
                HStack(spacing: 11) {
                    Image(systemName: statusSymbol).font(.system(size: 27)).foregroundStyle(statusTint)
                    Text(status).font(.system(size: 30, weight: .semibold)).tracking(-0.8).lineLimit(1).minimumScaleFactor(0.6).monospacedDigit()
                    if let since = app.playingSince { Text(since, style: .timer).font(.system(size: 14, design: .monospaced)).foregroundStyle(Brand.muted) }
                }.padding(.top, 6)
                Text(setupProblem != nil ? needsGame ? "Choose your game to get started." : "One more step before you can play." : progressDetail ?? heroDetail)
                    .font(.system(size: 13)).foregroundStyle(Brand.muted).monospacedDigit()
                    .fixedSize(horizontal: false, vertical: true).padding(.top, 7)
                if progress != nil || (busy && app.playingSince == nil) {
                    Group {
                        if let progress { ProgressView(value: min(1, max(0, progress))) } else { ProgressView().progressViewStyle(.linear) }
                    }.frame(width: 244).padding(.top, 10)
                }
                playButton(large: true).padding(.top, 22)
            }.frame(maxWidth: .infinity, alignment: .leading)
            CircuitArt(moving: windowState != .inactive && app.playingSince == nil).frame(width: 300, height: 184).padding(.vertical, -8).padding(.trailing, -6)
        }
        .padding(.horizontal, 28).padding(.vertical, 20)
        .background { Dither(kind: .backdrop) }
        .background(Brand.hero).clipShape(RoundedRectangle(cornerRadius: Brand.Radius.panel))
        .overlay(RoundedRectangle(cornerRadius: Brand.Radius.panel).strokeBorder(Brand.border))
    }
    private var heroDetail: String {
        if app.playingSince != nil { return "You can change settings and players after GT7 closes." }
        if let lastSave { return "Last save " + lastSave.formatted(date: .abbreviated, time: .shortened) }
        return "No save yet. GT7 creates one the first time you play."
    }

    private var needsGame: Bool { !Session.readable(game + "/sce_sys/param.sfo") }
    private func nextStep() {
        if needsGame, setupPage == .files { select("Game folder", $game, importGame: true) } else { page = setupPage }
    }
    private var setupSteps: some View {
        let hasGame = Session.readable(game + "/sce_sys/param.sfo"), hasStage = Session.executable(stage + "/armgt-game")
        let hasRenderer = Session.executable(config.daemonBinary)
        return VStack(alignment: .leading, spacing: 10) {
            CardHeader(title: "Setup steps", link: "Setup guide") { showGuide = true }
            SetupStep(number: 1, title: "Choose your game", detail: "Choose the extracted folder or the .pkg of your GT7 v1.71.", done: hasGame, note: "Needed", button: "Choose…", action: nextStep)
            Divider()
            SetupStep(number: 2, title: "Build it for this Mac", detail: hasStage ? hasGame ? "armGT has translated the game’s code for your Mac." : "armGT found a build that you made earlier." : "armGT translates the game’s code for your Mac. This takes 10 to 40 minutes, and you only do it once.", done: hasStage, note: hasGame ? nil : "After step 1", button: "Build…") { page = .files }
            Divider()
            SetupStep(number: 3, title: "Renderer", detail: "The renderer draws the game. It comes with armGT.", done: hasRenderer, button: "Choose…") { page = .files }
            if hasGame, hasStage, hasRenderer, let setupProblem {
                Divider()
                SetupStep(number: 4, title: "One more thing", detail: setupProblem, done: false, button: "Show") { page = setupPage }
            }
        }.panel()
    }
    private var lockReason: String {
        app.playingSince != nil ? "Locked while GT7 is running" : "Locked until this finishes"
    }
    private var proStop: Binding<Int> {
        Binding(get: { ProGraphics.allCases.firstIndex(of: proGraphics) ?? 0 }, set: { proGraphics = ProGraphics.allCases[$0] })
    }
    private func resolutionLabel(_ value: OutputResolution) -> String {
        guard value == .display else { return value.label }
        let size = value.size(screenPixels: screenPixels)
        return "Match display · \(String(size.width)) × \(String(size.height))"
    }
    private func detail(_ value: Renderer) -> String {
        value == .main ? "Recommended. It saves compiled shaders, so later sessions stutter less." : "It compiles shaders again in every session. Some effects and scenery are missing."
    }
    private func rendererRow(_ value: Renderer) -> some View {
        PickRow(symbol: value == .main ? "cube" : "bolt", title: value.rawValue, badge: value == .direct ? "Experimental" : nil, detail: detail(value),
                selected: renderer == value) { renderer = value }
    }
    /// The renderer and output size in one place.
    private var rendererSelector: some View {
        Button { choosingRenderer.toggle() } label: {
            HStack(spacing: 11) {
                Image(systemName: renderer == .main ? "cube" : "bolt").font(.system(size: 16)).frame(width: 24).foregroundStyle(Brand.link)
                VStack(alignment: .leading, spacing: 2) {
                    Text(renderer.rawValue).font(.system(size: 13, weight: .semibold))
                    Text((resolution == .display ? "Match display · " : "Output · ") + "\(String(graphicsOptions.width)) × \(String(graphicsOptions.height))").font(.system(size: 12)).foregroundStyle(Brand.muted).monospacedDigit()
                }
                Spacer()
                Image(systemName: "chevron.up.chevron.down").font(.system(size: 10, weight: .semibold)).foregroundStyle(Brand.muted)
            }.padding(.horizontal, 12).frame(height: 50).background { Dither(kind: .backdrop) }.background(Brand.field)
                .clipShape(RoundedRectangle(cornerRadius: Brand.Radius.control))
                .overlay(RoundedRectangle(cornerRadius: Brand.Radius.control).strokeBorder(Color.primary.opacity(0.11))).contentShape(Rectangle())
        }.buttonStyle(BareAction())
            .accessibilityLabel("Renderer and output resolution").accessibilityValue("\(renderer.rawValue), \(resolutionLabel(resolution))")
            .popover(isPresented: $choosingRenderer, arrowEdge: .bottom) { rendererChoices }
    }
    private var rendererChoices: some View {
        VStack(alignment: .leading, spacing: 3) {
            PopoverHeader(symbol: renderer == .main ? "cube" : "bolt", title: renderer.rawValue,
                          detail: "\(String(graphicsOptions.width)) × \(String(graphicsOptions.height)) output") {}
                .padding(.horizontal, -10).padding(.top, -10).padding(.bottom, 6)
            caption("Renderer")
            ForEach(Renderer.allCases, id: \.self) { rendererRow($0) }
            separateSaves.padding(.horizontal, 10).padding(.top, 6)
            Divider().padding(.vertical, 6)
            caption("Output resolution")
            ForEach(OutputResolution.allCases) { value in
                let size = value.size(screenPixels: screenPixels)
                PickRow(title: value == .display ? "Match display" : value.rawValue, value: "\(String(size.width)) × \(String(size.height))", selected: resolution == value) { resolution = value }
            }
        }.padding(10).frame(width: 350).background(Brand.base)
    }
    private var separateSaves: some View {
        Label("Each renderer has its own GT7 saves.", systemImage: "info.circle").font(.system(size: 12)).foregroundStyle(Brand.muted)
    }
    private func caption(_ text: String) -> some View {
        Text(text).font(.system(size: 12, weight: .medium)).foregroundStyle(Brand.muted).padding(.horizontal, 10).padding(.vertical, 4)
    }

    @ViewBuilder var overview: some View {
        hero
        if setupProblem != nil { setupSteps }
        HStack(alignment: .top, spacing: 14) {
            VStack(alignment: .leading, spacing: 17) {
                HStack {
                    CardHeader(title: "Graphics", link: busy ? nil : "All settings") { page = .graphics }
                    if busy { LockNote(text: "Locked") }
                }
                Group {
                rendererSelector
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        Text("PS4 Pro render resolution").font(.system(size: 13, weight: .medium)).lineLimit(1)
                        Badge(text: "Experimental", tint: Brand.muted)
                    }.opacity(busy ? 0.65 : 1)
                    StopSlider(title: "PS4 Pro graphics", stops: ProGraphics.allCases.map(\.label), selection: proStop).disabled(!proAvailable)
                    Text(proSummary).font(.system(size: 12)).foregroundStyle(Brand.muted).fixedSize(horizontal: false, vertical: true)
                }.padding(.top, 2)
                Divider()
                SettingRow(title: "Upscaling") {
                    ChoiceMenu(title: "Upscaling", options: Upscaler.allCases, selection: $upscaler) { $0.label }
                }
                SettingRow(title: "Frame generation", badge: "Experimental") {
                    Toggle("Frame generation", isOn: $frameGeneration).disabled(!GraphicsOptions.frameGenerationAvailable)
                }
                SettingRow(title: "Metal HUD") { Toggle("Metal HUD", isOn: $hud) }
                }.disabled(busy)
            }.panel(fill: true)
            VStack(spacing: 14) {
            VStack(alignment: .leading, spacing: 11) {
                HStack {
                    CardHeader(title: "Players", link: renderer == .main && !busy ? "Change" : nil, action: { showUsers() })
                    if busy { LockNote(text: "Locked") }
                }
                playerRow(profiles[players.primary] ?? DriverProfile(), players.primary, name: labels[players.primary] ?? "armGT", detail: "Player 1")
                if renderer == .main && players.mode != .solo {
                    playerRow(partner.profile, partner.id, name: partner.name, detail: "Player 2 · Split screen")
                } else if renderer == .main {
                    Button { showUsers(.second) } label: {
                        HStack(spacing: 11) {
                            Image(systemName: "plus").font(.system(size: 13, weight: .medium)).frame(width: 36, height: 36)
                                .overlay(Circle().strokeBorder(Color.primary.opacity(0.25), style: StrokeStyle(dash: [3, 3])))
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Add Player 2").font(.system(size: 13, weight: .medium)).foregroundStyle(Color.primary)
                                Text("Split screen on this Mac").font(.system(size: 12))
                            }
                            Spacer(minLength: 0)
                        }.foregroundStyle(Brand.muted).contentShape(Rectangle())
                    }.buttonStyle(BareAction()).disabled(busy)
                }
                Divider()
                DetailRow(symbol: "person.2.wave.2", title: "LAN Battle", value: lanSummary, tint: app.relay == nil ? Brand.muted : Brand.ready) { page = .lan }
                    .padding(.vertical, -5)
            }.panel()
            VStack(alignment: .leading, spacing: 8) {
                CardHeader(title: "Storage", link: "Manage") { page = .storage }
                if let space {
                    SpaceBar(space: space).frame(height: 10)
                    LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 6, alignment: .leading), count: 3), alignment: .leading, spacing: 12) {
                        ForEach(space.items) { SpaceFigure(tint: $0.kind.tint, name: $0.kind.short, bytes: $0.bytes) }
                        SpaceFigure(tint: Color.primary.opacity(0.34), name: "Other", bytes: space.other)
                        SpaceFigure(tint: Color.primary.opacity(0.12), name: "Free", bytes: space.free)
                    }.padding(.vertical, 3)
                } else {
                    Text(cacheMessage ?? "Measuring…").font(.system(size: 13)).foregroundStyle(Brand.muted).frame(maxWidth: .infinity, minHeight: 100, alignment: .topLeading)
                }
                Spacer(minLength: 0)
                Divider()
                DetailRow(symbol: "folder", title: "Saves and logs", value: "Show") { revealData() }.padding(.vertical, -4)
            }.panel(fill: true)
            }.frame(width: 300)
        }.fixedSize(horizontal: false, vertical: true)
    }
    private var proSummary: String {
        if !proAvailable { return proDetail }
        let cost = switch proGraphics {
        case .off: "This is the standard PS4 version."
        case .hd1080: "This adds the extra detail of a PS4 Pro."
        case .qhd: "This is slower and needs more memory."
        case .qhdPlus: "This is the slowest and needs the most memory."
        }
        let lines = max(1080, proGraphics.rawValue)
        return "Renders at \(String(lines * 16 / 9))\u{A0}×\u{A0}\(String(lines)), then scales to \(String(graphicsOptions.width))\u{A0}×\u{A0}\(String(graphicsOptions.height)). \(cost)"
    }
    private var lanSummary: String {
        if app.relay == nil { return lanMode == .join ? "Joining" : "Off" }
        return app.server == nil ? "Hosting" : app.serverState == .open ? app.serverPhase.label : app.serverState.label
    }
    private var partner: (profile: DriverProfile, id: UUID?, name: String) {
        switch players.secondary {
        case .guest: return (DriverProfile(name: "Guest"), nil, "Guest")
        case .original: return (profiles[nil] ?? DriverProfile(), nil, labels[nil] ?? "armGT")
        case .account(let id): return (profiles[id] ?? DriverProfile(), id, labels[id] ?? "armGT")
        }
    }
    private func playerRow(_ profile: DriverProfile, _ id: UUID?, name: String, detail: String) -> some View {
        HStack(spacing: 11) {
            DriverPortrait(profile: profile, index: id.flatMap { players.accounts.firstIndex(of: $0) }.map { $0 + 1 } ?? 0)
                .scaleEffect(0.28).frame(width: 36, height: 36).clipShape(RoundedRectangle(cornerRadius: Brand.Radius.control))
            VStack(alignment: .leading, spacing: 2) {
                Text(name).font(.system(size: 13, weight: .medium)).lineLimit(1)
                Text(detail).font(.system(size: 12)).foregroundStyle(Brand.muted)
            }
            Spacer(minLength: 0)
        }.accessibilityElement(children: .combine)
    }
    private func loadPlayers(_ next: LocalPlayers) throws {
        let profiles = try next.profiles(in: config.data)
        players = next
        self.profiles = profiles
        labels = profiles.mapValues { ($0.flag.isEmpty ? "" : $0.flag + " ") + ($0.name.isEmpty ? "armGT" : $0.name) }
        driver = profiles[next.primary]!
        savedDriver = driver
        driverFolder = config.data
    }

    @discardableResult private func changePlayers(_ edit: (inout LocalPlayers) throws -> Void) -> Bool {
        do {
            guard driverFolder == config.data, dataRoot.isEmpty || Session.folder(dataRoot),
                  try LocalPlayers.read(from: config.data) == players else {
                throw LaunchError("Account data changed or disconnected. Reopen the launcher.")
            }
            var next = players
            try edit(&next)
            try next.save(to: config.data)
            try loadPlayers(next)
            return true
        } catch { app.notice = error.localizedDescription; return false }
    }

    private func showUsers(_ next: SwitchUser.Seat? = nil) {
        guard driver == savedDriver else { app.notice = "Save or undo your profile edits first."; return }
        guard !busy, driverFolder == config.data else { return }
        seat = next
        saves = [:]
        for id in [nil] + players.accounts.map(Optional.some) {
            let file = LocalPlayers.folder(id, in: config.data).appendingPathComponent("saves/download0/gt7save.bin")
            saves[id] = try? file.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate
        }
        switching = true
    }

    private func deleteProfile(_ id: UUID) {
        guard !busy, driverFolder == config.data, driver == savedDriver, let profile = profiles[id] else { return }
        do {
            let wasPrimary = players.primary == id
            var next = players
            try next.delete(id, expected: profile, in: config.data)
            try loadPlayers(next)
            app.notice = wasPrimary ? "Profile and saves moved to Trash. Switched to the original profile."
                                    : "Profile and saves moved to Trash."
        } catch { app.notice = error.localizedDescription }
    }

    private func choosePhoto() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg, .heic]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                       kCGImageSourceCreateThumbnailWithTransform: true,
                                       kCGImageSourceThumbnailMaxPixelSize: 384]
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary),
              let data = NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [.compressionFactor: 0.85]),
              data.count <= 256 * 1024 else { app.notice = "Choose a different profile image."; return }
        driver.photo = data
    }

    private var portrait: some View {
            DriverPortrait(profile: driver, index: players.primary.flatMap { players.accounts.firstIndex(of: $0) }.map { $0 + 1 } ?? 0)
                .scaleEffect(0.27).frame(width: 35, height: 35).clipShape(RoundedRectangle(cornerRadius: 7))
    }

    private func saveProfile() {
        do {
            guard dataRoot.isEmpty || Session.folder(dataRoot) else { throw LaunchError("Reconnect your data drive first.") }
            try LocalPlayers.checkPath(players.primary, in: config.data)
            try driver.save(to: config.playerData)
            try loadPlayers(players)
            app.notice = "Profile saved. Changes apply on next Play."
        } catch { app.notice = error.localizedDescription }
    }

    @ViewBuilder private var profilePage: some View {
        heading("Profile", "Each profile has its own name, photo and GT7 save.")
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 13) {
                Button(action: choosePhoto) {
                    DriverPortrait(profile: driver, index: players.primary.flatMap { players.accounts.firstIndex(of: $0) }.map { $0 + 1 } ?? 0)
                        .scaleEffect(0.40).frame(width: 52, height: 52).clipShape(RoundedRectangle(cornerRadius: Brand.Radius.panel))
                }.buttonStyle(.plain).help("Choose a photo").accessibilityLabel("Choose photo")
                    .overlay(alignment: .bottomTrailing) {
                        Image(systemName: "camera.fill").font(.system(size: 9, weight: .semibold)).foregroundStyle(.white)
                            .frame(width: 20, height: 20).background(Brand.blue, in: Circle()).overlay(Circle().strokeBorder(Brand.panel, lineWidth: 2)).offset(x: 5, y: 5).allowsHitTesting(false)
                    }
                VStack(alignment: .leading, spacing: 3) {
                    Text(labels[players.primary] ?? "armGT").font(.system(size: 17, weight: .semibold)).lineLimit(1)
                    Text(lastSave.map { "Last save " + $0.formatted(date: .abbreviated, time: .shortened) } ?? "No GT7 save yet")
                        .font(.system(size: 13)).foregroundStyle(Brand.muted)
                }
                Spacer()
                if renderer == .main {
                    Button("Players and Controllers…", action: { showUsers() }).disabled(driver != savedDriver)
                }
                Menu {
                    Button("Choose Photo…", action: choosePhoto)
                    if driver.photo != nil { Button("Remove Photo") { driver.photo = nil } }
                    if let id = players.primary {
                        Divider()
                        Button("Delete Profile…", role: .destructive) { deletingProfile = id }.disabled(driver != savedDriver)
                    }
                } label: { Image(systemName: "ellipsis") }
                    .menuStyle(.button).buttonStyle(QuietAction()).menuIndicator(.hidden).fixedSize().accessibilityLabel("More profile options")
            }
            Divider()
            SettingRow(title: "Name", detail: driver.valid ? nil : "Use up to 16 letters, numbers or symbols, without accents or spaces around them.", warning: true) {
                TextField("armGT", text: $driver.name).fieldSurface().frame(width: 230).accessibilityLabel("Profile name")
            }
            SettingRow(title: "Flag") {
                ChoiceMenu(title: "Flag", options: [""] + DriverProfile.regions, selection: $driver.country, width: 230) { code in
                    code.isEmpty ? "No flag" : DriverProfile(country: code).flag + " " + DriverProfile.title(code)
                }
            }
            SettingRow(title: "Allow debug settings", detail: "Shows GT7’s debug menu and gives new saves free cars. Some builds of the game don’t support it. Your existing cars and progress don’t change.") {
                Toggle("Allow debug settings", isOn: $driver.allowDebugSettings)
            }
            if driver != savedDriver {
                Divider()
                HStack {
                    Text("Unsaved changes").font(.system(size: 13)).foregroundStyle(Brand.muted)
                    Spacer()
                    Button("Undo") { driver = savedDriver }
                    Button("Save", action: saveProfile).buttonStyle(PrimaryAction()).disabled(!driver.valid)
                }
            }
        }.panel().disabled(busy || driverFolder != config.data)
            // macOS selects the first text field when the page opens.
            .task {
                try? await Task.sleep(for: .milliseconds(200))
                for window in NSApp.windows where window.firstResponder is NSText { window.makeFirstResponder(nil) }
            }
        VStack(alignment: .leading, spacing: 14) {
            CardHeader(title: "For every profile")
            SettingRow(title: "Game language", detail: autoRuntimeUpdates ? "Changes the next time you press Play."
                                                                         : "Turn on Update runtime on Play under Game files → Advanced to use this.") {
                ChoiceMenu(title: "Game language", options: [""] + GameLanguage.all.map(\.code), selection: $gameLanguage, width: 230) { code in
                    code.isEmpty ? "Same as Mac" : GameLanguage.all.first { $0.code == code }?.title ?? code
                }
            }
            SettingRow(title: "Units", detail: autoRuntimeUpdates ? "Changes speed and distance the next time you press Play. In English, GT7 uses miles unless you choose kilometers."
                                                                 : "Turn on Update runtime on Play under Game files → Advanced to use this.") {
                ChoiceMenu(title: "Units", options: SpeedUnit.allCases, selection: $speedUnit, width: 230) { $0.title }
            }
        }.panel().disabled(busy)
    }
    @ViewBuilder var lanPage: some View {
        if renderer == .main && players.mode == .solo {
            LANPage(mode: Binding(get: { lanMode }, set: { next in
                        guard next != lanMode else { return }
                        app.stopHosting()
                        lanMode = next
                        lan = PrivateLAN(enabled: next != .off)
                    }), invite: $lan.invite,
                    problem: validation != nil ? "Finish setting up your game files first." :
                        trustedPaths != selection ? "armGT runs native code from your game folders. Confirm them once before you host or join." : nil,
                    fix: (validation != nil ? "Set Up" : "Confirm Files…", { if validation != nil { page = setupPage } else { trustOnly = true; showTrust = true } }),
                    busy: busy, serverFolder: root.appendingPathComponent("server"),
                    openServer: openServer, openRequest: openRequest, room: $roomButton, play: { play() })
        } else {
            heading("LAN Battle", "Race friends on your network, without PSN.")
            VStack(alignment: .leading, spacing: 10) {
                Text(renderer == .main ? "LAN Battle needs one player per Mac. Turn off split screen first." : "LAN Battle needs the shadGT renderer.").font(.callout)
                if renderer != .main { Button("Use shadGT") { renderer = .main }.disabled(busy) }
            }.panel()
        }
    }
    /// What other Macs on the network see, or nil while the room is hidden.
    private var announcement: LANRoom? {
        guard announceRoom, let invite = app.relay?.invite else { return nil }
        let endpoint = String(invite.dropFirst("ARMGT_LAN=".count))
        guard let info = app.serverInfo else { return LANRoom(id: roomID, host: savedDriver.name, invite: endpoint) }
        return LANRoom(id: roomID, host: savedDriver.name, room: info.room, track: info.race.track, laps: info.race.laps,
                       open: app.serverState == .open, invite: endpoint)
    }
    /// The server takes the host's seat. This Mac's game joins like any other.
    private func openServer(_ info: LANServer) {
        var session = config
        session.lan = lan
        session.lan.host = true
        if app.server == nil { app.startServer(session, info) } else { app.reopenServer(session, info) }
    }
    var rendererPicker: some View {
        VStack(alignment: .leading, spacing: 8) {
            CardHeader(title: "Renderer", link: "Renderer app file") { page = .files }
            VStack(spacing: 3) { ForEach(Renderer.allCases, id: \.self) { rendererRow($0) } }.padding(.horizontal, -6)
            separateSaves
        }.panel()
    }
    @ViewBuilder var files: some View {
        heading("Game files", "armGT needs Gran Turismo 7 v1.71. It reads your files where they are and doesn’t move them.")
        Label("Drop your game folder or .pkg here", systemImage: "square.and.arrow.down")
            .font(.system(size: 13)).foregroundStyle(Brand.muted).frame(maxWidth: .infinity).frame(height: 52)
            .overlay(RoundedRectangle(cornerRadius: Brand.Radius.panel).strokeBorder(Color.primary.opacity(0.2), style: StrokeStyle(lineWidth: 1, dash: [5, 4])))
        VStack(alignment: .leading, spacing: 14) {
            row("gamecontroller", "Game folder", "Choose a folder or drop it here", $game, importGame: true, about: "Gran Turismo 7 v1.71").disabled(busy)
            Divider()
            row("cpu", "Native stage", "The folder containing armgt-game and runtime/", $stage, about: "The game’s code, translated for your Mac").disabled(busy)
            if GameTools.bundled != nil {
                StageRow(stage: stage, build: app.stageBuild, stopping: app.stopping, ready: !busy && app.server == nil && Session.folder(game),
                         start: buildStage, cancel: app.stop)
            }
            if hasRuntimeUpdate && hasGameCodeTools {
                Divider()
                    SettingRow(title: "Faster game code", symbol: "gauge.with.dots.needle.67percent", detail: "The game uses less CPU in races. The first time you press Play with this on, armGT spends a few minutes building the code from your game files. It needs about 2.5 GB of free space next to the stage. Turn it off to go back to the original code.") {
                        Toggle("Faster game code", isOn: $fasterGameCode).disabled(busy || !autoRuntimeUpdates)
                    }
            }
        }.panel()
        packagePanel
        VStack(alignment: .leading, spacing: 14) {
            Button { showOptional.toggle() } label: {
                HStack(spacing: 8) {
                    Text("Advanced").font(.system(size: 15, weight: .semibold))
                    Text("Renderer app, runtime updates, fonts and compiler").font(.system(size: 12)).foregroundStyle(Brand.muted)
                    Spacer()
                    Image(systemName: "chevron.right").font(.system(size: 11, weight: .semibold)).foregroundStyle(Brand.muted).rotationEffect(.degrees(showOptional ? 90 : 0))
                }.contentShape(Rectangle())
            }.buttonStyle(.plain).accessibilityValue(showOptional ? "Expanded" : "Collapsed")
            if showOptional || !Session.executable(config.daemonBinary) {
            if hasRuntimeUpdate {
                SettingRow(title: "Update runtime on Play", symbol: "arrow.triangle.2.circlepath", detail: "When you press Play, armGT installs its newest runtime in your stage and keeps the old one as a backup. This needs Xcode command line tools and FreeType.") {
                    Toggle("Update runtime on Play", isOn: $autoRuntimeUpdates).disabled(busy)
                }
                Divider()
            }
            row("display", "\(renderer.rawValue) renderer", "armGT Renderer.app or armgt-daemon", renderer == .main ? $mainPath : $directPath, file: true, about: "Draws the game").disabled(busy)
            Divider()
            row("hammer", "Compiler checkout", GameTools.bundled == nil ? "Trusted armGT source folder for on-demand compilation" : "Not needed. For developers testing their own compiler", $checkout, optional: true)
            Divider()
            row("textformat", "Fonts", "Use the stage’s fallback fonts", $fonts, optional: true)
            Divider()
            row("shippingbox", "System modules", "No system folder required", $modules, optional: true)
            }
        }.panel().disabled(busy)
    }
    private func buildStage() {
        guard !busy, let tools = GameTools.bundled else { return }
        let missing = MissingTool.find()
        guard missing.isEmpty else { app.notice = MissingTool.message(missing); return }
        Session.clearQuarantine(tools.compiler.resolvingSymlinksInPath().path)
        Session.clearQuarantine(tools.resources.appendingPathComponent("cpu").path)
        app.buildStage(config, tools: tools) { stage = $0; validationID += 1 }
    }
    var packagePanel: some View {
        VStack(alignment: .leading, spacing: 14) {
            let open = showInstaller || needsGame || job != nil
            Button { showInstaller.toggle() } label: {
                HStack(spacing: 8) {
                    Text("Install from package").font(.system(size: 15, weight: .semibold))
                    if !open { Text("Extract a .pkg or apply an update").font(.system(size: 12)).foregroundStyle(Brand.muted) }
                    Spacer()
                    if !needsGame && job == nil {
                        Image(systemName: "chevron.right").font(.system(size: 11, weight: .semibold)).foregroundStyle(Brand.muted).rotationEffect(.degrees(open ? 90 : 0))
                    }
                }.contentShape(Rectangle())
            }.buttonStyle(.plain).disabled(needsGame || job != nil).accessibilityValue(open ? "Expanded" : "Collapsed")
            if open {
            Text("armGT can extract a .pkg that you dumped from your own console. You need to choose a package tool, because armGT doesn’t include one. It doesn’t include any keys either.")
                .font(.system(size: 13)).foregroundStyle(Brand.muted).fixedSize(horizontal: false, vertical: true)
            Group {
                row("wrench.and.screwdriver", "Package tool", "PkgTool.Core from LibOrbisPkg", $pkgTool, file: true)
                Divider()
                HStack(spacing: 12) {
                    Image(systemName: "key").font(.system(size: 15)).frame(width: 24).foregroundStyle(Brand.muted)
                    Text("Passcode").font(.system(size: 13, weight: .medium))
                    Spacer()
                    TextField("Optional · 32 characters", text: $passcode)
                        .font(.system(size: 12, design: .monospaced)).fieldSurface().frame(maxWidth: 320)
                        .autocorrectionDisabled().accessibilityLabel("Package passcode")
                }
            }.disabled(busy)
            if let job {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(job.phase).fontWeight(.medium)
                        Text(job.title).foregroundStyle(Brand.muted).lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Button("Cancel") { app.installing?.cancel() }.disabled(job.phase == "Applying update…")
                    }
                    if let p = job.progress {
                        ProgressView(value: p.fraction)
                        HStack {
                            Text("\(ByteCountFormatter.string(fromByteCount: p.done, countStyle: .file)) of \(ByteCountFormatter.string(fromByteCount: p.total, countStyle: .file))")
                            Spacer()
                            Text(p.fraction.formatted(.percent.precision(.fractionLength(0))))
                        }.font(.caption).monospacedDigit().foregroundStyle(Brand.muted)
                        if !p.file.isEmpty {
                            Text(p.file).font(.caption).foregroundStyle(.tertiary).lineLimit(1).truncationMode(.middle)
                        }
                    } else {
                        ProgressView().progressViewStyle(.linear)
                    }
                }.padding(.top, 2)
            } else {
                HStack {
                    Button("Install Game…", systemImage: "square.and.arrow.down") { choosePackage(update: false) }
                    Button("Apply Update…", systemImage: "arrow.triangle.2.circlepath") { choosePackage(update: true) }
                        .disabled(!Session.folder(game))
                    Spacer()
                }.disabled(busy)
                Text("If an install stops halfway, start it again and it continues. Apply Update replaces the older files in your game folder.")
                    .font(.caption).foregroundStyle(Brand.muted).fixedSize(horizontal: false, vertical: true)
            }
            }
        }.panel()
    }
    private func workerLabel(_ n: Int) -> String {
        renderer == .main && waitForShaders ? String(n) : "\(n) + \(n)"
    }
    @ViewBuilder var graphics: some View {
        heading("Graphics", "Settings apply the next time you press Play.")
        rendererPicker.disabled(busy)
        VStack(alignment: .leading, spacing: 12) {
            CardHeader(title: "PS4 Pro render resolution", badge: "Experimental")
            StopSlider(title: "PS4 Pro graphics", stops: ProGraphics.allCases.map(\.label), selection: proStop).disabled(!proAvailable)
            Text(proDetail + (proAvailable && proGraphics != .off ? " On your first visit to a track, some objects can be black until armGT has built their shaders." : ""))
                .font(.system(size: 12)).foregroundStyle(Brand.muted).fixedSize(horizontal: false, vertical: true)
        }.panel().disabled(busy)
        VStack(alignment: .leading, spacing: 14) {
            CardHeader(title: "Display")
            SettingRow(title: "Upscaling", detail: upscalerDetail) {
                ChoiceMenu(title: "Upscaling", options: Upscaler.allCases, selection: $upscaler) { $0.label }
            }
            Divider()
            SettingRow(title: "Output resolution", detail: "The size of the final image on your screen. GT7 always runs fullscreen.") {
                ChoiceMenu(title: "Output resolution", options: OutputResolution.allCases, selection: $resolution, label: resolutionLabel)
            }
            Divider()
            SettingRow(title: "Frame generation", badge: "Experimental", detail: GraphicsOptions.frameGenerationAvailable
                 ? "MetalFX adds a generated frame between real ones when the game drops below about 55 FPS. Fast scenes can look wrong, and the controls react a little later."
                 : "Frame generation requires macOS 26 or newer.") {
                Toggle("Frame generation", isOn: $frameGeneration).disabled(!GraphicsOptions.frameGenerationAvailable)
            }
        }.panel().disabled(busy)
        VStack(alignment: .leading, spacing: 14) {
            CardHeader(title: "Performance", link: renderer == .main ? "Prepare shaders" : nil) { page = .storage }
            SettingRow(title: "Metal HUD", detail: "Shows the frame rate and GPU use over the game.") { Toggle("Metal performance HUD", isOn: $hud) }
            if renderer == .main {
                Divider()
                SettingRow(title: "Wait for shaders", detail: "The game pauses until new shaders are ready, so effects don’t flicker. The first visit to a track can pause for a while.") {
                    Toggle("Wait for shaders", isOn: $waitForShaders)
                }
            }
            Divider()
            SettingRow(title: "Shader workers", detail: config.synchronousShaders ? "Only the parallel workers run while waiting for shaders." : "How many shaders armGT compiles at once. Choose a lower number if other apps slow down.") {
                ChoiceStrip(title: "Shader workers", options: [2, 4, 6], selection: $workers, label: workerLabel).fixedSize()
            }
        }.panel().disabled(busy)
    }
    @ViewBuilder var storage: some View {
        heading("Storage", "Saves and logs are separate for each renderer.")
        if let space {
            VStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(SpaceUse.text(space.items.reduce(0) { $0 + $1.bytes })).font(.system(size: 28, weight: .semibold)).tracking(-0.7).monospacedDigit()
                    Text("Used by GT7 and armGT").font(.system(size: 12)).foregroundStyle(Brand.muted)
                }
                SpaceBar(space: space).frame(height: 20)
                VStack(spacing: 0) {
                    ForEach(space.items) { item in
                        SpaceRow(item: item)
                        Divider()
                    }
                    SpaceRow(tint: Color.primary.opacity(0.34), name: "Everything else", detail: "Other files on \(space.drive)", bytes: space.other)
                    Divider()
                    SpaceRow(tint: Color.primary.opacity(0.12), name: "Free", detail: "Available on \(space.drive)", bytes: space.free)
                }
            }.panel()
        }
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 3) {
                    CardHeader(title: "shadGT shader cache")
                    Text(usage.map { "\($0.formatted) in \($0.files.formatted()) \($0.files == 1 ? "file" : "files")" } ?? (cacheMessage == nil ? "Measuring…" : "Unavailable"))
                        .font(.system(size: 13)).monospacedDigit().foregroundStyle(Brand.muted)
                        .help(usage.map { "\($0.libraries.formatted()) Metal libraries and \($0.blocks.formatted()) pipeline blocks" } ?? "")
                }
                Button { refreshID += 1 } label: { Image(systemName: "arrow.clockwise") }
                    .disabled(reading || clearing).help("Measure again").accessibilityLabel("Measure storage again")
                Button("Clear Cache…", role: .destructive) { showClear = true }
                    .disabled(busy || reading || (usage?.files ?? 0) == 0)
                Button("Prepare Now") {
                    if trustedPaths == selection { app.prepare(config) } else { confirmPreparation = true }
                }.disabled(busy || renderer != .main || mainPath.isEmpty || (usage?.files ?? 0) == 0)
            }
            if let progress = app.preparation {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(progress.title).font(.system(size: 13, weight: .medium))
                        Spacer()
                        Text(progress.detail).font(.system(size: 12)).monospacedDigit().foregroundStyle(Brand.muted)
                    }
                    if let fraction = progress.fraction { ProgressView(value: fraction) } else { ProgressView().progressViewStyle(.linear) }
                    Text(progress.message).font(.system(size: 12)).foregroundStyle(Brand.muted)
                }
            }
            Text(cacheMessage ?? (app.playingSince != nil ? "Stop the session before clearing the cache." : "Clearing the cache doesn’t touch your saves. The next session can stutter while armGT builds the shaders again."))
                .font(.system(size: 12)).foregroundStyle(Brand.muted).fixedSize(horizontal: false, vertical: true)
            Divider()
            SettingRow(title: "Prepare after playing", detail: renderer == .main ? "After you close GT7, armGT builds the shaders it recorded, using Xcode’s Metal tools. If you cancel, it keeps the ones it finished." : "Switch to shadGT to prepare shaders. Direct uses a separate renderer.") {
                Toggle("Prepare after playing with shadGT", isOn: $autoPrepare).disabled(busy)
            }
        }.panel()
        VStack(alignment: .leading, spacing: 14) {
            CardHeader(title: "Data", link: "Open \(renderer.rawValue) data folder", action: revealData)
            row("externaldrive", "Data location", "Application Support", $dataRoot, optional: true).disabled(busy)
            Text("If you change the location, your existing saves and caches stay in the old one.").font(.system(size: 12)).foregroundStyle(Brand.muted).padding(.leading, 36)
        }.panel()
    }
    var guide: some View {
        VStack(alignment: .leading, spacing: 16) {
            heading("Set up armGT", "Use your own game files. No full PS4 system folder is needed.", symbol: "book")
            Text("1. In Game files, choose the extracted game folder containing sce_sys/param.sfo. To install from your own .pkg, choose PkgTool.Core (LibOrbisPkg) under Install from package, then Install Game and Apply Update.")
            Text("2. Choose Build Stage under Game files, or select a stage you already have. It needs Xcode command line tools and FreeType, which you can install in Terminal:")
            Text("xcode-select --install\nbrew install freetype").font(.system(.callout, design: .monospaced)).textSelection(.enabled)
            Text("3. Pick shadGT or Direct in Graphics. Release builds include both renderers. Only use stages and renderers you trust.")
            HStack { Spacer(); Button("Done") { showGuide = false }.buttonStyle(PrimaryAction()).keyboardShortcut(.defaultAction) }
        }.padding(26).frame(width: 490)
    }
}


private struct DriverPortrait: View {
    let profile: DriverProfile
    let index: Int
    var body: some View {
        ZStack {
            if let data = profile.photo, let image = NSImage(data: data) {
                Image(nsImage: image).resizable().scaledToFill()
            } else {
                let colors: [Color] = [.blue, .red, .green, .pink]
                let tint = colors[index % colors.count]
                Rectangle().fill(LinearGradient(colors: [tint, tint.opacity(0.72)], startPoint: .topLeading, endPoint: .bottomTrailing))
                Path { p in
                    p.addLines([CGPoint(x: 74, y: 128), CGPoint(x: 118, y: 0), CGPoint(x: 144, y: 0), CGPoint(x: 100, y: 128)])
                    p.addLines([CGPoint(x: 108, y: 128), CGPoint(x: 152, y: 0), CGPoint(x: 160, y: 0), CGPoint(x: 116, y: 128)])
                }.fill(.white.opacity(0.22))
                Text((profile.name.first.map(String.init) ?? "A").uppercased())
                    .font(.system(size: 66, weight: .heavy)).italic().foregroundStyle(.white)
            }
        }.frame(width: 128, height: 128).clipShape(Circle())
    }
}

private struct SwitchUser: View {
    typealias Partner = LocalPlayers.Partner
    typealias Mode = LocalPlayers.Mode
    let players: LocalPlayers
    let profiles: [UUID?: DriverProfile]
    enum Seat { case first, second }
    let multiplayer: Bool
    /// Opens on this player’s choices instead of the list of both.
    let start: Seat?
    let saves: [UUID?: Date]
    let cancel: () -> Void
    let remove: (UUID) -> Void
    let select: (Partner, DriverProfile?, Mode?) -> Void

    private enum Page { case seats, primary, partner }
    @State private var page: Page = .seats
    @State private var cursor = 0
    @State private var steering = false
    @State private var mode: Mode = .controller
    @State private var creating = false
    @State private var draft = DriverProfile()
    @State private var previous: Int?
    @State private var pads: [GCController] = []
    @State private var lit: [GCController] = []
    @State private var originals: [GCColor?] = []
    @FocusState private var focused: Bool
    @Environment(\.accessibilityReduceMotion) var reduceMotion

    private var paired: Bool { multiplayer && players.mode != .solo }
    private var primary: Partner { Partner(players.primary) }
    private var choices: [Partner] {
        let users: [Partner] = [.original] + players.accounts.map(Partner.account)
        return page == .partner ? [.guest] + users.filter { $0 != primary } : users
    }
    private var devices: [Mode] {
        var modes: [Mode] = [.controller, .swapped, .keyboard, .mirror]
        if players.mode == .independent { modes.append(.independent) }
        return modes
    }
    private func profile(_ user: Partner) -> DriverProfile {
        switch user {
        case .guest: return DriverProfile(name: "Guest")
        case .original: return profiles[nil] ?? DriverProfile()
        case .account(let id): return profiles[id] ?? DriverProfile()
        }
    }
    private func name(_ user: Partner) -> String {
        let value = profile(user).name
        return value.isEmpty ? "armGT" : value
    }
    private func padName(_ index: Int) -> String {
        guard pads.indices.contains(index) else { return "Controller \(index + 1) · Offline" }
        let pad = pads[index]
        let label = pad.vendorName ?? pad.productCategory
        return pads.filter { ($0.vendorName ?? $0.productCategory) == label }.count > 1 ? "\(label) · \(index + 1)" : label
    }
    private func device(_ input: Mode) -> String {
        switch input {
        case .solo: "Not connected"
        case .controller: padName(1)
        case .swapped: padName(0)
        case .keyboard: "Mac keyboard"
        case .mirror: "Mirror P1"
        case .independent: "Controller 2 + keyboard"
        }
    }
    private var primaryDevice: String {
        let index = paired && players.mode == .swapped ? 1 : 0
        if pads.indices.contains(index) { return padName(index) }
        return paired && (players.mode == .keyboard || players.mode == .independent)
            ? "Connect a controller" : "Mac keyboard"
    }

    private func open(_ second: Bool) {
        page = second ? .partner : .primary
        mode = paired ? players.mode : pads.isEmpty ? .swapped : pads.count == 1 ? .keyboard : .controller
        cursor = choices.firstIndex(of: second ? players.secondary : primary) ?? 0
        focused = true
    }
    private func back() {
        if page == .seats || !multiplayer || start != nil { cancel(); return }
        cursor = page == .partner ? 1 : 0
        page = .seats
        focused = true
    }
    private func move(_ step: Int) {
        steering = true
        cursor = min(page == .seats ? 1 : choices.count, max(0, cursor + step))
    }
    private func horizontal(_ step: Int) {
        if page == .partner, let index = devices.firstIndex(of: mode) {
            mode = devices[(index + step + devices.count) % devices.count]
        } else { move(step) }
    }
    private func choose() {
        if page == .seats { open(cursor == 1) }
        else if choices.indices.contains(cursor) {
            select(choices[cursor], nil, page == .partner ? mode : nil)
        } else {
            draft = DriverProfile(name: "Player \(players.accounts.count + 2)", debugSettings: false)
            creating = true
        }
    }

    private func poll() {
        guard NSApp.isActive, NSApp.keyWindow != nil else { light([]); previous = nil; return }
        let connected = GCController.controllers().filter { $0.extendedGamepad != nil }
        if !connected.elementsEqual(pads, by: { $0 === $1 }) { pads = connected; previous = nil }
        var ordered = connected
        if (page == .partner ? mode : players.mode) == .swapped && ordered.count > 1 { ordered.swapAt(0, 1) }
        light(ordered)
        guard !creating else { previous = nil; return }
        var buttons = 0
        for pad in connected.compactMap(\.extendedGamepad) {
            if pad.dpad.left.isPressed || pad.leftThumbstick.xAxis.value < -0.65 { buttons |= 1 }
            if pad.dpad.right.isPressed || pad.leftThumbstick.xAxis.value > 0.65 { buttons |= 2 }
            if pad.buttonA.isPressed { buttons |= 4 }
            if pad.buttonB.isPressed { buttons |= 8 }
            if pad.dpad.up.isPressed || pad.leftThumbstick.yAxis.value > 0.65 { buttons |= 16 }
            if pad.dpad.down.isPressed || pad.leftThumbstick.yAxis.value < -0.65 { buttons |= 32 }
        }
        defer { previous = buttons }
        guard let previous else { return }
        let pressed = buttons & ~previous
        if pressed & 8 != 0 { back() }
        else if pressed & 4 != 0 { choose() }
        else if pressed & 1 != 0 { horizontal(-1) }
        else if pressed & 2 != 0 { horizontal(1) }
        else if pressed & 16 != 0 { move(-1) }
        else if pressed & 32 != 0 { move(1) }
    }

    private func light(_ controllers: [GCController]) {
        let singleP2 = controllers.count == 1 && (page == .partner ? mode : players.mode) == .swapped
        let next = controllers.count < 2 && !singleP2 ? [] : Array(controllers.prefix(4))
        guard !next.elementsEqual(lit, by: { $0 === $1 }) else { return }
        for (pad, old) in zip(lit, originals) {
            if let old { pad.light?.color = old }
        }
        lit = next
        originals = next.map { $0.light?.color }
        let colors: [(Float, Float, Float)] = [(0, 0.28, 1), (1, 0.05, 0.08), (0, 1, 0.27), (1, 0.13, 0.66)]
        for (pad, color) in zip(next, colors.dropFirst(singleP2 ? 1 : 0)) {
            pad.light?.color = GCColor(red: color.0, green: color.1, blue: color.2)
        }
    }

    private func tag(_ second: Bool) -> some View {
        let tint: Color = second ? .red : .blue
        return Text(second ? "P2" : "P1").font(.system(size: 10, weight: .bold))
            .foregroundStyle(tint).padding(.horizontal, 5).padding(.vertical, 2)
            .background(tint.opacity(0.13), in: RoundedRectangle(cornerRadius: 4))
    }
    private func portrait(_ user: Partner, size: CGFloat) -> some View {
        let index = (user == .original ? 0 : players.accounts.firstIndex { .account($0) == user }.map { $0 + 1 }) ?? 1
        return DriverPortrait(profile: profile(user), index: index)
            .scaleEffect(size / 128).frame(width: size, height: size)
    }
    private func seat(_ second: Bool) -> some View {
        let empty = second && !paired
        let user = second ? players.secondary : primary
        let input = second ? device(players.mode) : primaryDevice
        return HStack(spacing: 12) {
            if empty {
                Image(systemName: "person.fill").foregroundStyle(Brand.muted).frame(width: 38, height: 38)
                    .overlay { Circle().strokeBorder(.secondary.opacity(0.5), style: StrokeStyle(dash: [3, 3])) }
            } else { portrait(user, size: 38) }
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    tag(second)
                    Text(empty ? "Player 2" : (profile(user).flag.isEmpty ? "" : profile(user).flag + " ") + name(user)).fontWeight(.semibold).lineLimit(1)
                }
                HStack(spacing: 5) {
                    if !empty {
                        Image(systemName: input == "Mac keyboard" ? "keyboard" : "gamecontroller.fill")
                            .foregroundStyle(second ? Color.red : Color.blue)
                    }
                    Text(input).lineLimit(1).help(input)
                }.font(.caption).foregroundStyle(Brand.muted)
            }
            Spacer(minLength: 0)
            Button { open(second) } label: {
                if empty { Label("Add Player 2", systemImage: "plus") }
                else { Text("Switch profile") }
            }.buttonStyle(QuietAction()).focusable(false)
                .overlay { if steering && cursor == (second ? 1 : 0) { RoundedRectangle(cornerRadius: 7).stroke(.tint.opacity(0.65)) } }
        }.frame(height: 65).contentShape(Rectangle()).onTapGesture { open(second) }
    }

    private func subtitle(_ user: Partner?) -> String {
        let id: UUID?
        switch user {
        case nil: return "Starts a new GT7 save"
        case .guest: return "Temporary, for Player 2 only"
        case .original: id = nil
        case .account(let account): id = account
        }
        return saves[id].map { "Last save " + $0.formatted(date: .abbreviated, time: .shortened) } ?? "No GT7 save yet"
    }
    private func tile(_ i: Int) -> some View {
        let user = choices.indices.contains(i) ? choices[i] : nil
        let title = user.map { (profile($0).flag.isEmpty ? "" : profile($0).flag + " ") + name($0) } ?? "New profile"
        let active = cursor == i
        let current = user != nil && user == (page == .partner ? (paired ? players.secondary : nil) : primary)
        return Button {
            cursor = i
            choose()
        } label: {
            HStack(spacing: 11) {
                if let user { portrait(user, size: 34) }
                else { Image(systemName: "plus").font(.system(size: 14, weight: .medium)).frame(width: 34, height: 34).foregroundStyle(Brand.muted).background(Brand.field, in: Circle()) }
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.system(size: 13, weight: .medium)).lineLimit(1)
                    Text(subtitle(user)).font(.system(size: 12)).foregroundStyle(Brand.muted).lineLimit(1)
                }
                Spacer(minLength: 8)
                if user == primary { tag(false) } else if paired && user == players.secondary { tag(true) }
                Image(systemName: "checkmark.circle.fill").font(.system(size: 14)).foregroundStyle(Brand.link).opacity(current ? 1 : 0)
            }.padding(.horizontal, 10).frame(height: 50)
                .background(active ? Brand.selection : .clear, in: RoundedRectangle(cornerRadius: Brand.Radius.control))
                .contentShape(Rectangle())
        }.buttonStyle(.plain).focusable(false)
            .accessibilityLabel(title).accessibilityAddTraits(active ? .isSelected : [])
            .contextMenu {
                if case .account(let id) = user {
                    Button("Delete Profile…", systemImage: "trash", role: .destructive) { remove(id) }
                }
            }
    }

    private var chooser: some View {
        VStack(alignment: .leading, spacing: 12) {
            if page == .partner {
                HStack {
                    Text("Controls").font(.system(size: 13))
                    ChoiceMenu(title: "Controls", options: devices, selection: $mode, label: device).focusable(false)
                    Spacer(minLength: 0)
                    Image(systemName: "arrow.left.arrow.right").font(.caption).foregroundStyle(Brand.muted)
                        .help("Use Left and Right to change controls")
                }
            }
            ScrollViewReader { reader in
                ScrollView {
                    VStack(spacing: 3) {
                        ForEach(0...choices.count, id: \.self) { i in tile(i).id(i) }
                    }
                }.onChange(of: cursor, initial: true) {
                    withAnimation(reduceMotion ? nil : .easeOut(duration: 0.15)) { reader.scrollTo(cursor, anchor: .center) }
                }
            }.frame(height: min(265, CGFloat(choices.count + 1) * 53 - 3)).padding(.horizontal, -6)
            HStack {
                Text(page == .primary ? "Saves are also separate for each renderer." :
                    mode == .mirror ? "P1 controls both cars." : "Choose who uses these controls.")
                    .foregroundStyle(Brand.muted).font(.caption)
                Spacer()
                if page == .partner && paired {
                    Button("Remove P2", role: .destructive) { select(.guest, nil, .solo) }
                        .buttonStyle(.borderless).foregroundStyle(.red)
                }
            }
        }.padding(.top, 12)
    }

    var body: some View {
        VStack(spacing: 0) {
            if page == .seats {
                PopoverHeader(symbol: "gamecontroller", title: "Players", detail: paired ? "Two players · Split screen" : "One player") {}
                    .padding(.horizontal, -16).padding(.top, -16)
            } else { HStack(spacing: 7) {
                if start != nil || !multiplayer {
                    Image(systemName: page == .partner ? "gamecontroller" : "person.crop.circle").font(.system(size: 20)).foregroundStyle(Brand.link).frame(width: 30).padding(.trailing, 5)
                }
                if page != .seats && multiplayer && start == nil {
                    Button(action: back) { Image(systemName: "chevron.left") }
                        .buttonStyle(.plain).accessibilityLabel("Back")
                    tag(page == .partner)
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text(page == .partner ? "Player 2" : "Switch profile").font(.system(size: 17, weight: .semibold)).tracking(-0.3)
                    Text(page == .partner ? "Split screen" : "Each profile has its own GT7 save").font(.system(size: 12)).foregroundStyle(Brand.muted)
                }
                Spacer()
            }.padding(.horizontal, 16).frame(height: 68).background { Dither(kind: .header) }.background(Brand.panel)
                .overlay(alignment: .bottom) { Divider() }.padding(.horizontal, -16).padding(.top, -16) }
            if page == .seats {
                seat(false)
                Divider()
                seat(true)
                if paired {
                    Divider()
                    Text("Only P1’s save is loaded. Select split screen in GT7.")
                        .font(.caption).foregroundStyle(Brand.muted).padding(.top, 10)
                }
            } else { chooser }
        }.padding(16).frame(width: 430)
        .background(Brand.base)
        .onDisappear { light([]) }
        .focusable().focusEffectDisabled().focused($focused)
        .onAppear { poll(); if !multiplayer { open(false) } else if let start { open(start == .second) }; focused = true }
        .onKeyPress(.leftArrow) { horizontal(-1); return .handled }
        .onKeyPress(.rightArrow) { horizontal(1); return .handled }
        .onKeyPress(.upArrow) { move(-1); return .handled }
        .onKeyPress(.downArrow) { move(1); return .handled }
        .onKeyPress(.return) { choose(); return .handled }
        .onKeyPress(.escape) { back(); return .handled }
        .onReceive(Timer.publish(every: 1.0 / 30, on: .main, in: .common).autoconnect()) { _ in poll() }
        .sheet(isPresented: $creating, onDismiss: { focused = true }) {
            VStack(alignment: .leading, spacing: 16) {
                Text("New profile").font(.system(size: 17, weight: .semibold))
                TextField("Name", text: $draft.name).fieldSurface()
                Picker("Flag", selection: $draft.country) {
                    Text("No flag").tag("")
                    ForEach(DriverProfile.regions, id: \.self) { code in
                        Text(DriverProfile(country: code).flag + " " + DriverProfile.title(code)).tag(code)
                    }
                }
                Toggle("Allow debug settings", isOn: $draft.allowDebugSettings)
                    .toggleStyle(.switch).tint(Brand.blue).controlSize(.small)
                Text(draft.valid && !draft.name.isEmpty
                     ? (draft.allowDebugSettings ? "This stage may give the new profile all cars at startup." : "Start a new save without the free cars on supported stages.")
                     : "Enter 1–16 printable ASCII characters without outer spaces.")
                    .foregroundStyle(Brand.muted)
                HStack {
                    Spacer()
                    Button("Cancel") { creating = false }.buttonStyle(QuietAction()).keyboardShortcut(.cancelAction)
                    Button("Create") {
                        creating = false
                        select(.guest, draft, page == .partner ? mode : nil)
                    }.buttonStyle(PrimaryAction()).keyboardShortcut(.defaultAction).disabled(!draft.valid || draft.name.isEmpty)
                }
            }.padding(24).frame(width: 380)
        }
    }
}

/// Builds the first native stage, or a newer one, under Game files.
struct StageRow: View {
    let stage: String
    let build: StageBuild?
    let stopping, ready: Bool
    let start, cancel: () -> Void
    @State private var confirm = false
    @State private var missing: [MissingTool] = []

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let build {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(build.phase).fontWeight(.medium)
                        Spacer()
                        Button("Cancel", action: cancel).disabled(stopping)
                    }
                    ProgressView(value: build.fraction)
                    Text(build.remaining() ?? "You can keep using your Mac. It may feel slower.")
                        .font(.caption).monospacedDigit().foregroundStyle(Brand.muted)
                }
            } else if stage.isEmpty || Session.executable(stage + "/armgt-game") {
                HStack(alignment: .firstTextBaseline, spacing: 12) {
                    Text(detail).font(.system(size: 13)).foregroundStyle(Brand.muted).fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                    Button(stage.isEmpty ? "Build Stage…" : "Rebuild Stage…") { confirm = true }.disabled(!ready || !missing.isEmpty)
                }
                .confirmationDialog(stage.isEmpty ? "Build your native stage?" : "Rebuild your native stage?", isPresented: $confirm) {
                    Button(stage.isEmpty ? "Build" : "Rebuild", action: start)
                    Button("Cancel", role: .cancel) {}
                } message: {
                    Text(stage.isEmpty
                         ? "armGT translates your own game files and saves the result in its data folder. It takes 10 to 40 minutes, depending on your Mac, and needs about 5 GB of free space."
                         : "armGT translates your own game files again and saves the result next to your current stage. It takes 10 to 40 minutes, depending on your Mac, and needs about 5 GB of free space. Your current stage, saves and shaders stay as they are.")
                }
                if !missing.isEmpty { MissingToolsNote(missing: missing) }
            }
        }.padding(.leading, 36)
        .task { await check() }
        // Coming back from Terminal, or from Apple’s installer.
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in Task { await check() } }
    }
    private func check() async { missing = await Task.detached { MissingTool.find() }.value }
    private var detail: String {
        if stage.isEmpty { return "Your game’s code, translated for Mac. Choose your game folder, then build it here. It needs a decrypted dump, and converts the game’s code files by itself." }
        return StageBuild.version(of: stage) < StageBuild.codeVersion
            ? "This stage was built by an older armGT. Rebuild it to get every fix in this version. It’s optional if your game runs well."
            : "This stage has the current game code. You only need to rebuild it if something is wrong with it."
    }
}

/// Says exactly what to install before a stage can be built, with commands to copy.
struct MissingToolsNote: View {
    let missing: [MissingTool]

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(missing.count == 1 ? "Install \(missing[0].name) to build a stage" : "Install these to build a stage", systemImage: "exclamationmark.triangle.fill")
                .fontWeight(.medium).foregroundStyle(Brand.warning)
            ForEach(missing, id: \.self) { tool in
                VStack(alignment: .leading, spacing: 4) {
                    if missing.count > 1 { Text(tool.name).font(.callout) }
                    HStack {
                        Text(tool.command).font(.system(.callout, design: .monospaced)).textSelection(.enabled)
                        Spacer(minLength: 0)
                        Button("Copy") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(tool.command, forType: .string)
                        }.accessibilityLabel("Copy the command for \(tool.name)")
                    }
                    if tool == .freeType && !Session.executable(MissingTool.homebrew) {
                        Text("This needs Homebrew. Install it from [brew.sh](https://brew.sh) first.").font(.caption).foregroundStyle(Brand.muted)
                    }
                }
            }
            Text("Paste \(missing.count == 1 ? "the command" : "each command") into Terminal and wait for it to finish. armGT checks again when you come back.")
                .font(.caption).foregroundStyle(Brand.muted).fixedSize(horizontal: false, vertical: true)
        }
        .padding(12)
        .background(Brand.warning.opacity(0.1), in: RoundedRectangle(cornerRadius: Brand.Radius.panel))
    }
}
