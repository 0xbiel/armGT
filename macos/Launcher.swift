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
            .defaultSize(width: 940, height: 660)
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
    enum Page: String, CaseIterable {
        case overview = "Overview", lan = "LAN Battle", files = "Game files", graphics = "Graphics", controls = "Controls", storage = "Storage"
        var symbol: String {
            switch self {
            case .overview: "square.grid.2x2"
            case .lan: "person.2.wave.2"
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
        case .off: "The game image is scaled to the output resolution without extra processing."
        case .spatial: "Sharpens and upscales each frame on its own. Low cost and no ghosting."
        case .temporal: "Combines several frames for a smoother, anti-aliased image. Motion is estimated from the image, so fast movement can ghost."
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
            let detail = "GT7 uses its PS4 Pro graphics at \(proGraphics == .qhd ? "2560 × 1440" : "3200 × 1800"). Slower than standard graphics, and it needs more memory."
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
    func play(confirmed: Bool = false) {
        guard !busy, validation == nil else { return }
        guard dataRoot.isEmpty || Session.folder(dataRoot) else { app.notice = "Reconnect your data drive first."; return }
        guard driverFolder == config.data, driver == savedDriver else {
            app.notice = "Load or save your local account before playing."
            return
        }
        guard confirmed || trustedPaths == selection else { showTrust = true; return }
        if confirmed {
            trustedPaths = selection
            Session.clearQuarantine(config.daemon)
            Session.clearQuarantine(Bundle.main.bundlePath + "/Contents/Helpers/armgt-fuse")
            Session.clearQuarantine(Bundle.main.bundlePath + "/Contents/Resources/cpu")
        }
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
    func row(_ symbol: String, _ title: String, _ hint: String, _ value: Binding<String>, file: Bool = false, optional: Bool = false, importGame: Bool = false) -> some View {
        HStack(spacing: 12) {
            Image(systemName: symbol).frame(width: 24).font(.title3).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 4) {
                Text(title).fontWeight(.medium)
                Text(value.wrappedValue.isEmpty ? hint : value.wrappedValue)
                    .lineLimit(1).truncationMode(.middle).font(.caption).foregroundStyle(.secondary)
                    .help(value.wrappedValue.isEmpty ? hint : value.wrappedValue)
            }
            Spacer()
            if optional && !value.wrappedValue.isEmpty {
                Button("Reset") { value.wrappedValue = "" }.buttonStyle(.borderless)
            }
            Button(value.wrappedValue.isEmpty ? (importGame ? "Import…" : "Choose…") : "Change…") {
                select(title, value, file: file, importGame: importGame)
            }.accessibilityLabel("Choose \(title)")
        }.frame(minHeight: 40)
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
        let result = await Task.detached(priority: .utility) { () -> (ShaderCache.Usage?, String?, String?) in
            do {
                let info = try FileManager.default.attributesOfFileSystem(forPath: volume)
                let available = (info[.systemFreeSize] as? NSNumber).map { ByteCountFormatter.string(fromByteCount: $0.int64Value, countStyle: .file) }
                return (try cache.measure(), available, nil)
            } catch { return (nil, nil, error.localizedDescription) }
        }.value
        guard !Task.isCancelled, root == cache.root else { return }
        (usage, dataFree, cacheMessage) = result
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
            sidebar.frame(width: 202)
            VStack(spacing: 0) {
                toolbar
                Divider().opacity(0.55)
                ScrollView {
                    VStack(alignment: .leading, spacing: 17) {
                        if let progress = app.preparation {
                            VStack(alignment: .leading, spacing: 9) {
                                HStack {
                                    Label(progress.title, systemImage: "cpu").font(.headline)
                                    Spacer()
                                    Text(progress.detail).monospacedDigit().foregroundStyle(.secondary)
                                }
                                if let fraction = progress.fraction { ProgressView(value: fraction) }
                                else { ProgressView().controlSize(.small) }
                                Text(progress.message).font(.callout).foregroundStyle(.secondary)
                            }.panel()
                        }
                        if let notice = app.notice {
                            HStack { Text(notice).font(.callout); Spacer(); Button { app.notice = nil } label: { Image(systemName: "xmark") }.buttonStyle(.plain).accessibilityLabel("Dismiss") }.panel()
                        }
                        if let validation, app.task == nil, validation != "Checking your folders…" {
                            HStack { Image(systemName: "exclamationmark.circle.fill").foregroundStyle(.orange); Text(validation); Spacer(); Button("Set up") { page = validation.contains("data drive") ? .storage : .files } }.font(.callout).panel()
                        }
                        switch page {
                        case .overview: overview
                        case .lan: lanPage
                        case .files: files
                        case .graphics: graphics
                        case .controls:
                            heading("Controls", "Changes apply the next time you press Play. Controllers and wheels aren’t affected.")
                            if renderer != .main {
                                Label("These keys need the shadGT renderer. Direct uses the default keys.", systemImage: "info.circle").font(.callout).panel()
                            }
                            ControlsEditor(text: $keyMap).disabled(busy)
                        case .storage: storage
                        }
                    }.padding(26).frame(maxWidth: 850).frame(maxWidth: .infinity)
                    .dropDestination(for: URL.self) { urls, _ in
                        guard page == .files, !busy, urls.count == 1, let url = urls.first, url.isFileURL else { return false }
                        useGame(url); return true
                    }
                }.id(page)
            }
            .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 16))
            .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(.separator.opacity(0.28)))
            .padding(9)
        }
    }
    var body: some View {
        dashboard
        .frame(minWidth: 850, minHeight: 580)
        .background(Color(nsColor: .windowBackgroundColor)).ignoresSafeArea(.container, edges: .top)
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
            Button("Trust and Play") { play(confirmed: true) }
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
        .onChange(of: dataRoot) { usage = nil; cacheMessage = nil; dataFree = nil; refreshID += 1 }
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
        Button { showUsers() } label: {
            HStack(spacing: 9) {
                portrait
                VStack(alignment: .leading, spacing: 2) {
                    Text(labels[players.primary] ?? "armGT").fontWeight(.medium).lineLimit(1)
                    Text(renderer == .main && players.mode != .solo ? "Split screen" : "Switch User").font(.caption).foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
                Image(systemName: "chevron.up.chevron.down").font(.caption).foregroundStyle(.secondary)
            }.padding(7).background(.primary.opacity(0.045), in: RoundedRectangle(cornerRadius: 9))
        }.buttonStyle(.plain).disabled(busy || driverFolder != config.data)
            .popover(isPresented: $switching, arrowEdge: .trailing) {
                SwitchUser(players: players, profiles: profiles, multiplayer: renderer == .main, cancel: { switching = false }, remove: { id in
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
        VStack(alignment: .leading, spacing: 5) {
            Canvas { context, size in
                context.withCGContext { cg in
                    let scale = size.width / 81
                    cg.scaleBy(x: scale, y: scale)
                    cg.translateBy(x: 6.6, y: 0)
                    drawWorksMark(cg, lightInk: context.environment.colorScheme == .dark)
                }
            }
            .frame(width: 89, height: 46)
            .accessibilityLabel("armGT")
            .padding(.top, 40).padding(.bottom, 10).padding(.leading, 11)
            switchUserButton
            ForEach(Page.allCases, id: \.self) { item in
                if item == .overview || item == .graphics {
                    Text(item == .overview ? "WORKSPACE" : "SETTINGS").tracking(1).font(.system(size: 10, weight: .medium))
                        .foregroundStyle(.secondary).padding(.leading, 11).padding(.top, 16).padding(.bottom, 3)
                }
                Button { page = item } label: {
                    HStack(spacing: 10) {
                        Image(systemName: item.symbol).frame(width: 18).foregroundStyle(.secondary)
                        Text(item.rawValue).fontWeight(item == page ? .medium : .regular)
                        Spacer()
                    }.padding(10).background(Color.primary.opacity(page == item ? 0.075 : 0), in: RoundedRectangle(cornerRadius: 8)).contentShape(Rectangle())
                }.buttonStyle(.plain).accessibilityAddTraits(page == item ? .isSelected : [])
            }
            Spacer()
            VStack(alignment: .leading, spacing: 13) {
                #if ARMGT_UPDATES
                Button("Check for Updates…", systemImage: "arrow.triangle.2.circlepath") { app.checkUpdates() }
                    .buttonStyle(.plain).disabled(busy)
                #endif
                Button("Setup guide", systemImage: "book") { showGuide = true }.buttonStyle(.plain)
                Divider()
                Label(renderer.rawValue, systemImage: "cpu").fontWeight(.medium)
                Text("v\(Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "–")  ·  Apple Silicon").foregroundStyle(.secondary).font(.caption)
            }.padding(10).padding(.bottom, 12)
        }.padding(.horizontal, 12)
    }
    var toolbar: some View {
        HStack(spacing: 8) {
            Circle().fill(busy || validation == nil ? Color.mint : Color.orange).frame(width: 7, height: 7)
            Text(status).font(.system(size: 12, weight: .medium))
                .task(id: app.task != nil) {
                    codeProgress = nil
                    while app.task != nil, !Task.isCancelled {
                        codeProgress = (try? String(contentsOf: config.progressFile, encoding: .utf8)).flatMap { Int($0) }
                        try? await Task.sleep(for: .seconds(1))
                    }
                }
            Spacer()
            Button("Open Data", systemImage: "folder") { revealData() }.buttonStyle(.borderless).foregroundStyle(.secondary)
            if app.task == nil {
                Button("Play", systemImage: "play.fill") { play() }
                    .buttonStyle(.borderedProminent).tint(Color(red: 0.08, green: 0.39, blue: 0.96))
                    .keyboardShortcut(.defaultAction).disabled(validation != nil || busy)
            } else {
                Button(app.preparation == nil && app.stageBuild == nil ? "Stop" : "Cancel", systemImage: "stop.fill", role: .destructive) { app.stop() }.disabled(app.stopping)
            }
        }.padding(.horizontal, 20).frame(height: 52)
    }
    func heading(_ title: String, _ detail: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title).font(.system(size: 25, weight: .semibold))
            Text(detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }
    @ViewBuilder var overview: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Image(systemName: "flag.checkered")
                Text("ARMGT")
                Text("/").foregroundStyle(.white.opacity(0.65))
                Text("PS4").foregroundStyle(CircuitArt.red)
            }.tracking(1.3).font(.system(size: 10, weight: .semibold)).foregroundStyle(CircuitArt.blue)
            Text("Gran Turismo 7").font(.system(size: 30, weight: .semibold))
            Text(graphicsOptions.summary).font(.callout).foregroundStyle(.white.opacity(0.75))
            Button { page = .files } label: {
                HStack { Text(game.isEmpty ? "Import game" : "Game files"); Image(systemName: "arrow.up.right") }.font(.callout.weight(.medium))
            }.buttonStyle(.plain).padding(.top, 7)
        }.foregroundStyle(.white).padding(24).frame(maxWidth: .infinity, alignment: .leading)
            .background { CircuitArt() }.clipShape(RoundedRectangle(cornerRadius: 14))
        rendererPicker.disabled(busy)
        driverPanel
        HStack(alignment: .top, spacing: 16) {
            VStack(alignment: .leading, spacing: 13) {
                CardHeader(title: "Graphics", symbol: "display", link: "Edit") { page = .graphics }
                Divider()
                fact("Resolution", "\(String(graphicsOptions.width)) × \(String(graphicsOptions.height))")
                fact("PS4 Pro graphics", graphicsOptions.pro.label)
                fact("Upscaling", upscaler.label)
                fact("Shader workers", workerLabel(workers))
                HStack {
                    Text("Metal HUD").foregroundStyle(.secondary)
                    Spacer()
                    Toggle("Metal HUD", isOn: $hud).labelsHidden().toggleStyle(.switch).controlSize(.mini).disabled(busy)
                }
            }.panel(fill: true)
            VStack(spacing: 16) {
                VStack(alignment: .leading, spacing: 13) {
                    CardHeader(title: "Shader cache", symbol: "square.stack.3d.up", link: "Manage") { page = .storage }
                    Divider()
                    HStack(alignment: .firstTextBaseline) {
                        Text(usage?.formatted ?? (cacheMessage == nil ? "Measuring…" : "Unavailable"))
                            .font(.title2.weight(.semibold)).monospacedDigit()
                        Spacer()
                        if let dataFree { Text("\(dataFree) free").font(.callout).foregroundStyle(.secondary).monospacedDigit() }
                    }
                }.panel(fill: true)
                VStack(alignment: .leading, spacing: 13) {
                    CardHeader(title: "LAN Battle", symbol: "network", link: app.relay == nil ? "Host or join" : "Manage") { page = .lan }
                    Divider()
                    Text(app.relay == nil ? "Race friends on your network, without PSN." :
                         app.server == nil ? "Hosting from your own game." :
                         app.serverState == .open ? "Your room is open: \(app.serverPhase.label.lowercased())." : app.serverState.label)
                        .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }.panel(fill: true)
            }
        }.fixedSize(horizontal: false, vertical: true)
    }
    private func fact(_ name: String, _ value: String) -> some View {
        HStack {
            Text(name).foregroundStyle(.secondary)
            Spacer()
            Text(value).monospacedDigit().lineLimit(1)
        }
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

    private func showUsers() {
        guard driver == savedDriver else { app.notice = "Save or undo your profile edits first."; return }
        guard !busy, driverFolder == config.data else { return }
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

    private var driverPanel: some View {
        VStack(alignment: .leading, spacing: 13) {
            HStack(spacing: 13) {
                Button(action: choosePhoto) {
                    DriverPortrait(profile: driver, index: players.primary.flatMap { players.accounts.firstIndex(of: $0) }.map { $0 + 1 } ?? 0)
                        .scaleEffect(0.37).frame(width: 48, height: 48).clipShape(RoundedRectangle(cornerRadius: 10))
                }.buttonStyle(.plain).help("Choose a photo").accessibilityLabel("Choose photo")
                VStack(alignment: .leading, spacing: 3) {
                    Text(labels[players.primary] ?? "armGT").font(.title3.weight(.semibold)).lineLimit(1)
                    Text(lastSave.map { "Last save: " + $0.formatted(date: .abbreviated, time: .shortened) } ?? "No GT7 save yet")
                        .font(.callout).foregroundStyle(.secondary)
                }
                Spacer()
                if renderer == .main {
                    Button("Players and Controllers…", action: showUsers).disabled(driver != savedDriver)
                }
                Menu {
                    Button("Choose Photo…", action: choosePhoto)
                    if driver.photo != nil { Button("Remove Photo") { driver.photo = nil } }
                    if let id = players.primary {
                        Divider()
                        Button("Delete Profile…", role: .destructive) { deletingProfile = id }.disabled(driver != savedDriver)
                    }
                } label: { Image(systemName: "ellipsis.circle") }
                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize().accessibilityLabel("More profile options")
            }
            Divider()
            SettingRow(title: "Username", detail: driver.valid ? nil : "Use up to 16 letters, numbers or symbols, without accents or spaces around them.", warning: true) {
                TextField("armGT", text: $driver.name).textFieldStyle(.roundedBorder).frame(width: 230).accessibilityLabel("Username")
            }
            SettingRow(title: "Flag") {
                Picker("Flag", selection: $driver.country) {
                    Text("No flag").tag("")
                    ForEach(DriverProfile.regions, id: \.self) { code in
                        Text(DriverProfile(country: code).flag + " " + DriverProfile.title(code)).tag(code)
                    }
                }.fixedSize().frame(width: 230, alignment: .trailing)
            }
            SettingRow(title: "Allow Debug Settings", detail: "On supported stages, shows GT7’s debug menu and gives a new save free cars. Existing cars and progress stay either way.") {
                Toggle("Allow Debug Settings", isOn: $driver.allowDebugSettings)
            }
            if driver != savedDriver {
                HStack {
                    Text("Unsaved changes").font(.callout).foregroundStyle(.secondary)
                    Spacer()
                    Button("Undo") { driver = savedDriver }
                    Button("Save", action: saveProfile).buttonStyle(.borderedProminent).disabled(!driver.valid)
                }
            }
            Divider()
            SettingRow(title: "Game language", detail: autoRuntimeUpdates ? "For every profile, from the next time you press Play."
                                                                         : "Turn on Update runtime on Play under Game files to use this.") {
                Picker("Game language", selection: $gameLanguage) {
                    Text("Same as Mac").tag("")
                    Divider()
                    ForEach(GameLanguage.all, id: \.code) { Text($0.title).tag($0.code) }
                }.fixedSize().frame(width: 230, alignment: .trailing)
            }
            SettingRow(title: "Units", detail: autoRuntimeUpdates ? "For speed and distance, from the next time you press Play. GT7 uses miles in English."
                                                                 : "Turn on Update runtime on Play under Game files to use this.") {
                Picker("Units", selection: $speedUnit) {
                    ForEach(SpeedUnit.allCases, id: \.self) { Text($0.title).tag($0) }
                }.fixedSize().frame(width: 230, alignment: .trailing)
            }
        }.panel().disabled(busy || driverFolder != config.data)
            // macOS selects the first text field when the window opens.
            .task {
                try? await Task.sleep(for: .milliseconds(200))
                for window in NSApp.windows where window.firstResponder is NSText { window.makeFirstResponder(nil) }
            }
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
                        trustedPaths != selection ? "Press Play once first to confirm your game files." : nil,
                    busy: busy, serverFolder: root.appendingPathComponent("server"),
                    openServer: openServer, play: { play() })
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
        VStack(alignment: .leading, spacing: 12) {
            Text("Renderer").font(.headline)
            Picker("Renderer", selection: $renderer) {
                Text("shadGT").tag(Renderer.main)
                Text("Direct · Experimental").tag(Renderer.direct)
            }.pickerStyle(.segmented).labelsHidden()
            Text(renderer == .main ? "Recommended for gameplay. Compiled shaders are saved between sessions." : "Direct compiles shaders in memory. Some effects and scenery are incomplete.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }.panel()
    }
    @ViewBuilder var files: some View {
        heading("Game files", "Choose the files for your copy of CUSA24769 v1.71. They stay where they are.")
        VStack(alignment: .leading, spacing: 14) {
            row("gamecontroller", "Game folder", "Choose a folder or drop it here", $game, importGame: true).disabled(busy)
            Divider()
            row("cpu", "Native stage", "The folder containing armgt-game and runtime/", $stage).disabled(busy)
            if GameTools.bundled != nil {
                StageRow(stage: stage, build: app.stageBuild, stopping: app.stopping, ready: !busy && app.server == nil && Session.folder(game),
                         start: buildStage, cancel: app.stop)
            }
            Divider()
            if hasRuntimeUpdate {
                SettingRow(title: "Update runtime on Play", detail: "Uses the runtime included with this launcher. Keeps the previous library as a backup and leaves the compiled game untouched. Requires Xcode command line tools and FreeType.") {
                    Toggle("Update runtime on Play", isOn: $autoRuntimeUpdates).disabled(busy)
                }
                Divider()
                if hasGameCodeTools {
                    SettingRow(title: "Faster game code", detail: "Optional. Lowers how much CPU the game needs in races. The next Play takes a few minutes, once, to build it from your own game files. The original code stays in the stage, and turning this off restores it on the next Play. Needs about 2.5 GB free next to the stage.") {
                        Toggle("Faster game code", isOn: $fasterGameCode).disabled(busy || !autoRuntimeUpdates)
                    }
                    Divider()
                }
            }
            row("display", "\(renderer.rawValue) renderer", "armGT Renderer.app or armgt-daemon", renderer == .main ? $mainPath : $directPath, file: true).disabled(busy)
        }.panel()
        Label("Drop an extracted game folder, its param.sfo or your .pkg here.", systemImage: "square.and.arrow.down")
            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        packagePanel
        VStack(alignment: .leading, spacing: 14) {
            Text("Optional files").font(.headline)
            row("hammer", "Compiler checkout", GameTools.bundled == nil ? "Trusted armGT source folder for on-demand compilation" : "Not needed. For developers testing their own compiler", $checkout, optional: true)
            Divider()
            row("textformat", "Fonts", "Use the stage’s fallback fonts", $fonts, optional: true)
            Divider()
            row("shippingbox", "System modules", "No system folder required", $modules, optional: true)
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
            Label("Install from package", systemImage: "shippingbox").font(.headline)
            Text("Extract a .pkg dumped from your own console. armGT runs the package tool you choose and doesn’t include one, or any keys.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Group {
                row("wrench.and.screwdriver", "Package tool", "PkgTool.Core from LibOrbisPkg", $pkgTool, file: true)
                Divider()
                HStack(spacing: 12) {
                    Image(systemName: "key").frame(width: 24).font(.title3).foregroundStyle(.secondary)
                    Text("Passcode").fontWeight(.medium)
                    Spacer()
                    TextField("Optional · 32 characters", text: $passcode)
                        .textFieldStyle(.roundedBorder).font(.system(.callout, design: .monospaced)).frame(maxWidth: 320)
                        .autocorrectionDisabled().accessibilityLabel("Package passcode")
                }
            }.disabled(busy)
            if let job {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(job.phase).fontWeight(.medium)
                        Text(job.title).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Button("Cancel") { app.installing?.cancel() }.disabled(job.phase == "Applying update…")
                    }
                    if let p = job.progress {
                        ProgressView(value: p.fraction)
                        HStack {
                            Text("\(ByteCountFormatter.string(fromByteCount: p.done, countStyle: .file)) of \(ByteCountFormatter.string(fromByteCount: p.total, countStyle: .file))")
                            Spacer()
                            Text(p.fraction.formatted(.percent.precision(.fractionLength(0))))
                        }.font(.caption).monospacedDigit().foregroundStyle(.secondary)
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
                Text("Interrupted installs resume where they stopped. Updates such as v1.71 are applied over the game folder.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }.panel()
    }
    private func workerLabel(_ n: Int) -> String {
        renderer == .main && waitForShaders ? String(n) : "\(n) + \(n)"
    }
    @ViewBuilder var graphics: some View {
        heading("Graphics", "Settings apply the next time you press Play.")
        rendererPicker.disabled(busy)
        VStack(alignment: .leading, spacing: 16) {
            CardHeader(title: "Display", symbol: "display")
            SettingRow(title: "Output resolution") { Picker("Output resolution", selection: $resolution) {
                ForEach(OutputResolution.allCases) { r in
                    if r == .display {
                        Text("Match display (\(String(r.size(screenPixels: screenPixels).width)) × \(String(r.size(screenPixels: screenPixels).height)))").tag(r)
                    } else {
                        Text(r.label).tag(r)
                    }
                }
            }.fixedSize() }
            Text("GT7 renders at 1920 × 1080 unless you choose a higher PS4 Pro setting, and always runs fullscreen. Higher output resolutions are filled in by the upscaler, or by plain scaling when upscaling is off.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Divider()
            Text("PS4 Pro graphics · Experimental").font(.headline)
            Picker("PS4 Pro graphics", selection: $proGraphics) {
                ForEach(ProGraphics.allCases) { Text($0.label).tag($0) }
            }.pickerStyle(.segmented).labelsHidden().disabled(!proAvailable)
            Text(proDetail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if proAvailable && proGraphics != .off {
                Text("The first time you visit a track or scene, some objects can be black until their new shaders are ready.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Divider()
            Text("Upscaling").font(.headline)
            Picker("Upscaling", selection: $upscaler) {
                ForEach(Upscaler.allCases) { Text($0.label).tag($0) }
            }.pickerStyle(.segmented).labelsHidden()
            Text(upscalerDetail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Divider()
            SettingRow(title: "Frame generation · Experimental", detail: GraphicsOptions.frameGenerationAvailable
                 ? "MetalFX Frame Interpolation adds a generated frame between real ones whenever the game drops below about 55 FPS. Motion is estimated from the image, so fast scenes can show artifacts, and it adds a little input latency."
                 : "Frame generation requires macOS 26 or newer.") {
                Toggle("Frame generation", isOn: $frameGeneration).disabled(!GraphicsOptions.frameGenerationAvailable)
            }
        }.panel().disabled(busy)
        VStack(alignment: .leading, spacing: 16) {
            CardHeader(title: "Performance", symbol: "gauge.with.dots.needle.67percent", link: renderer == .main ? "Prepare shaders" : nil) { page = .storage }
            SettingRow(title: "Metal performance HUD", detail: "Shows the frame rate and GPU use over the game.") { Toggle("Metal performance HUD", isOn: $hud) }
            if renderer == .main {
                Divider()
                SettingRow(title: "Wait for shaders", detail: "Reduces flicker from missing effects by waiting for new shaders. First visits to a track or scene can pause for a while.") {
                    Toggle("Wait for shaders", isOn: $waitForShaders)
                }
            }
            Divider()
            SettingRow(title: "Shader workers", detail: config.synchronousShaders ? "Only the parallel workers run while waiting for shaders." : "For parallel and background compilation. Lower the count if other apps slow down.") {
                Picker("Shader workers", selection: $workers) {
                    ForEach([2,4,6], id: \.self) { n in Text(workerLabel(n)).tag(n) }
                }.pickerStyle(.segmented).fixedSize()
            }
        }.panel().disabled(busy)
        Button("Choose renderer app…") { page = .files }.buttonStyle(.borderless)
    }
    @ViewBuilder var storage: some View {
        heading("Storage", "Saves and logs are separate for each renderer.")
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Prepare shadGT shaders").font(.headline)
                Spacer()
                Button("Prepare Now") {
                    if trustedPaths == selection { app.prepare(config) } else { confirmPreparation = true }
                }.disabled(busy || renderer != .main || mainPath.isEmpty || (usage?.files ?? 0) == 0)
            }
            if let usage {
                Text("\(usage.libraries.formatted()) Metal libraries  ·  \(usage.blocks.formatted()) pipeline blocks")
                    .monospacedDigit().foregroundStyle(.secondary)
            }
            SettingRow(title: "Prepare automatically after playing with shadGT") {
                Toggle("Prepare automatically", isOn: $autoPrepare).disabled(busy)
            }
            Text(renderer == .main ? "Builds shaders and pipelines recorded during previous sessions with Xcode’s Metal tools. New effects can still compile during play. Cancelling keeps completed work." : "Switch to shadGT to prepare shaders. Direct uses a separate renderer.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }.panel()
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("shadGT shader cache", systemImage: "square.stack.3d.up").font(.headline)
                Spacer()
                Button { refreshID += 1 } label: { Image(systemName: "arrow.clockwise") }
                    .disabled(reading || clearing).help("Refresh size").accessibilityLabel("Refresh cache size")
            }
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(usage?.formatted ?? (cacheMessage == nil ? "Measuring…" : "Unavailable")).font(.system(size: 28, weight: .semibold)).monospacedDigit()
                if let usage { Text("on disk  ·  \(usage.files.formatted()) \(usage.files == 1 ? "file" : "files")").foregroundStyle(.secondary) }
                Spacer()
                Button("Clear Cache…", role: .destructive) { showClear = true }
                    .disabled(busy || reading || (usage?.files ?? 0) == 0)
            }
            Text(cacheMessage ?? (app.task != nil ? "Stop the session before clearing the cache." : "Clearing removes compiled shaders and pipelines, not saves. Direct uses memory only."))
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Text(ShaderCache(root: root).directory.path).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle).textSelection(.enabled)
        }.panel()
        VStack(alignment: .leading, spacing: 14) {
            row("externaldrive", "Data location", "Application Support", $dataRoot, optional: true).disabled(busy)
            Divider()
            HStack { Text("Available on data drive"); Spacer(); Text(dataFree ?? "—").monospacedDigit() }
            Text("Changing the location won’t move existing saves or caches.").font(.callout).foregroundStyle(.secondary)
        }.panel()
        Button("Open \(renderer.rawValue) data folder", systemImage: "folder", action: revealData)
    }
    var guide: some View {
        VStack(alignment: .leading, spacing: 16) {
            heading("Set up armGT", "Use your own game files. No full PS4 system folder is needed.")
            Text("1. In Game files, choose the extracted game folder containing sce_sys/param.sfo. To install from your own .pkg, choose PkgTool.Core (LibOrbisPkg) under Install from package, then Install Game and Apply Update.")
            Text("2. Choose Build Stage under Game files, or select a stage you already have. It needs Xcode command line tools and FreeType, which you can install in Terminal:")
            Text("xcode-select --install\nbrew install freetype").font(.system(.callout, design: .monospaced)).textSelection(.enabled)
            Text("3. Pick shadGT or Direct in Graphics. Release builds include both renderers. Only use stages and renderers you trust.")
            HStack { Spacer(); Button("Done") { showGuide = false }.keyboardShortcut(.defaultAction) }
        }.padding(26).frame(width: 490)
    }
}

/// One setting: its name and explanation on the left, its control on the right.
struct SettingRow<Control: View>: View {
    let title: String
    var detail: String?
    var warning = false
    @ViewBuilder let control: Control

    var body: some View {
        HStack(alignment: .center, spacing: 20) {
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                if let detail {
                    Text(detail).font(.callout).foregroundStyle(warning ? Color.orange : Color.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }.frame(maxWidth: .infinity, alignment: .leading)
            control.labelsHidden().toggleStyle(.switch).controlSize(.regular)
        }.frame(minHeight: 28)
    }
}

/// The title of a card, with an optional link to its page.
struct CardHeader: View {
    let title: String
    let symbol: String
    var link: String?
    var action: () -> Void = {}

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: symbol).foregroundStyle(.secondary).frame(width: 18)
            Text(title).font(.headline)
            Spacer()
            if let link { Button(link, action: action).buttonStyle(.link) }
        }
    }
}

extension View {
    /// `fill` stretches a card to the height of the one beside it.
    func panel(fill: Bool = false) -> some View {
        padding(18).frame(maxWidth: .infinity, maxHeight: fill ? .infinity : nil, alignment: .topLeading)
            .background(Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.separator.opacity(0.16)))
    }
}

/// An original abstract circuit, independent of any game artwork or track data.
private struct CircuitArt: View {
    static let blue = Color(red: 0.31, green: 0.67, blue: 1)
    static let red = Color(red: 1, green: 0.36, blue: 0.41)

    var body: some View {
        Canvas { context, size in
            let unit = min(size.width * 0.42 / 240, size.height / 155)
            context.translateBy(x: size.width * 0.76, y: size.height / 2)
            context.scaleBy(x: unit, y: unit)
            var route = Path()
            route.move(to: CGPoint(x: -92, y: 30))
            route.addCurve(to: CGPoint(x: 80, y: -56), control1: CGPoint(x: -63, y: 15), control2: CGPoint(x: 60, y: -55))
            route.addCurve(to: CGPoint(x: 86, y: -9), control1: CGPoint(x: 116, y: -60), control2: CGPoint(x: 116, y: -12))
            route.addCurve(to: CGPoint(x: 38, y: 45), control1: CGPoint(x: 39, y: -4), control2: CGPoint(x: 70, y: 35))
            route.addCurve(to: CGPoint(x: -30, y: 36), control1: CGPoint(x: 4, y: 58), control2: CGPoint(x: -2, y: 27))
            route.addLine(to: CGPoint(x: -78, y: 55))
            route.addCurve(to: CGPoint(x: -92, y: 30), control1: CGPoint(x: -106, y: 65), control2: CGPoint(x: -112, y: 40))
            let livery = Gradient(stops: [
                .init(color: Self.blue, location: 0), .init(color: .blue, location: 0.48),
                .init(color: .red, location: 0.52), .init(color: Self.red, location: 1)
            ])
            let ink = GraphicsContext.Shading.linearGradient(livery, startPoint: CGPoint(x: -85, y: -42), endPoint: CGPoint(x: 85, y: 42))
            context.opacity = 0.42
            for i in 1...14 {
                let scale = 1 + CGFloat(i) * 0.115
                let line = route.applying(.init(scaleX: scale, y: scale))
                context.stroke(line, with: ink, lineWidth: 0.65)
            }
            context.stroke(route, with: ink, lineWidth: 10)
            context.opacity = 1
            context.stroke(route, with: .color(.white), lineWidth: 3)
            context.fill(Path(ellipseIn: CGRect(x: 76, y: -60, width: 8, height: 8)), with: .color(.red))
        }.background(LinearGradient(colors: [Color(red: 0.06, green: 0.14, blue: 0.31), Color(red: 0.06, green: 0.14, blue: 0.31), Color(red: 0.30, green: 0.065, blue: 0.12)], startPoint: .leading, endPoint: .trailing))
        .accessibilityHidden(true)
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
                Circle().fill(tint.opacity(0.13))
                Image(systemName: index == 0 ? "face.smiling" : "person.fill")
                    .resizable().scaledToFit().padding(28).foregroundStyle(tint)
            }
        }.frame(width: 128, height: 128).clipShape(Circle())
    }
}

private struct SwitchUser: View {
    typealias Partner = LocalPlayers.Partner
    typealias Mode = LocalPlayers.Mode
    let players: LocalPlayers
    let profiles: [UUID?: DriverProfile]
    let multiplayer: Bool
    let cancel: () -> Void
    let remove: (UUID) -> Void
    let select: (Partner, DriverProfile?, Mode?) -> Void

    private enum Page { case seats, primary, partner }
    @State private var page: Page = .seats
    @State private var cursor = 0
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
        if page == .seats || !multiplayer { cancel(); return }
        cursor = page == .partner ? 1 : 0
        page = .seats
        focused = true
    }
    private func move(_ step: Int) {
        cursor = min(page == .seats ? 1 : choices.count, max(0, cursor + step))
    }
    private func vertical(_ step: Int) {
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
        else if pressed & 1 != 0 { move(-1) }
        else if pressed & 2 != 0 { move(1) }
        else if pressed & 16 != 0 { vertical(-1) }
        else if pressed & 32 != 0 { vertical(1) }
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
            .overlay(alignment: .bottomTrailing) { Text(profile(user).flag).font(.system(size: 13)).offset(x: 4, y: 1) }
    }
    private func seat(_ second: Bool) -> some View {
        let empty = second && !paired
        let user = second ? players.secondary : primary
        let input = second ? device(players.mode) : primaryDevice
        return HStack(spacing: 12) {
            if empty {
                Image(systemName: "person.fill").foregroundStyle(.secondary).frame(width: 38, height: 38)
                    .overlay { Circle().strokeBorder(.secondary.opacity(0.5), style: StrokeStyle(dash: [3, 3])) }
            } else { portrait(user, size: 38) }
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    tag(second)
                    Text(empty ? "Player 2" : name(user)).fontWeight(.semibold).lineLimit(1)
                }
                HStack(spacing: 5) {
                    if !empty {
                        Image(systemName: input == "Mac keyboard" ? "keyboard" : "gamecontroller.fill")
                            .foregroundStyle(second ? Color.red : Color.blue)
                    }
                    Text(input).lineLimit(1).help(input)
                }.font(.caption).foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
            Button { open(second) } label: {
                if empty { Label("Add controller", systemImage: "plus") }
                else { Text(second ? "Change" : "Switch user") }
            }.focusable(false)
                .overlay { if cursor == (second ? 1 : 0) { RoundedRectangle(cornerRadius: 7).stroke(.tint.opacity(0.65)) } }
        }.frame(height: 65).contentShape(Rectangle()).onTapGesture { open(second) }
    }

    private func tile(_ i: Int) -> some View {
        let user = choices.indices.contains(i) ? choices[i] : nil
        let title = user.map(name) ?? "New User"
        let active = cursor == i
        let tint: Color = page == .partner ? .red : .blue
        return Button {
            cursor = i
            choose()
        } label: {
            VStack(spacing: 5) {
                if let user { portrait(user, size: 42) }
                else {
                    Image(systemName: "plus").font(.system(size: 19, weight: .medium))
                        .frame(width: 42, height: 42).foregroundStyle(.secondary)
                        .background(.primary.opacity(0.06), in: Circle())
                }
                Text(title).font(.system(size: 12, weight: .medium)).lineLimit(1).minimumScaleFactor(0.8)
                if user == primary { tag(false) }
                else if paired && user == players.secondary { tag(true) }
                else {
                    Text(user == nil ? "Create" : user == .original ? "Original" : user == .guest ? "Temporary" : "Local user")
                        .foregroundStyle(.secondary).font(.caption)
                }
            }.padding(.horizontal, 4).frame(width: 93, height: 102)
                .background(.primary.opacity(active ? 0.075 : 0.035), in: RoundedRectangle(cornerRadius: 10))
                .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(active ? tint : Color.primary.opacity(0.06), lineWidth: active ? 1.5 : 1) }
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
                    Picker("Controls", selection: $mode) {
                        ForEach(devices, id: \.self) { item in Text(device(item)).tag(item) }
                    }.focusable(false)
                    Spacer(minLength: 0)
                    Image(systemName: "arrow.up.arrow.down").font(.caption).foregroundStyle(.secondary)
                        .help("Use Up and Down to change controls")
                }
            }
            ScrollViewReader { reader in
                ScrollView(.horizontal) {
                    HStack(spacing: 8) {
                        ForEach(0...choices.count, id: \.self) { i in tile(i).id(i) }
                    }.padding(.bottom, 5)
                }.onChange(of: cursor, initial: true) {
                    withAnimation(reduceMotion ? nil : .easeOut(duration: 0.15)) { reader.scrollTo(cursor, anchor: .center) }
                }
            }.frame(height: 109)
            HStack {
                Text(page == .primary ? "Choose a user to switch saves." :
                    mode == .mirror ? "P1 controls both cars." : "Choose a user to assign these controls.")
                    .foregroundStyle(.secondary).font(.caption)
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
            HStack(spacing: 7) {
                if page != .seats && multiplayer {
                    Button(action: back) { Image(systemName: "chevron.left") }
                        .buttonStyle(.plain).accessibilityLabel("Back")
                    tag(page == .partner)
                }
                Text(page == .seats ? "Switch User" : "Who’s playing?").font(.headline)
                Spacer()
                if page == .seats {
                    Text(paired ? "Split screen" : "Solo").font(.caption).foregroundStyle(.secondary)
                } else {
                    Button(action: cancel) { Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary) }
                        .buttonStyle(.plain).accessibilityLabel("Close")
                }
            }
            if page == .seats {
                seat(false)
                Divider()
                seat(true)
                if paired {
                    Divider()
                    Text("Only P1’s save is loaded. Select split screen in GT7.")
                        .font(.caption).foregroundStyle(.secondary).padding(.top, 10)
                }
            } else { chooser }
        }.padding(16).frame(width: 430)
        .background(Color(nsColor: .windowBackgroundColor))
        .onDisappear { light([]) }
        .focusable().focusEffectDisabled().focused($focused)
        .onAppear { poll(); if !multiplayer { open(false) }; focused = true }
        .onKeyPress(.leftArrow) { move(-1); return .handled }
        .onKeyPress(.rightArrow) { move(1); return .handled }
        .onKeyPress(.upArrow) { vertical(-1); return .handled }
        .onKeyPress(.downArrow) { vertical(1); return .handled }
        .onKeyPress(.return) { choose(); return .handled }
        .onKeyPress(.escape) { back(); return .handled }
        .onReceive(Timer.publish(every: 1.0 / 30, on: .main, in: .common).autoconnect()) { _ in poll() }
        .sheet(isPresented: $creating, onDismiss: { focused = true }) {
            VStack(alignment: .leading, spacing: 16) {
                Text("New User").font(.title2)
                TextField("Username", text: $draft.name).textFieldStyle(.roundedBorder)
                Picker("Flag", selection: $draft.country) {
                    Text("No flag").tag("")
                    ForEach(DriverProfile.regions, id: \.self) { code in
                        Text(DriverProfile(country: code).flag + " " + DriverProfile.title(code)).tag(code)
                    }
                }
                Toggle("Allow Debug Settings", isOn: $draft.allowDebugSettings)
                    .toggleStyle(.switch).controlSize(.small)
                Text(draft.valid && !draft.name.isEmpty
                     ? (draft.allowDebugSettings ? "This stage may give the new user all cars at startup." : "Start a new save without the free cars on supported stages.")
                     : "Enter 1–16 printable ASCII characters without outer spaces.")
                    .foregroundStyle(.secondary)
                HStack {
                    Spacer()
                    Button("Cancel") { creating = false }.keyboardShortcut(.cancelAction)
                    Button("Create") {
                        creating = false
                        select(.guest, draft, page == .partner ? mode : nil)
                    }.keyboardShortcut(.defaultAction).disabled(!draft.valid || draft.name.isEmpty)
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
                        .font(.caption).monospacedDigit().foregroundStyle(.secondary)
                }
            } else if stage.isEmpty || Session.executable(stage + "/armgt-game") {
                HStack(alignment: .firstTextBaseline, spacing: 12) {
                    Text(detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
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
                .fontWeight(.medium).foregroundStyle(.orange)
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
                        Text("This needs Homebrew. Install it from [brew.sh](https://brew.sh) first.").font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            Text("Paste \(missing.count == 1 ? "the command" : "each command") into Terminal and wait for it to finish. armGT checks again when you come back.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .padding(12)
        .background(.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
    }
}
