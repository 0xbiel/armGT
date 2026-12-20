import SwiftUI
import AppKit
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

    func prepare(_ config: Session) {
        guard task == nil, config.renderer == .main else { return }
        do {
            try config.checkRenderer()
            let cache = ShaderCache(root: config.data.deletingLastPathComponent())
            guard Session.folder(cache.directory.path) else { throw LaunchError("Play with shadGT first to record shaders.") }
            let lock = try cache.lockSession()
            let proc = Process(), pipe = Pipe()
            proc.executableURL = URL(fileURLWithPath: config.daemonBinary)
            proc.arguments = ["--prepare-shaders", "--user-dir", cache.directory.path]
            proc.currentDirectoryURL = config.data
            let tmp = config.data.appendingPathComponent("tmp")
            try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
            proc.environment = config.environment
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
                if self.quitting { NSApp.reply(toApplicationShouldTerminate: true) }
            }
        } catch { notice = error.localizedDescription }
    }
    /// A running package installation. Cancelling it stops the package tool; it resumes next time.
    var installing: Task<Void, Never>?
    private var quitting = false
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        installing?.cancel()
        guard task != nil else { return .terminateNow }
        quitting = true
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
            try config.checkRenderer()
            let fm = FileManager.default
            guard let python = ["/opt/homebrew/bin/python3", "/usr/local/bin/python3", "/usr/bin/python3"].first(where: Session.executable),
                  let script = Bundle.main.url(forResource: "launch_gt7_armgt", withExtension: "py") else {
                throw LaunchError("Install Python 3.10+ (brew install python) and check the launcher’s support files.")
            }
            let work = config.data.appendingPathComponent("tmp")
            try fm.createDirectory(at: work, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let log = config.data.appendingPathComponent("session.log")
            try Data().write(to: log, options: .atomic)
            let output = try FileHandle(forWritingTo: log)
            defer { try? output.close() }
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: python)
            proc.arguments = ["-E", "-s", "-B", "-u", script.path] + config.arguments
            proc.environment = config.environment
            proc.currentDirectoryURL = config.data
            proc.standardOutput = output
            proc.standardError = output
            proc.standardInput = FileHandle.nullDevice
            proc.terminationHandler = { process in
                let status = process.terminationStatus
                Task { @MainActor in
                    self.task = nil
                    if self.stopping || status == 0 { self.notice = "Session closed." }
                    else if status == 75 { self.notice = "Game files became unavailable. Reconnect your drive and check session.log." }
                    else { self.notice = "Session ended (\(status)). Check session.log and renderer.log in the data folder." }
                    let finished = self.stopping || status == 0
                    self.stopping = false
                    if self.quitting { NSApp.reply(toApplicationShouldTerminate: true) }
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
    @AppStorage("dataRoot") var dataRoot = ""
    @AppStorage("hud") var hud = true
    @AppStorage("autoRuntimeUpdates") var autoRuntimeUpdates = true
    @AppStorage("autoPrepareShaders") var autoPrepare = true
    @State private var confirmPreparation = false
    @AppStorage("workers") var workers = 6
    @AppStorage("resolution") var resolution = OutputResolution.hd1080
    @AppStorage("upscaler") var upscaler = Upscaler.off
    @AppStorage("frameGeneration") var frameGeneration = false
    @AppStorage("checkout") var checkout = ""
    @AppStorage("trustedPaths") var trustedPaths = Data()
    @State private var showTrust = false
    enum Page: String, CaseIterable {
        case overview = "Overview", files = "Game files", graphics = "Graphics", storage = "Storage"
        var symbol: String {
            switch self {
            case .overview: "square.grid.2x2"
            case .files: "folder"
            case .graphics: "display"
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
        return GraphicsOptions(width: size.width, height: size.height, upscaler: upscaler, frameGeneration: frameGeneration)
    }
    var hasRuntimeUpdate: Bool { Bundle.main.url(forResource: "runtime", withExtension: "a") != nil }
    var config: Session {
        Session(game: game, stage: stage, daemon: renderer == .main ? mainPath : directPath,
                fonts: fonts, modules: modules, checkout: checkout, renderer: renderer, hud: hud, workers: workers,
                data: root.appendingPathComponent(renderer.folder), graphics: graphicsOptions, updateRuntime: hasRuntimeUpdate && autoRuntimeUpdates)
    }
    var launchPaths: [String] { [stage, config.daemon, checkout, dataRoot].filter { !$0.isEmpty } }
    var selection: Data { (try? JSONEncoder().encode(launchPaths)) ?? Data() }
    var busy: Bool { app.task != nil || clearing || job != nil }
    var status: String {
        if app.preparation != nil { return app.stopping ? "Cancelling…" : "Preparing shaders…" }
        if app.task != nil { return app.stopping ? "Stopping…" : "Session active" }
        if clearing { return "Clearing shader cache…" }
        if let job { return job.phase }
        if validation != nil { return validation == "Checking your folders…" ? "Checking setup…" : "Setup needed" }
        return "Ready to play"
    }
    func play(confirmed: Bool = false) {
        guard !busy, validation == nil else { return }
        guard dataRoot.isEmpty || Session.folder(dataRoot) else { app.notice = "Reconnect your data drive first."; return }
        guard confirmed || trustedPaths == selection else { showTrust = true; return }
        if confirmed {
            trustedPaths = selection
            Session.clearQuarantine(config.daemon)
        }
        app.play(config, autoPrepare: autoPrepare)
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
    var body: some View {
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
                        case .files: files
                        case .graphics: graphics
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
            Spacer()
            Button("Open Data", systemImage: "folder") { revealData() }.buttonStyle(.borderless).foregroundStyle(.secondary)
            if app.task == nil {
                Button("Play", systemImage: "play.fill") { play() }
                    .buttonStyle(.borderedProminent).tint(Color(red: 0.08, green: 0.39, blue: 0.96))
                    .keyboardShortcut(.defaultAction).disabled(validation != nil || busy)
            } else {
                Button(app.preparation == nil ? "Stop" : "Cancel", systemImage: "stop.fill", role: .destructive) { app.stop() }.disabled(app.stopping)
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
        HStack(spacing: 16) {
            VStack(alignment: .leading, spacing: 14) {
                HStack { Text("Graphics").font(.headline); Spacer(); Button("Edit") { page = .graphics }.buttonStyle(.borderless) }
                HStack { Text("Resolution"); Spacer(); Text("\(graphicsOptions.width) × \(graphicsOptions.height)").monospacedDigit() }
                HStack { Text("Upscaling"); Spacer(); Text(upscaler.label) }
                HStack { Text("Shader workers"); Spacer(); Text("\(workers) + \(workers)").monospacedDigit() }
                HStack { Text("Metal HUD"); Spacer(); Toggle("Metal HUD", isOn: $hud).labelsHidden().toggleStyle(.switch).controlSize(.small).disabled(busy) }
            }.panel()
            VStack(alignment: .leading, spacing: 9) {
                HStack { Text("shadGT shader cache").font(.headline); Spacer() }
                Text(usage?.formatted ?? (cacheMessage == nil ? "Measuring…" : "Unavailable")).font(.title2.weight(.semibold)).monospacedDigit()
                Button("Manage storage", systemImage: "arrow.up.right") { page = .storage }.buttonStyle(.borderless)
            }.panel()
        }.fixedSize(horizontal: false, vertical: true)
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
            row("gamecontroller", "Game folder", "Choose a folder or drop it here", $game, importGame: true)
            Divider()
            row("cpu", "Native stage", "The folder containing armgt-game and runtime/", $stage)
            Divider()
            if hasRuntimeUpdate {
                Toggle("Update runtime on Play", isOn: $autoRuntimeUpdates)
                Text("Uses the runtime included with this launcher. Keeps the previous library as a backup and leaves the compiled game untouched. Requires Xcode command line tools and FreeType.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Divider()
            }
            row("display", "\(renderer.rawValue) renderer", "armGT Renderer.app or armgt-daemon", renderer == .main ? $mainPath : $directPath, file: true)
        }.panel().disabled(busy)
        Label("Drop an extracted game folder, its param.sfo or your .pkg here.", systemImage: "square.and.arrow.down")
            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        packagePanel
        VStack(alignment: .leading, spacing: 14) {
            Text("Optional files").font(.headline)
            row("hammer", "Compiler checkout", "Trusted armGT source folder for on-demand compilation", $checkout, optional: true)
            Divider()
            row("textformat", "Fonts", "Use the stage’s fallback fonts", $fonts, optional: true)
            Divider()
            row("shippingbox", "System modules", "No system folder required", $modules, optional: true)
        }.panel().disabled(busy)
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
    @ViewBuilder var graphics: some View {
        heading("Graphics", "Settings apply the next time you press Play.")
        rendererPicker.disabled(busy)
        VStack(alignment: .leading, spacing: 16) {
            Text("Display").font(.headline)
            Picker("Output resolution", selection: $resolution) {
                ForEach(OutputResolution.allCases) { r in
                    if r == .display {
                        Text("Match display (\(r.size(screenPixels: screenPixels).width) × \(r.size(screenPixels: screenPixels).height))").tag(r)
                    } else {
                        Text(r.label).tag(r)
                    }
                }
            }
            Text("GT7 renders at 1920 × 1080 and always runs fullscreen. Higher output resolutions are filled in by the upscaler, or by plain scaling when upscaling is off.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Divider()
            Text("Upscaling").font(.headline)
            Picker("Upscaling", selection: $upscaler) {
                ForEach(Upscaler.allCases) { Text($0.label).tag($0) }
            }.pickerStyle(.segmented).labelsHidden()
            Text(upscalerDetail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Divider()
            Toggle("Frame generation · Experimental", isOn: $frameGeneration).toggleStyle(.switch).controlSize(.small)
                .disabled(!GraphicsOptions.frameGenerationAvailable)
            Text(GraphicsOptions.frameGenerationAvailable
                 ? "MetalFX Frame Interpolation adds a generated frame between real ones whenever the game drops below about 55 FPS. Motion is estimated from the image, so fast scenes can show artifacts, and it adds a little input latency."
                 : "Frame generation requires macOS 26 or newer.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }.panel().disabled(busy)
        VStack(alignment: .leading, spacing: 16) {
            Toggle("Metal performance HUD", isOn: $hud).toggleStyle(.switch).controlSize(.small)
            Divider()
            Picker("Shader workers", selection: $workers) {
                ForEach([2,4,6], id: \.self) { n in Text("\(n) + \(n)").tag(n) }
            }.pickerStyle(.segmented)
            Text("The two pools handle parallel and background compilation. Lower the count if other apps slow down.").font(.callout).foregroundStyle(.secondary)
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
            Toggle("Prepare automatically after playing with shadGT", isOn: $autoPrepare)
                .toggleStyle(.switch).controlSize(.small).disabled(busy)
            Text(renderer == .main ? "Builds missing shaders and pipelines locally with Xcode’s Metal tools. Cancel anytime to play; completed work is kept. New scenes can still compile during play." : "Switch to shadGT to prepare shaders. Direct uses a separate renderer.")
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
            Text("2. Select your matching native stage. If you need one, follow the README and run this from your armGT source checkout with prepared ELF files:")
            Text("bash macos/prepare-stage.sh \"/path/to/Game/elf\"").font(.system(.callout, design: .monospaced)).textSelection(.enabled)
            Text("Choose local/native-cpu-tools/aot-stage when the build finishes. For on-demand compilation, set Compiler checkout to that trusted source folder.")
            Text("3. Pick shadGT or Direct in Graphics. Release builds include both renderers. Only use stages and renderers you trust.")
            HStack { Spacer(); Button("Done") { showGuide = false }.keyboardShortcut(.defaultAction) }
        }.padding(26).frame(width: 490)
    }
}

private extension View {
    func panel() -> some View {
        padding(18).frame(maxWidth: .infinity, alignment: .leading)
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
