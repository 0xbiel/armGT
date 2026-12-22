import AppKit
import SwiftUI

enum LANMode: String, CaseIterable { case off = "Off", host = "Host", join = "Join" }

/// The LAN Battle page: open a room on this Mac or join one on the network.
struct LANPage: View {
    @EnvironmentObject var app: AppDelegate
    @Binding var mode: LANMode
    @Binding var invite: String
    /// Why GT7 can't start from here yet, if anything.
    let problem: String?
    let busy: Bool
    let serverFolder: URL
    let openServer: (LANServer) -> Void
    let play: () -> Void

    @StateObject private var nearby = LANRooms()
    @AppStorage("raceSetup") private var savedRace = Data()
    @State private var race = RaceSetup()
    @AppStorage("serverRoom") private var roomName = "armGT1"
    @AppStorage("sharedMemoryGB") private var sharedMemory = SharedMemory.standard
    @AppStorage("announceRoom") private var announce = true
    @AppStorage("lanAddress") private var address = ""
    @State private var opening = false
    @State private var copied = false
    @State private var connected = 0

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text("LAN Battle").font(.system(size: 25, weight: .semibold))
            Text("Race friends on your network, without PSN.").font(.callout).foregroundStyle(.secondary)
        }
        Picker("LAN Battle", selection: $mode) {
            ForEach(LANMode.allCases, id: \.self) { Text($0.rawValue).tag($0) }
        }.pickerStyle(.segmented).labelsHidden().fixedSize().disabled(busy || opening || app.server != nil)
        switch mode {
        case .off:
            VStack(alignment: .leading, spacing: 10) {
                choice("antenna.radiowaves.left.and.right", "Host a race", "This Mac runs the room in the background, and you can drive in it too.", .host)
                Divider()
                choice("person.2", "Join a race", "See the rooms on your network and join with one click.", .join)
            }.lanCard()
        case .host: host
        case .join: join
        }
    }

    private func choice(_ symbol: String, _ title: String, _ detail: String, _ next: LANMode) -> some View {
        HStack(spacing: 12) {
            Image(systemName: symbol).font(.title3).foregroundStyle(.secondary).frame(width: 28)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.headline)
                Text(detail).font(.callout).foregroundStyle(.secondary)
            }
            Spacer()
            Button(next.rawValue) { mode = next }.disabled(busy)
        }
    }

    // MARK: Host

    @ViewBuilder private var host: some View {
        if app.relay != nil || app.server != nil { status }
        raceCard
        roomCard
    }

    private var tint: Color {
        guard app.server != nil, app.serverState == .open else { return .orange }
        return app.serverPhase == .racing ? .red : .green
    }
    private var headline: String {
        guard app.server != nil else { return "Hosting from your own game" }
        return app.serverState == .open ? app.serverPhase.label : app.serverState.label
    }
    private var hint: String {
        guard app.server != nil else {
            return "Press Play. In GT7, open Multiplayer → LAN Battle → Create Room. When the track loads, open the crown menu and choose Allow Track Entry."
        }
        switch app.serverState {
        case .starting, .loading, .opening: return "This takes two to three minutes. Nothing appears on screen."
        case .help: return "GT7 is somewhere the server didn’t expect. In its window, open Multiplayer → LAN Battle → Create Room, then allow track entry. The window hides itself afterwards."
        case .open: break
        }
        switch app.serverPhase {
        case .preparing: return "GT7 is getting the room ready."
        case .practice: return "Press Play to drive too, then open Multiplayer → LAN Battle → Search Session. Start when everyone is on the track."
        case .starting: return "Cars are going to the grid."
        case .racing: return "The room returns to practice when the race ends."
        }
    }
    private var status: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .firstTextBaseline, spacing: 9) {
                Circle().fill(tint).frame(width: 9, height: 9)
                Text(headline).font(.title3.weight(.semibold))
                if app.server != nil && app.serverState != .open && app.serverState != .help { ProgressView().controlSize(.small) }
                Spacer()
                Text(connected == 1 ? "1 game connected" : "\(connected) games connected").font(.callout).foregroundStyle(.secondary)
            }
            if let info = app.serverInfo {
                Label(info.room + " · " + Track.name(info.race.track) + " · " + RaceSetup.lapText(info.race.laps), systemImage: "flag.checkered")
                    .font(.callout)
            }
            Text(hint).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                if app.server != nil {
                    if app.serverPhase == .starting || app.serverPhase == .racing {
                        Button("End Race", systemImage: "stop.fill") { app.ask(.cancel) }
                            .disabled(app.serverPhase != .racing || app.serverAsked)
                    } else {
                        Button("Start Race", systemImage: "flag.checkered") { app.ask(.race) }.buttonStyle(.borderedProminent)
                            .disabled(app.serverState != .open || app.serverPhase != .practice || app.serverAsked)
                    }
                }
                Button(copied ? "Copied" : "Copy Invite", systemImage: copied ? "checkmark" : "doc.on.doc") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(app.relay?.invite ?? "", forType: .string)
                    copied = true
                }.disabled(app.relay == nil)
                Spacer()
                if app.server != nil {
                    Button(app.serverVisible ? "Hide Screen" : "Show Screen") { app.showServer(!app.serverVisible) }
                        .disabled(app.serverState == .starting)
                }
                Button("Close Room", role: .destructive) { app.stopHosting(); invite = ""; copied = false }
            }.controlSize(.large)
        }.lanCard()
            .task(id: app.relay == nil) {
                while !Task.isCancelled, let relay = app.relay {
                    connected = relay.players
                    try? await Task.sleep(for: .seconds(1))
                }
                connected = 0
            }
    }

    private var circuit: Binding<String> {
        Binding(get: { Track.group(of: race.track)?.name ?? "" },
                set: { name in if let first = Track.groups.first(where: { $0.name == name })?.layouts.first { race.track = first.id } })
    }
    private var raceCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Race").font(.headline)
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 18, verticalSpacing: 13) {
                GridRow {
                    label("Circuit")
                    Picker("Circuit", selection: circuit) {
                        ForEach(Track.groups, id: \.name) { Text($0.name).tag($0.name) }
                    }.labelsHidden().frame(maxWidth: 320, alignment: .leading)
                }
                if let layouts = Track.group(of: race.track)?.layouts, layouts.count > 1 {
                    GridRow {
                        label("Layout")
                        Picker("Layout", selection: $race.track) {
                            ForEach(layouts) { Text($0.title).tag($0.id) }
                        }.labelsHidden().frame(maxWidth: 320, alignment: .leading)
                    }
                }
                GridRow {
                    label("Laps")
                    HStack(spacing: 6) {
                        TextField("Laps", value: $race.laps, format: .number).textFieldStyle(.roundedBorder)
                            .multilineTextAlignment(.trailing).frame(width: 54).labelsHidden()
                        Stepper("Laps", value: $race.laps, in: RaceSetup.lapRange).labelsHidden()
                        if !RaceSetup.lapRange.contains(race.laps) { Text("Choose 1 to 200.").font(.callout).foregroundStyle(.orange) }
                    }
                }
                GridRow {
                    label("Time of day")
                    HStack(spacing: 10) {
                        Image(systemName: (6...19).contains(race.hour) ? "sun.max" : "moon.stars").foregroundStyle(.secondary).frame(width: 18)
                        Slider(value: Binding(get: { Double(race.hour) }, set: { race.hour = Int($0.rounded()) }), in: 0...23)
                            .frame(width: 210).accessibilityLabel("Time of day")
                        Text(String(format: "%02d:00", race.hour)).monospacedDigit()
                    }
                }
                GridRow {
                    label("Damage")
                    Picker("Damage", selection: $race.damage) {
                        ForEach(RaceSetup.Damage.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                    }.pickerStyle(.segmented).labelsHidden().fixedSize()
                }
                GridRow {
                    label("Tire wear")
                    rate("Tire wear", $race.tireWear, [0, 1, 2, 3, 4, 5, 8, 10, 15, 20, 30, 50])
                }
                GridRow {
                    label("Fuel use")
                    rate("Fuel use", $race.fuel, [0, 1, 2, 3, 4, 5, 8, 10, 15, 20])
                }
            }
            if let info = app.serverInfo, info.race != race {
                Divider()
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("The open room still uses its old race").font(.callout.weight(.medium))
                        Text(app.task != nil ? "Close your game to reopen the room." : "Reopening takes two to three minutes. Everyone joins again.")
                            .font(.callout).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Undo") { race = info.race }
                    Button("Reopen Room") { start() }.buttonStyle(.borderedProminent).disabled(app.task != nil || !race.valid)
                }
            }
        }.lanCard()
            .onAppear { if let saved = try? JSONDecoder().decode(RaceSetup.self, from: savedRace), saved.valid { race = saved } }
            .onChange(of: race) { _, next in if next.valid { savedRace = (try? JSONEncoder().encode(next)) ?? savedRace } }
    }
    private func label(_ text: String) -> some View {
        Text(text).foregroundStyle(.secondary).frame(width: 92, alignment: .leading)
    }
    private func rate(_ title: String, _ value: Binding<Int>, _ steps: [Int]) -> some View {
        Picker(title, selection: value) {
            ForEach(steps.contains(value.wrappedValue) ? steps : (steps + [value.wrappedValue]).sorted(), id: \.self) {
                Text($0 == 0 ? "Off" : "\($0)×").tag($0)
            }
        }.labelsHidden().fixedSize()
    }

    private var roomCard: some View {
        let networks = LANRelay.addresses()
        return VStack(alignment: .leading, spacing: 14) {
            Text("Room").font(.headline)
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 18, verticalSpacing: 13) {
                GridRow {
                    label("Name")
                    HStack(spacing: 10) {
                        TextField("Room name", text: Binding(get: { roomName }, set: { roomName = LANServer.typed($0) }))
                            .textFieldStyle(.roundedBorder).frame(width: 190).disabled(app.server != nil).labelsHidden()
                        Text(app.server != nil ? "Close the room to rename it." : "\(roomName.count) of \(LANServer.nameLimit)")
                            .font(.callout).monospacedDigit().foregroundStyle(.secondary)
                    }
                }
                GridRow {
                    label("Visibility")
                    VStack(alignment: .leading, spacing: 3) {
                        Toggle("Show on this network", isOn: $announce)
                        Text(announce ? "Anyone on this network can join without an invite." : "Only people with the invite can join.")
                            .font(.callout).foregroundStyle(.secondary)
                    }
                }
                GridRow {
                    label("Memory limit")
                    VStack(alignment: .leading, spacing: 3) {
                        Picker("Memory limit", selection: $sharedMemory) {
                            ForEach(SharedMemory.choices(), id: \.self) { Text($0 == 0 ? "No limit" : "\($0) GB").tag($0) }
                        }.labelsHidden().fixedSize().disabled(app.task != nil)
                        Text("For the room and your game together. Above it, your game closes and the room stays open.")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                }
                if networks.count > 1 && app.relay == nil {
                    GridRow {
                        label("Network")
                        Picker("Network", selection: Binding(get: { host(in: networks) }, set: { address = $0 })) {
                            ForEach(networks) { Text($0.label).tag($0.ip) }
                        }.labelsHidden().fixedSize()
                    }
                }
            }
            if app.server == nil {
                Divider()
                HStack(spacing: 12) {
                    Button { start() } label: {
                        HStack { if opening { ProgressView().controlSize(.small) }; Text(opening ? "Opening…" : "Open Room") }.frame(minWidth: 110)
                    }.buttonStyle(.borderedProminent).controlSize(.large)
                        .disabled(busy || opening || problem != nil || networks.isEmpty || !race.valid || !LANServer.valid(name))
                    Text(problem ?? (!LANServer.valid(name) ? "Give the room a name first." : networks.isEmpty ? "Connect to your home network first." :
                         "Runs in the background without a window or sound. Uses about 4 GB of memory."))
                        .font(.callout).foregroundStyle(problem != nil || networks.isEmpty || !LANServer.valid(name) ? Color.orange : Color.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                    if app.relay == nil {
                        Menu("More") {
                            Button("Host from My Own Game Instead") { start(ownGame: true) }
                        }.menuStyle(.borderlessButton).fixedSize().disabled(busy || opening || networks.isEmpty)
                            .help("You control the room inside GT7. The host can’t drive.")
                    }
                }
            }
        }.lanCard()
    }
    private var name: String { roomName.trimmingCharacters(in: .whitespaces) }
    private func host(in networks: [LANRelay.Address]) -> String {
        networks.contains { $0.ip == address } ? address : networks.first?.ip ?? ""
    }
    private func start(ownGame: Bool = false) {
        guard !opening else { return }
        opening = true
        Task { @MainActor in
            defer { opening = false }
            if app.relay == nil {
                guard await app.host(on: host(in: LANRelay.addresses())) else { return }
                copied = false
            }
            invite = app.relay?.localInvite ?? ""
            if !ownGame { openServer(LANServer(room: app.serverInfo?.room ?? name, race: race, folder: serverFolder)) }
        }
    }

    // MARK: Join

    @ViewBuilder private var join: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Rooms on this network").font(.headline)
                Spacer()
                if nearby.rooms.isEmpty && !nearby.blocked { ProgressView().controlSize(.small) }
            }
            if nearby.blocked {
                Text("Allow armGT under System Settings → Privacy & Security → Local Network, then reopen it.")
                    .font(.callout).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
            } else if nearby.rooms.isEmpty {
                Text("Looking for rooms. They appear here when a friend on the same network opens one.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            RoomList(rooms: nearby.rooms, disabled: busy || problem != nil) { invite = $0; play() }
            if let problem { Text(problem).font(.callout).foregroundStyle(.orange) }
            else if !nearby.rooms.isEmpty {
                Text("Join starts GT7. Then open Multiplayer → LAN Battle → Search Session.").font(.callout).foregroundStyle(.secondary)
            }
        }.lanCard().onAppear { nearby.start() }.onDisappear { nearby.stop() }
        DisclosureGroup("Join with an invite") {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    TextField("Paste your friend’s invite", text: $invite).textFieldStyle(.roundedBorder)
                    Button("Join") { play() }.disabled(busy || problem != nil || endpoint == nil)
                }
                Text(invite.isEmpty || endpoint != nil ? "For a hidden room, or a friend on a private VPN." : "That invite isn’t complete. Copy the whole line again.")
                    .foregroundStyle(invite.isEmpty || endpoint != nil ? Color.secondary : Color.orange)
            }.padding(.top, 8).disabled(busy)
        }.font(.callout).lanCard()
    }
    private var endpoint: String? { PrivateLAN(enabled: true, invite: invite).endpoint }
}

struct RoomList: View {
    let rooms: [LANRoom]
    let disabled: Bool
    let join: (String) -> Void
    var body: some View {
        ForEach(rooms) { room in
            HStack(spacing: 12) {
                Image(systemName: "flag.checkered").font(.title3).foregroundStyle(.secondary).frame(width: 28)
                VStack(alignment: .leading, spacing: 2) {
                    // Another Mac wrote these. Show them as they are.
                    Text(verbatim: room.title).fontWeight(.medium)
                    if !room.detail.isEmpty { Text(verbatim: room.detail).font(.callout).foregroundStyle(.secondary) }
                }
                Spacer()
                if room.open { Button("Join") { join(room.invite) }.buttonStyle(.borderedProminent).disabled(disabled) }
                else { Text("Opening…").font(.callout).foregroundStyle(.secondary) }
            }.padding(10).background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8))
        }
    }
}

private extension View {
    func lanCard() -> some View {
        padding(18).frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.separator.opacity(0.16)))
    }
}
