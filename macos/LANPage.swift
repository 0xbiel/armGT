import AppKit
import SwiftUI

enum LANMode: String, CaseIterable { case off = "Off", host = "Host", join = "Join" }

struct RoomButton: Equatable { var ready = false, opening = false }

/// The LAN Battle page: open a room on this Mac or join one on the network.
struct LANPage: View {
    @EnvironmentObject var app: AppDelegate
    @Binding var mode: LANMode
    @Binding var invite: String
    /// Why GT7 can't start from here yet, if anything.
    let problem: String?
    /// The button that solves it.
    let fix: (title: String, action: () -> Void)
    let busy: Bool
    let serverFolder: URL
    let openServer: (LANServer) -> Void
    /// The top bar holds the Open Room button. It counts up when pressed, and learns here if it can be.
    let openRequest: Int
    @Binding var room: RoomButton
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
        PageHeading(symbol: "person.2.wave.2", title: "LAN Battle", detail: "Race friends on your network, without PSN.") {
            if mode != .off {
                ChoiceStrip(title: "LAN Battle", options: LANMode.allCases, selection: $mode) { $0.rawValue }.fixedSize()
                    .disabled(busy || opening || app.server != nil)
            }
        }
        .onChange(of: RoomButton(ready: canOpen, opening: opening), initial: true) { _, next in room = next }
        .onChange(of: openRequest) { if canOpen { start() } }
        if let problem, mode != .off {
            HStack(spacing: 10) {
                Image(systemName: "exclamationmark.circle.fill").foregroundStyle(Brand.warning)
                Text(problem).font(.system(size: 13))
                Spacer()
                Button(fix.title, action: fix.action).buttonStyle(PrimaryAction())
            }.panel()
        }
        switch mode {
        case .off:
            HStack(spacing: 14) {
                choice("antenna.radiowaves.left.and.right", "Host a race", "Your Mac runs the room in the background. You can drive in the race too.", .host)
                choice("person.2", "Join a race", "Find a room on your network and join it.", .join)
            }.fixedSize(horizontal: false, vertical: true)
            VStack(alignment: .leading, spacing: 14) {
                Text("How it works").font(.system(size: 15, weight: .semibold))
                step(1, "One Mac hosts", "Choose the circuit and rules, then open the room. It takes two to three minutes.")
                step(2, "Everyone joins", "Press Join next to the room. In GT7, open Multiplayer → LAN Battle → Search Session.")
                step(3, "The host starts the race", "Press Start Race when everyone is on the track.")
            }.panel()
        case .host: host
        case .join: join
        }
    }

    private func choice(_ symbol: String, _ title: String, _ detail: String, _ next: LANMode) -> some View {
        Button { mode = next } label: {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 11) {
                    Image(systemName: symbol).font(.system(size: 17, weight: .medium)).foregroundStyle(Brand.link)
                        .frame(width: 38, height: 38).background(Brand.link.opacity(0.12), in: RoundedRectangle(cornerRadius: Brand.Radius.control))
                    Text(title).font(.system(size: 17, weight: .semibold)).tracking(-0.3)
                    Spacer(minLength: 0)
                    Image(systemName: "chevron.right").font(.system(size: 12, weight: .semibold)).foregroundStyle(Brand.muted)
                }
                Text(detail).font(.system(size: 13)).foregroundStyle(Brand.muted).multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
            }.padding(16).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .background { Dither(kind: .backdrop) }.background(Brand.panel).clipShape(RoundedRectangle(cornerRadius: Brand.Radius.panel))
                .overlay(RoundedRectangle(cornerRadius: Brand.Radius.panel).strokeBorder(Color.primary.opacity(0.11))).contentShape(Rectangle())
        }.buttonStyle(.plain).disabled(busy).accessibilityLabel(title)
    }

    private func step(_ number: Int, _ title: String, _ detail: String) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Text("\(number)").font(.system(size: 12, weight: .semibold)).monospacedDigit().foregroundStyle(Brand.link)
                .frame(width: 24, height: 24).background(Brand.link.opacity(0.14), in: RoundedRectangle(cornerRadius: Brand.Radius.control))
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 13, weight: .medium))
                Text(detail).font(.system(size: 12)).foregroundStyle(Brand.muted).fixedSize(horizontal: false, vertical: true)
            }
        }.accessibilityElement(children: .combine)
    }

    // MARK: Host

    @ViewBuilder private var host: some View {
        if app.relay != nil || app.server != nil { status }
        raceCard
        roomCard
    }

    private var tint: Color {
        guard app.server != nil, app.serverState == .open else { return Brand.warning }
        return app.serverPhase == .racing ? Brand.danger : Brand.ready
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
                Text(connected == 1 ? "1 game connected" : "\(connected) games connected").font(.system(size: 13)).foregroundStyle(Brand.muted)
            }
            if let info = app.serverInfo {
                Label(info.room + " · " + Track.name(info.race.track) + " · " + RaceSetup.lapText(info.race.laps), systemImage: "flag.checkered")
                    .font(.system(size: 13))
            }
            Text(hint).font(.system(size: 13)).foregroundStyle(Brand.muted).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                if app.server != nil {
                    if app.serverPhase == .starting || app.serverPhase == .racing {
                        Button("End Race", systemImage: "stop.fill") { app.ask(.cancel) }
                            .disabled(app.serverPhase != .racing || app.serverAsked)
                    } else {
                        Button("Start Race", systemImage: "flag.checkered") { app.ask(.race) }.buttonStyle(PrimaryAction())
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
            }
        }.panel()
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
            Text("Race").font(.system(size: 15, weight: .semibold))
            SettingRow(title: "Circuit") {
                ChoiceMenu(title: "Circuit", options: Track.groups.map(\.name), selection: circuit, width: 320) { $0 }
            }
            if let layouts = Track.group(of: race.track)?.layouts, layouts.count > 1 {
                SettingRow(title: "Layout") {
                    ChoiceMenu(title: "Layout", options: layouts.map(\.id), selection: $race.track, width: 320) { id in layouts.first { $0.id == id }?.title ?? "" }
                }
            }
            SettingRow(title: "Laps", detail: RaceSetup.lapRange.contains(race.laps) ? nil : "Choose 1 to 200.", warning: true) {
                HStack(spacing: 6) {
                    TextField("Laps", value: $race.laps, format: .number).multilineTextAlignment(.trailing).fieldSurface().frame(width: 58)
                    Stepper("Laps", value: $race.laps, in: RaceSetup.lapRange).labelsHidden()
                }
            }
            VStack(spacing: 7) {
                SettingRow(title: "Time of day") {
                    Label(hours[race.hour], systemImage: (6...19).contains(race.hour) ? "sun.max" : "moon.stars").labelStyle(.titleAndIcon)
                        .font(.system(size: 13, weight: .medium)).monospacedDigit()
                }
                StopSlider(title: "Time of day", stops: hours, selection: $race.hour, labels: false)
                GeometryReader { geometry in
                    ForEach([0, 6, 12, 18, 23], id: \.self) { hour in
                        Text(hours[hour]).font(.system(size: 11)).monospacedDigit().foregroundStyle(Brand.muted).fixedSize()
                            .position(x: hour == 0 ? 16 : hour == 23 ? geometry.size.width - 16 : 10 + CGFloat(hour) * (geometry.size.width - 20) / 23, y: 7)
                    }
                }.frame(height: 14).accessibilityHidden(true)
            }
            Divider()
            SettingRow(title: "Damage") {
                ChoiceStrip(title: "Damage", options: RaceSetup.Damage.allCases, selection: $race.damage) { $0.rawValue }.fixedSize()
            }
            SettingRow(title: "Tire wear") { rate("Tire wear", $race.tireWear, [0, 1, 2, 3, 4, 5, 8, 10, 15, 20, 30, 50]) }
            SettingRow(title: "Fuel use") { rate("Fuel use", $race.fuel, [0, 1, 2, 3, 4, 5, 8, 10, 15, 20]) }
            if let info = app.serverInfo, info.race != race {
                Divider()
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("The open room still uses its old race").font(.callout.weight(.medium))
                        Text(app.task != nil ? "Close your game to reopen the room." : "Reopening takes two to three minutes. Everyone joins again.")
                            .font(.system(size: 13)).foregroundStyle(Brand.muted)
                    }
                    Spacer()
                    Button("Undo") { race = info.race }
                    Button("Reopen Room") { start() }.buttonStyle(PrimaryAction()).disabled(app.task != nil || !race.valid)
                }
            }
        }.panel()
            .onAppear { if let saved = try? JSONDecoder().decode(RaceSetup.self, from: savedRace), saved.valid { race = saved } }
            .onChange(of: race) { _, next in if next.valid { savedRace = (try? JSONEncoder().encode(next)) ?? savedRace } }
    }
    private let hours = (0..<24).map { String(format: "%02d:00", $0) }
    private func rate(_ title: String, _ value: Binding<Int>, _ steps: [Int]) -> some View {
        ChoiceMenu(title: title, options: steps.contains(value.wrappedValue) ? steps : (steps + [value.wrappedValue]).sorted(), selection: value) {
            $0 == 0 ? "Off" : "\($0)×"
        }
    }

    private var roomCard: some View {
        let networks = LANRelay.addresses()
        return VStack(alignment: .leading, spacing: 14) {
            Text("Room").font(.system(size: 15, weight: .semibold))
            SettingRow(title: "Name", detail: app.server != nil ? "Close the room to rename it." : "\(roomName.count) of \(LANServer.nameLimit) characters") {
                TextField("Room name", text: Binding(get: { roomName }, set: { roomName = LANServer.typed($0) }))
                    .fieldSurface().frame(width: 230).disabled(app.server != nil)
            }
            SettingRow(title: "Show on this network", detail: announce ? "Anyone on this network can join without an invite." : "Only people with the invite can join.") {
                Toggle("Show on this network", isOn: $announce)
            }
            SettingRow(title: "Memory limit", detail: "If the room and your game use more than this together, armGT closes your game and keeps the room open.") {
                ChoiceMenu(title: "Memory limit", options: SharedMemory.choices(), selection: $sharedMemory) { $0 == 0 ? "No limit" : "\($0) GB" }
                    .disabled(app.task != nil)
            }
            if networks.count > 1 && app.relay == nil {
                SettingRow(title: "Network") {
                    ChoiceMenu(title: "Network", options: networks.map(\.ip), selection: Binding(get: { host(in: networks) }, set: { address = $0 })) { ip in
                        networks.first { $0.ip == ip }?.label ?? ip
                    }
                }
            }
            if app.server == nil {
                Divider()
                HStack(spacing: 12) {
                    if problem == nil {
                        Text(!LANServer.valid(name) ? "Give the room a name first." : networks.isEmpty ? "Connect to your home network first." :
                             "The room runs without a window or sound and uses about 4 GB of memory.")
                            .font(.system(size: 13)).foregroundStyle(networks.isEmpty || !LANServer.valid(name) ? Brand.warning : Brand.muted)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 0)
                    if app.relay == nil {
                        Menu("Other options") {
                            Button("Host from My Own Game Instead") { start(ownGame: true) }
                        }.menuStyle(.borderlessButton).fixedSize().disabled(busy || opening || networks.isEmpty)
                            .help("You control the room inside GT7. The host can’t drive.")
                    }
                }
            }
        }.panel()
    }
    private var name: String { roomName.trimmingCharacters(in: .whitespaces) }
    private func host(in networks: [LANRelay.Address]) -> String {
        networks.contains { $0.ip == address } ? address : networks.first?.ip ?? ""
    }
    private var canOpen: Bool {
        mode == .host && app.server == nil && !busy && !opening && problem == nil && race.valid && LANServer.valid(name) && !LANRelay.addresses().isEmpty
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
                Text("Rooms on this network").font(.system(size: 15, weight: .semibold))
                Spacer()
                if nearby.rooms.isEmpty && !nearby.blocked { ProgressView().controlSize(.small) }
            }
            if nearby.blocked {
                Text("Allow armGT under System Settings → Privacy & Security → Local Network, then reopen it.")
                    .font(.system(size: 13)).foregroundStyle(Brand.warning).fixedSize(horizontal: false, vertical: true)
            } else if nearby.rooms.isEmpty {
                Text("Looking for rooms. They appear here when a friend on the same network opens one.")
                    .font(.system(size: 13)).foregroundStyle(Brand.muted).fixedSize(horizontal: false, vertical: true)
            }
            RoomList(rooms: nearby.rooms, disabled: busy || problem != nil) { invite = $0; play() }
            if !nearby.rooms.isEmpty {
                Text("Join starts GT7. Then open Multiplayer → LAN Battle → Search Session.").font(.system(size: 13)).foregroundStyle(Brand.muted)
            }
        }.panel().onAppear { nearby.start() }.onDisappear { nearby.stop() }
        DisclosureGroup("Join with an invite") {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    TextField("Paste your friend’s invite", text: $invite).fieldSurface()
                    Button("Join") { play() }.disabled(busy || problem != nil || endpoint == nil)
                }
                Text(invite.isEmpty || endpoint != nil ? "For a hidden room, or a friend on a private VPN." : "That invite isn’t complete. Copy the whole line again.")
                    .foregroundStyle(invite.isEmpty || endpoint != nil ? Brand.muted : Brand.warning)
            }.padding(.top, 8).disabled(busy)
        }.font(.system(size: 13)).panel()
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
                Image(systemName: "flag.checkered").font(.title3).foregroundStyle(Brand.muted).frame(width: 28)
                VStack(alignment: .leading, spacing: 2) {
                    // Another Mac wrote these. Show them as they are.
                    Text(verbatim: room.title).fontWeight(.medium)
                    if !room.detail.isEmpty { Text(verbatim: room.detail).font(.system(size: 13)).foregroundStyle(Brand.muted) }
                }
                Spacer()
                if room.open { Button("Join") { join(room.invite) }.buttonStyle(PrimaryAction()).disabled(disabled) }
                else { Text("Opening…").font(.system(size: 13)).foregroundStyle(Brand.muted) }
            }.padding(10).background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: Brand.Radius.control))
        }
    }
}
