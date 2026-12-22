import Darwin
import Foundation
import Network

/// Carries GT7's LAN Battle packets between the Macs that share an invite. Games connect out to
/// this relay only, so no game opens a port. Same protocol and limits as server/lan.py.
final class LANRelay: @unchecked Sendable {
    struct Address: Hashable, Identifiable {
        let ip: String
        var id: String { ip }
        /// Carrier-grade addresses (100.64.0.0/10) are what private VPNs such as Tailscale hand out.
        var label: String { (ip.hasPrefix("100.") ? "VPN" : "Local network") + " · " + ip }
    }

    static let probeMagic = Array("AGP1".utf8)
    static let header = 26, maxPacket = 26 + 1400, lease = 15.0

    static func isPrivate(_ ip: UInt32) -> Bool {
        ip >> 24 == 127 || ip >> 24 == 10 || ip >> 20 == 0xac1 || ip >> 16 == 0xc0a8 || ip >> 22 == 0x6440 >> 6
    }

    /// This Mac's private addresses, home network first.
    static func addresses() -> [Address] {
        var list: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&list) == 0 else { return [] }
        defer { freeifaddrs(list) }
        var found: [Address] = []
        for item in sequence(first: list, next: { $0?.pointee.ifa_next }) {
            guard let entry = item?.pointee, let address = entry.ifa_addr, address.pointee.sa_family == UInt8(AF_INET),
                  entry.ifa_flags & UInt32(IFF_UP) != 0, entry.ifa_flags & UInt32(IFF_LOOPBACK) == 0 else { continue }
            let raw = address.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { UInt32(bigEndian: $0.pointee.sin_addr.s_addr) }
            guard isPrivate(raw) else { continue }
            let next = Address(ip: text(raw))
            if !found.contains(next) { found.append(next) }
        }
        return found.filter { !$0.ip.hasPrefix("100.") } + found.filter { $0.ip.hasPrefix("100.") }
    }

    static func text(_ ip: UInt32) -> String { [24, 16, 8, 0].map { String(ip >> $0 & 255) }.joined(separator: ".") }

    /// Whether the relay behind an invite answers. Also makes macOS ask for local network access
    /// now, while armGT is in front, and not during the game's start.
    static func reachable(_ endpoint: String) async -> Bool {
        let parts = endpoint.split(separator: ":").map(String.init)
        guard parts.count == 3, let port = UInt16(parts[1]), parts[2].utf8.count == 32 else { return false }
        let hex = Array(parts[2])
        let code = stride(from: 0, to: 32, by: 2).compactMap { UInt8(String(hex[$0..<$0 + 2]), radix: 16) }
        let packet = probeMagic + code + [UInt8](repeating: 0, count: 6)
        return await Task.detached {
            let fd = socket(AF_INET, SOCK_DGRAM, 0)
            guard fd >= 0 else { return false }
            defer { close(fd) }
            var address = sockaddr_in()
            address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            address.sin_family = sa_family_t(AF_INET)
            address.sin_port = port.bigEndian
            guard inet_pton(AF_INET, parts[0], &address.sin_addr) == 1 else { return false }
            for _ in 0..<20 {
                _ = withUnsafePointer(to: &address) { p in
                    p.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                        sendto(fd, packet, packet.count, 0, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                    }
                }
                var ready = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                var answer = [UInt8](repeating: 0, count: 64)
                if poll(&ready, 1, 250) > 0, recv(fd, &answer, 64, 0) == packet.count + 2, Array(answer[0..<packet.count]) == packet { return true }
            }
            return false
        }.value
    }

    // MARK: Seats

    struct Endpoint: Hashable { let ip: UInt32, port: UInt16 }

    final class Member {
        let endpoint: Endpoint
        var seen: Double, window: Double, count = 0
        init(_ endpoint: Endpoint, _ now: Double) { self.endpoint = endpoint; seen = now; window = now }
    }

    struct Packet {
        let magic: [UInt8], code: [UInt8], sender, target: UInt8, sport, dport: UInt16
        init?(_ b: [UInt8]) {
            guard b.count >= LANRelay.header else { return nil }
            magic = Array(b[0..<4]); code = Array(b[4..<20]); sender = b[20]; target = b[21]
            sport = UInt16(b[22]) << 8 | UInt16(b[23]); dport = UInt16(b[24]) << 8 | UInt16(b[25])
        }
    }

    struct Room {
        let code: [UInt8]
        var members: [UInt8: Member] = [:]

        func active(_ seat: UInt8, _ member: Member, _ now: Double) -> Bool {
            members[seat] === member && now - member.seen < LANRelay.lease
        }

        /// Which seats are taken, one bit each. Asking does not take one.
        func probe(_ bytes: [UInt8], from endpoint: Endpoint, at now: Double) -> [UInt8]? {
            guard bytes.count == LANRelay.header, LANRelay.isPrivate(endpoint.ip), let p = Packet(bytes),
                  p.magic == LANRelay.probeMagic, p.code == code else { return nil }
            let taken = members.reduce(UInt16(0)) { now - $1.value.seen < LANRelay.lease ? $0 | 1 << UInt16($1.key - 1) : $0 }
            return bytes + [UInt8(taken >> 8), UInt8(taken & 255)]
        }

        /// Where a datagram goes. An empty registration is the only way to take or keep a seat.
        mutating func route(_ bytes: [UInt8], from endpoint: Endpoint, at now: Double) -> [Endpoint] {
            guard bytes.count <= LANRelay.maxPacket, LANRelay.isPrivate(endpoint.ip), let p = Packet(bytes),
                  p.magic == Array("AGL1".utf8), p.code == code, (1...16).contains(p.sender) else { return [] }
            members = members.filter { now - $0.value.seen < LANRelay.lease }
            let member = members[p.sender]
            if let member, member.endpoint != endpoint { return [] }
            if p.target == 0 {
                guard p.sport == 0, p.dport == 0, bytes.count == LANRelay.header else { return [] }
                if let member { member.seen = now } else {
                    guard !members.values.contains(where: { $0.endpoint == endpoint }) else { return [] }
                    members[p.sender] = Member(endpoint, now)
                }
                return [endpoint]
            }
            guard let member, p.sport != 0, p.dport != 0 else { return [] }
            if now - member.window >= 1 { member.window = now; member.count = 0 }
            member.count += 1
            guard member.count <= 512 else { return [] }
            if p.target == 255 { return members.filter { $0.key != p.sender }.map(\.value.endpoint) }
            return members[p.target].map { [$0.endpoint] } ?? []
        }
    }

    // MARK: Streams

    /// One side of a stream. A listening game offers a connection. The next caller is joined to it.
    private final class Link {
        let connection: NWConnection
        var seat: UInt8 = 0, member: Member?, peer: Link?
        var early: (Data?, Bool)?  // arrived before a caller did
        var greeted = false, finished = false
        init(_ connection: NWConnection) { self.connection = connection }
    }
    /// The listener reports several states. Only the first one that settles it counts.
    private final class Answer: @unchecked Sendable {
        private var done: CheckedContinuation<Void, Error>?
        init(_ done: CheckedContinuation<Void, Error>) { self.done = done }
        func give(_ result: Result<Void, Error>) { done?.resume(with: result); done = nil }
    }
    private struct Offer: Hashable { let seat: UInt8, port: UInt16 }

    private let queue = DispatchQueue(label: "org.armgt.lan-relay")
    private var room: Room
    private var links: [ObjectIdentifier: Link] = [:]
    private var offers: [Offer: Link] = [:]
    private var listeners: [NWListener] = []
    private var datagrams: [DispatchSourceRead] = []
    private var sockets: [Bool: Int32] = [:]  // loopback or not
    private var sweep: DispatchSourceTimer?
    private var activity: NSObjectProtocol?
    private(set) var invite = ""
    /// The same room for a game on this Mac. Loopback needs no firewall or local network permission.
    private(set) var localInvite = ""

    init() { room = Room(code: (0..<16).map { _ in UInt8.random(in: .min ... .max) }) }
    deinit { tearDown() }

    private var now: Double { Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e9 }
    /// Games that are connected right now.
    var players: Int { queue.sync { room.members.values.filter { now - $0.seen < Self.lease }.count } }

    /// Listens on one private address and returns the invite. Prefers the usual port.
    func start(on host: String, port wanted: UInt16 = 7891) async throws -> String {
        guard let ip = IPv4Address(host)?.rawValue.reduce(UInt32(0), { $0 << 8 | UInt32($1) }), Self.isPrivate(ip) else {
            throw LaunchError("Choose a local network or VPN address.")
        }
        for port in wanted == 0 ? [0, 0, 0] : [wanted, 0, 0, 0] {
            guard let (fd, bound) = Self.bindDatagrams(ip, port) else { continue }
            var opened = [fd]
            do {
                try await listen(IPv4Address(host)!, bound)
                if ip != Self.loopback {
                    guard let (own, _) = Self.bindDatagrams(Self.loopback, bound) else { throw CancellationError() }
                    opened.append(own)
                    try await listen(.loopback, bound)
                }
                queue.sync {
                    for (index, fd) in opened.enumerated() { receiveDatagrams(fd, loopback: index == 1 || ip == Self.loopback) }
                    startSweep()
                }
                let code = room.code.map { String(format: "%02x", $0) }.joined()
                invite = "ARMGT_LAN=\(host):\(bound):" + code
                localInvite = "ARMGT_LAN=127.0.0.1:\(bound):" + code
                activity = ProcessInfo.processInfo.beginActivity(options: .idleSystemSleepDisabled, reason: "Hosting LAN Battle")
                return invite
            } catch {
                opened.forEach { close($0) }
                queue.sync { listeners.forEach { $0.cancel() }; listeners = [] }
            }
        }
        throw LaunchError("Couldn’t start hosting on \(host). Check that you’re still connected to that network.")
    }

    func stop() { queue.sync { tearDown() } }

    /// Shows the room to other Macs on this network, or takes it off their list. The announcement
    /// holds the invite, so anyone on the network can join a room that is shown.
    func announce(_ room: LANRoom?) {
        queue.sync {
            guard let listener = listeners.first else { return }
            listener.service = room.map { NWListener.Service(name: $0.id, type: LANRoom.service, txtRecord: $0.record) }
        }
    }

    private func tearDown() {
        listeners.forEach { $0.cancel() }; listeners = []
        datagrams.forEach { $0.cancel() }; datagrams = []; sockets = [:]
        sweep?.cancel(); sweep = nil
        for link in links.values { link.connection.cancel() }
        links = [:]; offers = [:]
        if let activity { ProcessInfo.processInfo.endActivity(activity) }
        activity = nil
    }

    private static func bindDatagrams(_ ip: UInt32, _ port: UInt16) -> (Int32, UInt16)? {
        let fd = socket(AF_INET, SOCK_DGRAM, 0)
        guard fd >= 0 else { return nil }
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = port.bigEndian
        address.sin_addr.s_addr = ip.bigEndian
        var size = socklen_t(MemoryLayout<sockaddr_in>.size)
        let bound = withUnsafeMutablePointer(to: &address) { p in
            p.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(fd, $0, size) == 0 && getsockname(fd, $0, &size) == 0 }
        }
        guard bound, fcntl(fd, F_SETFL, O_NONBLOCK) == 0, fcntl(fd, F_SETFD, FD_CLOEXEC) == 0 else { close(fd); return nil }
        return (fd, UInt16(bigEndian: address.sin_port))
    }

    private static let loopback: UInt32 = 0x7f000001

    private func receiveDatagrams(_ fd: Int32, loopback: Bool) {
        sockets[loopback] = fd
        let source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: queue)
        source.setEventHandler { [weak self] in
            var buffer = [UInt8](repeating: 0, count: Self.maxPacket + 1)
            for _ in 0..<256 {
                var from = sockaddr_in()
                var size = socklen_t(MemoryLayout<sockaddr_in>.size)
                let count = withUnsafeMutablePointer(to: &from) { p in
                    p.withMemoryRebound(to: sockaddr.self, capacity: 1) { recvfrom(fd, &buffer, buffer.count, 0, $0, &size) }
                }
                guard count >= 0, let self else { return }
                let packet = Array(buffer[0..<count])
                let sender = Endpoint(ip: UInt32(bigEndian: from.sin_addr.s_addr), port: UInt16(bigEndian: from.sin_port))
                if let answer = self.room.probe(packet, from: sender, at: self.now) {
                    self.send(answer, to: sender)
                    continue
                }
                for target in self.room.route(packet, from: sender, at: self.now) { self.send(packet, to: target) }
            }
        }
        source.setCancelHandler { close(fd) }
        source.resume()
        datagrams.append(source)
    }

    private func send(_ packet: [UInt8], to target: Endpoint) {
        guard let fd = sockets[target.ip >> 24 == 127] ?? sockets[true] else { return }
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = target.port.bigEndian
        address.sin_addr.s_addr = target.ip.bigEndian
        _ = withUnsafePointer(to: &address) { p in
            p.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                sendto(fd, packet, packet.count, 0, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
    }

    private func startSweep() {
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + 0.25, repeating: 0.25)
        timer.setEventHandler { [weak self] in self?.dropExpired() }
        timer.resume()
        sweep = timer
    }

    private func listen(_ host: IPv4Address, _ port: UInt16) async throws {
        let tcp = NWProtocolTCP.Options()
        tcp.noDelay = true
        let parameters = NWParameters(tls: nil, tcp: tcp)
        parameters.requiredLocalEndpoint = .hostPort(host: .ipv4(host), port: NWEndpoint.Port(rawValue: port)!)
        parameters.allowLocalEndpointReuse = true  // the same port on the network and on loopback
        let listener = try NWListener(using: parameters)
        listener.newConnectionHandler = { [weak self] in self?.accept($0) }
        try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, Error>) in
            let answer = Answer(done)
            listener.stateUpdateHandler = { state in
                switch state {
                case .ready: answer.give(.success(()))
                case .failed(let error), .waiting(let error):
                    answer.give(.failure(error))
                    listener.cancel()
                case .cancelled: answer.give(.failure(CancellationError()))
                default: break
                }
            }
            listener.start(queue: queue)
        }
        queue.sync { listeners.append(listener) }
    }

    private func accept(_ connection: NWConnection) {
        guard links.count < 128, case .hostPort(.ipv4(let remote), _) = connection.endpoint else { return connection.cancel() }
        let ip = remote.rawValue.reduce(UInt32(0)) { $0 << 8 | UInt32($1) }
        let link = Link(connection)
        links[ObjectIdentifier(link)] = link
        connection.stateUpdateHandler = { [weak self, weak link] state in
            if case .failed = state, let link { self?.drop(link) }
        }
        connection.start(queue: queue)
        connection.receive(minimumIncompleteLength: Self.header, maximumLength: Self.header) { [weak self] data, _, _, _ in
            guard let self, self.links[ObjectIdentifier(link)] != nil else { return }
            link.greeted = true
            self.greet(link, ip, data.map(Array.init) ?? [])
        }
        queue.asyncAfter(deadline: .now() + 3) { [weak self, weak link] in
            if let link, !link.greeted { self?.drop(link) }
        }
    }

    private func greet(_ link: Link, _ ip: UInt32, _ intro: [UInt8]) {
        guard Self.isPrivate(ip), let p = Packet(intro), p.magic == Array("AGT1".utf8), p.code == room.code, p.sport != 0,
              let member = room.members[p.sender], room.active(p.sender, member, now), member.endpoint.ip == ip else { return drop(link) }
        link.seat = p.sender
        link.member = member
        if p.target == 0 {
            let key = Offer(seat: p.sender, port: p.sport)
            guard p.dport == 0, offers[key] == nil, offers.count < 64 else { return drop(link) }
            offers[key] = link
            link.connection.send(content: Data(intro), completion: .contentProcessed { _ in })
            read(link)
            return
        }
        let key = Offer(seat: p.target, port: p.dport)
        guard p.target != p.sender, let host = offers[key], let owner = host.member, room.active(host.seat, owner, now) else { return drop(link) }
        offers[key] = nil
        link.peer = host
        host.peer = link
        for side in [host, link] { side.connection.send(content: Data(intro), completion: .contentProcessed { _ in }) }
        read(link)
        if let (data, ended) = host.early { host.early = nil; forward(data, ended, from: host) }
    }

    private func read(_ link: Link) {
        link.connection.receive(minimumIncompleteLength: 1, maximumLength: 32768) { [weak self] data, _, ended, error in
            guard let self, self.links[ObjectIdentifier(link)] != nil else { return }
            if error != nil { return self.drop(link) }
            if link.peer != nil { self.forward(data, ended, from: link) }
            else if ended { self.drop(link) }
            else { link.early = (data, ended) }
        }
    }

    private func forward(_ data: Data?, _ ended: Bool, from link: Link) {
        guard let peer = link.peer else { return }
        // Read more only once this is handed over, so a slow side slows the fast one down.
        peer.connection.send(content: data, contentContext: ended ? .finalMessage : .defaultMessage, isComplete: ended,
                             completion: .contentProcessed { [weak self] error in
            guard let self, self.links[ObjectIdentifier(link)] != nil else { return }
            if error != nil { return self.drop(link) }
            guard ended else { return self.read(link) }
            link.finished = true
            if peer.finished { self.drop(link) }
        })
    }

    private func drop(_ link: Link) {
        guard links.removeValue(forKey: ObjectIdentifier(link)) != nil else { return }
        offers = offers.filter { $0.value !== link }
        link.connection.cancel()
        let peer = link.peer
        link.peer = nil
        if let peer { drop(peer) }
    }

    private func dropExpired() {
        let time = now
        for link in links.values {
            if let member = link.member, !room.active(link.seat, member, time) { drop(link) }
        }
    }
}

/// A room that a Mac on this network announces with Bonjour.
struct LANRoom: Identifiable, Equatable {
    static let service = "_armgt-lan._tcp"
    var id: String  // Random, so the name says nothing about the Mac.
    var host = ""
    var room = ""
    var track = ""
    var laps = 0
    var open = true
    var invite: String

    var record: NWTXTRecord {
        NWTXTRecord(["v": "1", "invite": invite, "host": String(host.prefix(16)), "room": String(room.prefix(15)),
                     "track": String(track.prefix(40)), "laps": String(laps), "open": open ? "1" : "0"])
    }
    init(id: String, host: String = "", room: String = "", track: String = "", laps: Int = 0, open: Bool = true, invite: String) {
        (self.id, self.host, self.room, self.track, self.laps, self.open, self.invite) = (id, host, room, track, laps, open, invite)
    }
    /// Another Mac wrote this. Keep only what has the expected form.
    init?(id: String, record: NWTXTRecord) {
        func text(_ key: String, _ most: Int) -> String {
            String((record[key] ?? "").unicodeScalars.filter { $0.value >= 32 && $0.value < 127 }.prefix(most).map(Character.init))
        }
        let invite = text("invite", 80)
        guard record["v"] == "1", let endpoint = PrivateLAN(enabled: true, invite: invite).endpoint,
              !endpoint.hasPrefix("127.") else { return nil }
        self.init(id: id, host: text("host", 16), room: text("room", 15), track: text("track", 40),
                  laps: Int(text("laps", 3)) ?? 0, open: record["open"] != "0", invite: endpoint)
    }
    var title: String { room.isEmpty ? (host.isEmpty ? "armGT" : host + "’s room") : room }
    var detail: String {
        var parts: [String] = []
        if !host.isEmpty && !room.isEmpty { parts.append(host) }
        if Track.group(of: track) != nil { parts.append(Track.name(track)) }
        if laps > 0 { parts.append(RaceSetup.lapText(laps)) }
        return parts.joined(separator: " · ")
    }
}

/// Finds announced rooms while the Join page is open.
@MainActor
final class LANRooms: ObservableObject {
    @Published private(set) var rooms: [LANRoom] = []
    @Published private(set) var blocked = false
    private var browser: NWBrowser?

    func start() {
        guard browser == nil else { return }
        let next = NWBrowser(for: .bonjourWithTXTRecord(type: LANRoom.service, domain: nil), using: .tcp)
        next.browseResultsChangedHandler = { [weak self] results, _ in
            let found = results.compactMap { result -> LANRoom? in
                guard case .service(let name, _, _, _) = result.endpoint, case .bonjour(let record) = result.metadata else { return nil }
                return LANRoom(id: name, record: record)
            }
            // One Mac can appear once per network interface.
            let unique = Dictionary(found.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first }).values
            let sorted = unique.sorted { ($0.title, $0.id) < ($1.title, $1.id) }
            Task { @MainActor in self?.rooms = sorted }
        }
        next.stateUpdateHandler = { [weak self] state in
            var denied = false
            if case .waiting = state { denied = true }
            if case .failed = state { denied = true }
            Task { @MainActor in self?.blocked = denied }
        }
        next.start(queue: .main)
        browser = next
    }
    func stop() {
        browser?.cancel()
        browser = nil
        rooms = []
        blocked = false
    }
}
