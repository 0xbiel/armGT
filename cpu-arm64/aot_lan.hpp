#pragma once
// Private virtual IPv4 sockets. Only the relay receives host connections.
// Guest ports and addresses live entirely inside this process and server/lan.py.
#include "aot_memory_access.hpp"
#include "aot_services.hpp"
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <poll.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <vector>
#include <string_view>

namespace armgt::aot::lan {
using Clock = std::chrono::steady_clock;
constexpr uint32_t subnet = 0x0a470000; // 10.71.0.0/24
constexpr size_t max_payload = 1400;

struct Header {
    char magic[4] = {'A','G','L','1'};
    uint8_t room[16]{};
    uint8_t source{}, target{};
    uint16_t sport{}, dport{}; // network byte order
};
static_assert(sizeof(Header) == 26);
struct Packet { Header header; std::array<uint8_t, max_payload + 1> bytes; };
static_assert(offsetof(Packet, bytes) == sizeof(Header));
struct Event { uint32_t events, pad; uint64_t ident, data; };
struct Message { sockaddr_in from; std::vector<uint8_t> bytes; };
// Streams use real TCP to the relay only. One outbound stream per listener
// becomes the accepted connection. Replenish the listener without ever
// exposing a host port to the guest or other machines.
struct Stream {
    int fd = -1;
    bool listener = false, established = false;
    Header intro{}, incoming{};
    size_t sent = 0, received = 0;
    Clock::time_point deadline{};
    ~Stream() { if (fd >= 0) ::close(fd); }
    Stream() = default;
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    int start(const sockaddr_in& relay, Header hello, uint16_t port, uint8_t target, uint16_t dest) {
        listener = !target;
        hello.magic[2] = 'T';
        hello.sport = port;
        hello.target = target;
        hello.dport = dest;
        intro = hello;
        sent = received = 0;
        established = false;
        deadline = Clock::now() + std::chrono::seconds(4);
        fd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (fd < 0) return errno;
        const int one = 1;
        if (fcntl(fd, F_SETFD, FD_CLOEXEC) < 0 || fcntl(fd, F_SETFL, O_NONBLOCK) < 0 ||
            setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) < 0 ||
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) < 0 ||
            (::connect(fd, reinterpret_cast<const sockaddr*>(&relay), sizeof(relay)) < 0 &&
             errno != EINPROGRESS)) return errno;
        return 0;
    }

    int readIntro() {
        auto n = ::recv(fd, reinterpret_cast<char*>(&incoming)+received, sizeof(Header)-received, 0);
        if (!n) return ECONNRESET;
        if (n < 0) return errno;
        received += size_t(n);
        return received == sizeof(Header) ? 0 : EAGAIN;
    }

    int handshake() {
        if (established) return 0;
        if (Clock::now() >= deadline) return ETIMEDOUT;
        if (sent < sizeof(Header)) {
            pollfd p{fd,POLLOUT,0};
            if (::poll(&p,1,0) <= 0) return EAGAIN;
            auto n = ::send(fd, reinterpret_cast<const char*>(&intro)+sent, sizeof(Header)-sent, 0);
            if (n < 0) return errno;
            sent += size_t(n);
            if (sent < sizeof(Header)) return EAGAIN;
        }
        if (auto err=readIntro()) return err==ECONNRESET ? ECONNREFUSED : err;
        if (std::memcmp(&intro,&incoming,sizeof(Header))) return EPROTO;
        established = true;
        received = 0;
        return 0;
    }
};

struct Socket {
    uint64_t generation{};
    uint16_t port{};
    sockaddr_in peer{};
    bool stream=false, closed=false;
    int error = 0;
    bool accepted = false;
    bool nonblocking = false;
    bool web = false;
    Stream tcp;
    // The host reads its own event over the virtual LAN address. Keep both
    // endpoints in this process, without opening a listening port on macOS.
    struct Pending {
        int fd;
        sockaddr_in peer;
        Pending(int fd, sockaddr_in peer) : fd(fd), peer(peer) {}
        Pending(const Pending&) = delete;
        Pending& operator=(const Pending&) = delete;
        ~Pending() { if (fd >= 0) ::close(fd); }
    };
    std::deque<Pending> pending;

    int connectLocal(Socket& listener, const sockaddr_in& from) {
        if (listener.pending.size() >= 8) return ECONNREFUSED;
        int pair[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) < 0) return errno;
        const int one = 1;
        for (int end : pair) {
            if (fcntl(end, F_SETFD, FD_CLOEXEC) < 0 || fcntl(end, F_SETFL, O_NONBLOCK) < 0 ||
                setsockopt(end, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) < 0) {
                int err = errno;
                ::close(pair[0]);
                ::close(pair[1]);
                return err;
            }
        }
        listener.pending.emplace_back(pair[0], from);
        tcp.fd = pair[1];
        tcp.established = true;
        return 0;
    }

    uint32_t events(bool online) {
        if (closed) return 1;
        if (!stream) return (input.empty() ? 0u : 1u) | (online ? 2u : 0u);
        if (!pending.empty()) return 1;
        if (error) return 3;
        if (tcp.fd < 0) return 0;
        if (int status=tcp.handshake()) {
            if (status==EAGAIN) return 0;
            error=status;
            return 3;
        }
        if (tcp.listener) {
            if (tcp.received != sizeof(Header)) {
                if (int status=tcp.readIntro()) {
                    if (status==EAGAIN) return 0;
                    error=status;
                    return 1;
                }
            }
            const auto& h=tcp.incoming;
            if (std::memcmp(&h,&tcp.intro,offsetof(Header,source)) || !h.source || h.source>16 ||
                h.target!=tcp.intro.source || !h.sport || h.dport!=port) error=EPROTO;
            return 1;
        }
        pollfd p{tcp.fd,POLLIN|POLLOUT,0};
        if (::poll(&p,1,0)<=0) return 0;
        return ((p.revents & (POLLIN|POLLERR|POLLHUP)) ? 1u : 0u) |
               ((p.revents & (POLLOUT|POLLERR|POLLHUP)) ? 2u : 0u);
    }

    std::deque<Message> input;
};

inline bool privateHost(uint32_t ip) {
    return ip >> 24 == 127 || ip >> 24 == 10 || ip >> 20 == 0xac1 ||
           ip >> 16 == 0xc0a8 || ip >> 22 == 0x191;
}
inline sockaddr_in address(uint8_t slot, uint16_t port) {
    sockaddr_in out{};
    out.sin_len = sizeof(out);
    out.sin_family = AF_INET;
    out.sin_addr.s_addr = htonl(subnet | slot);
    out.sin_port = port;
    return out;
}

struct Network {
    std::mutex mutex;
    bool enabled = false;
    int fd = -1;
    Header hello;
    sockaddr_in relay{};
    Clock::time_point renew{}, expires{};
    std::map<int, Socket> sockets;
    std::map<int, std::map<int, Event>> polls;
    bool automatic = false;  // take any free seat but the host's
    // The guest indexes its 1024-bit fd_set before calling select().
    // Keep virtual sockets in a bounded, reusable part of that namespace.
    static constexpr int first = 512, limit = 544;
    uint64_t generation{};
    int next = 0x5000; // epoll objects are never socket descriptors

    ~Network() { if (fd >= 0) ::close(fd); }

    bool configure() {
        const auto* raw = std::getenv("ARMGT_LAN");
        char fileSpec[64]{};
        if (const auto* file = std::getenv("ARMGT_LAN_FILE")) {
            int input = ::open(file, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
            if (input < 0) return false;
            struct stat st{};
            bool valid = !fstat(input,&st) && S_ISREG(st.st_mode) && st.st_uid==getuid() &&
                !(st.st_mode&077) && st.st_size>0 && st.st_size<int(sizeof(fileSpec)) &&
                ::read(input,fileSpec,st.st_size)==st.st_size && !std::memchr(fileSpec,0,st.st_size);
            ::close(input);
            if (!valid) return false;
            raw = fileSpec;
        }
        const auto* number = std::getenv("ARMGT_LAN_SLOT");
        if (!raw || !number) return false;
        auto parse = [](std::string_view text, auto& value, int base = 10) {
            auto end = text.data() + text.size();
            auto result = std::from_chars(text.data(), end, value, base);
            return result.ec == std::errc{} && result.ptr == end;
        };
        std::string_view spec(raw);
        auto colon = spec.find(':');
        if (colon == spec.npos || colon >= INET_ADDRSTRLEN) return false;
        auto host = std::string(spec.substr(0, colon));
        spec.remove_prefix(colon + 1);
        colon = spec.find(':');
        uint16_t port{};
        if (colon == spec.npos || !parse(spec.substr(0, colon), port) || port < 1024 ||
            !(automatic = !std::strcmp(number, "auto")) && (!parse(number, hello.source) || !hello.source || hello.source > 16) ||
            inet_pton(AF_INET, host.c_str(), &relay.sin_addr) != 1 ||
            !privateHost(ntohl(relay.sin_addr.s_addr))) return false;
        spec.remove_prefix(colon + 1);
        if (spec.size() != 32) return false;
        for (auto& byte : hello.room) {
            if (!parse(spec.substr(0, 2), byte, 16)) return false;
            spec.remove_prefix(2);
        }
        relay.sin_len = sizeof(relay);
        relay.sin_family = AF_INET;
        relay.sin_port = htons(port);
        return true;
    }

    // Ask which seats are taken and choose the first free one. Two games can still pick the same
    // seat. The relay ignores the second, which then asks again.
    bool chooseSeat() {
        Header probe = hello;
        std::memcpy(probe.magic, "AGP1", 4);
        probe.source = 0;
        if (fd >= 0) ::close(fd);
        fd = -1;
        hello.source = 16;
        renew = Clock::time_point::max();  // open the socket without registering
        pump();
        renew = {};
        if (fd < 0) return false;
        ::send(fd, &probe, sizeof(probe), 0);
        pollfd answer{fd, POLLIN, 0};
        if (::poll(&answer, 1, 250) <= 0) return false;
        uint8_t bytes[sizeof(Header) + 3];
        if (::recv(fd, bytes, sizeof(bytes), 0) != ssize_t(sizeof(Header) + 2) || std::memcmp(bytes, &probe, sizeof(Header))) return false;
        const unsigned taken = bytes[sizeof(Header)] << 8 | bytes[sizeof(Header) + 1];
        for (uint8_t seat = 2; seat <= 16; ++seat) {
            if (!(taken >> (seat - 1) & 1)) {
                hello.source = seat;
                return true;
            }
        }
        return false;
    }

    // A listener must register before a peer can connect, even if GT7
    // waits for a discovery response before calling accept or select.
    void advanceStreams() {
        for (auto& [_, s] : sockets) {
            if (!s.stream || s.closed || s.error || s.tcp.fd < 0 || s.tcp.established) continue;
            const int error = s.tcp.handshake();
            if (error != EAGAIN) s.error = error;
        }
    }

    bool pump() {
        advanceStreams();
        if (fd < 0) {
            int candidate = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
            if (candidate < 0) return false;
            if (fcntl(candidate, F_SETFD, FD_CLOEXEC) < 0 || fcntl(candidate, F_SETFL, O_NONBLOCK) < 0 ||
                ::connect(candidate, reinterpret_cast<sockaddr*>(&relay), sizeof(relay)) < 0) {
                ::close(candidate);
                return false;
            }
            fd = candidate;
        }
        const auto now = Clock::now();
        if (now >= renew) {
            ::send(fd, &hello, sizeof(hello), 0);
            renew = now + (now < expires ? std::chrono::seconds(4) : std::chrono::seconds(1));
        }
        for (int i = 0; i < 128; ++i) {
            Packet p;
            ssize_t n = ::recv(fd, &p, sizeof(p), 0);
            if (n < 0) break;
            if (size_t(n) < sizeof(Header) || size_t(n) > sizeof(Header) + max_payload ||
                std::memcmp(&p.header, &hello, offsetof(Header, source))) continue;
            const auto& h = p.header;
            if (size_t(n) == sizeof(Header) && !std::memcmp(&h, &hello, sizeof(Header))) {
                expires = now + std::chrono::seconds(12);
                continue;
            }
            if (!h.source || h.source > 16 || !h.sport || !h.dport ||
                (h.target != hello.source && h.target != 255) || now >= expires) continue;
            auto src = address(h.source, h.sport);
            for (auto& [id, s] : sockets) {
                if (s.stream || s.closed || s.port != h.dport || s.input.size() >= 64) continue;
                if (s.peer.sin_port && (s.peer.sin_port != src.sin_port ||
                    s.peer.sin_addr.s_addr != src.sin_addr.s_addr)) continue;
                s.input.push_back({src, {p.bytes.data(), p.bytes.data() + (size_t(n) - sizeof(Header))}});
            }
        }
        return now < expires;
    }

    int bindPort(Socket& s, uint16_t port) {
        if (s.port) return EINVAL;
        auto taken = [&](uint16_t p) {
            return std::any_of(sockets.begin(), sockets.end(), [p,&s](auto& it) { return !it.second.accepted && it.second.stream == s.stream && it.second.port == p; });
        };
        if (!port) {
            unsigned nextPort = 49152;
            while (taken(htons(nextPort))) ++nextPort;
            port = htons(nextPort);
        }
        if (taken(port)) return EADDRINUSE;
        s.port = port;
        return 0;
    }
};

inline Network& network() { static Network value; return value; }
inline bool result(ServiceCall& c, int value) {
    if (value < 0) {
        *guest_errno() = -value;
        c.status(int32_t(0x80410100u + unsigned(-value)));
    } else c.result(value);
    return true;
}
inline bool getAddress(ServiceCall& c, int i, sockaddr_in& out) {
    auto* a = c.pointer<const sockaddr_in>(i);
    if (c.i32(i+1) < int(sizeof(*a)) || !accessible(a, sizeof(*a), VM_PROT_READ)) return false;
    std::memcpy(&out, a, sizeof(out));
    return out.sin_family == AF_INET;
}
inline bool putAddress(ServiceCall& c, int i, const sockaddr_in& addr) {
    auto* a = c.pointer<sockaddr_in>(i);
    auto* len = c.pointer<uint32_t>(i+1);
    if (!accessible(len, sizeof(*len), VM_PROT_READ | VM_PROT_WRITE) ||
        *len < sizeof(addr) || !accessible(a, sizeof(addr), VM_PROT_WRITE)) return false;
    std::memcpy(a, &addr, sizeof(addr));
    *len = sizeof(addr);
    return true;
}
inline uint8_t destination(const sockaddr_in& addr) {
    const auto ip = ntohl(addr.sin_addr.s_addr);
    if (!addr.sin_port) return 0;
    // GT7's LAN discovery uses the mDNS group on its own port. Fan out
    // inside this room only. Never join a physical multicast interface.
    if (ip == 0xe00000fb && addr.sin_port == htons(15353)) return 255;
    if (ip == 0xffffffffu || ip == (subnet | 255)) return 255;
    return ip > subnet && ip <= subnet + 16 ? uint8_t(ip) : 0;
}

enum class Op { State, Info, Open, Close, Bind, Connect, Name, Peer, Send, SendTo, Recv, RecvFrom,
                CreatePoll, ControlPoll, WaitPoll, DestroyPoll, Shutdown, Mac, Listen, Accept, Option, GetOption };

template<Op op> bool service(ServiceCall& c) {
    auto& lan = network();
    std::unique_lock lock(lan.mutex);
    const int id = c.i32(0);
    auto done = [&](int n) { return result(c, n); };
    bool ready = lan.pump();
    if constexpr (op == Op::State) {
        if (!ready && lan.fd >= 0) {
            pollfd relay{lan.fd, POLLIN, 0};
            ::poll(&relay, 1, 50);
            ready = lan.pump();
        }
    }
    if constexpr (op == Op::State) {
        auto* state = c.pointer<int32_t>(0);
        if (!accessible(state, sizeof(*state), VM_PROT_WRITE)) return done(-EFAULT);
        *state = ready ? 3 : 0;
        return done(0);
    }
    if constexpr (op == Op::Mac) {
        auto* out = c.pointer<void>(0);
        const uint8_t mac[]{0x02, 0x47, 0x54, 0x71, 0, lan.hello.source};
        if (!accessible(out,sizeof(mac),VM_PROT_WRITE)) return done(-EFAULT);
        std::memcpy(out,mac,sizeof(mac));
        return done(0);
    }
    if constexpr (op == Op::Info) {
        if (!ready) { c.status(int32_t(0x80412108u)); return true; }
        auto* out = c.pointer<char>(1);
        if (id == 2) {
            if (!accessible(out, 6, VM_PROT_WRITE)) return done(-EFAULT);
            const uint8_t mac[]{0x02, 0x47, 0x54, 0x71, 0, lan.hello.source};
            std::memcpy(out, mac, sizeof(mac));
            return done(0);
        }
        if (id == 14 || id == 15) {
            auto ip = address(lan.hello.source, 0).sin_addr;
            if (id == 15) ip.s_addr = htonl(0xffffff00);
            if (!accessible(out, INET_ADDRSTRLEN, VM_PROT_WRITE)) return done(-EFAULT);
            return done(inet_ntop(AF_INET, &ip, out, INET_ADDRSTRLEN) ? 0 : -EINVAL);
        }
        if (id != 1 && id != 3 && id != 4) return done(-EINVAL);
        if (!accessible(out, 4, VM_PROT_WRITE)) return done(-EFAULT);
        uint32_t value = id == 3 ? 1428 : id == 4 ? 1 : 0;
        std::memcpy(out, &value, 4);
        return done(0);
    }
    if constexpr (op == Op::Open) {
        bool stream=c.i32(2)==SOCK_STREAM;
        if (c.i32(1)!=AF_INET || (!stream && c.i32(2)!=SOCK_DGRAM) ||
            (c.i32(3) && c.i32(3)!=(stream ? IPPROTO_TCP : IPPROTO_UDP))) return done(-EPROTONOSUPPORT);
        bool web = false;
        if (stream) {
            // Only the LAN session transport and its event information service.
            const auto* name=c.pointer<const char>(0);
            web = accessible(name,16,VM_PROT_READ) &&
                  (!std::memcmp(name,"SimpleTcpServer",16) || !std::memcmp(name,"SimpleTcpClient",16));
            if (!web && (!accessible(name,10,VM_PROT_READ) ||
                (std::memcmp(name,"SmeListen",10) && (!accessible(name,11,VM_PROT_READ) ||
                 std::memcmp(name,"SmeConnect",11))))) return done(-EPROTONOSUPPORT);
        }
        for (int fd = Network::first; fd < Network::limit; ++fd)
            if (lan.sockets.try_emplace(fd).second) {
                lan.sockets.at(fd).generation=++lan.generation;
                lan.sockets.at(fd).stream=stream;
                lan.sockets.at(fd).web=web;
                return done(fd);
            }
        return done(-EMFILE);
    }
    if constexpr (op == Op::CreatePoll) {
        if (lan.polls.size() >= 16) return done(-EMFILE);
        lan.polls.try_emplace(lan.next);
        return done(lan.next++);
    }
    // GT7's web workers release the transient epoll handle with sceNetSocketClose.
    // These handles have a separate range and must never close a watched socket.
    if constexpr (op == Op::Close || op == Op::DestroyPoll) {
        if (lan.polls.erase(id)) return done(0);
        if constexpr (op == Op::DestroyPoll) return done(-EBADF);
    }
    if constexpr (op == Op::ControlPoll) {
        int fd = c.i32(2);
        if (!lan.polls.contains(id) || !lan.sockets.contains(fd)) return done(-EBADF);
        auto& events = lan.polls.at(id);
        if (c.i32(1) == 3) return done(events.erase(fd) ? 0 : -ENOENT);
        if (c.i32(1) != 1 && c.i32(1) != 2) return done(-EINVAL);
        if (events.contains(fd) != (c.i32(1) == 2)) return done(c.i32(1) == 1 ? -EEXIST : -ENOENT);
        auto* ev = c.pointer<Event>(3);
        if (!accessible(ev, sizeof(*ev), VM_PROT_READ)) return done(-EFAULT);
        events[fd] = *ev;
        return done(0);
    }
    if constexpr (op == Op::WaitPoll) {
        int limit = std::min(c.i32(2), 32), timeout = c.i32(3);
        auto* out = c.pointer<Event>(1);
        if (limit < 1) return done(-EINVAL);
        auto end = Clock::now() + std::chrono::microseconds(std::max(timeout, 0));
        for (;;) {
            if (!lan.polls.contains(id)) return done(-EBADF);
            if (!accessible(out, sizeof(Event) * limit, VM_PROT_WRITE)) return done(-EFAULT);
            int count = 0;
            bool online = lan.pump();
            for (const auto& [fd, ev] : lan.polls.at(id)) {
                auto mask = ev.events & lan.sockets.at(fd).events(online);
                if (mask) out[count++] = Event{mask, 0, uint64_t(fd), ev.data};
                if (count == limit) break;
            }
            auto remaining = std::chrono::ceil<std::chrono::milliseconds>(end - Clock::now()).count();
            if (count || (timeout >= 0 && remaining <= 0)) return done(count);
            pollfd relay{lan.fd, POLLIN, 0};
            lock.unlock();
            ::poll(&relay, 1, timeout < 0 ? 50 : std::min<int64_t>(remaining, 50));
            lock.lock();
        }
    }

    if (!lan.sockets.contains(id)) return done(-EBADF);
    auto& s = lan.sockets.at(id);
    if constexpr (op == Op::Close) {
        for (auto& [_, events] : lan.polls) events.erase(id);
        lan.sockets.erase(id);
        return done(0);
    }
    if constexpr (op == Op::Shutdown) {
        if (c.i32(1) != 2) return done(-EINVAL);
        if (s.stream && s.tcp.fd>=0) ::shutdown(s.tcp.fd,SHUT_RDWR);
        s.closed=true;
        s.input.clear();
        return done(0);
    }
    if (s.closed) return done(-ESHUTDOWN);
    if constexpr (op == Op::Option) {
        if (c.i32(1)==0xffff && c.i32(2)==0x1200) {
            auto* value=c.pointer<const int>(3);
            if (c.i32(4)!=4 || !accessible(value,4,VM_PROT_READ)) return done(-EINVAL);
            s.nonblocking=*value!=0;
        }
        // Buffer sizes and address reuse are hints. No host socket is exposed.
        return done(0);
    }
    if constexpr (op == Op::GetOption) {
        auto* value=c.pointer<int>(3);
        auto* len=c.pointer<uint32_t>(4);
        if (!accessible(len,4,VM_PROT_READ|VM_PROT_WRITE) || *len<4 ||
            !accessible(value,4,VM_PROT_WRITE)) return done(-EFAULT);
        *len=4;
        s.events(ready);
        *value=c.i32(2)==0x1007 ? s.error : c.i32(2)==0x1200 ? s.nonblocking :
               c.i32(2)==0x1008 ? (s.stream ? SOCK_STREAM : SOCK_DGRAM) : 0;
        return done(0);
    }
    if constexpr (op == Op::Listen) {
        if (!s.stream || !s.port || s.tcp.fd>=0 || s.tcp.listener) return done(-EINVAL);
        // TinyWeb creates its listeners together and closes the event service
        // if a companion bind fails. Only port 8888 is shared with peers.
        if (s.web && s.port != htons(8888)) {
            s.tcp.listener = true;
            return done(0);
        }
        if (!ready) return done(-ENETDOWN);
        return done(-s.tcp.start(lan.relay,lan.hello,s.port,0,0));
    }
    if constexpr (op == Op::Accept) {
        if (!s.tcp.listener) return done(-EINVAL);
        if (!(s.events(ready)&1)) return done(-EAGAIN);
        const bool local = !s.pending.empty();
        if (!local && s.error) return done(-s.error);
        auto peer=local ? s.pending.front().peer : address(s.tcp.incoming.source,s.tcp.incoming.sport);
        if (c.arg(1) && !putAddress(c,1,peer)) return done(-EFAULT);
        for (int fd=Network::first;fd<Network::limit;++fd) {
            auto [it,inserted]=lan.sockets.try_emplace(fd);
            if (!inserted) continue;
            auto& child=it->second;
            child.generation=++lan.generation;
            child.stream=child.accepted=child.tcp.established=true;
            child.port=s.port;
            child.nonblocking=s.nonblocking;
            child.peer=peer;
            child.web=s.web;
            if (local) {
                child.tcp.fd=s.pending.front().fd;
                s.pending.front().fd=-1;
                s.pending.pop_front();
                return done(fd);
            }
            child.tcp.fd=s.tcp.fd;
            s.tcp.fd=-1;
            s.error=s.tcp.start(lan.relay,lan.hello,s.port,0,0);
            return done(fd);
        }
        return done(-EMFILE);
    }
    if constexpr (op == Op::Bind || op == Op::Connect) {
        sockaddr_in a{};
        if (!getAddress(c, 1, a)) return done(-EINVAL);
        if (s.web && a.sin_port != htons(8888)) {
            if (a.sin_port != htons(10080) && a.sin_port != htons(12080)) return done(-EACCES);
            if constexpr (op == Op::Connect) {
                if (destination(a) != lan.hello.source) return done(-EACCES);
            }
        }
        if constexpr (op == Op::Bind) {
            if (std::getenv("ARMGT_TRACE_LAN"))
                std::fprintf(stderr,"[armgt-lan] bind fd=%d port=%u\n",id,ntohs(a.sin_port));
            if (a.sin_addr.s_addr && ntohl(a.sin_addr.s_addr) != (subnet | lan.hello.source)) return done(-EADDRNOTAVAIL);
            return done(-lan.bindPort(s, a.sin_port));
        }
        if (!destination(a)) return done(-ENETUNREACH);
        if (s.stream) {
            if (!ready || destination(a)==255 || (!s.web && destination(a)==lan.hello.source)) return done(-ENETUNREACH);
            if (s.tcp.listener) return done(-EINVAL);
            if (s.error) return done(-s.error);
            if (s.tcp.fd>=0) return done(s.tcp.established ? -EISCONN : -EALREADY);
            if (!s.port) lan.bindPort(s,0);
            s.peer=a;
            if (destination(a)==lan.hello.source) {
                for (auto& [_, listener] : lan.sockets) {
                    if (listener.web && !listener.closed && listener.tcp.listener && listener.port == a.sin_port)
                        return done(-s.connectLocal(listener, address(lan.hello.source,s.port)));
                }
                return done(-ECONNREFUSED);
            }
            s.error=s.tcp.start(lan.relay,lan.hello,s.port,destination(a),a.sin_port);
            if (s.error) return done(-s.error);
            // Complete asynchronous connects through select/epoll and SO_ERROR.
            if (s.nonblocking) return done(-EINPROGRESS);
            const auto generation=s.generation;
            while (!s.events(ready)) {
                pollfd p{s.tcp.fd,short(s.tcp.sent<sizeof(Header) ? POLLOUT : POLLIN),0};
                lock.unlock();
                ::poll(&p,1,10);
                lock.lock();
                if (!lan.sockets.contains(id) || lan.sockets.at(id).generation!=generation) return done(-EBADF);
                if (s.closed) return done(-ESHUTDOWN);
            }
            return done(-s.error);
        }

        if (!s.port) lan.bindPort(s, 0);
        s.peer = a;
        return done(0);
    }
    if constexpr (op == Op::Name || op == Op::Peer) {
        if (op == Op::Peer && !s.peer.sin_port) return done(-ENOTCONN);
        return done(putAddress(c, 1, op == Op::Peer ? s.peer : address(lan.hello.source, s.port)) ? 0 : -EFAULT);
    }
    size_t n = c.arg(2);
    auto* data = c.pointer<void>(1);
    if (s.stream) {
        if (s.error) return done(-s.error);
        if (!s.tcp.established || s.tcp.listener) return done(-ENOTCONN);
        constexpr bool writing=op==Op::Send || op==Op::SendTo;
        n=std::min(n,size_t(1<<20));
        if (n && !accessible(data,n,writing ? VM_PROT_READ : VM_PROT_WRITE)) return done(-EFAULT);
        if (!n) return done(0);
        if (op==Op::RecvFrom && c.arg(4) && !putAddress(c,4,s.peer)) return done(-EFAULT);
        const auto count=writing ? ::send(s.tcp.fd,data,n,0) :
            ::recv(s.tcp.fd,data,n,(c.i32(3)&2) ? MSG_PEEK : 0);
        return done(count<0 ? -errno : int(count));
    }
    if constexpr (op == Op::Send || op == Op::SendTo) {
        sockaddr_in target = s.peer;
        if (op == Op::SendTo && c.arg(4) && !getAddress(c, 4, target)) return done(-EINVAL);
        auto slot = destination(target);
        if (std::getenv("ARMGT_TRACE_LAN")) {
            static unsigned logged;
            if (logged++ < 16) std::fprintf(stderr,"[armgt-lan] port=%u dest=%08x:%u size=%zu online=%d\n",
                ntohs(s.port),ntohl(target.sin_addr.s_addr),ntohs(target.sin_port),n,ready);
        }
        if (!slot) return done(-ENETUNREACH);
        if (!ready) return done(-EAGAIN);
        if (n > max_payload) return done(-EMSGSIZE);
        if (!accessible(data, n, VM_PROT_READ)) return done(-EFAULT);
        if (!s.port) lan.bindPort(s, 0);
        Packet p;
        p.header = lan.hello;
        p.header.target = slot;
        p.header.sport = s.port;
        p.header.dport = target.sin_port;
        if (n) std::memcpy(p.bytes.data(), data, n);
        return done(::send(lan.fd, &p, sizeof(Header) + n, 0) < 0 ? -errno : int(n));
    }
    if (s.input.empty()) return done(-EAGAIN);
    const auto& msg = s.input.front();
    n = std::min(n, msg.bytes.size());
    if (!accessible(data, n, VM_PROT_WRITE)) return done(-EFAULT);
    if (op == Op::RecvFrom && c.arg(4) && !putAddress(c, 4, msg.from)) return done(-EFAULT);
    if (n) std::memcpy(data, msg.bytes.data(), n);
    if (!(c.i32(3) & 2)) s.input.pop_front();
    return done(int(n));
}

// The guest fd_set is 1024 bits. Never pass virtual descriptors to host
// select, even if a file in the runtime happens to have the same number.
inline bool selectVirtual(ServiceCall& c) {
    using Set = std::array<uint32_t,32>;
    struct Timeval { int64_t sec, usec; };
    const int count = c.i32(0);
    auto fail = [&](int error) { *guest_errno() = error; c.status(-1); return true; };
    if (count < 0 || count > 1024) return fail(EINVAL);
    if (count <= Network::first) return false;
    auto* tv = c.pointer<const Timeval>(4);
    if (tv && !accessible(tv,sizeof(*tv),VM_PROT_READ)) return fail(EFAULT);
    if (tv && (tv->sec < 0 || tv->sec > INT32_MAX || tv->usec < 0 || tv->usec >= 1000000))
        return fail(EINVAL);
    const auto end = tv ? Clock::now() + std::chrono::seconds(tv->sec) +
                          std::chrono::microseconds(tv->usec) : Clock::time_point::max();
    auto& lan = network();
    std::unique_lock lock(lan.mutex);
    Set input[3]{};
    bool guest = false, other = false;
    const auto bytes = ((count+63)/64)*8;
    for (int i=0;i<3;i++) {
        auto* p = c.pointer<void>(1+i);
        if (!p) continue;
        if (!accessible(p,bytes,VM_PROT_READ | VM_PROT_WRITE)) return fail(EFAULT);
        std::memcpy(input[i].data(),p,bytes);
        for (int j=0;j<count;j++) {
            if (!(input[i][j/32] & (1u << (j%32)))) continue;
            if (j>=Network::first && j<Network::limit) guest=true;
            else other=true;
        }
    }
    if (!guest) return false;
    if (other) return fail(EBADF);
    for (;;) {
        const bool online = lan.pump();
        Set output[3]{};
        int ready = 0;
        for (int fd=Network::first;fd<std::min(count,Network::limit);fd++) {
            const unsigned mask = 1u << (fd%32);
            const int word = fd/32;
            if (!((input[0][word]|input[1][word]|input[2][word]) & mask)) continue;
            auto it = lan.sockets.find(fd);
            if (it==lan.sockets.end()) return fail(EBADF);
            const auto events=it->second.events(online);
            if ((input[0][word] & mask) && (events&1)) {
                output[0][word] |= mask;
                ++ready;
            }
            if ((input[1][word] & mask) && (events&2)) {
                output[1][word] |= mask;
                ++ready;
            }
        }
        auto remaining = std::chrono::ceil<std::chrono::milliseconds>(end-Clock::now()).count();
        if (ready || remaining<=0) {
            for (int i=0;i<3;i++) {
                if (auto* p = c.pointer<void>(1+i)) {
                    if (!accessible(p,bytes,VM_PROT_WRITE)) return fail(EFAULT);
                    std::memcpy(p,output[i].data(),bytes);
                }
            }
            c.result(ready);
            return true;
        }
        pollfd relay{lan.fd,POLLIN,0};
        lock.unlock();
        ::poll(&relay,1,std::min<int64_t>(remaining,20));
        lock.lock();
    }
}

// Menus can leave discovery sockets idle longer than the relay lease.
// Piggyback on pad polling without ever waiting on the network thread.
inline void tick() {
    auto& net=network();
    if (!net.enabled) return;
    std::unique_lock lock(net.mutex,std::try_to_lock);
    if (!lock) return;
    if (Clock::now() >= net.renew) net.pump();
    else net.advanceStreams();
}

inline void install() {
    auto& net=network();
    if (!net.configure()) return;
    // Without a confirmed slot the game can enter LAN Battle before it
    // has initialized a LAN manager. Keep the offline services in that case.
    // macOS can hold back the first packets while it asks for local network access.
    const auto patience = Clock::now() + std::chrono::seconds(8);
    for (int i=0; !net.enabled && (i<3 || Clock::now()<patience); ++i) {
        if (net.automatic && !net.chooseSeat()) {
            ::poll(nullptr,0,100);
            continue;
        }
        net.renew={};
        if (!net.pump() && net.fd>=0) {
            pollfd relay{net.fd,POLLIN,0};
            ::poll(&relay,1,150);
        }
        net.enabled=net.pump();
    }
    if (!net.enabled) {
        std::fprintf(stderr,"[armgt-lan] Relay unavailable or player number in use. Starting offline.\n");
        return;
    }
    register_nid_service("kOj1HiAGE54",service<Op::Listen>);
    register_nid_service("PIWqhn9oSxc",service<Op::Accept>);
    register_nid_service("2mKX2Spso7I",service<Op::Option>);
    register_nid_service("xphrZusl78E",service<Op::GetOption>);
    register_nid_service("6Oc0bLsIYe0", service<Op::Mac>);
    register_nid_service("TSM6whtekok", service<Op::Shutdown>);
    register_nid_service("9T2pDF2Ryqg", [](ServiceCall& c) { c.result(htonl(c.i32(0))); return true; });
    register_nid_service("uBPlr0lbuiI", service<Op::State>);
    register_nid_service("obuxdTiwkF8", service<Op::Info>);
    register_nid_service("Q4qBuN-c0ZM", service<Op::Open>);
    register_nid_service("45ggEzakPJQ", service<Op::Close>);
    register_nid_service("bErx49PgxyY", service<Op::Bind>);
    register_nid_service("OXXX4mUk3uk", service<Op::Connect>);
    register_nid_service("hoOAofhhRvE", service<Op::Name>);
    register_nid_service("TCkRD0DWNLg", service<Op::Peer>);
    register_nid_service("beRjXBn-z+o", service<Op::Send>);
    register_nid_service("gvD1greCu0A", service<Op::SendTo>);
    register_nid_service("9wO9XrMsNhc", service<Op::Recv>);
    register_nid_service("304ooNZxWDY", service<Op::RecvFrom>);
    register_nid_service("SF47kB2MNTo", service<Op::CreatePoll>);
    register_nid_service("ZVw46bsasAk", service<Op::ControlPoll>);
    register_nid_service("drjIbDbA7UQ", service<Op::WaitPoll>);
    register_nid_service("Inp1lfL+Jdw", service<Op::DestroyPoll>);
    register_nid_service("iWQWrwiSt8A", [](ServiceCall& c) { return result(c, htons(c.i32(0))); });
    register_nid_service("Rbvt+5Y2iEw", [](ServiceCall& c) { return result(c, ntohs(c.i32(0))); });
    register_nid_service("pQGpHYopAIY", [](ServiceCall& c) { c.result(ntohl(c.i32(0))); return true; });
    register_nid_service("HQOwnfMGipQ", [](ServiceCall& c) { c.result(Address(guest_errno())); return true; });
}
} // namespace armgt::aot::lan
