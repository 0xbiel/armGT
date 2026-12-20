// Link against libarmgt_runtime.dylib. Run with server/test_runtime_lan.py.
#include "aot_services.hpp"
#include "aot_runtime_api.hpp"
#include "test_check.hpp"
#include <arpa/inet.h>
#include <unistd.h>
#include <string>
using namespace armgt::aot;

static int call(const char* nid, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0,
                uint64_t d = 0, uint64_t e = 0, uint64_t f = 0) {
    ThreadState s{};
    s.gpr[DI] = a; s.gpr[SI] = b; s.gpr[DX] = c;
    s.gpr[CX] = d; s.gpr[R8] = e; s.gpr[R9] = f;
    auto name = std::string("'") + nid + "'";
    ServiceCall sc{s, name.c_str()};
    auto fn = find_service(sc.name);
    ARMGT_CHECK(fn && fn(sc));
    return int32_t(s.gpr[AX]);
}

namespace {
constexpr Address entry = 0x10000001000, callback = 0x10000002000;
unsigned deliveries = 0;

void onReachability(ThreadState* state) {
    ARMGT_CHECK(state->gpr[DI] == 1 && state->gpr[SI] == 2 && state->gpr[DX] == 17);
    ++deliveries;
    // A guest may poll recursively or unregister inside its callback.
    ARMGT_CHECK(!call("3Zl8BePTh9Y"));
    ARMGT_CHECK(!call("cRILAEvn+9M"));
    state->pc = *reinterpret_cast<Address*>(state->gpr[SP]);
    state->gpr[SP] += 8;
}

void pollNetwork(ThreadState* state) {
    ARMGT_CHECK(!call("hw5KNqAAels", callback, 17) && deliveries == 0);
    ARMGT_CHECK(!call("3Zl8BePTh9Y") && deliveries == 1);
    ARMGT_CHECK(!call("3Zl8BePTh9Y") && deliveries == 1);
    state->gpr[AX] = 0;
    state->pc = UINT64_MAX;
}
}

int main(int argc, char** argv) {
    ARMGT_CHECK(argc == 2);
    int slot = atoi(argv[1]);
    int state = -1;
    ARMGT_CHECK(call("uBPlr0lbuiI", Address(&state)) == 0);
    int presence = -1;
    ARMGT_CHECK(!call("eQH7nWPcAgc", 1, Address(&presence)));
    ARMGT_CHECK(presence == 1);
    ARMGT_CHECK(!call("eQH7nWPcAgc", 2, Address(&presence)) && presence == 1);
    int availability = 0;
    ARMGT_CHECK(!call("uqcPJLWL08M", 0, Address(&availability)) && availability == int32_t(0x80550006u));
    if (!slot) {
        ARMGT_CHECK(state == 0 && !find_service("'gvD1greCu0A'"));
        ARMGT_CHECK(!find_service("'rbknaUjpqWo'") && !find_service("'XDncXQIJUSk'"));
        return 0;
    }
    for (int i = 0; i < 200 && state != 3; i++) {
        usleep(10000);
        ARMGT_CHECK(call("uBPlr0lbuiI", Address(&state)) == 0);
    }
    ARMGT_CHECK(state == 3);
    uint64_t id = 0;
    ARMGT_CHECK(call("rbknaUjpqWo", 2, Address(&id)) == int32_t(0x80550006u) && id == 0);
    ARMGT_CHECK(call("rbknaUjpqWo", 1, 0) == int32_t(0x80550003u));
    ARMGT_CHECK(!call("rbknaUjpqWo", 1, Address(&id)) && id == (0x41524d4754000000ULL | slot));
    char handle[21];
    std::memset(handle, '!', sizeof(handle));
    ARMGT_CHECK(!call("XDncXQIJUSk", 1, Address(handle)));
    ARMGT_CHECK(std::string(handle) == (slot == 1 ? "Driver One" : "0123456789abcdef"));
    ARMGT_CHECK(!handle[19] && handle[20] == '!');
    ARMGT_CHECK(!call("3Zl8BePTh9Y"));
    ARMGT_CHECK(call("hw5KNqAAels", 0) == int32_t(0x80550003u));
    ARMGT_CHECK(!call("hw5KNqAAels", 42, 17));
    ARMGT_CHECK(call("hw5KNqAAels", 42, 17) == int32_t(0x80550008u));
    ARMGT_CHECK(!call("cRILAEvn+9M"));
    ARMGT_CHECK(call("cRILAEvn+9M") == int32_t(0x80550009u));
    ARMGT_CHECK(!call("3Zl8BePTh9Y"));
    char ip[16]{};
    ARMGT_CHECK(!call("obuxdTiwkF8", 14, Address(ip)));
    ARMGT_CHECK(std::string(ip) == "10.71.0." + std::to_string(slot));
    int sock = call("Q4qBuN-c0ZM", 0, 2, 2, 17);
    ARMGT_CHECK(sock > 0 && sock < 1024);
    uint8_t mac[6]{};
    ARMGT_CHECK(!call("6Oc0bLsIYe0", Address(mac)) && mac[5] == slot);
    fd_set input{};
    FD_SET(sock, &input);
    int64_t timeout[2]{};
    ARMGT_CHECK(!call("T8fER+tIGgk",sock+1,Address(&input),0,0,Address(timeout)));
    ARMGT_CHECK(!FD_ISSET(sock,&input));
    sockaddr_in local{};
    local.sin_family = AF_INET;
    local.sin_port = htons(15353);
    ARMGT_CHECK(!call("bErx49PgxyY", sock, Address(&local), sizeof(local)));
    uint32_t len = sizeof(local);
    ARMGT_CHECK(!call("hoOAofhhRvE", sock, Address(&local), Address(&len)));
    ARMGT_CHECK(local.sin_addr.s_addr == inet_addr(ip) && local.sin_port == htons(15353));
    auto dest = local;
    dest.sin_addr.s_addr = inet_addr("192.168.10.2");
    const char discovery[] = "discover", reply[] = "response";
    auto sendTo = [&](size_t n) {
        return call("gvD1greCu0A", sock, Address(discovery), n, 0, Address(&dest), sizeof(dest));
    };
    ARMGT_CHECK(sendTo(sizeof(discovery)) == int32_t(0x80410133u));
    dest.sin_addr.s_addr = inet_addr("224.0.0.251");
    dest.sin_port = htons(5353);
    ARMGT_CHECK(sendTo(sizeof(discovery)) == int32_t(0x80410133u));
    dest.sin_port = htons(15353);
    ARMGT_CHECK(sendTo(1401) == int32_t(0x80410128u));
    for (int i = 0; i < 40; ++i) {
        int transient = call("SF47kB2MNTo");
        ARMGT_CHECK(transient > 0 && !call("45ggEzakPJQ", transient));
        ARMGT_CHECK(call("Inp1lfL+Jdw", transient) == int32_t(0x80410109u));
    }
    int queue = call("SF47kB2MNTo");
    struct Event { uint32_t events, pad; uint64_t ident, data; };
    Event ev{1, 0, 0, 1234};
    ARMGT_CHECK(queue > 0 && !call("ZVw46bsasAk", queue, 1, sock, Address(&ev)));
    ARMGT_CHECK(!call("drjIbDbA7UQ", queue, Address(&ev), 1, 0));
    // Exercise GT7's separate TCP session channel on the same virtual port.
    ARMGT_CHECK(call("Q4qBuN-c0ZM",Address("OtherTcpServer"),2,1,6)<0);
    int listener=call("Q4qBuN-c0ZM",Address("SimpleTcpServer"),2,1,6);
    int client=call("Q4qBuN-c0ZM",Address("SimpleTcpClient"),2,1,6);
    ARMGT_CHECK(listener>0 && client>0);
    auto web=local;
    for (auto port : {10080,12080}) {
        int companion=call("Q4qBuN-c0ZM",Address("SimpleTcpServer"),2,1,6);
        web.sin_port=htons(port);
        ARMGT_CHECK(!call("bErx49PgxyY",companion,Address(&web),sizeof(web)));
        ARMGT_CHECK(!call("kOj1HiAGE54",companion,4));
        auto other=web;
        other.sin_addr.s_addr=inet_addr(slot==1?"10.71.0.2":"10.71.0.1");
        ARMGT_CHECK(call("OXXX4mUk3uk",client,Address(&other),sizeof(other))<0);
        ARMGT_CHECK(!call("45ggEzakPJQ",companion));
    }
    web.sin_port=htons(7777);
    ARMGT_CHECK(call("bErx49PgxyY",listener,Address(&web),sizeof(web))<0);
    ARMGT_CHECK(call("OXXX4mUk3uk",client,Address(&web),sizeof(web))<0);
    web.sin_port=htons(8888);
    ARMGT_CHECK(!call("bErx49PgxyY",listener,Address(&web),sizeof(web)));
    ARMGT_CHECK(!call("kOj1HiAGE54",listener,4));
    ARMGT_CHECK(!call("OXXX4mUk3uk",client,Address(&web),sizeof(web)));
    auto remote=web;
    int accepted=call("PIWqhn9oSxc",listener,Address(&remote),Address(&len));
    ARMGT_CHECK(accepted>0 && remote.sin_addr.s_addr==local.sin_addr.s_addr && remote.sin_port!=web.sin_port);
    ARMGT_CHECK(call("beRjXBn-z+o",client,Address(discovery),9)==9);
    char request[9]{};
    ARMGT_CHECK(call("9wO9XrMsNhc",accepted,Address(request),9)==9);
    ARMGT_CHECK(!std::memcmp(request,discovery,9));
    ARMGT_CHECK(call("beRjXBn-z+o",accepted,Address(reply),9)==9);
    ARMGT_CHECK(call("9wO9XrMsNhc",client,Address(request),9)==9);
    ARMGT_CHECK(!std::memcmp(request,reply,9));
    for (int fd : {accepted, client}) ARMGT_CHECK(!call("45ggEzakPJQ",fd));
    int stream=call("Q4qBuN-c0ZM",Address(slot==1?"SmeListen":"SmeConnect"),2,1,6);
    ARMGT_CHECK(stream>0);
    auto waitFor = [&](int descriptor, bool write) {
        fd_set fds{};
        FD_SET(descriptor,&fds);
        int64_t tv[2]{2,0};
        ARMGT_CHECK(call("T8fER+tIGgk",descriptor+1,write?0:Address(&fds),write?Address(&fds):0,0,Address(tv))==1);
        ARMGT_CHECK(FD_ISSET(descriptor,&fds));
    };
    if (slot==1) {
        ARMGT_CHECK(!call("bErx49PgxyY",stream,Address(&local),sizeof(local)));
        ARMGT_CHECK(!call("kOj1HiAGE54",stream,4));
        ARMGT_CHECK(call("PIWqhn9oSxc",stream)==int32_t(0x80410123u));
    }
    puts("ready"); fflush(stdout);
    if (slot == 1) {
        ARMGT_CHECK(getchar() == 's');
        ARMGT_CHECK(sendTo(sizeof(discovery)) == sizeof(discovery));
        dest.sin_addr.s_addr = INADDR_BROADCAST;
        ARMGT_CHECK(sendTo(sizeof(discovery)) == sizeof(discovery));
    }
    FD_SET(sock, &input);
    timeout[0]=2;
    ARMGT_CHECK(call("T8fER+tIGgk",sock+1,Address(&input),0,0,Address(timeout))==1);
    ARMGT_CHECK(FD_ISSET(sock,&input));
    ARMGT_CHECK(call("drjIbDbA7UQ", queue, Address(&ev), 1, 2000000) == 1);
    ARMGT_CHECK(ev.events == 1 && ev.ident == unsigned(sock) && ev.data == 1234);
    sockaddr_in src{};
    char bytes[32]{};
    ARMGT_CHECK(call("304ooNZxWDY", sock, Address(bytes), sizeof(bytes), 0, Address(&src), Address(&len)) == 9);
    ARMGT_CHECK(ntohl(src.sin_addr.s_addr) == 0x0a470000u + 3 - slot && src.sin_port == htons(15353));
    ARMGT_CHECK(std::string(bytes) == (slot == 1 ? reply : discovery));
    if (slot == 2) {
        ARMGT_CHECK(call("drjIbDbA7UQ", queue, Address(&ev), 1, 2000000) == 1);
        ARMGT_CHECK(call("304ooNZxWDY", sock, Address(bytes), sizeof(bytes), 0, Address(&src), Address(&len)) == 9);
        ARMGT_CHECK(std::string(bytes)==discovery);
        ARMGT_CHECK(!call("OXXX4mUk3uk", sock, Address(&src), sizeof(src)));
        ARMGT_CHECK(call("beRjXBn-z+o", sock, Address(reply), sizeof(reply)) == sizeof(reply));
    }
    // After the host's local request, a different guest must still be able
    // to obtain event details through the same virtual listener.
    if (slot==1) {
        waitFor(listener,false);
        int remoteClient=call("PIWqhn9oSxc",listener,Address(&src),Address(&len));
        ARMGT_CHECK(remoteClient>0 && src.sin_addr.s_addr==inet_addr("10.71.0.2"));
        waitFor(remoteClient,false);
        ARMGT_CHECK(call("9wO9XrMsNhc",remoteClient,Address(bytes),9)==9);
        ARMGT_CHECK(!std::memcmp(bytes,discovery,9));
        ARMGT_CHECK(call("beRjXBn-z+o",remoteClient,Address(reply),9)==9);
        ARMGT_CHECK(!call("45ggEzakPJQ",remoteClient));
    } else {
        web.sin_addr.s_addr=inet_addr("10.71.0.1");
        int remoteClient=call("Q4qBuN-c0ZM",Address("SimpleTcpClient"),2,1,6);
        ARMGT_CHECK(remoteClient>0);
        ARMGT_CHECK(!call("OXXX4mUk3uk",remoteClient,Address(&web),sizeof(web)));
        ARMGT_CHECK(call("beRjXBn-z+o",remoteClient,Address(discovery),9)==9);
        waitFor(remoteClient,false);
        ARMGT_CHECK(call("9wO9XrMsNhc",remoteClient,Address(bytes),9)==9);
        ARMGT_CHECK(!std::memcmp(bytes,reply,9));
        ARMGT_CHECK(!call("45ggEzakPJQ",remoteClient));
    }
    ARMGT_CHECK(!call("45ggEzakPJQ",listener));
    int connection=stream;
    if (slot==1) {
        waitFor(stream,false);
        connection=call("PIWqhn9oSxc",stream,Address(&src),Address(&len));
        ARMGT_CHECK(connection>0 && src.sin_addr.s_addr==inet_addr("10.71.0.2"));
    } else {
        dest.sin_addr.s_addr=inet_addr("10.71.0.1");
        dest.sin_port=htons(15353);
        int one=1;
        ARMGT_CHECK(!call("2mKX2Spso7I",stream,0xffff,0x1200,Address(&one),4));
        ARMGT_CHECK(call("OXXX4mUk3uk",stream,Address(&dest),sizeof(dest))==int32_t(0x80410124u));
        waitFor(stream,true);
    }
    const char* message=slot==1?discovery:reply;
    ARMGT_CHECK(call("beRjXBn-z+o",connection,Address(message),9)==9);
    waitFor(connection,false);
    ARMGT_CHECK(call("9wO9XrMsNhc",connection,Address(bytes),9,2)==9);
    ARMGT_CHECK(call("9wO9XrMsNhc",connection,Address(bytes),9)==9);
    ARMGT_CHECK(std::string(bytes)==(slot==1?reply:discovery));
    ARMGT_CHECK(!call("45ggEzakPJQ",connection));
    if(slot==1) ARMGT_CHECK(!call("45ggEzakPJQ",stream));
    ARMGT_CHECK(!call("45ggEzakPJQ", sock));
    ARMGT_CHECK(!call("Inp1lfL+Jdw", queue));
    ARMGT_CHECK(call("Q4qBuN-c0ZM", 0, 2, 2, 17) == sock);
    ARMGT_CHECK(!call("45ggEzakPJQ", sock));
    printf("guest %s received %s\n", ip, bytes);
    const TlsTemplate tls{0, 0, 16, 16};
    const Target targets[]{{entry, pollNetwork}, {callback, onReachability}};
    const Module module{"lan-test", entry, callback + 16, entry, 0};
    const AotImageDesc desc{.targets = targets, .target_count = 2, .direct_memory_size = 1 << 24,
        .guard_address = 0x10100000000, .tls_templates = &tls, .tls_template_count = 1,
        .images = &module, .image_count = 1, .startup = &module, .startup_count = 1};
    // The test initializer has no main executable.
    ARMGT_CHECK(armgt_aot_main(1, argv, &desc) == 1 && deliveries == 1);
}
