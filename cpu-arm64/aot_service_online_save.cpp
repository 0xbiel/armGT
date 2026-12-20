// Native arm64 implementations of PS4 libSceSaveData, libSceNpManager (offline),
// libSceNpTrophy, libSceNetCtl/Net/Ssl (offline), and posix_select.

#include "aot_services.hpp"
#include "aot_lan.hpp"
#include "aot_local_players.hpp"

#include <sys/select.h>
#include <sys/stat.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace armgt::aot {
namespace {

// ============================================================================
// libSceSaveData (file-backed in $ARMGT_GUEST_DATA/savedata0)
// ============================================================================
constexpr int32_t ORBIS_SAVE_DATA_ERROR_PARAMETER = static_cast<int32_t>(0x809f0000u);
constexpr int32_t ORBIS_SAVE_DATA_ERROR_NOT_FOUND = static_cast<int32_t>(0x809f0008u);

struct OrbisSaveDataMemoryData {
    void* buf;
    size_t bufSize;
    int64_t offset;
    uint8_t reserved[40];
};

struct OrbisSaveDataMemorySetup2 {
    uint32_t option;
    int32_t userId;
    size_t memorySize;
    size_t iconMemorySize;
    const void* initParam;
    const void* initIcon;
    uint32_t slotId;
    uint8_t reserved[20];
};

struct OrbisSaveDataMemorySetupResult {
    size_t existedMemorySize;
    uint8_t reserved[16];
};

struct OrbisSaveDataMemoryGet2 {
    int32_t userId;
    uint8_t pad[4];
    OrbisSaveDataMemoryData* data;
    void* param;
    void* icon;
    uint32_t slotId;
    uint8_t reserved[28];
};

struct OrbisSaveDataMemorySet2 {
    int32_t userId;
    uint8_t pad[4];
    const OrbisSaveDataMemoryData* data;
    const void* param;
    const void* icon;
    uint32_t dataNum;
    uint32_t slotId;
    uint8_t reserved[32];
};

struct OrbisSaveDataMount2 {
    int32_t userId;
    int32_t pad0;
    const char* dirName;
    uint64_t blocks;
    uint32_t mountMode;
    uint8_t reserved[32];
    int32_t pad1;
};

struct OrbisSaveDataMountResult {
    char mountPoint[16];
    uint64_t requiredBlocks;
    uint32_t unused;
    uint32_t mountStatus;
    uint8_t reserved[28];
};

std::mutex g_savedata_mutex;
std::unordered_map<uint32_t, std::vector<uint8_t>> g_save_memory;

std::filesystem::path savedata_root() {
    const char* data = std::getenv("ARMGT_GUEST_DATA");
    std::filesystem::path root = (data && *data)
        ? (std::filesystem::path(data) / "savedata0")
        : std::filesystem::path("/tmp/armgt-savedata0");
    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    return root;
}

std::filesystem::path save_memory_file(uint32_t slot_id) {
    return savedata_root() / ("_save_memory_" + std::to_string(slot_id) + ".bin");
}

ARMGT_SERVICE(sceSaveDataSetupSaveDataMemory2) {
    const auto* setup = call.pointer<OrbisSaveDataMemorySetup2>(0);
    auto* result = call.pointer<OrbisSaveDataMemorySetupResult>(1);
    if (!setup) { call.status(ORBIS_SAVE_DATA_ERROR_PARAMETER); return true; }

    std::lock_guard lock(g_savedata_mutex);
    const uint32_t slot = setup->slotId;
    const auto path = save_memory_file(slot);
    size_t existed = 0;
    std::vector<uint8_t> buf(setup->memorySize, 0);
    if (std::filesystem::is_regular_file(path)) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (in) {
            existed = static_cast<size_t>(in.tellg());
            in.seekg(0);
            in.read(reinterpret_cast<char*>(buf.data()),
                    static_cast<std::streamsize>(std::min(existed, buf.size())));
        }
    }
    g_save_memory[slot] = std::move(buf);
    if (result) {
        std::memset(result, 0, sizeof(*result));
        result->existedMemorySize = existed;
    }
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceSaveDataGetSaveDataMemory2) {
    auto* getp = call.pointer<OrbisSaveDataMemoryGet2>(0);
    if (!getp) { call.status(ORBIS_SAVE_DATA_ERROR_PARAMETER); return true; }
    std::lock_guard lock(g_savedata_mutex);
    auto it = g_save_memory.find(getp->slotId);
    if (it != g_save_memory.end() && getp->data && getp->data->buf) {
        const auto& mem = it->second;
        const size_t off = getp->data->offset >= 0 ? static_cast<size_t>(getp->data->offset) : 0;
        const size_t len = getp->data->bufSize;
        if (off < mem.size()) {
            const size_t avail = std::min(len, mem.size() - off);
            std::memcpy(getp->data->buf, mem.data() + off, avail);
            if (avail < len) std::memset(static_cast<uint8_t*>(getp->data->buf) + avail, 0, len - avail);
        } else {
            std::memset(getp->data->buf, 0, len);
        }
    }
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceSaveDataSetSaveDataMemory2) {
    const auto* setp = call.pointer<OrbisSaveDataMemorySet2>(0);
    if (!setp) { call.status(ORBIS_SAVE_DATA_ERROR_PARAMETER); return true; }
    std::lock_guard lock(g_savedata_mutex);
    auto it = g_save_memory.find(setp->slotId);
    if (it != g_save_memory.end() && setp->data) {
        auto& mem = it->second;
        const uint32_t count = setp->dataNum ? setp->dataNum : 1u;
        for (uint32_t i = 0; i < count; ++i) {
            const auto& d = setp->data[i];
            if (!d.buf || d.offset < 0) continue;
            const size_t off = static_cast<size_t>(d.offset);
            if (off < mem.size()) {
                const size_t n = std::min(d.bufSize, mem.size() - off);
                std::memcpy(mem.data() + off, d.buf, n);
            }
        }
        std::ofstream out(save_memory_file(setp->slotId), std::ios::binary | std::ios::trunc);
        if (out) out.write(reinterpret_cast<const char*>(mem.data()), static_cast<std::streamsize>(mem.size()));
    }
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceSaveDataMount2) {
    const auto* mount = call.pointer<OrbisSaveDataMount2>(0);
    auto* result = call.pointer<OrbisSaveDataMountResult>(1);
    if (!mount || !mount->dirName || !result) {
        call.status(ORBIS_SAVE_DATA_ERROR_PARAMETER);
        return true;
    }
    std::lock_guard lock(g_savedata_mutex);
    const std::string dir_name(mount->dirName, strnlen(mount->dirName, 32));
    const auto marker = savedata_root() / (".mounted_" + dir_name);
    const bool existed = std::filesystem::exists(marker);
    constexpr uint32_t kCreateMask = (1u << 2) | (1u << 5);  // CREATE | CREATE2
    if (!existed && !(mount->mountMode & kCreateMask)) {
        call.status(ORBIS_SAVE_DATA_ERROR_NOT_FOUND);
        return true;
    }
    if (!existed) {
        std::ofstream f(marker, std::ios::binary);
    }
    std::memset(result, 0, sizeof(*result));
    std::strcpy(result->mountPoint, "/savedata0");
    result->mountStatus = existed ? 0u : 1u;
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceSaveDataUmount) { call.result(0); return true; }
ARMGT_SERVICE(sceSaveDataSaveIcon) { call.result(0); return true; }
ARMGT_SERVICE(sceSaveDataSetParam) { call.result(0); return true; }
ARMGT_SERVICE(sceSaveDataSyncSaveDataMemory) { call.result(0); return true; }

// ============================================================================
// libSceNpManager & libSceNpTrophy (offline mode matching shadGT)
// ============================================================================
constexpr int32_t ORBIS_NP_ERROR_SIGNED_OUT = static_cast<int32_t>(0x80550006u);
std::atomic<int32_t> g_np_req_id{0x20000001};

ARMGT_SERVICE(sceNpCreateAsyncRequest) {
    call.result(static_cast<uint64_t>(g_np_req_id.fetch_add(1)));
    return true;
}

ARMGT_SERVICE(sceNpCheckNpAvailabilityA) {
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceNpPollAsync) {
    if (auto* res = call.pointer<int32_t>(1)) {
        *res = ORBIS_NP_ERROR_SIGNED_OUT;
    }
    call.result(0);  // ORBIS_NP_POLL_ASYNC_RET_FINISHED
    return true;
}

ARMGT_SERVICE(sceNpGetState) {
    if (auto* st = call.pointer<uint32_t>(1)) *st = 1;  // OrbisNpState::SignedOut
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceNpHasSignedUp) {
    if (auto* b = call.pointer<uint8_t>(1)) *b = 0;
    call.result(0);
    return true;
}

// A private LAN seat has a local display name and a numeric identifier.
// Neither lookup signs the guest into PSN or changes its save user.
template<bool numeric> bool lanIdentity(ServiceCall& call) {
    auto& net = lan::network();
    std::lock_guard lock(net.mutex);
    auto* out = call.pointer<char>(1);
    constexpr size_t size = numeric ? sizeof(uint64_t) : 20; // OrbisNpOnlineId
    if (call.i32(0) != 1 || !net.pump()) {
        call.status(ORBIS_NP_ERROR_SIGNED_OUT);
    } else if (!accessible(out, size, VM_PROT_WRITE)) {
        call.status(int32_t(0x80550003u));
    } else {
        if constexpr (numeric) {
            const uint64_t id = 0x41524d4754000000ULL | net.hello.source;
            std::memcpy(out, &id, sizeof(id));
        } else {
            const char* name = local_user_name(false);
            std::memset(out, 0, size);
            std::memcpy(out, name, std::strlen(name));
        }
        call.result(0);
    }
    return true;
}

// LAN Battle subscribes to network reachability separately from sign-in.
// Deliver changes on the guest polling thread, never from a socket worker.
struct Reachability {
    std::mutex mutex;
    Address handler{}, context{};
    int delivered = -1;
} reachability;

ARMGT_SERVICE(sceNpCheckCallback) {
    auto& net = lan::network();
    if (net.enabled) {
        Address handler = 0, context = 0;
        int state = 0;
        {
            std::scoped_lock lock(net.mutex, reachability.mutex);
            if (reachability.handler) {
                state = net.pump() ? 2 : 0;
                if (state != reachability.delivered) {
                    handler = reachability.handler;
                    context = reachability.context;
                    reachability.delivered = state;
                }
            }
        }
        if (handler) {
            uint64_t ignored{};
            if (std::getenv("ARMGT_TRACE_LAN")) std::fprintf(stderr, "[armgt-lan] reachability=%d\n", state);
            if (!run_guest_callback(handler, 1, state, context, ignored)) return false;
        }
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceNpRegisterStateCallbackA) { call.result(1); return true; }
ARMGT_SERVICE(sceNpRegisterNpReachabilityStateCallback) {
    if (!lan::network().enabled) { call.result(1); return true; }
    std::lock_guard lock(reachability.mutex);
    if (!call.arg(0)) call.status(int32_t(0x80550003u));
    else if (reachability.handler) call.status(int32_t(0x80550008u));
    else {
        reachability.handler = call.arg(0);
        reachability.context = call.arg(1);
        reachability.delivered = -1;
        call.result(0);
    }
    return true;
}
ARMGT_SERVICE(sceNpUnregisterNpReachabilityStateCallback) {
    std::lock_guard lock(reachability.mutex);
    if (!reachability.handler) call.status(int32_t(0x80550009u));
    else {
        reachability.handler = reachability.context = 0;
        call.result(0);
    }
    return true;
}

ARMGT_SERVICE(sceNpTrophyCreateContext) {
    if (auto* ctx = call.pointer<int32_t>(0)) *ctx = 1;
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceNpTrophyCreateHandle) {
    if (auto* h = call.pointer<int32_t>(0)) *h = 1;
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceNpTrophyRegisterContext) {
    call.result(0);
    return true;
}

// ============================================================================
// libSceNetCtl / libSceNet / libSceSsl (offline mode — clean errors, no hangs)
// ============================================================================
constexpr int32_t ORBIS_NET_CTL_ERROR_NOT_CONNECTED = static_cast<int32_t>(0x80412103u);
constexpr int32_t ORBIS_NET_ERROR_ENETUNREACH = static_cast<int32_t>(0x80410133u);
constexpr int32_t ORBIS_NET_ERROR_RESOLVER_ENOHOST = static_cast<int32_t>(0x804101E0u);
constexpr int32_t ORBIS_SSL_ERROR_SOCKET = static_cast<int32_t>(0x80435001u);

std::atomic<int32_t> g_net_handle{1};

ARMGT_SERVICE(sceNetCtlGetInfo) {
    call.status(ORBIS_NET_CTL_ERROR_NOT_CONNECTED);
    return true;
}

ARMGT_SERVICE(sceNetPoolCreate) { call.result(static_cast<uint64_t>(g_net_handle.fetch_add(1))); return true; }
ARMGT_SERVICE(sceNetPoolDestroy) { call.result(0); return true; }
ARMGT_SERVICE(sceNetResolverCreate) { call.result(static_cast<uint64_t>(g_net_handle.fetch_add(1))); return true; }
ARMGT_SERVICE(sceNetResolverDestroy) { call.result(0); return true; }
ARMGT_SERVICE(sceNetResolverStartNtoa) { call.status(ORBIS_NET_ERROR_RESOLVER_ENOHOST); return true; }
ARMGT_SERVICE(sceNetSocket) { call.result(static_cast<uint64_t>(g_net_handle.fetch_add(1))); return true; }
ARMGT_SERVICE(sceNetSocketClose) { call.result(0); return true; }
ARMGT_SERVICE(sceNetBind) { call.result(0); return true; }
ARMGT_SERVICE(sceNetConnect) { call.status(ORBIS_NET_ERROR_ENETUNREACH); return true; }
ARMGT_SERVICE(sceNetSetsockopt) { call.result(0); return true; }
ARMGT_SERVICE(sceNetGetsockopt) {
    if (auto* optval = call.pointer<int32_t>(3)) *optval = 0;
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceSslInit) { call.result(static_cast<uint64_t>(g_net_handle.fetch_add(1))); return true; }
ARMGT_SERVICE(sceSslCreateConnection) { call.result(static_cast<uint64_t>(g_net_handle.fetch_add(1))); return true; }
ARMGT_SERVICE(sceSslEnableVerifyOption) { call.result(0); return true; }
ARMGT_SERVICE(sceSslDisableVerifyOption) { call.result(0); return true; }
ARMGT_SERVICE(sceSslGetAlpnSelected) { call.status(ORBIS_SSL_ERROR_SOCKET); return true; }
ARMGT_SERVICE(sceSslConnect) { call.status(ORBIS_SSL_ERROR_SOCKET); return true; }
ARMGT_SERVICE(sceSslWrite) { call.status(ORBIS_SSL_ERROR_SOCKET); return true; }
ARMGT_SERVICE(sceSslTerm) { call.result(0); return true; }
ARMGT_SERVICE(sceHttp2Init) { call.result(static_cast<uint64_t>(g_net_handle.fetch_add(1))); return true; }
ARMGT_SERVICE(sceNpDeleteRequest) { call.result(0); return true; }
ARMGT_SERVICE(sceNetRecvFail) { call.status(ORBIS_NET_ERROR_ENETUNREACH); return true; }
ARMGT_SERVICE(posix_pthread_setschedparam) { call.result(0); return true; }

// ============================================================================
// posix_select (T8fER+tIGgk)
// ============================================================================
ARMGT_SERVICE(posix_select) {
    if (lan::network().enabled && lan::selectVirtual(call)) return true;
    int nfds = call.i32(0);
    auto* rfds = call.pointer<fd_set>(1);
    auto* wfds = call.pointer<fd_set>(2);
    auto* efds = call.pointer<fd_set>(3);
    struct GuestTimeval { int64_t tv_sec; int64_t tv_usec; };
    auto* gtv = call.pointer<GuestTimeval>(4);
    timeval tv{};
    timeval* tvp = nullptr;
    if (gtv) {
        tv.tv_sec = static_cast<decltype(tv.tv_sec)>(gtv->tv_sec);
        tv.tv_usec = static_cast<decltype(tv.tv_usec)>(gtv->tv_usec);
        tvp = &tv;
    }
    int r = ::select(nfds, rfds, wfds, efds, tvp);
    if (r < 0) *guest_errno() = errno;
    call.result(static_cast<uint64_t>(int64_t(r)));
    return true;
}

const bool registered = [] {
    // SaveData
    register_nid_service("oQySEUfgXRA", sceSaveDataSetupSaveDataMemory2);
    register_nid_service("QwOO7vegnV8", sceSaveDataGetSaveDataMemory2);
    register_nid_service("cduy9v4YmT4", sceSaveDataSetSaveDataMemory2);
    register_nid_service("wiT9jeC7xPw", sceSaveDataSyncSaveDataMemory);
    register_nid_service("0z45PIH+SNI", sceSaveDataMount2);
    register_nid_service("BMR4F-Uek3E", sceSaveDataUmount);
    register_nid_service("c88Yy54Mx0w", sceSaveDataSaveIcon);
    register_nid_service("85zul--eGXs", sceSaveDataSetParam);
    // NP Manager & Trophy
    register_nid_service("eiqMCt9UshI", sceNpCreateAsyncRequest);
    register_nid_service("8Z2Jc5GvGDI", sceNpCheckNpAvailabilityA);
    register_nid_service("uqcPJLWL08M", sceNpPollAsync);
    register_nid_service("eQH7nWPcAgc", sceNpGetState);
    register_nid_service("Oad3rvY-NJQ", sceNpHasSignedUp);
    register_nid_service("3Zl8BePTh9Y", sceNpCheckCallback);
    register_nid_service("qQJfO8HAiaY", sceNpRegisterStateCallbackA);
    register_nid_service("hw5KNqAAels", sceNpRegisterNpReachabilityStateCallback);
    register_nid_service("XbkjbobZlCY", sceNpTrophyCreateContext);
    register_nid_service("q7U6tEAQf7c", sceNpTrophyCreateHandle);
    register_nid_service("TJCAxto9SEU", sceNpTrophyRegisterContext);
    // NetCtl / Net / SSL
    register_nid_service("obuxdTiwkF8", sceNetCtlGetInfo);
    register_nid_service("dgJBaeJnGpo", sceNetPoolCreate);
    register_nid_service("K7RlrTkI-mw", sceNetPoolDestroy);
    register_nid_service("C4UgDHHPvdw", sceNetResolverCreate);
    register_nid_service("kJlYH5uMAWI", sceNetResolverDestroy);
    register_nid_service("Nd91WaWmG2w", sceNetResolverStartNtoa);
    register_nid_service("Q4qBuN-c0ZM", sceNetSocket);
    register_nid_service("bErx49PgxyY", sceNetBind);
    register_nid_service("OXXX4mUk3uk", sceNetConnect);
    register_nid_service("2mKX2Spso7I", sceNetSetsockopt);
    register_nid_service("xphrZusl78E", sceNetGetsockopt);
    register_nid_service("hdpVEUDFW3s", sceSslInit);
    register_nid_service("tuscfitnhEo", sceSslCreateConnection);
    register_nid_service("po1X86mgHDU", sceSslEnableVerifyOption);
    register_nid_service("PwsHbErG+e8", sceSslDisableVerifyOption);
    register_nid_service("4O7+bRkRUe8", sceSslGetAlpnSelected);
    register_nid_service("zXvd6iNyfgc", sceSslConnect);
    register_nid_service("iNjkt9Poblw", sceSslWrite);
    register_nid_service("0K1yQ6Lv-Yc", sceSslTerm);
    register_nid_service("3JCe3lCbQ8A", sceHttp2Init);
    register_nid_service("S7QTn72PrDw", sceNpDeleteRequest);
    register_nid_service("9wO9XrMsNhc", sceNetRecvFail);
    register_nid_service("304ooNZxWDY", sceNetRecvFail);
    register_nid_service("Xs9hdiD7sAA", posix_pthread_setschedparam);
    // POSIX select
    register_nid_service("T8fER+tIGgk", posix_select);
    lan::install();
    if (lan::network().enabled) {
        register_nid_service("cRILAEvn+9M", sceNpUnregisterNpReachabilityStateCallback);
        register_nid_service("rbknaUjpqWo", lanIdentity<true>);
        register_nid_service("XDncXQIJUSk", lanIdentity<false>);
    }
    return true;
}();

}  // namespace
}  // namespace armgt::aot
