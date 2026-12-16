// libSceUserService, libSceAppContentUtil, and libSceRandom.

#include "aot_services.hpp"

#include <arpa/inet.h>

#include <atomic>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <vector>

namespace {

using armgt::aot::ServiceCall;

// One local user, signed in at boot.
constexpr int32_t UserId = 1;
constexpr int32_t UserServiceInvalidArgument = int32_t(0x80960005);
constexpr int32_t UserServiceNoEvent = int32_t(0x80960007);
std::atomic<bool> login_reported{false};

ARMGT_SERVICE(sceUserServiceInitialize) { call.result(0); return true; }
ARMGT_SERVICE(sceUserServiceGetInitialUser) {
    auto* user = call.pointer<int32_t>(0);
    if (!user) {
        call.status(UserServiceInvalidArgument);
        return true;
    }
    *user = UserId;
    call.result(0);
    return true;
}
// The first poll reports the login of the initial user; later polls have no events.
ARMGT_SERVICE(sceUserServiceGetEvent) {
    auto* event = call.pointer<int32_t>(0);  // {int32 type (0 = login), int32 user}
    if (!event) {
        call.status(UserServiceInvalidArgument);
        return true;
    }
    if (login_reported.exchange(true)) {
        call.status(UserServiceNoEvent);
        return true;
    }
    event[0] = 0;
    event[1] = UserId;
    call.result(0);
    return true;
}

// A local display name only. The numeric user, save mounts and PSN state never change.
static const char* local_user_name() {
    constexpr const char* fallback = "armGT";
    const char* value = std::getenv("ARMGT_USER_NAME");
    if (!value || !*value || *value == ' ') return fallback;
    size_t i = 0;
    for (; value[i]; ++i) {
        if (i >= 16 || value[i] < ' ' || value[i] > '~') return fallback;
    }
    return value[i - 1] == ' ' ? fallback : value;
}

// sceUserServiceGetUserName(user, buffer, size)
ARMGT_SERVICE(sceUserServiceGetUserName) {
    char* buffer = call.pointer<char>(1);
    uint64_t size = call.arg(2);
    if (!buffer || call.i32(0) != UserId) {
        call.status(UserServiceInvalidArgument);
        return true;
    }
    const char* name = local_user_name();
    if (size <= std::strlen(name)) {
        call.status(int32_t(0x8096000A));  // ORBIS_USER_SERVICE_ERROR_BUFFER_TOO_SHORT
        return true;
    }
    std::strcpy(buffer, name);
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceUserServiceGetLoginUserIdList) {
    auto* list = call.pointer<int32_t>(0);
    if (!list) {
        call.status(UserServiceInvalidArgument);
        return true;
    }
    list[0] = UserId;
    list[1] = -1;
    list[2] = -1;
    list[3] = -1;
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceCommonDialogInitialize) { call.result(0); return true; }
ARMGT_SERVICE(sceSaveDataInitialize3) { call.result(0); return true; }

// libSceNetCtl: the console reports no network connection.
ARMGT_SERVICE(sceNetCtlRegisterCallback) {
    if (auto* id = call.pointer<int32_t>(2)) *id = 1;
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceNetCtlCheckCallback) { call.result(0); return true; }
ARMGT_SERVICE(sceNetCtlGetState) {
    auto* state = call.pointer<int32_t>(0);
    if (!state) {
        call.status(int32_t(0x80412107));  // ORBIS_NET_CTL_ERROR_INVALID_ADDR
        return true;
    }
    *state = 0;  // ORBIS_NET_CTL_STATE_DISCONNECTED
    call.result(0);
    return true;
}

// sceNetInetPton(family, source, destination): FreeBSD's AF_INET6 is 28.
ARMGT_SERVICE(sceNetInetPton) {
    int family = call.i32(0);
    int host = family == 2 ? AF_INET : family == 28 ? AF_INET6 : -1;
    if (host < 0) {
        call.status(int32_t(0x80410100 | EAFNOSUPPORT));  // ORBIS_NET_ERROR_EAFNOSUPPORT (0x8041012f)
        return true;
    }
    call.result(uint64_t(int64_t(inet_pton(host, call.pointer<const char>(1), call.pointer<void>(2)))));
    return true;
}

ARMGT_SERVICE(sceNetInetNtop) {
    int family = call.i32(0);
    int host = family == 2 ? AF_INET : family == 28 ? AF_INET6 : -1;
    const void* src = call.pointer<const void>(1);
    char* dst = call.pointer<char>(2);
    uint32_t size = static_cast<uint32_t>(call.arg(3));
    if (host < 0 || !src || !dst) {
        call.result(0);
        return true;
    }
    const char* ret = inet_ntop(host, src, dst, static_cast<socklen_t>(size));
    call.result(reinterpret_cast<uint64_t>(ret));
    return true;
}

constexpr int32_t AppContentParameter = int32_t(0x80D90002);
constexpr int32_t SkuFull = 3;

ARMGT_SERVICE(sceAppContentInitialize) { call.result(0); return true; }
// Parameter 0 is the SKU flag; 1..4 are the param.sfo USER_DEFINED_PARAM values (unset: 0).
ARMGT_SERVICE(sceAppContentAppParamGetInt) {
    auto* value = call.pointer<int32_t>(1);
    uint32_t id = uint32_t(call.arg(0));
    if (!value || id > 4) {
        call.status(AppContentParameter);
        return true;
    }
    *value = id == 0 ? SkuFull : 0;
    call.result(0);
    return true;
}

constexpr int32_t RandomInvalid = int32_t(0x817C0016);
constexpr uint64_t RandomMaxSize = 64;

ARMGT_SERVICE(sceRandomGetRandomNumber) {
    uint64_t size = call.arg(1);
    if (size > RandomMaxSize) {
        call.status(RandomInvalid);
        return true;
    }
    arc4random_buf(call.pointer<void>(0), size);
    call.result(0);
    return true;
}

// --- libSceAppContentUtil additions ---
ARMGT_SERVICE(sceAppContentTemporaryDataMount2) {
    char* mount_point = call.pointer<char>(1);
    if (!mount_point) {
        call.status(AppContentParameter);
        return true;
    }
    std::strcpy(mount_point, "/temp0");
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceAppContentTemporaryDataUnmount) { call.result(0); return true; }
ARMGT_SERVICE(sceAppContentTemporaryDataFormat) { call.result(0); return true; }
ARMGT_SERVICE(sceAppContentDownloadDataFormat) { call.result(0); return true; }

ARMGT_SERVICE(sceAppContentTemporaryDataGetAvailableSpaceKb) {
    auto* kb = call.pointer<uint64_t>(1);
    if (kb) *kb = 1048576ull;
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceAppContentDownloadDataGetAvailableSpaceKb) {
    auto* kb = call.pointer<uint64_t>(1);
    if (kb) *kb = 1048576ull;
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceAppContentGetAddcontInfoList) {
    auto* hit_num = call.pointer<uint32_t>(3);
    if (hit_num) *hit_num = 0;
    call.result(0);
    return true;
}

// --- libSceRudp / libSceSecure ---
ARMGT_SERVICE(sceRudpInit) { call.result(0); return true; }
ARMGT_SERVICE(sceLibSecureInit) { call.result(0); return true; }

// --- libScePlayGo ---
struct PlayGoState {
    bool initialized = false;
    uint32_t chunk_count = 0;
    uint64_t lang_mask = 1ull << 62;  // English
    int32_t speed = 2;               // Full
    std::vector<uint64_t> chunk_sizes;
};

std::mutex g_playgo_mutex;
PlayGoState g_playgo;
constexpr uint32_t kPlayGoHandle = 1;
constexpr int32_t kPlayGoBadHandle = int32_t(0x80B20009);
constexpr int32_t kPlayGoBadPointer = int32_t(0x80B2000A);
constexpr int32_t kPlayGoBadSize = int32_t(0x80B2000B);
constexpr int32_t kPlayGoNotInit = int32_t(0x80B20005);
constexpr int32_t kPlayGoAlreadyInit = int32_t(0x80B20006);
constexpr int32_t kPlayGoBadChunkId = int32_t(0x80B2000C);

static void parse_playgo_dat(PlayGoState& state) {
    state.chunk_count = 0;
    state.chunk_sizes.clear();
    const char* app0 = std::getenv("ARMGT_APP0");
    if (!app0 || !*app0) return;
    std::filesystem::path p = std::filesystem::path(app0) / "sce_sys/playgo-chunk.dat";
    std::ifstream f(p, std::ios::binary);
    if (!f) return;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (data.size() < 0x100) return;
    uint32_t magic = 0;
    std::memcpy(&magic, data.data(), 4);
    if (magic != 0x6F676C70u) return;
    uint16_t chunk_count = 0;
    std::memcpy(&chunk_count, data.data() + 10, 2);
    state.chunk_count = chunk_count;
    state.chunk_sizes.assign(chunk_count, 64ull * 1024 * 1024);
}

ARMGT_SERVICE(scePlayGoInitialize) {
    struct InitParams { const void* bufAddr; uint32_t bufSize; uint32_t reserved; };
    const auto* param = call.pointer<InitParams>(0);
    if (!param || !param->bufAddr) { call.status(kPlayGoBadPointer); return true; }
    if (param->bufSize < 0x200000u) { call.status(kPlayGoBadSize); return true; }
    std::lock_guard lock(g_playgo_mutex);
    if (g_playgo.initialized) { call.status(kPlayGoAlreadyInit); return true; }
    parse_playgo_dat(g_playgo);
    g_playgo.initialized = true;
    call.result(0);
    return true;
}

ARMGT_SERVICE(scePlayGoTerminate) {
    std::lock_guard lock(g_playgo_mutex);
    if (!g_playgo.initialized) { call.status(kPlayGoNotInit); return true; }
    g_playgo = PlayGoState{};
    call.result(0);
    return true;
}

ARMGT_SERVICE(scePlayGoOpen) {
    auto* out_handle = call.pointer<uint32_t>(0);
    if (!out_handle) { call.status(kPlayGoBadPointer); return true; }
    std::lock_guard lock(g_playgo_mutex);
    if (!g_playgo.initialized) { call.status(kPlayGoNotInit); return true; }
    *out_handle = kPlayGoHandle;
    call.result(0);
    return true;
}

ARMGT_SERVICE(scePlayGoClose) {
    if (static_cast<uint32_t>(call.arg(0)) != kPlayGoHandle) { call.status(kPlayGoBadHandle); return true; }
    call.result(0);
    return true;
}

ARMGT_SERVICE(scePlayGoGetChunkId) {
    if (static_cast<uint32_t>(call.arg(0)) != kPlayGoHandle) { call.status(kPlayGoBadHandle); return true; }
    auto* list = call.pointer<uint16_t>(1);
    uint32_t num = static_cast<uint32_t>(call.arg(2));
    auto* out_entries = call.pointer<uint32_t>(3);
    if (!out_entries) { call.status(kPlayGoBadPointer); return true; }
    if (list && num == 0) { call.status(kPlayGoBadSize); return true; }
    std::lock_guard lock(g_playgo_mutex);
    if (!list) {
        *out_entries = g_playgo.chunk_count;
        call.result(0);
        return true;
    }
    uint32_t count = std::min(num, g_playgo.chunk_count);
    for (uint32_t i = 0; i < count; ++i) list[i] = static_cast<uint16_t>(i);
    *out_entries = count;
    call.result(0);
    return true;
}

ARMGT_SERVICE(scePlayGoGetLocus) {
    if (static_cast<uint32_t>(call.arg(0)) != kPlayGoHandle) { call.status(kPlayGoBadHandle); return true; }
    const auto* ids = call.pointer<uint16_t>(1);
    uint32_t num = static_cast<uint32_t>(call.arg(2));
    auto* loci = call.pointer<int8_t>(3);
    if (!ids || !loci) { call.status(kPlayGoBadPointer); return true; }
    if (num == 0) { call.status(kPlayGoBadSize); return true; }
    std::lock_guard lock(g_playgo_mutex);
    for (uint32_t i = 0; i < num; ++i) {
        if (ids[i] < g_playgo.chunk_count) loci[i] = 3;  // LocalFast
        else { loci[i] = 0; call.status(kPlayGoBadChunkId); return true; }
    }
    call.result(0);
    return true;
}

ARMGT_SERVICE(scePlayGoGetProgress) {
    if (static_cast<uint32_t>(call.arg(0)) != kPlayGoHandle) { call.status(kPlayGoBadHandle); return true; }
    const auto* ids = call.pointer<uint16_t>(1);
    uint32_t num = static_cast<uint32_t>(call.arg(2));
    auto* progress = call.pointer<uint64_t>(3);
    if (!ids || !progress) { call.status(kPlayGoBadPointer); return true; }
    if (num == 0) { call.status(kPlayGoBadSize); return true; }
    std::lock_guard lock(g_playgo_mutex);
    uint64_t total = 0;
    for (uint32_t i = 0; i < num; ++i) {
        if (ids[i] >= g_playgo.chunk_count) { call.status(kPlayGoBadChunkId); return true; }
        total += g_playgo.chunk_sizes[ids[i]];
    }
    progress[0] = total;
    progress[1] = total;
    call.result(0);
    return true;
}

ARMGT_SERVICE(scePlayGoGetEta) {
    if (static_cast<uint32_t>(call.arg(0)) != kPlayGoHandle) { call.status(kPlayGoBadHandle); return true; }
    if (auto* eta = call.pointer<int64_t>(3)) *eta = 0;
    call.result(0);
    return true;
}

ARMGT_SERVICE(scePlayGoGetToDoList) {
    if (static_cast<uint32_t>(call.arg(0)) != kPlayGoHandle) { call.status(kPlayGoBadHandle); return true; }
    if (auto* out = call.pointer<uint32_t>(3)) *out = 0;
    call.result(0);
    return true;
}

ARMGT_SERVICE(scePlayGoSetToDoList) { call.result(0); return true; }
ARMGT_SERVICE(scePlayGoPrefetch) { call.result(0); return true; }
ARMGT_SERVICE(scePlayGoGetInstallSpeed) {
    if (auto* sp = call.pointer<int32_t>(1)) *sp = g_playgo.speed;
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePlayGoSetInstallSpeed) {
    g_playgo.speed = call.i32(1);
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePlayGoGetLanguageMask) {
    if (auto* mask = call.pointer<uint64_t>(1)) *mask = g_playgo.lang_mask;
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePlayGoSetLanguageMask) {
    g_playgo.lang_mask = call.arg(1);
    call.result(0);
    return true;
}

const armgt::aot::NamedService services[] = {
#define S(name) {#name, name},
    S(sceUserServiceInitialize) S(sceUserServiceGetInitialUser) S(sceUserServiceGetEvent)
    S(sceAppContentInitialize) S(sceAppContentAppParamGetInt) S(sceRandomGetRandomNumber)
    S(sceUserServiceGetUserName) S(sceUserServiceGetLoginUserIdList) S(sceCommonDialogInitialize) S(sceSaveDataInitialize3)
    S(sceNetCtlRegisterCallback) S(sceNetCtlCheckCallback) S(sceNetCtlGetState) S(sceNetInetPton) S(sceNetInetNtop)
    S(sceAppContentTemporaryDataMount2) S(sceAppContentTemporaryDataUnmount)
    S(sceAppContentTemporaryDataFormat) S(sceAppContentDownloadDataFormat)
    S(sceAppContentTemporaryDataGetAvailableSpaceKb) S(sceAppContentDownloadDataGetAvailableSpaceKb)
    S(sceAppContentGetAddcontInfoList)
    S(sceRudpInit) S(sceLibSecureInit)
    S(scePlayGoInitialize) S(scePlayGoTerminate) S(scePlayGoOpen) S(scePlayGoClose)
    S(scePlayGoGetChunkId) S(scePlayGoGetLocus) S(scePlayGoGetProgress) S(scePlayGoGetEta)
    S(scePlayGoGetToDoList) S(scePlayGoSetToDoList) S(scePlayGoPrefetch)
    S(scePlayGoGetInstallSpeed) S(scePlayGoSetInstallSpeed)
    S(scePlayGoGetLanguageMask) S(scePlayGoSetLanguageMask)
#undef S
};
const bool registered = armgt::aot::register_services(std::begin(services), std::end(services));

}  // namespace
