#pragma once
#include "aot_local_players.hpp"
#include "aot_memory_access.hpp"
#include "aot_state.hpp"
#include <cstdlib>
#include <cstring>

namespace armgt::aot::race_options {
template<size_t N> bool matches(Address address, const char (&bytes)[N]) {
    const auto* p = reinterpret_cast<const void*>(address);
    return accessible(p,N-1,VM_PROT_READ) && !std::memcmp(p,bytes,N-1);
}

// Some GT7 1.71 stages always answer true to both script queries. Only
// suppress that specific behavior. Never enable extra options on other builds.
constexpr Address debugEnabled = 0x1f55c0, debugAvailable = 0x209d00;
inline bool forcedDebugSettings(Address base) {
    return matches(base + debugEnabled,
        "\xc6\x07\x01\xc3\x90\x50\x48\x89\xfb\x48\x8b\x3e\xe8\x9f\x5d\x5b\x03\x88\x03") &&
           matches(base + debugAvailable,
        "\xc6\x07\x01\xc3\x90\x50\x48\x89\xfb\x48\x8b\x3e\xe8\xaf\x48\x55\x03\x88\x03");
}

inline bool returnDebugOff(ThreadState& s) {
    auto* out = reinterpret_cast<uint8_t*>(s.gpr[DI]);
    auto* ret = reinterpret_cast<const Address*>(s.gpr[SP]);
    if (!accessible(out, 1, VM_PROT_WRITE) || !accessible(ret, sizeof(*ret), VM_PROT_READ)) return false;
    *out = 0;
    s.pc = *ret;
    s.gpr[SP] += sizeof(Address);
    return true;
}

// GT7 1.71 finishes copying the two local driver regions under the race
// setup lock. These fields are separate from save data and the AI roster.
constexpr Address localRegions = 0x39465ca;
inline bool regionsCompatible(Address base) {
    return matches(base + localRegions - 23,
        "\x49\x81\xc6\xc8\x05\x00\x00\xba\x04\x00\x00\x00\x4c\x89\xf7\x4c\x89\xfe"
        "\xe8\x96\xec\x40\x00\x48\x8b\x85\x50\xff\xff\xff");
}
inline const char* country(bool second) {
    const auto* v = std::getenv(second ? "ARMGT_USER_COUNTRY_2" : "ARMGT_USER_COUNTRY");
    return v && v[0] >= 'A' && v[0] <= 'Z' && v[1] >= 'A' && v[1] <= 'Z' && !v[2] ? v : nullptr;
}
inline void setLocalRegions(ThreadState& s) {
    const auto first = s.gpr[15];
    if (s.gpr[14] - first != 48 || !accessible(reinterpret_cast<void*>(first),52,VM_PROT_WRITE)) return;
    for (unsigned i = 0; i < (two_players() ? 2 : 1); ++i) {
        if (const char* value = country(i != 0)) {
            const char region[4]{value[0],value[1],0,0};
            std::memcpy(reinterpret_cast<void*>(first + 48*i),region,4);
        }
    }
}

// Read the local LAN Battle option for this session only. Other option
// readers must continue to see the normal settings stored by the game.
constexpr Address lanOption = 0x171fff0;
constexpr Address readOne = 0xf6ec91, readTwo = 0xf6f215;
inline bool lanCompatible(Address base) {
    return matches(base+lanOption,"\x55\x48\x89\xe5\x41\x57\x41\x56\x53\x48\x83\xec\x28\x4c\x8b\x3d") &&
           matches(base+readOne-5,"\xe8\x5f\x13\x7b\x00\x41\x8a\x06\x88\x03") &&
           matches(base+readTwo-5,"\xe8\xdb\x0d\x7b\x00\xc6\x03\x01\x48\x83");
}
inline bool readLan(ThreadState& s, Address base) {
    auto* ret = reinterpret_cast<const Address*>(s.gpr[SP]);
    auto* value = reinterpret_cast<uint8_t*>(s.gpr[SI]);
    if (!accessible(ret,sizeof(*ret),VM_PROT_READ) || (*ret != base+readOne && *ret != base+readTwo) ||
        !accessible(value,1,VM_PROT_WRITE)) return false;
    s.pc = *ret;
    s.gpr[SP] += sizeof(Address);
    *value = 1;
    return true;
}
}
