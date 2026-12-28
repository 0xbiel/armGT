#pragma once
#include "aot_race_options.hpp"
#include <algorithm>
#include <cstdint>

// What GT7 1.71 shows while driving: its speed unit and the weather radar's zoom.
namespace armgt::aot::race_display {
using race_options::matches;
constexpr size_t BP = 5;  // x86 register number

// GT7 chooses the unit by its language and lets scripts change it. These are the instructions after
// its two ways to set the language, the script function that does the same and the unit's setter.
constexpr Address speedUnit = 0x5953668;
constexpr Address languageRead = 0x1d76b6e, languageSet = 0x32c0701;
constexpr Address scriptLanguage = 0x1a51bf0, setLanguage = 0x1a70190, scriptUnit = 0x1a51be0;
inline bool unitCompatible(Address base) {
    return matches(base + languageRead - 8, "\x44\x89\xff\xe8\x72\x49\x63\x01\x48\x8d\x7d\xa8") &&
           matches(base + languageSet - 5, "\xe8\xdf\xad\x0e\x00\x83\xfb\x1b\x0f\x92\xc0") &&
           matches(base + scriptLanguage, "\x48\x8b\x3e\xe9\x98\xe5\x01\x00") &&
           matches(base + scriptUnit, "\x48\x8b\x06\x8b\x00\x89\x05\x7d\x1a\xf0\x03\xc3") &&
           accessible(reinterpret_cast<void*>(base + speedUnit), sizeof(int32_t), VM_PROT_READ | VM_PROT_WRITE);
}
inline void setUnit(Address base, int unit) { *reinterpret_cast<volatile int32_t*>(base + speedUnit) = unit; }
inline bool leave(ThreadState& s) {
    const auto* ret = reinterpret_cast<const Address*>(s.gpr[SP]);
    if (!accessible(ret, sizeof(*ret), VM_PROT_READ)) return false;
    s.pc = *ret;
    s.gpr[SP] += sizeof(Address);
    return true;
}
// 0: km/h, 1: mph, -1: GT7's own choice.
inline int unit(const char* value) {
    return !value || (*value != '0' && *value != '1') || value[1] ? -1 : *value - '0';
}

// The radar has six scales, in miles or kilometres: 3 (5), 5 (10), 10 (20), 25 (50), 50 (100) and 1.
// GT7 can draw all of them, but its buttons stop at the fifth. This adds the last one below the
// first, where it belongs. rax holds the current scale, r12d the step and rbp-0x40 the page.
constexpr Address zoom = 0x2485a34, zoomStore = 0x2485f04, zoomStored = 0x2485f13;
constexpr uint8_t radarPage = 3;
constexpr unsigned closest = 5, scales = 6;
inline bool radarCompatible(Address base) {
    return matches(base + zoom, "\x0f\xb6\xc0\x44\x01\xe0\x80\x7d\xc0\x03\x89\x45\xcc") &&
           matches(base + zoomStore, "\x49\x8b\x0e\x0f\xb6\xf0\x4c\x89\xf7\xff\x91\xa8\x06\x00\x00") &&
           matches(base + 0x467fca0, "\x03\0\0\0\x05\0\0\0\x0a\0\0\0\x19\0\0\0\x32\0\0\0\x01\0\0\0");
}
inline unsigned nextScale(unsigned scale, int step) {
    const int place = scale >= closest ? 0 : int(scale) + 1;  // 0 is the closest
    const int next = std::clamp(place + std::clamp(step, -1, 1), 0, int(scales) - 1);
    return next ? unsigned(next) - 1 : closest;
}
inline bool zoomRadar(ThreadState& s, Address base) {
    const auto* page = reinterpret_cast<const uint8_t*>(s.gpr[BP] - 0x40);
    if (!accessible(page, 1, VM_PROT_READ) || *page != radarPage) return false;
    // Do what GT7 does at zoomStore: owner->setScale(scale).
    const auto owner = s.gpr[14];
    const auto* table = reinterpret_cast<const Address*>(owner);
    if (!accessible(table, sizeof(*table), VM_PROT_READ)) return false;
    const auto* method = reinterpret_cast<const Address*>(*table + 0x6a8);
    auto* stack = reinterpret_cast<Address*>(s.gpr[SP]) - 1;
    if (!accessible(method, sizeof(*method), VM_PROT_READ) || !accessible(stack, sizeof(*stack), VM_PROT_WRITE)) return false;
    s.gpr[SI] = nextScale(uint8_t(s.gpr[AX]), int32_t(uint32_t(s.gpr[12])));
    s.gpr[DI] = owner;
    *stack = base + zoomStored;
    s.gpr[SP] -= sizeof(Address);
    s.pc = *method;
    return true;
}
}
