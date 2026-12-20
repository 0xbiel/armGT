#pragma once
#include "aot_memory_access.hpp"
#include "aot_state.hpp"
#include <cstring>

namespace armgt::aot::local_shop {
// GT7 1.71 loads its own local stock, then waits for a dated shop summary.
// Supply the summary only for a missing offline resource. Leave every
// other resource and any actual shop response with the game's loader.
constexpr Address entry = 0x38bb800;
constexpr Address caller = 0x3bea520;
constexpr char guest_path[] = "/APP_DATA/generic/armgt-local-shop.json";
constexpr char mount_path[] = "/download0/APP_DATA/generic/armgt-local-shop.json";

inline bool compatible(Address base) {
    auto match = [base](Address offset, const auto& bytes) {
        auto* p = reinterpret_cast<const void*>(base + offset);
        return accessible(p, sizeof(bytes)-1, VM_PROT_READ) && !std::memcmp(p, bytes, sizeof(bytes)-1);
    };
    return match(entry, "\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x48\x81\xec\xb8\x04\x00\x00") &&
           match(entry+0x3a, "\x48\x8b\x7e\x08\x48\x8b\x46\x10\x48\x29\xf8\x48\x83\xf8\x40") &&
           match(0x42353c0, "used_car_dealer\0") && match(0x42353f7, "shop_info\0");
}

struct File {
    Address reserved, path, padding, length, capacity;
    uint32_t metadata[3], status;
    Address tail;
};
struct Files { Address reserved, begin, end, capacity; };
static_assert(sizeof(File) == 64 && offsetof(File, status) == 0x34);

inline bool supply(ThreadState& s, Address base) {
    const auto* ret = reinterpret_cast<const Address*>(s.gpr[SP]);
    const auto* list = reinterpret_cast<const Files*>(s.gpr[SI]);
    if (!accessible(ret, sizeof(*ret), VM_PROT_READ) || *ret != base + caller ||
        !accessible(list, sizeof(*list), VM_PROT_READ) || list->end - list->begin != sizeof(File)) return false;
    const auto* file = reinterpret_cast<const File*>(list->begin);
    if (!accessible(file, sizeof(*file), VM_PROT_READ) || file->status != 0xce900201u || file->length) return false;
    static const File local{0, Address(guest_path), 0, sizeof(guest_path)-1, sizeof(guest_path)-1, {}, 0, 0};
    static const Files result{0, Address(&local), Address(&local+1), Address(&local+1)};
    s.gpr[SI] = Address(&result);
    return true;
}
}
