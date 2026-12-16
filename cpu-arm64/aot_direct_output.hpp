#pragma once

#include "aot_memory_access.hpp"
#include "aot_services.hpp"
#include "native_direct_memory.hpp"

#include <algorithm>
#include <cerrno>

namespace armgt::aot {

// An inaccessible host page can be a genuine guest protection, a reservation,
// or a temporary renderer watch. Only the last case permits a write fault.
inline bool writable_direct_result(DirectMemory& memory, uint64_t* word) {
    auto at = reinterpret_cast<uint64_t>(word);
    if (!at || at > UINT64_MAX - sizeof(*word)) return false;
    const auto end = at + sizeof(*word);
    while (at < end) {
        DirectMemory::VirtualQueryInfo region{};
        if (memory.query_virtual(at, false, region)) {
            if (!region.is_committed || !(region.protection & VM_PROT_WRITE) || region.end <= at)
                return false;
            at = region.end;
            continue;
        }
        const auto segments = active_segment_backings();
        const auto segment = std::ranges::find_if(segments, [at](const auto& s) {
            return at >= s.guest_vaddr && at - s.guest_vaddr < s.size_bytes;
        });
        if (segment == segments.end() || !(segment->prot_flags & VM_PROT_WRITE)) return false;
        at += std::min(end - at, segment->size_bytes - (at - segment->guest_vaddr));
    }
    return true;
}

// Both operations check every output before modifying any state. On EFAULT
// the allocator lock is already released. Recheck all blocked words before
// requesting tracked faults, then retry once with full allocator validation.
inline bool prepare_direct_results(DirectMemory& memory, uint64_t* first, uint64_t* second = nullptr) {
    const bool a = !accessible(first, sizeof(*first), VM_PROT_WRITE);
    const bool b = second && !accessible(second, sizeof(*second), VM_PROT_WRITE);
    if ((a && !writable_direct_result(memory, first)) ||
        (b && !writable_direct_result(memory, second))) return false;
    const auto lift = [](uint64_t* word) {
        return prepare_guest_memory_access(word, sizeof(*word), true) ||
               accessible(word, sizeof(*word), VM_PROT_WRITE);
    };
    return (!a || lift(first)) && (!b || lift(second));
}

inline int allocate_guest_direct(DirectMemory& memory, uint64_t start, uint64_t end, uint64_t length,
                                 uint64_t alignment, int type, uint64_t* output) {
    const auto call = [&] { return memory.allocate(start, end, length, alignment, type, output); };
    const int err = call();
    return err == EFAULT && prepare_direct_results(memory, output) ? call() : err;
}

inline int query_guest_direct(DirectMemory& memory, uint64_t start, uint64_t end, uint64_t alignment,
                              uint64_t* offset, uint64_t* size) {
    const auto call = [&] { return memory.query_available(start, end, alignment, offset, size); };
    const int err = call();
    return err == EFAULT && prepare_direct_results(memory, offset, size) ? call() : err;
}

} // namespace armgt::aot
