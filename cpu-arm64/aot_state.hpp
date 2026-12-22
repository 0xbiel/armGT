#pragma once

#include <arm_neon.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "aot_x87_state.hpp"

using Address = uint64_t;

using Lane128 = uint32x4_t;
struct Vector256 {
    Lane128 low, high;
};
static_assert(sizeof(Vector256) == 32);
// What fused functions (fuse.cpp) need from the host thread that runs them: how deep its stack
// may grow before they return to the dispatcher, and its dispatch cache. A guest fiber can be
// saved on one thread and resumed on another, so assigning a ThreadState leaves these alone.
struct HostThread {
    Address stack_limit = 0;
    void* dispatch_cache = nullptr;
    HostThread() = default;
    HostThread(const HostThread&) = default;
    HostThread& operator=(const HostThread&) { return *this; }
};
struct alignas(16) ThreadState {
    Address pc;
    std::array<Address, 16> gpr;
    Address flags, fsbase, gsbase;
    std::array<Lane128, 16> xmm;
    std::array<Lane128, 16> ymm_high;
    // Not part of the Rellume CPU structure; only native lowerings access it.
    X87State x87;
    HostThread host;
};
static_assert(offsetof(ThreadState, xmm) == 160 && offsetof(ThreadState, host) == 816);
// Guest memory access for generated code. x86 keeps loads in order and stores in order, and GT7's
// threads rely on it when one tells another that data is ready. Arm does not, so order these as
// guest_lift.hpp orders integer accesses. Without this a store can land after the thread that was
// waiting for it has already reused the memory.
static inline void guest_load(void* value, Address address, size_t bytes) {
    std::memcpy(value, reinterpret_cast<const void*>(address), bytes);
#ifndef ARMGT_UNORDERED_VECTORS  // only for tests/test_vector_order.py
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
}
static inline void guest_store(Address address, const void* value, size_t bytes) {
#ifndef ARMGT_UNORDERED_VECTORS
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
    std::memcpy(reinterpret_cast<void*>(address), value, bytes);
}
enum Register { AX = 0, CX = 1, DX = 2, SP = 4, SI = 6, DI = 7, R8 = 8, R9 = 9 };
