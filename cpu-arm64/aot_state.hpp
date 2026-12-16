#pragma once

#include <arm_neon.h>
#include <array>
#include <cstddef>
#include <cstdint>

#include "aot_x87_state.hpp"

using Address = uint64_t;

using Lane128 = uint32x4_t;
struct Vector256 {
    Lane128 low, high;
};
static_assert(sizeof(Vector256) == 32);
struct alignas(16) ThreadState {
    Address pc;
    std::array<Address, 16> gpr;
    Address flags, fsbase, gsbase;
    std::array<Lane128, 16> xmm;
    std::array<Lane128, 16> ymm_high;
    // Not part of the Rellume CPU structure; only native lowerings access it.
    X87State x87;
};
static_assert(offsetof(ThreadState, xmm) == 160);
enum Register { AX = 0, CX = 1, DX = 2, SP = 4, SI = 6, DI = 7, R8 = 8, R9 = 9 };
