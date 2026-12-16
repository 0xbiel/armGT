#pragma once
// Generic C++20 System V AMD64 -> native arm64 trampoline for reusing shadGT HLE functions.

#include "aot_services.hpp"

#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>

namespace armgt::aot {

struct SysVArgCursor {
    const ThreadState& cpu;
    int int_idx = 0;
    int fp_idx = 0;
    int stack_idx = 0;

    uint64_t next_int() {
        static constexpr int kRegs[6] = {DI, SI, DX, CX, R8, R9};
        if (int_idx < 6) {
            return cpu.gpr[kRegs[int_idx++]];
        }
        uint64_t val = 0;
        std::memcpy(&val, reinterpret_cast<const void*>(cpu.gpr[SP] + 8 + 8 * stack_idx++), 8);
        return val;
    }

    double next_double() {
        double val = 0.0;
        if (fp_idx < 8) {
            uint64_t bits = vgetq_lane_u64(vreinterpretq_u64_u32(cpu.xmm[fp_idx++]), 0);
            std::memcpy(&val, &bits, sizeof(val));
            return val;
        }
        std::memcpy(&val, reinterpret_cast<const void*>(cpu.gpr[SP] + 8 + 8 * stack_idx++), sizeof(val));
        return val;
    }

    float next_float() {
        float val = 0.0f;
        if (fp_idx < 8) {
            uint32_t bits = vgetq_lane_u32(cpu.xmm[fp_idx++], 0);
            std::memcpy(&val, &bits, sizeof(val));
            return val;
        }
        std::memcpy(&val, reinterpret_cast<const void*>(cpu.gpr[SP] + 8 + 8 * stack_idx++), sizeof(val));
        return val;
    }

    template <typename T>
    T pop() {
        using U = std::remove_cv_t<T>;
        if constexpr (std::is_same_v<U, float>) {
            return next_float();
        } else if constexpr (std::is_same_v<U, double>) {
            return next_double();
        } else if constexpr (std::is_pointer_v<U>) {
            return reinterpret_cast<U>(next_int());
        } else if constexpr (std::is_enum_v<U>) {
            return static_cast<U>(next_int());
        } else if constexpr (std::is_same_v<U, bool>) {
            return (next_int() & 0xffu) != 0;
        } else {
            static_assert(std::is_integral_v<U> && sizeof(U) <= 8);
            return static_cast<U>(next_int());
        }
    }
};

template <typename R>
inline void store_sysv_return(ThreadState& cpu, R value) {
    using U = std::remove_cv_t<R>;
    if constexpr (std::is_same_v<U, float>) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        cpu.xmm[0] = vsetq_lane_u32(bits, vdupq_n_u32(0), 0);
    } else if constexpr (std::is_same_v<U, double>) {
        uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        cpu.xmm[0] = vreinterpretq_u32_u64(vsetq_lane_u64(bits, vdupq_n_u64(0), 0));
    } else if constexpr (std::is_pointer_v<U>) {
        cpu.gpr[AX] = reinterpret_cast<uint64_t>(value);
    } else if constexpr (std::is_same_v<U, bool>) {
        cpu.gpr[AX] = value ? 1ull : 0ull;
    } else if constexpr (std::is_enum_v<U>) {
        using Base = std::underlying_type_t<U>;
        if constexpr (std::is_signed_v<Base>) {
            cpu.gpr[AX] = static_cast<uint64_t>(static_cast<int64_t>(static_cast<Base>(value)));
        } else {
            cpu.gpr[AX] = static_cast<uint64_t>(static_cast<Base>(value));
        }
    } else if constexpr (std::is_signed_v<U>) {
        cpu.gpr[AX] = static_cast<uint64_t>(static_cast<int64_t>(value));
    } else {
        cpu.gpr[AX] = static_cast<uint64_t>(value);
    }
}

template <auto Fn, typename Signature = decltype(Fn)>
struct SysVTrampoline;

template <auto Fn, typename R, typename... Args>
struct SysVTrampoline<Fn, R (*)(Args...)> {
    static bool invoke(ServiceCall& call) {
        SysVArgCursor cursor{call.cpu};
        // Brace-init guarantees strict left-to-right evaluation order matching SysV ABI registers.
        std::tuple<std::decay_t<Args>...> args{cursor.pop<std::decay_t<Args>>()...};
        if constexpr (std::is_void_v<R>) {
            std::apply(Fn, args);
        } else {
            store_sysv_return(call.cpu, std::apply(Fn, args));
        }
        return true;
    }
};

template <auto Fn>
inline void register_sysv_nid(const char* nid) {
    register_nid_service(nid, &SysVTrampoline<Fn>::invoke);
}

}  // namespace armgt::aot
