#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace armgt {

// Process-wide shader build timings, reported (and reset) with the [armgt-metal-compile] stats.
struct MetalCompileProfile {
    std::atomic<std::uint64_t> front_ns{0}, front_n{0};       // guest program -> verified programs (GCN/SPIR-V)
    std::atomic<std::uint64_t> warm_ns{0}, warm_n{0};         // off-thread MSL + PSO pre-creation
    std::atomic<std::uint64_t> msl_ns{0}, msl_n{0};           // SPIR-V -> MSL translation
    std::atomic<std::uint64_t> lib_ns{0}, lib_n{0};           // MTLLibrary creation on a function-cache miss
    std::atomic<std::uint64_t> precompiled{0};              // local metallib loads, included in lib_n
    std::atomic<std::uint64_t> lib_hits{0};                   // in-memory MTLFunction cache hits
    std::atomic<std::uint64_t> pso_ns{0}, pso_n{0};           // new*PipelineState (archive lookup + create)
    std::atomic<std::uint64_t> expired{0};                    // async jobs dropped as too old
    std::atomic<std::uint64_t> visible{0};                    // live builds given a normal priority slot
    std::atomic<std::uint64_t> shared_builds{0};              // PSO requests waiting on an identical build
};

MetalCompileProfile& CompileProfile() noexcept;

inline bool TraceShaderWork() noexcept {
    static const bool trace = [] {
        const auto* option = std::getenv("ARMGT_RACE_LIBRARY_TRACE");
        const auto* any = std::getenv("ARMGT_TRACE_SHADER_WORK");  // outside race preparation, too
        return (option && !std::strcmp(option, "1")) || (any && !std::strcmp(any, "1"));
    }();
    return trace;
}

inline std::uint64_t CompileProfileNowNs() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

struct CompileProfileScope {
    std::atomic<std::uint64_t>& ns;
    std::atomic<std::uint64_t>& n;
    std::uint64_t t0 = CompileProfileNowNs();
    ~CompileProfileScope() {
        ns.fetch_add(CompileProfileNowNs() - t0, std::memory_order_relaxed);
        n.fetch_add(1, std::memory_order_relaxed);
    }
};

#if defined(__APPLE__)
// QoS for background shader-build workers (SPIR-V opt, MSL, PSO creation). XPC requests to
// MTLCompilerService carry the caller's QoS, so this also sets where the compiler service runs.
// ARMGT_ASYNC_COMPILE_QOS=default|utility|background|user_initiated (default: default).
inline qos_class_t ShaderWorkerQos(const char* env, qos_class_t fallback) noexcept {
    if (!env || !*env) return fallback;
    if (!std::strcmp(env, "default")) return QOS_CLASS_DEFAULT;
    if (!std::strcmp(env, "utility")) return QOS_CLASS_UTILITY;
    if (!std::strcmp(env, "background")) return QOS_CLASS_BACKGROUND;
    if (!std::strcmp(env, "user_initiated")) return QOS_CLASS_USER_INITIATED;
    return fallback;
}

inline qos_class_t AsyncCompileQos() noexcept {
    static const auto qos = ShaderWorkerQos(std::getenv("ARMGT_ASYNC_COMPILE_QOS"), QOS_CLASS_DEFAULT);
    return qos;
}

inline qos_class_t AsyncReaderQos() noexcept {
    static const auto qos = ShaderWorkerQos(std::getenv("ARMGT_ASYNC_READER_QOS"), AsyncCompileQos());
    return qos;
}
#endif

// Spare the render thread under a flood of misses, but don't leave every
// currently visible material at background QoS. Share a few slots (four unless
// ARMGT_VISIBLE_COMPILE_SLOTS says otherwise) across the
// raster, tessellation and shader workers. Never queue or block for a slot.
class VisibleCompileScope {
public:
    explicit VisibleCompileScope(bool live = true) noexcept {
#if defined(__APPLE__)
        static const bool enabled = [] {
            const auto* v = std::getenv("ARMGT_ASYNC_VISIBLE_PRIORITY");
            return v && !std::strcmp(v, "1");
        }();
        if (!enabled || !live) return;
        const auto qos = AsyncCompileQos();
        if (qos != QOS_CLASS_BACKGROUND && qos != QOS_CLASS_UTILITY) return;
        static const unsigned slots = [] {
            const auto* v = std::getenv("ARMGT_VISIBLE_COMPILE_SLOTS");
            const auto n = v ? std::strtoul(v, nullptr, 10) : 0ul;
            return n >= 1 && n <= 16 ? static_cast<unsigned>(n) : 4u;
        }();
        auto count = active.load(std::memory_order_relaxed);
        do {
            if (count >= slots) return;
        } while (!active.compare_exchange_weak(count, count + 1, std::memory_order_relaxed));
        if (pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, 0) != 0) {
            active.fetch_sub(1, std::memory_order_relaxed);
            return;
        }
        promoted = true;
        CompileProfile().visible.fetch_add(1, std::memory_order_relaxed);
#else
        (void)live;
#endif
    }
    ~VisibleCompileScope() {
#if defined(__APPLE__)
        if (!promoted) return;
        pthread_set_qos_class_self_np(AsyncCompileQos(), 0);
        active.fetch_sub(1, std::memory_order_relaxed);
#endif
    }
    VisibleCompileScope(const VisibleCompileScope&) = delete;
    VisibleCompileScope& operator=(const VisibleCompileScope&) = delete;

private:
#if defined(__APPLE__)
    inline static std::atomic_uint active{0};
    bool promoted = false;
#endif
};

} // namespace armgt
