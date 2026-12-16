#pragma once

#include <chrono>
#include "common/types.h"

namespace RyDiag {

enum class Zone : u32 {
    None = 0,
    GameFlip = 1,
    FrameRecorded = 2,
    FrameShown = 3,
    ShaderCompile = 10,
    PipelineBuild = 11,
    PipelineWait = 12,
    WriteFault = 20,
    FaultFlush = 21,
    ReadbackWait = 22,
    Protect = 23,
    ProtectLockWait = 24,
    ProtectApiSuccess = 25,
    ProtectApiFailure = 26,
    WriteThroughHold = 27,
    WriteThroughAttempt = 28,
    Submit = 30,
    GpuWait = 31,
    CommandWait = 32,
    PresentWait = 40,
    Present = 41,
    EqueueWait = 50,
    SemaWait = 51,
    EventFlagWait = 52,
    MutexWait = 53,
    CondWait = 54,
    Sleep = 55,
    FileRead = 56,
    CondWoken = 57,
    EqueueWoken = 58,
    GameSubmit = 59,
    GpuEventSent = 60,
    Count = 64,
};

constexpr bool Enabled() {
    return false;
}

inline u64 Now() {
#if defined(__aarch64__) || defined(_M_ARM64)
    u64 v = 0;
    asm volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    return static_cast<u64>(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

inline void Record(Zone, u64, u64, u64 = 0) {}
inline void RecordElapsed(Zone, std::chrono::steady_clock::duration, u64 = 0) {}
inline void Mark(Zone, u64 = 0) {}
inline void FrameShown() {}
inline void NoteTrackedFault(u64, bool) {}
inline void NoteProtectionRequest(u64, u64, bool) {}

class Scope {
public:
    explicit Scope(Zone, u64 = 0) noexcept {}
    ~Scope() noexcept = default;
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

} // namespace RyDiag

#define RYDIAG_CONCAT2(x, y) x##y
#define RYDIAG_CONCAT(x, y) RYDIAG_CONCAT2(x, y)
#define RYDIAG_SCOPE(zone, ...)                                                                    \
    ::RyDiag::Scope RYDIAG_CONCAT(rydiag_scope_, __LINE__) {                                       \
        ::RyDiag::Zone::zone __VA_OPT__(, ) __VA_ARGS__                                            \
    }
