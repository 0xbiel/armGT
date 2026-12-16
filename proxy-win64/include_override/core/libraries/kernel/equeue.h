#pragma once
#include "common/types.h"
#include <bit>
#include <chrono>
#include <string>
#include <string_view>

namespace Core::Loader {
class SymbolsResolver;
}

namespace Libraries::Kernel {

class EqueueInternal;
struct EqueueEvent;

struct OrbisKernelBintime {
    s64 sec;
    s64 frac;
};

using OrbisKernelUseconds = u32;
using OrbisKernelEqueue = s64;

struct OrbisKernelEvent {
    enum Filter : s16 {
        None = 0,
        Read = -1,
        Write = -2,
        Aio = -3,
        Vnode = -4,
        Proc = -5,
        Signal = -6,
        Timer = -7,
        Fs = -9,
        Lio = -10,
        User = -11,
        Polling = -12,
        VideoOut = -13,
        GraphicsCore = -14,
        HrTimer = -15,
    };

    enum Flags : u16 {
        Add = 1u,
        Delete = 2u,
        Enable = 4u,
        Disable = 8u,
        OneShot = 0x10u,
        Clear = 0x20u,
        Receipt = 0x40u,
        Dispatch = 0x80u,
        Flag1 = 0x2000u,
        System = 0xf000u,
    };

    u64 ident = 0;
    Filter filter = Filter::None;
    u16 flags = 0;
    u32 fflags = 0;
    u64 data = 0;
    void* udata = nullptr;
};

struct OrbisVideoOutEventData {
    u64 time : 12;
    u64 count : 4;
    u64 flip_arg : 48;
};

struct EqueueEvent {
    OrbisKernelEvent event{};
    void* data = nullptr;
    std::chrono::steady_clock::time_point time_added{};
    std::chrono::nanoseconds timer_interval{};
    bool is_triggered = false;

    bool IsTriggered() const noexcept { return is_triggered; }
    void Clear() noexcept {
        is_triggered = false;
        event.fflags = 0;
        event.data = 0;
    }
};

class EqueueInternal {
public:
    explicit EqueueInternal(OrbisKernelEqueue handle, std::string_view name)
        : m_handle(handle), m_name(name) {}
    ~EqueueInternal() = default;

    bool AddEvent(EqueueEvent& event);
    bool TriggerEvent(u64 ident, s16 filter, void* trigger_data);
    bool RemoveEvent(u64 id, s16 filter);
    std::string_view GetName() const noexcept { return m_name; }

private:
    OrbisKernelEqueue m_handle{};
    std::string m_name;
};

EqueueInternal* GetEqueue(OrbisKernelEqueue eq);
u64 PS4_SYSV_ABI sceKernelGetEventData(const OrbisKernelEvent* ev);

} // namespace Libraries::Kernel
