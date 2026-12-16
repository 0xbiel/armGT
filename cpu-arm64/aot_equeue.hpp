#pragma once
// Native macOS implementation of PS4 kernel event queues (OrbisKernelEqueue).

#include <cstdint>

namespace armgt::aot {

struct OrbisKernelEvent {
    uint64_t ident = 0;
    int16_t filter = 0;
    uint16_t flags = 0;
    uint32_t fflags = 0;
    uint64_t data = 0;
    void* udata = nullptr;
};
static_assert(sizeof(OrbisKernelEvent) == 32);

namespace EventFilter {
constexpr int16_t None = 0;
constexpr int16_t Read = -1;
constexpr int16_t Write = -2;
constexpr int16_t Aio = -3;
constexpr int16_t Vnode = -4;
constexpr int16_t Proc = -5;
constexpr int16_t Signal = -6;
constexpr int16_t Timer = -7;
constexpr int16_t Fs = -9;
constexpr int16_t Lio = -10;
constexpr int16_t User = -11;
constexpr int16_t Polling = -12;
constexpr int16_t VideoOut = -13;
constexpr int16_t GraphicsCore = -14;
constexpr int16_t HrTimer = -15;
}  // namespace EventFilter

namespace EventFlags {
constexpr uint16_t Add = 0x0001u;
constexpr uint16_t Delete = 0x0002u;
constexpr uint16_t Enable = 0x0004u;
constexpr uint16_t Disable = 0x0008u;
constexpr uint16_t OneShot = 0x0010u;
constexpr uint16_t Clear = 0x0020u;
constexpr uint16_t Receipt = 0x0040u;
constexpr uint16_t Dispatch = 0x0080u;
}  // namespace EventFlags

bool equeue_exists(int64_t eq);
bool equeue_add_event(int64_t eq, uint64_t ident, int16_t filter, uint16_t flags,
                      uint32_t fflags, uint64_t data, void* udata);
bool equeue_remove_event(int64_t eq, uint64_t ident, int16_t filter);
bool equeue_trigger_event(int64_t eq, uint64_t ident, int16_t filter, void* trigger_data);

}  // namespace armgt::aot
