// The wheel driver can't handle a refused USB transfer in translated code: every transfer must be accepted and
// must finish exactly once, with or without a wheel.
#include "aot_service_wheel.cpp"

#undef NDEBUG
#include <cassert>

namespace armgt::aot {
static std::vector<int32_t> g_results;
bool register_services(const NamedService*, const NamedService*) { return true; }
bool run_guest_callback(Address, uint64_t transfer) {
    g_results.push_back(reinterpret_cast<UsbTransfer*>(transfer)->status);
    return true;
}
static int32_t submit(UsbTransfer& transfer) {
    ThreadState cpu{};
    cpu.gpr[DI] = reinterpret_cast<uint64_t>(&transfer);
    ServiceCall call{cpu, ""};
    assert(sceUsbdSubmitTransfer(call));
    return int32_t(cpu.gpr[AX]);
}
static void finish_all() {
    const auto limit = std::chrono::steady_clock::now() + milliseconds(500);
    while (!g_pending.empty() && std::chrono::steady_clock::now() < limit) wheel::handle_usb_events(milliseconds(20));
    wheel::handle_usb_events(milliseconds(20));
}
}  // namespace armgt::aot

int main() {
    using namespace armgt::aot;
    auto wheel = std::make_shared<Wheel>();
    UsbDevice device{1, wheel};
    UsbHandle handle{&device};
    uint8_t data[64]{};
    const auto transfer = [&](uint8_t endpoint) {
        UsbTransfer t{};
        t.handle = &handle;
        t.endpoint = endpoint;
        t.buffer = data;
        t.length = sizeof(data);
        t.callback = 1;
        return t;
    };
    for (const uint8_t endpoint : {0x83, 0x03}) {  // No interface at all.
        auto t = transfer(endpoint);
        assert(submit(t) == 0 && g_results.empty());
        finish_all();
        assert(g_results == std::vector<int32_t>{kGone});
        g_results.clear();
    }
    // One interface with an input and an output endpoint.
    wheel->configuration = {9, 4, 2, 0, 2, 3, 0, 0, 0, 7, 5, 0x83, 3, 64, 0, 1, 7, 5, 0x03, 3, 64, 0, 1};
    auto interface = std::make_shared<Interface>();
    interface->number = 2;
    wheel->interfaces.push_back(interface);
    auto read = transfer(0x83);
    interface->inputs.push_back(Bytes(64, 7));
    assert(submit(read) == 0);
    finish_all();
    assert(g_results == std::vector<int32_t>{kCompleted} && read.actual == 64 && data[5] == 7);
    g_results.clear();
    // Unplugged while a read waits, then the driver tries again.
    assert(submit(read) == 0);
    interface->gone = true;
    complete_reads();
    finish_all();
    assert(g_results == std::vector<int32_t>{kGone});
    for (const uint8_t endpoint : {0x83, 0x03}) {
        auto t = transfer(endpoint);
        assert(submit(t) == 0);
        complete_reads();
        finish_all();
    }
    assert((g_results == std::vector<int32_t>{kGone, kGone, kGone}));
    g_results.clear();
    // The queue to the wheel is full.
    interface->gone = false;
    for (int i = 0; i < 64; ++i) assert(interface->send(Bytes(64), nullptr, 64));
    auto write = transfer(0x03);
    assert(submit(write) == 0);
    finish_all();
    assert(g_results == std::vector<int32_t>{kFailed} && g_pending.empty() && g_finished.empty());
    std::puts("Wheel USB transfer checks passed");
}
