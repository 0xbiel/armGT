// Logitech steering wheels. GT7 brings Logitech's own PS4 driver (logiWheel.prx), which talks to the
// wheel through libScePad's special port and, for TRUEFORCE, through libSceUsbd. Both are provided
// here on top of macOS HID, which needs neither a driver nor administrator rights.
//
// ARMGT_WHEEL=0 turns wheels off. ARMGT_WHEEL_TRACE=1 logs reports. ARMGT_WHEEL_FORCE=0 keeps the wheel still
// but leaves everything else working.

#include "aot_services.hpp"
#include "aot_wheel.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOCFPlugIn.h>
#include <IOKit/hid/IOHIDLib.h>
#include <IOKit/hid/IOHIDManager.h>
#include <IOKit/usb/IOUSBLib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <pthread/qos.h>
#include <string>
#include <thread>
#include <vector>

namespace armgt::aot {
namespace {

using namespace wheel;
using Bytes = std::vector<uint8_t>;
using std::chrono::milliseconds;

const bool g_trace = [] {
    const char* v = std::getenv("ARMGT_WHEEL_TRACE");
    return v && *v && *v != '0';
}();

const bool g_forces = [] {
    const char* v = std::getenv("ARMGT_WHEEL_FORCE");
    return !v || *v != '0';
}();

void trace(const char* what, uint8_t id, const uint8_t* data, size_t size, int status) {
    if (!g_trace) return;
    static std::atomic<int> lines{0};
    if (lines.fetch_add(1) > 20000) return;
    std::string text;
    char hex[4];
    for (size_t i = 0; i < std::min<size_t>(size, 64); ++i) {
        std::snprintf(hex, sizeof(hex), "%02x ", data[i]);
        text += hex;
    }
    std::fprintf(stderr, "[armgt-wheel] %s id=%#x size=%zu status=%#x %s\n", what, id, size, unsigned(status), text.c_str());
}

// Zero force, with the same packet flow.
void make_still(uint8_t id, Bytes& data) {
    if (id == 1 && data.size() >= 10 && data[4] == 1) {
        for (size_t at = 6; at + 1 < data.size(); at += 2)
            if (at < 10 || at >= 12) data[at] = 0, data[at + 1] = 0x80;
    } else if (id != 1) {
        const uint8_t command = id == 0x30 ? data[1] : data[0];
        if (command < 0xf0 && (command & 15) != 3) data.assign(data.size(), 0), data[id == 0x30 ? 1 : 0] = 0xf3, data[0] = id == 0x30 ? 0x30 : 0xf3;
    }
}

// With tracing on: every command on the controller interface that differs from the last, and a summary of
// the TRUEFORCE stream every five seconds.
void record(uint8_t id, const Bytes& data) {
    if (!g_trace) return;
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    if (id != 1) {
        static Bytes last;
        if (data != last) trace("command", id, data.data(), data.size(), 0);
        last = data;
        return;
    }
    if (data.size() < 10 || data[4] != 1) return trace("trueforce", id, data.data(), data.size(), 0);
    static int packets = 0, moving = 0, low = 0, high = 0;
    static size_t largest = 0;
    static auto since = std::chrono::steady_clock::now();
    const int torque = int(data[6] | data[7] << 8) - 0x8000;
    ++packets;
    moving += std::abs(torque) > 16;
    low = std::min(low, torque);
    high = std::max(high, torque);
    largest = std::max(largest, data.size());
    if (const auto now = std::chrono::steady_clock::now(); now - since >= std::chrono::seconds(5)) {
        std::fprintf(stderr, "[armgt-wheel] trueforce %.1f s: packets=%d moving=%d torque=%d..%d largest=%zu bytes\n",
                     std::chrono::duration<double>(now - since).count(), packets, moving, low, high, largest);
        packets = moving = low = high = 0;
        largest = 0;
        since = now;
    }
}

std::string text_property(io_registry_entry_t entry, CFStringRef key) {
    char buffer[256] = "";
    if (CFTypeRef value = IORegistryEntrySearchCFProperty(entry, kIOServicePlane, key, kCFAllocatorDefault,
                                                          kIORegistryIterateRecursively | kIORegistryIterateParents)) {
        if (CFGetTypeID(value) == CFStringGetTypeID())
            CFStringGetCString(static_cast<CFStringRef>(value), buffer, sizeof(buffer), kCFStringEncodingUTF8);
        CFRelease(value);
    }
    return buffer;
}

int number(IOHIDDeviceRef device, CFStringRef key) {
    int value = 0;
    if (auto ref = static_cast<CFNumberRef>(IOHIDDeviceGetProperty(device, key)))
        CFNumberGetValue(ref, kCFNumberIntType, &value);
    return value;
}

// One HID interface of a wheel. Reports go out in order on its own thread: macOS waits for the wheel
// to accept each one, and the game's force feedback thread must not.
struct Interface {
    IOHIDDeviceRef device = nullptr;
    int number = 0;
    int location = 0;
    bool numbered = true;  // Reports start with their ID.
    size_t command_size = 16;  // Without an ID.
    Bytes descriptor;
    std::array<uint8_t, 512> buffer{};
    std::atomic<bool> gone{false};

    std::mutex mutex;
    std::condition_variable wake;
    struct Output {
        Bytes data;
        std::function<void(bool)> done;
    };
    std::deque<Output> outputs;
    std::deque<Bytes> inputs;  // Kept only for the USB interface's reader.
    std::thread sender;

    bool send(Bytes data, std::function<void(bool)> done, size_t limit) {
        {
            std::lock_guard lock(mutex);
            if (gone || outputs.size() >= limit) return false;
            outputs.push_back({std::move(data), std::move(done)});
        }
        wake.notify_one();
        return true;
    }

    void run() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::unique_lock lock(mutex);
        for (;;) {
            wake.wait(lock, [&] { return gone || !outputs.empty(); });
            if (gone) break;
            Output out = std::move(outputs.front());
            outputs.pop_front();
            lock.unlock();
            const uint8_t id = numbered ? out.data[0] : 0;
            record(id, out.data);
            if (!g_forces) make_still(id, out.data);
            const IOReturn status = IOHIDDeviceSetReport(device, kIOHIDReportTypeOutput, id, out.data.data(),
                                                         CFIndex(out.data.size()));
            if (status != kIOReturnSuccess) {
                static std::atomic<int> failures{0};
                if (failures.fetch_add(1) < 5)
                    std::fprintf(stderr, "[armgt-wheel] The wheel refused a command on interface %d: id=%#x size=%zu status=%#x\n",
                                 number, id, out.data.size(), unsigned(status));
                trace("output failed", id, out.data.data(), out.data.size(), status);
            }
            if (out.done) out.done(status == kIOReturnSuccess);
            lock.lock();
        }
        auto left = std::move(outputs);
        lock.unlock();
        for (auto& out : left)
            if (out.done) out.done(false);
    }

    ~Interface() {
        gone = true;
        wake.notify_all();
        if (sender.joinable()) sender.join();
        if (device) CFRelease(device);
    }
};

// The connected wheel: its controller interface and, on the G923, a second one for TRUEFORCE.
struct Wheel {
    uint16_t product = 0;
    int location = 0;
    std::string serial;
    Bytes configuration;       // USB configuration descriptor
    std::array<uint8_t, 18> device_descriptor{};
    std::vector<std::shared_ptr<Interface>> interfaces;
    std::shared_ptr<Interface> controller;
    int max_angle = 900;
    uint8_t capability = 0;
};

std::mutex g_mutex;
std::condition_variable g_changed;
std::shared_ptr<Wheel> g_wheel;
State g_state;
std::atomic<uint32_t> g_input_serial{0};

void complete_reads();

void on_report(void* context, IOReturn status, void*, IOHIDReportType, uint32_t id, uint8_t* data, CFIndex size) {
    auto* interface = static_cast<Interface*>(context);
    if (status != kIOReturnSuccess || size <= 0) return;
    if (g_trace) {
        static std::atomic<uint32_t> count{0};
        if (count.fetch_add(1) % 250 == 0) trace("input", uint8_t(id), data, size_t(size), status);
    }
    bool read_ready = false;
    {
        std::lock_guard lock(g_mutex);
        if (!g_wheel) return;
        if (interface == g_wheel->controller.get()) {
            const std::span report(data, size_t(size));
            if (const auto input = ps4_mode(g_wheel->product) ? parse(report) : parse_pc(report)) {
                if (g_input_serial.fetch_add(1) == 0)
                    std::fprintf(stderr, "[armgt-wheel] The wheel is sending input\n");
                g_state.input = *input;
            }
        } else {
            std::lock_guard queue(interface->mutex);
            if (interface->inputs.size() >= 64) interface->inputs.pop_front();
            interface->inputs.emplace_back(data, data + size);
            read_ready = true;
        }
    }
    if (read_ready) complete_reads();
}

// Copies the USB descriptors of the wheel. Reading them doesn't open the device.
void read_usb_descriptors(Wheel& wheel, io_service_t hid) {
    io_service_t parent = hid;
    IOObjectRetain(parent);
    while (parent && !IOObjectConformsTo(parent, "IOUSBHostDevice")) {
        io_service_t next = 0;
        IORegistryEntryGetParentEntry(parent, kIOServicePlane, &next);
        IOObjectRelease(parent);
        parent = next;
    }
    if (!parent) return;
    IOCFPlugInInterface** plugin = nullptr;
    SInt32 score = 0;
    if (IOCreatePlugInInterfaceForService(parent, kIOUSBDeviceUserClientTypeID, kIOCFPlugInInterfaceID, &plugin, &score) ==
            kIOReturnSuccess && plugin) {
        IOUSBDeviceInterface** usb = nullptr;
        (*plugin)->QueryInterface(plugin, CFUUIDGetUUIDBytes(kIOUSBDeviceInterfaceID), reinterpret_cast<void**>(&usb));
        IODestroyPlugInInterface(plugin);
        if (usb) {
            IOUSBConfigurationDescriptorPtr config = nullptr;
            if ((*usb)->GetConfigurationDescriptorPtr(usb, 0, &config) == kIOReturnSuccess && config) {
                const auto* bytes = reinterpret_cast<const uint8_t*>(config);
                wheel.configuration.assign(bytes, bytes + (bytes[2] | bytes[3] << 8));
            }
            const uint16_t ps4 = ps4_mode(wheel.product) ? wheel.product : wheel.product == kG29Pc ? kG29 : kG923;
            UInt16 release = 0;
            UInt8 manufacturer = 0, product = 0, serial = 0;
            (*usb)->GetDeviceReleaseNumber(usb, &release);
            (*usb)->USBGetManufacturerStringIndex(usb, &manufacturer);
            (*usb)->USBGetProductStringIndex(usb, &product);
            (*usb)->USBGetSerialNumberStringIndex(usb, &serial);
            wheel.device_descriptor = {18, 1, 0, 2, 0, 0, 0, 64, uint8_t(kLogitech), uint8_t(kLogitech >> 8),
                                       uint8_t(ps4), uint8_t(ps4 >> 8), uint8_t(release),
                                       uint8_t(release >> 8), manufacturer, product, serial, 1};
            (*usb)->Release(usb);
        }
    }
    IOObjectRelease(parent);
}

void on_attach(void*, IOReturn, void*, IOHIDDeviceRef device) {
    const auto product = uint16_t(number(device, CFSTR(kIOHIDProductIDKey)));
    if (!ps4_mode(product) && !pc_mode(product)) return;
    const IOReturn opened = IOHIDDeviceOpen(device, kIOHIDOptionsTypeNone);
    if (opened != kIOReturnSuccess) {
        std::fprintf(stderr, "[armgt-wheel] Cannot open the %s: %#x\n", name(product), unsigned(opened));
        return;
    }
    auto interface = std::make_shared<Interface>();
    interface->device = device;
    CFRetain(device);
    interface->location = number(device, CFSTR(kIOHIDLocationIDKey));
    const io_service_t service = IOHIDDeviceGetService(device);
    if (CFTypeRef value = IORegistryEntrySearchCFProperty(service, kIOServicePlane, CFSTR("bInterfaceNumber"), kCFAllocatorDefault,
                                                          kIORegistryIterateRecursively | kIORegistryIterateParents)) {
        if (CFGetTypeID(value) == CFNumberGetTypeID())
            CFNumberGetValue(static_cast<CFNumberRef>(value), kCFNumberIntType, &interface->number);
        CFRelease(value);
    }
    if (auto data = static_cast<CFDataRef>(IOHIDDeviceGetProperty(device, CFSTR(kIOHIDReportDescriptorKey))))
        interface->descriptor.assign(CFDataGetBytePtr(data), CFDataGetBytePtr(data) + CFDataGetLength(data));
    interface->sender = std::thread([raw = interface.get()] { raw->run(); });
    const int page = number(device, CFSTR(kIOHIDPrimaryUsagePageKey)), usage = number(device, CFSTR(kIOHIDPrimaryUsageKey));
    const bool controller = page == kHIDPage_GenericDesktop;
    interface->numbered = !controller || ps4_mode(product);
    const int output_size = number(device, CFSTR(kIOHIDMaxOutputReportSizeKey));
    interface->command_size = pc_command_size(product, output_size);
    std::fprintf(stderr, "[armgt-wheel] %s interface %d: usage %#x/%#x, %zu-byte descriptor, %d-byte output%s\n", name(product), interface->number,
                 unsigned(page), unsigned(usage), interface->descriptor.size(), output_size, controller ? " (controller)" : "");
    trace("descriptor", uint8_t(interface->number), interface->descriptor.data(), interface->descriptor.size(), 0);

    std::shared_ptr<Wheel> wheel;
    {
        std::lock_guard lock(g_mutex);
        if (g_wheel && g_wheel->location != interface->location) return;  // One wheel at a time.
        wheel = g_wheel;
    }
    if (!wheel) {
        wheel = std::make_shared<Wheel>();
        wheel->product = product;
        wheel->location = interface->location;
        wheel->serial = text_property(service, CFSTR("USB Serial Number"));
        read_usb_descriptors(*wheel, service);
    }
    if (controller && ps4_mode(product)) {
        // Controllers for the PS4 describe themselves in feature report 3.
        uint8_t about[64] = {3};
        CFIndex size = sizeof(about);
        const IOReturn status = IOHIDDeviceGetReport(device, kIOHIDReportTypeFeature, 3, about, &size);
        trace("about", 3, about, status ? 0 : size_t(size), status);
        if (status == kIOReturnSuccess && size > 6 && about[5] == 6) wheel->capability = about[4];
    }
    {
        std::lock_guard lock(g_mutex);
        g_wheel = wheel;
        wheel->interfaces.push_back(interface);
        if (controller && !wheel->controller) {
            wheel->controller = interface;
            g_state.connected = true;
            ++g_state.connections;
            g_state.vendor = kLogitech;
            g_state.product = ps4_mode(product) ? product : product == kG29Pc ? kG29 : kG923;
            g_state.input = {};
            g_state.input.unique = {0, 0x80, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
            g_input_serial = 0;
            std::fprintf(stderr, "[armgt-wheel] %s connected in %s mode\n", name(product), ps4_mode(product) ? "PS4" : "PC");
        }
    }
    IOHIDDeviceRegisterInputReportCallback(device, interface->buffer.data(), CFIndex(interface->buffer.size()), on_report,
                                           interface.get());
    g_changed.notify_all();
}

void on_detach(void*, IOReturn, void*, IOHIDDeviceRef device) {
    std::shared_ptr<Interface> removed;
    {
        std::lock_guard lock(g_mutex);
        if (!g_wheel) return;
        auto& all = g_wheel->interfaces;
        const auto it = std::find_if(all.begin(), all.end(), [&](const auto& i) { return i->device == device; });
        if (it == all.end()) return;
        removed = *it;
        removed->gone = true;
        if (removed == g_wheel->controller) {
            g_wheel->controller = nullptr;
            g_state.connected = false;
            std::fprintf(stderr, "[armgt-wheel] %s disconnected\n", name(g_wheel->product));
        }
        // Handles held by the game keep the old wheel alive; a reconnected one is a new device.
        auto left = std::make_shared<Wheel>(*g_wheel);
        std::erase(left->interfaces, removed);
        g_wheel = left->interfaces.empty() ? nullptr : left;
    }
    removed->wake.notify_all();
    complete_reads();
    // Reports stop before the interface can be freed.
    IOHIDDeviceRegisterInputReportCallback(device, removed->buffer.data(), CFIndex(removed->buffer.size()), nullptr, nullptr);
}

// Finds wheels from the first time the game asks for one.
void start_host() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* setting = std::getenv("ARMGT_WHEEL");
        if (setting && *setting == '0') return;
        if (const char* server = std::getenv("ARMGT_SERVER_DIR"); server && *server) return;
        std::thread([] {
            pthread_setname_np("armgt-wheel");
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            IOHIDManagerRef manager = IOHIDManagerCreate(kCFAllocatorDefault, kIOHIDOptionsTypeNone);
            int vendor = kLogitech;
            CFNumberRef value = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &vendor);
            const void* keys[] = {CFSTR(kIOHIDVendorIDKey)};
            const void* values[] = {value};
            CFDictionaryRef match = CFDictionaryCreate(kCFAllocatorDefault, keys, values, 1, &kCFTypeDictionaryKeyCallBacks,
                                                       &kCFTypeDictionaryValueCallBacks);
            IOHIDManagerSetDeviceMatching(manager, match);
            IOHIDManagerRegisterDeviceMatchingCallback(manager, on_attach, nullptr);
            IOHIDManagerRegisterDeviceRemovalCallback(manager, on_detach, nullptr);
            // Devices are opened one by one, so other Logitech devices are left alone.
            IOHIDManagerScheduleWithRunLoop(manager, CFRunLoopGetCurrent(), kCFRunLoopDefaultMode);
            CFRunLoopRun();
        }).detach();
    });
}

// ---- libSceUsbd -------------------------------------------------------------------------------
// The PS4 library is libusb 1.0 under other names, and so are its structures.

constexpr int32_t kUsbIo = int32_t(0x80240001), kUsbInvalid = int32_t(0x80240002), kUsbNoDevice = int32_t(0x80240004),
                  kUsbNotFound = int32_t(0x80240005), kUsbBusy = int32_t(0x80240006), kUsbUnsupported = int32_t(0x8024000c);

struct UsbEndpoint {
    uint8_t length, type, address, attributes;
    uint16_t max_packet;
    uint8_t interval, refresh, synch;
    uint8_t pad[7];
    const uint8_t* extra;
    int32_t extra_length;
    int32_t pad2;
};
struct UsbInterfaceDescriptor {
    uint8_t length, type, number, alternate, endpoints, klass, subclass, protocol, string;
    uint8_t pad[7];
    const UsbEndpoint* endpoint;
    const uint8_t* extra;
    int32_t extra_length;
    int32_t pad2;
};
struct UsbInterface {
    const UsbInterfaceDescriptor* alternates;
    int32_t count;
    int32_t pad;
};
struct UsbConfiguration {
    uint8_t length, type;
    uint16_t total;
    uint8_t interfaces, value, string, attributes, power;
    uint8_t pad[7];
    const UsbInterface* interface;
    const uint8_t* extra;
    int32_t extra_length;
    int32_t pad2;
};
static_assert(offsetof(UsbEndpoint, extra) == 16 && sizeof(UsbEndpoint) == 32);
static_assert(offsetof(UsbInterfaceDescriptor, endpoint) == 16 && offsetof(UsbInterfaceDescriptor, extra_length) == 32);
static_assert(sizeof(UsbInterface) == 16 && offsetof(UsbConfiguration, interface) == 16);

struct UsbTransfer {
    void* handle;
    uint8_t flags, endpoint, type;
    uint8_t pad;
    uint32_t timeout;
    int32_t status, length, actual;
    int32_t pad2;
    Address callback;
    uint64_t user;
    uint8_t* buffer;
    int32_t packets;
    int32_t pad3;
};
static_assert(offsetof(UsbTransfer, timeout) == 12 && offsetof(UsbTransfer, callback) == 32 &&
              offsetof(UsbTransfer, buffer) == 48 && sizeof(UsbTransfer) == 64);
constexpr int32_t kCompleted = 0, kFailed = 1, kTimedOut = 2, kCancelled = 3, kGone = 5;

struct UsbDevice {
    std::atomic<int> references{1};
    std::shared_ptr<Wheel> wheel;
};
struct UsbHandle {
    UsbDevice* device;
};

void unref(UsbDevice* device) {
    if (device && device->references.fetch_sub(1) == 1) delete device;
}

struct Pending {
    UsbTransfer* transfer;
    std::shared_ptr<Interface> interface;
    bool input;
    std::chrono::steady_clock::time_point deadline;
    int32_t late = kTimedOut;  // The status at the deadline.
};
std::mutex g_usb_mutex;
std::condition_variable g_usb_ready;
std::vector<Pending> g_pending;
std::deque<UsbTransfer*> g_finished;  // Their callbacks run in sceUsbdHandleEvents, on the game's thread.

// g_usb_mutex is held.
void finish(UsbTransfer* transfer, int32_t status, int32_t actual) {
    const auto it = std::find_if(g_pending.begin(), g_pending.end(), [&](const Pending& p) { return p.transfer == transfer; });
    if (it == g_pending.end()) return;  // Already cancelled or timed out.
    g_pending.erase(it);
    transfer->status = status;
    transfer->actual = actual;
    g_finished.push_back(transfer);
    g_usb_ready.notify_all();
}

void complete_reads() {
    std::lock_guard lock(g_usb_mutex);
    for (auto waiting = g_pending; const auto& p : waiting) {
        if (p.late != kTimedOut) continue;
        if (p.interface->gone) {
            finish(p.transfer, kGone, 0);
        } else if (p.input) {
            Bytes report;
            {
                std::lock_guard queue(p.interface->mutex);
                if (p.interface->inputs.empty()) continue;
                report = std::move(p.interface->inputs.front());
                p.interface->inputs.pop_front();
            }
            const size_t size = std::min(report.size(), size_t(std::max(p.transfer->length, 0)));
            std::memcpy(p.transfer->buffer, report.data(), size);
            finish(p.transfer, kCompleted, int32_t(size));
        }
    }
}

std::shared_ptr<Interface> interface_with_endpoint(const Wheel& wheel, uint8_t endpoint) {
    int current = -1;
    for (size_t at = 0; at + 2 <= wheel.configuration.size() && wheel.configuration[at]; at += wheel.configuration[at]) {
        const uint8_t* d = &wheel.configuration[at];
        if (d[1] == 4) current = d[2];
        if (d[1] == 5 && d[2] == endpoint)
            for (const auto& i : wheel.interfaces)
                if (i->number == current) return i;
    }
    return nullptr;
}

ARMGT_SERVICE(sceUsbdGetDeviceList) {
    auto*** list = call.pointer<UsbDevice**>(0);
    if (!list) { call.status(kUsbInvalid); return true; }
    std::shared_ptr<Wheel> wheel;
    {
        std::lock_guard lock(g_mutex);
        // Without the serial number and descriptors, the driver can't match this to the controller.
        if (g_wheel && g_wheel->interfaces.size() > 1 && !g_wheel->configuration.empty()) wheel = g_wheel;
    }
    auto** entries = static_cast<UsbDevice**>(std::calloc(2, sizeof(UsbDevice*)));
    if (wheel) entries[0] = new UsbDevice{1, wheel};
    *list = entries;
    call.result(wheel ? 1 : 0);
    return true;
}
ARMGT_SERVICE(sceUsbdFreeDeviceList) {
    auto** list = call.pointer<UsbDevice*>(0);
    if (list && call.i32(1)) for (auto** d = list; *d; ++d) unref(*d);
    std::free(list);
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceUsbdRefDevice) {
    auto* device = call.pointer<UsbDevice>(0);
    if (device) ++device->references;
    call.result(reinterpret_cast<uint64_t>(device));
    return true;
}
ARMGT_SERVICE(sceUsbdUnrefDevice) { unref(call.pointer<UsbDevice>(0)); call.result(0); return true; }
ARMGT_SERVICE(sceUsbdGetDeviceDescriptor) {
    auto* device = call.pointer<UsbDevice>(0);
    auto* out = call.pointer<uint8_t>(1);
    if (!device || !out) { call.status(kUsbInvalid); return true; }
    std::memcpy(out, device->wheel->device_descriptor.data(), device->wheel->device_descriptor.size());
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceUsbdGetBusNumber) { call.result(1); return true; }
ARMGT_SERVICE(sceUsbdGetDeviceAddress) { call.result(1); return true; }

ARMGT_SERVICE(sceUsbdGetActiveConfigDescriptor) {
    auto* device = call.pointer<UsbDevice>(0);
    auto** out = call.pointer<UsbConfiguration*>(1);
    if (!device || !out) { call.status(kUsbInvalid); return true; }
    const Bytes& raw = device->wheel->configuration;
    if (raw.size() < 9) { call.status(kUsbNotFound); return true; }
    // One block holds the raw bytes and the libusb view of them, so one free releases it.
    struct Block {
        UsbConfiguration config{};
        UsbInterface interfaces[16]{};
        UsbInterfaceDescriptor alternates[16]{};
        UsbEndpoint endpoints[32]{};
        uint8_t raw[1024]{};
    };
    auto* block = new (std::calloc(1, sizeof(Block))) Block;
    const size_t size = std::min(raw.size(), sizeof(block->raw));
    std::memcpy(block->raw, raw.data(), size);
    std::memcpy(&block->config, raw.data(), 9);
    block->config.interface = block->interfaces;
    int alternates = 0, endpoints = 0, interfaces = 0;
    UsbInterfaceDescriptor* current = nullptr;
    UsbEndpoint* endpoint = nullptr;
    for (size_t at = 9; at + 2 <= size;) {
        const uint8_t* d = block->raw + at;
        if (d[0] < 2 || at + d[0] > size) break;
        if (d[1] == 4 && d[0] >= 9) {
            endpoint = nullptr;
            if (alternates == 16) break;
            current = &block->alternates[alternates++];
            std::memcpy(current, d, 9);
            current->endpoint = &block->endpoints[endpoints];
            if (d[3] == 0) block->interfaces[interfaces++].alternates = current;
            if (interfaces) ++block->interfaces[interfaces - 1].count;
        } else if (d[1] == 5 && d[0] >= 7 && current) {
            if (endpoints == 32) break;
            endpoint = &block->endpoints[endpoints++];
            std::memcpy(endpoint, d, std::min<size_t>(d[0], 9));
        } else if (endpoint) {
            if (!endpoint->extra) endpoint->extra = d;
            endpoint->extra_length += d[0];
        } else if (current) {
            if (!current->extra) current->extra = d;
            current->extra_length += d[0];
        }
        at += d[0];
    }
    block->config.interfaces = uint8_t(interfaces);
    *out = &block->config;
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceUsbdGetConfigDescriptor) {
    if (call.arg(1)) { call.status(kUsbNotFound); return true; }
    call.cpu.gpr[SI] = call.arg(2);
    return sceUsbdGetActiveConfigDescriptor(call);
}
ARMGT_SERVICE(sceUsbdFreeConfigDescriptor) { std::free(call.pointer<void>(0)); call.result(0); return true; }

ARMGT_SERVICE(sceUsbdOpen) {
    auto* device = call.pointer<UsbDevice>(0);
    auto** out = call.pointer<UsbHandle*>(1);
    if (!device || !out) { call.status(kUsbInvalid); return true; }
    ++device->references;
    *out = new UsbHandle{device};
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceUsbdClose) {
    if (auto* handle = call.pointer<UsbHandle>(0)) {
        unref(handle->device);
        delete handle;
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceUsbdCheckConnected) {
    const auto* handle = call.pointer<UsbHandle>(0);
    bool here = false;
    if (handle) for (const auto& i : handle->device->wheel->interfaces) here |= !i->gone;
    call.status(here ? 0 : kUsbNoDevice);
    return true;
}
// macOS shares HID interfaces, so there is nothing to claim or detach.
ARMGT_SERVICE(sceUsbdClaimInterface) { call.result(0); return true; }
ARMGT_SERVICE(sceUsbdReleaseInterface) { call.result(0); return true; }
ARMGT_SERVICE(sceUsbdKernelDriverActive) { call.result(0); return true; }
ARMGT_SERVICE(sceUsbdAttachKernelDriver) { call.result(0); return true; }
ARMGT_SERVICE(sceUsbdSetConfiguration) { call.result(0); return true; }
ARMGT_SERVICE(sceUsbdResetDevice) { call.result(0); return true; }
ARMGT_SERVICE(sceUsbdExit) { call.result(0); return true; }

ARMGT_SERVICE(sceUsbdGetStringDescriptor) {
    const auto* handle = call.pointer<UsbHandle>(0);
    auto* out = call.pointer<uint8_t>(3);
    const int length = call.i32(4);
    if (!handle || !out || length < 2) { call.status(kUsbInvalid); return true; }
    const Wheel& wheel = *handle->device->wheel;
    const auto index = uint8_t(call.arg(1));
    const std::string text = index == wheel.device_descriptor[16] ? wheel.serial
                           : index == wheel.device_descriptor[15] ? name(wheel.product) : "Logitech";
    Bytes data{0, 3};
    for (const char c : text) data.insert(data.end(), {uint8_t(c), 0});
    data[0] = uint8_t(std::min<size_t>(data.size(), 254));
    const int size = std::min<int>(int(data[0]), length);
    std::memcpy(out, data.data(), size_t(size));
    call.status(size);
    return true;
}

ARMGT_SERVICE(sceUsbdControlTransfer) {
    const auto* handle = call.pointer<UsbHandle>(0);
    const auto type = uint8_t(call.arg(1)), request = uint8_t(call.arg(2));
    const auto value = uint16_t(call.arg(3)), index = uint16_t(call.arg(4));
    auto* data = call.pointer<uint8_t>(5);
    const auto length = uint16_t(call.arg(6));
    if (!handle) { call.status(kUsbInvalid); return true; }
    std::shared_ptr<Interface> interface;
    for (const auto& i : handle->device->wheel->interfaces) if (i->number == index) interface = i;
    if (!interface || interface->gone) { call.status(kUsbNoDevice); return true; }
    if (type == 0x81 && request == 6 && value == 0x2200) {  // HID report descriptor
        const size_t size = std::min<size_t>(interface->descriptor.size(), length);
        std::memcpy(data, interface->descriptor.data(), size);
        call.result(size);
        return true;
    }
    const auto kind = IOHIDReportType((value >> 8) - 1);
    const auto id = uint8_t(value);
    if ((type == 0xa1 && request == 1) || (type == 0x21 && request == 9)) {  // Get_Report and Set_Report
        CFIndex size = length;
        const IOReturn status = type == 0xa1 ? IOHIDDeviceGetReport(interface->device, kind, id, data, &size)
                                             : IOHIDDeviceSetReport(interface->device, kind, id, data, size);
        trace(type == 0xa1 ? "get" : "set", id, data, size_t(size), status);
        call.status(status == kIOReturnSuccess ? int32_t(size) : kUsbIo);
        return true;
    }
    call.status(kUsbUnsupported);
    return true;
}

ARMGT_SERVICE(sceUsbdAllocTransfer) {
    call.result(reinterpret_cast<uint64_t>(std::calloc(1, sizeof(UsbTransfer) + 16 * size_t(std::max(call.i32(0), 0)))));
    return true;
}
ARMGT_SERVICE(sceUsbdFreeTransfer) {
    auto* transfer = call.pointer<UsbTransfer>(0);
    {
        std::lock_guard lock(g_usb_mutex);
        std::erase_if(g_pending, [&](const Pending& p) { return p.transfer == transfer; });
        std::erase(g_finished, transfer);
    }
    std::free(transfer);
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceUsbdFillInterruptTransfer) {
    auto* t = call.pointer<UsbTransfer>(0);
    if (!t) { call.result(0); return true; }
    t->handle = call.pointer<void>(1);
    t->endpoint = uint8_t(call.arg(2));
    t->type = 3;
    t->buffer = call.pointer<uint8_t>(3);
    t->length = call.i32(4);
    t->callback = call.arg(5);
    t->user = call.arg(6);
    t->timeout = uint32_t(call.arg(7));
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceUsbdSubmitTransfer) {
    auto* t = call.pointer<UsbTransfer>(0);
    if (!t || !t->handle || !t->buffer || t->length <= 0) { call.status(kUsbInvalid); return true; }
    auto interface = interface_with_endpoint(*static_cast<UsbHandle*>(t->handle)->device->wheel, t->endpoint);
    const bool input = t->endpoint & 0x80;
    // The driver answers a refused transfer with a C++ exception that it catches itself, which translated code
    // can't do. Accept every transfer, and report a missing wheel as its result a little later.
    const auto refuse = [t](int32_t status) {
        std::lock_guard lock(g_usb_mutex);
        std::erase_if(g_pending, [&](const Pending& p) { return p.transfer == t; });
        g_pending.push_back({t, nullptr, false, std::chrono::steady_clock::now() + milliseconds(10), status});
        g_usb_ready.notify_all();
    };
    if (!interface || interface->gone) { refuse(kGone); call.result(0); return true; }
    {
        std::lock_guard lock(g_usb_mutex);
        if (std::any_of(g_pending.begin(), g_pending.end(), [&](const Pending& p) { return p.transfer == t; })) {
            call.status(kUsbBusy);
            return true;
        }
        const auto now = std::chrono::steady_clock::now();
        g_pending.push_back({t, interface, input, t->timeout ? now + milliseconds(t->timeout) : now + std::chrono::hours(24)});
    }
    if (input) {
        complete_reads();
    } else {
        const auto done = [t](bool ok) {
            std::lock_guard lock(g_usb_mutex);
            // A freed or cancelled transfer is no longer pending.
            const bool pending = std::any_of(g_pending.begin(), g_pending.end(), [&](const Pending& p) { return p.transfer == t; });
            if (pending) finish(t, ok ? kCompleted : kFailed, ok ? t->length : 0);
        };
        if (!interface->send(Bytes(t->buffer, t->buffer + t->length), done, 64)) refuse(interface->gone ? kGone : kFailed);
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceUsbdCancelTransfer) {
    auto* transfer = call.pointer<UsbTransfer>(0);
    std::lock_guard lock(g_usb_mutex);
    const bool pending = std::any_of(g_pending.begin(), g_pending.end(), [&](const Pending& p) { return p.transfer == transfer; });
    if (pending) finish(transfer, kCancelled, 0);
    call.status(pending ? 0 : kUsbNotFound);
    return true;
}
ARMGT_SERVICE(sceUsbdEventHandlingOk) { call.result(1); return true; }

}  // namespace

namespace wheel {

// Test hook: ARMGT_WHEEL_SCRIPT names a file with a 12-byte PC mode report in hex, used instead of the wheel's own.
static void read_script() {
    static const char* path = std::getenv("ARMGT_WHEEL_SCRIPT");
    if (!path || !*path) return;
    static std::mutex mutex;
    static auto next = std::chrono::steady_clock::now();
    std::lock_guard lock(mutex);
    if (std::chrono::steady_clock::now() < next) return;
    next = std::chrono::steady_clock::now() + milliseconds(5);
    std::FILE* file = std::fopen(path, "r");
    if (!file) return;
    std::array<uint8_t, 12> report{};
    size_t count = 0;
    for (unsigned byte; count < report.size() && std::fscanf(file, "%x", &byte) == 1;) report[count++] = uint8_t(byte);
    std::fclose(file);
    if (count != report.size()) return;
    std::lock_guard state_lock(g_mutex);
    if (const auto input = parse_pc(report)) g_state.input = *input;
}

State state() {
    start_host();
    read_script();
    std::lock_guard lock(g_mutex);
    return g_state;
}

bool wait_connected(int ms) {
    start_host();
    std::unique_lock lock(g_mutex);
    return g_changed.wait_for(lock, milliseconds(ms), [] { return g_state.connected; });
}

int max_angle() {
    std::lock_guard lock(g_mutex);
    return g_wheel ? g_wheel->max_angle : 900;
}

uint8_t capability() {
    std::lock_guard lock(g_mutex);
    return g_wheel ? g_wheel->capability : 0;
}

static std::shared_ptr<Interface> controller() {
    std::lock_guard lock(g_mutex);
    return g_wheel ? g_wheel->controller : nullptr;
}

int32_t output_report(uint8_t id, const uint8_t* data, size_t size) {
    const auto target = controller();
    if (!target) return int32_t(0x80920007);  // not connected
    if (!data || !size || size > 64) return int32_t(0x80920102);
    Bytes report(data, data + size);
    if (report[0] != id) report.insert(report.begin(), id);
    if (!target->numbered) {
        // In PC mode the wheel takes the same commands without the PS4's report around them.
        if (id != 0x30) return 0;
        report.erase(report.begin());
        report.resize(target->command_size);
    }
    return target->send(std::move(report), nullptr, 4) ? 0 : int32_t(0x80920105);  // send again
}

int32_t feature_report(uint8_t id, uint8_t* data, size_t size, bool set) {
    const auto target = controller();
    if (!target) return int32_t(0x80920007);
    if (!data || !size) return int32_t(0x80920102);
    CFIndex length = CFIndex(size);
    if (!set) data[0] = id;
    if (!target->numbered) {
        if (set || id != 0x31) return int32_t(0x80920104);
        // The PS4 mode's report 0x31 is the USB serial number, which pairs the two interfaces.
        std::string serial;
        {
            std::lock_guard lock(g_mutex);
            if (g_wheel) serial = g_wheel->serial;
        }
        std::memset(data + 1, 0, size - 1);
        for (size_t i = 0; i < serial.size() && 2 * i + 4 < size; ++i) data[1 + 2 * i] = uint8_t(serial[i]);
        return 0;
    }
    const IOReturn status = set ? IOHIDDeviceSetReport(target->device, kIOHIDReportTypeFeature, id, data, length)
                                : IOHIDDeviceGetReport(target->device, kIOHIDReportTypeFeature, id, data, &length);
    trace(set ? "feature set" : "feature", id, data, status ? 0 : size_t(length), status);
    return status == kIOReturnSuccess ? 0 : int32_t(0x80920104);
}

// Runs finished transfers' callbacks. Returns false when nothing happened within the timeout.
bool handle_usb_events(std::chrono::microseconds timeout) {
    std::unique_lock lock(g_usb_mutex);
    const auto now = std::chrono::steady_clock::now();
    auto until = now + timeout;
    for (const auto& p : g_pending) until = std::min(until, std::max(now, p.deadline));
    g_usb_ready.wait_until(lock, until, [] { return !g_finished.empty(); });
    for (auto waiting = g_pending; const auto& p : waiting)
        if (p.deadline <= std::chrono::steady_clock::now()) finish(p.transfer, p.late, 0);
    bool any = false;
    while (!g_finished.empty()) {
        auto* transfer = g_finished.front();
        g_finished.pop_front();
        const Address callback = transfer->callback;
        lock.unlock();
        if (callback) run_guest_callback(callback, reinterpret_cast<uint64_t>(transfer));
        any = true;
        lock.lock();
    }
    return any;
}

}  // namespace wheel

namespace {
const NamedService services[] = {
#define S(name) {#name, name},
    S(sceUsbdGetDeviceList) S(sceUsbdFreeDeviceList) S(sceUsbdRefDevice) S(sceUsbdUnrefDevice)
    S(sceUsbdGetDeviceDescriptor) S(sceUsbdGetBusNumber) S(sceUsbdGetDeviceAddress)
    S(sceUsbdGetActiveConfigDescriptor) S(sceUsbdGetConfigDescriptor) S(sceUsbdFreeConfigDescriptor)
    S(sceUsbdOpen) S(sceUsbdClose) S(sceUsbdCheckConnected) S(sceUsbdClaimInterface) S(sceUsbdReleaseInterface)
    S(sceUsbdKernelDriverActive) S(sceUsbdAttachKernelDriver) S(sceUsbdSetConfiguration) S(sceUsbdResetDevice)
    S(sceUsbdExit) S(sceUsbdGetStringDescriptor) S(sceUsbdControlTransfer) S(sceUsbdAllocTransfer)
    S(sceUsbdFreeTransfer) S(sceUsbdFillInterruptTransfer) S(sceUsbdSubmitTransfer) S(sceUsbdCancelTransfer)
    S(sceUsbdEventHandlingOk)
#undef S
};
const bool registered = register_services(std::begin(services), std::end(services));
}  // namespace
}  // namespace armgt::aot
