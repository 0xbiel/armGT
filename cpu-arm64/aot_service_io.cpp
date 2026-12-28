// Native macOS implementations of PS4 Pad, AudioOut, Audio3d, SystemService,
// Rtc, Zlib (via macOS libz), Fiber, and peripheral/streaming system services.

#include "aot_server.hpp"
#include "aot_services.hpp"
#include "aot_wheel.hpp"
#include "aot_direct_output.hpp"
#include "aot_audio_pacing.hpp"
#include "native_direct_memory.hpp"
#include "armgt/protocol.hpp"

#include <zlib.h>
#include <AudioToolbox/AudioToolbox.h>
#include <pthread/qos.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#include "stb_image.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iterator>
#include <mutex>
#include <queue>
#include <array>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>
#include <cstdlib>
#include "aot_local_players.hpp"
#include "aot_ime.hpp"
#include "aot_image_encode.hpp"

namespace armgt::aot {

// Provided by aot_service_graphics.cpp (from armgt-daemon reverse ring).
armgt::PadInput latest_pad_input(bool second);
std::optional<armgt::PadMotion> latest_pad_motion();
// Controller output, applied by armgt-daemon to the host controller.
void set_pad_vibration(uint8_t large_motor, uint8_t small_motor);
void set_pad_light_bar(std::optional<std::array<uint8_t, 3>> rgb);
void reset_pad_orientation();

namespace {

// --- Memory helpers exposed as services ---
ARMGT_SERVICE(sceKernelMapFlexibleMemory) {
    auto* dmem = active_direct_memory();
    if (!dmem) { call.status(kernel_error(ENOMEM)); return true; }
    int err = dmem->map_flexible(call.pointer<uint64_t>(0), call.arg(1),
                                 static_cast<unsigned>(call.arg(2)),
                                 static_cast<unsigned>(call.arg(3)));
    call.status(err ? kernel_error(err) : 0);
    return true;
}

ARMGT_SERVICE(sceKernelMapNamedFlexibleMemory) {
    auto* dmem = active_direct_memory();
    if (!dmem) { call.status(kernel_error(ENOMEM)); return true; }
    int err = dmem->map_flexible(call.pointer<uint64_t>(0), call.arg(1),
                                 static_cast<unsigned>(call.arg(2)),
                                 static_cast<unsigned>(call.arg(3)));
    call.status(err ? kernel_error(err) : 0);
    return true;
}

ARMGT_SERVICE(sceKernelMprotect) {
    auto* dmem = active_direct_memory();
    if (!dmem) { call.status(kernel_error(EINVAL)); return true; }
    int err = dmem->protect(call.arg(0), call.arg(1), static_cast<unsigned>(call.arg(2)));
    call.status(err ? kernel_error(err) : 0);
    return true;
}

ARMGT_SERVICE(sceKernelMtypeprotect) {
    auto* dmem = active_direct_memory();
    if (!dmem) { call.status(kernel_error(EINVAL)); return true; }
    int err = dmem->protect(call.arg(0), call.arg(1), static_cast<unsigned>(call.arg(3)));
    call.status(err ? kernel_error(err) : 0);
    return true;
}

struct OrbisVirtualQueryInfo {
    uint64_t start;
    uint64_t end;
    uint64_t offset;
    int32_t protection;
    int32_t memory_type;
    uint8_t flags;
    char name[32];
};
static_assert(sizeof(OrbisVirtualQueryInfo) == 72);

ARMGT_SERVICE(sceKernelVirtualQuery) {
    const uint64_t addr = call.arg(0);
    const int32_t flags = call.i32(1);
    auto* info = call.pointer<OrbisVirtualQueryInfo>(2);
    const uint64_t info_size = call.arg(3);
    if (!info || info_size != sizeof(OrbisVirtualQueryInfo)) {
        call.status(kernel_error(EINVAL));
        return true;
    }
    std::memset(info, 0, sizeof(*info));
    auto* dmem = active_direct_memory();
    DirectMemory::VirtualQueryInfo q{};
    if (dmem && dmem->query_virtual(addr, (flags & 1) != 0, q)) {
        info->start = q.start;
        info->end = q.end;
        info->offset = q.offset;
        info->protection = q.protection;
        info->memory_type = q.memory_type;
        info->flags = static_cast<uint8_t>((q.is_flexible ? 1u : 0u) |
                                           (q.is_direct ? 2u : 0u) |
                                           (q.is_committed ? 16u : 0u));
        call.result(0);
        return true;
    }
    call.status(kernel_error(EACCES));
    return true;
}

ARMGT_SERVICE(sceKernelAvailableDirectMemorySize) {
    auto* dmem = active_direct_memory();
    if (!dmem) { call.status(kernel_error(ENOMEM)); return true; }
    const int err = query_guest_direct(*dmem, call.arg(0), call.arg(1), call.arg(2),
                                       call.pointer<uint64_t>(3), call.pointer<uint64_t>(4));
    call.status(err ? kernel_error(err) : 0);
    return true;
}

ARMGT_SERVICE(sceKernelSetVirtualRangeName) { call.result(0); return true; }
ARMGT_SERVICE(sceKernelClearVirtualRangeName) { call.result(0); return true; }

// --- libScePad (wired to armgt-daemon GuestPadInput) ---
struct OrbisPadTouch {
    uint16_t x, y;
    uint8_t id;
    uint8_t reserve[3];
};
struct OrbisPadTouchData {
    uint8_t touchNum;
    uint8_t reserve[3];
    uint32_t time_since_touch_held_down;
    OrbisPadTouch touch[2];
};
struct OrbisPadExtensionUnitData {
    uint32_t extensionUnitId;
    uint8_t reserve[1];
    uint8_t dataLength;
    uint8_t data[10];
};
struct OrbisPadData {
    uint32_t buttons;
    uint8_t lx, ly;
    uint8_t rx, ry;
    uint8_t l2, r2;
    uint8_t padding[2];
    float ox, oy, oz, ow;
    float ax, ay, az;
    float gx, gy, gz;
    OrbisPadTouchData touchData;
    uint8_t connected;
    uint8_t pad_bool[3];
    uint64_t timestamp;
    OrbisPadExtensionUnitData extensionUnitData;
    uint8_t connectedCount;
    uint8_t reserve[2];
    uint8_t deviceUniqueDataLen;
    uint8_t deviceUniqueData[12];
};
static_assert(offsetof(OrbisPadData, connected) == 0x4c && offsetof(OrbisPadData, timestamp) == 0x50 &&
              offsetof(OrbisPadData, connectedCount) == 0x68 && offsetof(OrbisPadData, deviceUniqueData) == 0x6c &&
              sizeof(OrbisPadData) == 0x78);
struct OrbisPadControllerInformation {
    float pixelDensity;
    uint16_t resX, resY;
    uint8_t deadZoneLeft, deadZoneRight;
    uint8_t connectionType;
    uint8_t connectedCount;
    uint8_t connected;
    uint8_t pad0[3];
    int32_t deviceClass;
    uint8_t reserve[8];
};

std::atomic<bool> g_pad_init{false};
std::atomic<int32_t> g_next_pad_handle{1};

// The special port (type 2) is where a PS4 presents steering wheels. Its handles are kWheelPad and up;
// each belongs to a user and accepts the products the game asked for.
constexpr int32_t kWheelPad = 0x100, kWheelPads = 64;
struct WheelPad { bool first_user; uint16_t vendor, first, last; };
std::array<WheelPad, kWheelPads> g_wheel_pads{};
std::atomic<int32_t> g_wheel_pad_count{0};
static bool wheel_pad(int handle) { return handle >= kWheelPad && handle < kWheelPad + kWheelPads; }
static int32_t open_wheel_pad(int user, const uint16_t* filter) {
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    const WheelPad pad{user == 1, filter ? filter[0] : uint16_t(0), filter ? filter[1] : uint16_t(0),
                       filter ? std::max(filter[1], filter[2]) : uint16_t(0xffff)};
    const int32_t count = g_wheel_pad_count.load();
    for (int32_t i = 0; i < count; ++i)
        if (std::memcmp(&g_wheel_pads[size_t(i)], &pad, sizeof(pad)) == 0) return kWheelPad + i;
    if (count == kWheelPads) return int32_t(0x80920008);
    g_wheel_pads[size_t(count)] = pad;
    g_wheel_pad_count.store(count + 1);
    return kWheelPad + count;
}
static wheel::State wheel_state(int handle) {
    auto state = wheel::state();
    const auto& pad = g_wheel_pads[size_t(handle - kWheelPad)];
    // GT7 takes the first of two views of a wheel: a plain one without force feedback, and Logitech's
    // driver, which asks for its vendor. Show the wheel only to the driver once that is running.
    if (!pad.vendor && optional_module_loaded()) state.connected = false;
    if (!pad.first_user || (pad.vendor && pad.vendor != state.vendor) || state.product < pad.first || state.product > pad.last)
        state.connected = false;
    return state;
}
static void fill_wheel_data(OrbisPadData* out, int handle) {
    std::memset(out, 0, sizeof(*out));
    const auto state = wheel_state(handle);
    const auto& in = state.input;
    out->lx = out->ly = out->rx = out->ry = 128;
    out->ow = 1.0f;
    out->connected = state.connected;
    out->connectedCount = state.connections;
    // A wheel at rest sends nothing in PC mode, but its position is still current.
    out->timestamp = active_process_time_us();
    if (!state.connected) return;
    out->buttons = in.buttons;
    out->lx = in.sticks[0];
    out->ly = in.sticks[1];
    out->rx = in.sticks[2];
    out->ry = in.sticks[3];
    out->l2 = in.l2;
    out->r2 = in.r2;
    out->deviceUniqueDataLen = wheel::kUniqueSize;
    std::memcpy(out->deviceUniqueData, in.unique.data(), in.unique.size());
}

static bool second_pad(int handle) { return wheel_pad(handle) || (two_players() && handle == 2); }
static int open_pad(int user) {
    if (!two_players()) return g_next_pad_handle.fetch_add(1);
    // Keep handles 1 and 2 stable across close/reopen and system-user requests.
    if (user == 1 || user == 2) return user;
    return 2 + g_next_pad_handle.fetch_add(1);
}
static void fill_pad_data(OrbisPadData* out, int handle) {
    if (wheel_pad(handle)) return fill_wheel_data(out, handle);
    std::memset(out, 0, sizeof(*out));
    const bool independent = handle == 2 && local_pads() == LocalPads::Independent;
    auto pad = latest_pad_input(independent);
    if (handle == 1) {
        lan::tick();
        if (ime::consume(pad.buttons)) pad = {};
    }
    out->buttons = pad.buttons;
    // Neutral sticks are 128 when pad hasn't received live input yet.
    const bool has_sticks = (pad.sticks[0] | pad.sticks[1] | pad.sticks[2] | pad.sticks[3]) != 0;
    out->lx = has_sticks ? pad.sticks[0] : 128;
    out->ly = has_sticks ? pad.sticks[1] : 128;
    out->rx = has_sticks ? pad.sticks[2] : 128;
    out->ry = has_sticks ? pad.sticks[3] : 128;
    out->l2 = pad.l2;
    out->r2 = pad.r2;
    out->ow = 1.0f;
    out->ay = 0.96f;
    if (const auto motion = independent ? std::nullopt : latest_pad_motion()) {
        out->ox = motion->orientation[0];
        out->oy = motion->orientation[1];
        out->oz = motion->orientation[2];
        out->ow = motion->orientation[3];
        out->ax = motion->acceleration[0];
        out->ay = motion->acceleration[1];
        out->az = motion->acceleration[2];
        out->gx = motion->angular_velocity[0];
        out->gy = motion->angular_velocity[1];
        out->gz = motion->angular_velocity[2];
        // Active contacts fill touch[] from the front, as on a PS4.
        for (const auto& t : motion->touches) {
            if (!t.active) continue;
            auto& dst = out->touchData.touch[out->touchData.touchNum++];
            dst.x = t.x;
            dst.y = t.y;
            dst.id = t.id;
        }
    }
    out->connected = 1;
    out->timestamp = active_process_time_us();
    out->connectedCount = 1;
}

ARMGT_SERVICE(scePadInit) { g_pad_init.store(true); call.result(0); return true; }
ARMGT_SERVICE(scePadOpen) {
    int32_t user_id = call.i32(0);
    int32_t type = call.i32(1);
    if (user_id < 0) { call.status(int32_t(0x80920001)); return true; }
    if (type == 16 && user_id != 255) { call.status(int32_t(0x80920001)); return true; }
    call.status(type == 2 ? open_wheel_pad(user_id, nullptr) : open_pad(user_id));
    return true;
}
ARMGT_SERVICE(scePadOpenExt) {
    if (call.i32(1) == 2) { call.status(open_wheel_pad(call.i32(0), call.pointer<uint16_t>(3))); return true; }
    call.status(open_pad(call.i32(0)));
    return true;
}
ARMGT_SERVICE(scePadClose) { call.result(0); return true; }
ARMGT_SERVICE(scePadGetHandle) { call.status(two_players() && call.i32(0) == 2 ? 2 : 1); return true; }
ARMGT_SERVICE(scePadReadState) {
    auto* data = call.pointer<OrbisPadData>(1);
    if (!data) { call.status(int32_t(0x80920001)); return true; }
    fill_pad_data(data, call.i32(0));
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePadRead) {
    auto* data = call.pointer<OrbisPadData>(1);
    int32_t num = call.i32(2);
    if (!data || num < 1) { call.status(int32_t(0x80920001)); return true; }
    fill_pad_data(data, call.i32(0));
    call.status(1);
    return true;
}
ARMGT_SERVICE(scePadGetControllerInformation) {
    auto* info = call.pointer<OrbisPadControllerInformation>(1);
    if (!info) { call.status(int32_t(0x80920001)); return true; }
    std::memset(info, 0, sizeof(*info));
    info->pixelDensity = 1.0f;
    info->resX = 1920;
    info->resY = 950;
    info->deadZoneLeft = 1;
    info->deadZoneRight = 1;
    info->connectionType = 0;
    info->connectedCount = 1;
    info->connected = 1;
    info->deviceClass = 0;
    if (wheel_pad(call.i32(0))) {
        const auto state = wheel_state(call.i32(0));
        info->connected = state.connected;
        info->connectedCount = state.connections;
        info->deviceClass = state.connected ? 6 : 0;
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePadGetExtControllerInformation) {
    auto* raw = call.pointer<uint8_t>(1);
    if (!raw) { call.status(int32_t(0x80920001)); return true; }
    std::memset(raw, 0, sizeof(OrbisPadControllerInformation) + 16);
    auto* info = reinterpret_cast<OrbisPadControllerInformation*>(raw);
    info->pixelDensity = 1.0f;
    info->resX = 1920;
    info->resY = 950;
    info->deadZoneLeft = 1;
    info->deadZoneRight = 1;
    info->connectedCount = 1;
    info->connected = 1;
    if (wheel_pad(call.i32(0))) {
        const auto state = wheel_state(call.i32(0));
        info->connected = state.connected;
        info->connectedCount = state.connections;
        info->deviceClass = state.connected ? 6 : 0;
        if (state.connected) {
            const uint16_t ids[] = {state.vendor, state.product};
            std::memcpy(raw + 0x1c, ids, sizeof(ids));
            raw[0x20] = wheel::capability();
        }
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePadDeviceClassParseData) {
    const auto* data = call.pointer<OrbisPadData>(1);
    auto* out = call.pointer<wheel::WheelData>(2);
    if (!data || !out) { call.status(int32_t(0x80920001)); return true; }
    *out = {};
    if (!wheel_pad(call.i32(0))) out->device_class = 0;
    else if (data->connected && data->deviceUniqueDataLen == wheel::kUniqueSize) {
        wheel::Unique raw;
        std::memcpy(raw.data(), data->deviceUniqueData, raw.size());
        *out = wheel::decode(raw, wheel::max_angle());
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePadOutputReport) {
    if (!wheel_pad(call.i32(0)) || !wheel_state(call.i32(0)).connected) { call.status(int32_t(0x80920007)); return true; }
    call.status(wheel::output_report(uint8_t(call.arg(1)), call.pointer<uint8_t>(2), size_t(call.arg(3))));
    return true;
}
ARMGT_SERVICE(scePadGetFeatureReport) {
    if (!wheel_pad(call.i32(0)) || !wheel_state(call.i32(0)).connected) { call.status(int32_t(0x80920007)); return true; }
    call.status(wheel::feature_report(uint8_t(call.arg(1)), call.pointer<uint8_t>(2), size_t(call.arg(3)), false));
    return true;
}
ARMGT_SERVICE(scePadSetFeatureReport) {
    if (!wheel_pad(call.i32(0)) || !wheel_state(call.i32(0)).connected) { call.status(int32_t(0x80920007)); return true; }
    call.status(wheel::feature_report(uint8_t(call.arg(1)), call.pointer<uint8_t>(2), size_t(call.arg(3)), true));
    return true;
}
ARMGT_SERVICE(scePadSetTiltCorrectionState) { call.result(0); return true; }
ARMGT_SERVICE(scePadSetAngularVelocityDeadbandState) { call.result(0); return true; }
ARMGT_SERVICE(scePadSetMotionSensorState) { call.result(0); return true; }
struct OrbisPadLightBarParam {
    uint8_t r, g, b;
    uint8_t reserve[1];
};
struct OrbisPadVibrationParam {
    uint8_t largeMotor;
    uint8_t smallMotor;
};
ARMGT_SERVICE(scePadSetLightBar) {
    const auto* p = call.pointer<OrbisPadLightBarParam>(1);
    if (!p) { call.status(int32_t(0x80920001)); return true; }
    if (!second_pad(call.i32(0))) set_pad_light_bar(std::array<uint8_t, 3>{p->r, p->g, p->b});
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePadResetLightBar) { if (!second_pad(call.i32(0))) set_pad_light_bar(std::nullopt); call.result(0); return true; }
ARMGT_SERVICE(scePadResetOrientation) { if (!second_pad(call.i32(0))) reset_pad_orientation(); call.result(0); return true; }
ARMGT_SERVICE(scePadSetVibration) {
    const auto* p = call.pointer<OrbisPadVibrationParam>(1);
    if (!p) { call.status(int32_t(0x80920001)); return true; }
    if (!second_pad(call.i32(0))) set_pad_vibration(p->largeMotor, p->smallMotor);
    call.result(0);
    return true;
}
ARMGT_SERVICE(scePadSetVibrationMode) { call.result(0); return true; }
ARMGT_SERVICE(scePadSetProcessPrivilege) { call.result(0); return true; }
ARMGT_SERVICE(scePadDeviceClassGetExtendedInformation) {
    if (auto* p = call.pointer<uint8_t>(1)) {
        std::memset(p, 0, 20);
        if (wheel_pad(call.i32(0)) && wheel_state(call.i32(0)).connected) {
            const int32_t device_class = 6;
            const auto angle = uint16_t(wheel::max_angle());
            std::memcpy(p, &device_class, sizeof(device_class));
            p[8] = wheel::capability();
            std::memcpy(p + 10, &angle, sizeof(angle));
        }
    }
    call.result(0);
    return true;
}

// --- libSceAudioOut & libSceAudio3d ---
// Ports are paced in wall time (the game uses sceAudioOutOutput's blocking as its audio
// clock). Their samples are converted to 48 kHz stereo float and mixed into one CoreAudio
// output unit. ARMGT_AUDIO=0 keeps the old silent behaviour.
struct AudioPort {
    int32_t handle = 0;
    int32_t type = 0;
    uint32_t frames = 256;
    uint32_t sample_rate = 48000;
    uint8_t channels = 2;
    std::chrono::steady_clock::time_point next_due{};
    bool is_float = false;
    float volume = 1.0f;
};

class HostAudioMixer {
public:
    static HostAudioMixer& Instance() {
        static HostAudioMixer mixer;
        return mixer;
    }
    // Interleaved `channels` samples (1, 2 or 8; s16 or float) -> stereo float, queued per port.
    void Push(int32_t port, const void* samples, uint32_t frames, uint8_t channels, bool is_float, float volume) {
        if (!samples || !frames || !Start()) return;
        std::lock_guard lock(mutex_);
        auto& ring = rings_[port];
        if (ring.data.empty()) ring.data.assign(kRingFrames * 2, 0.0f);
        ring.prime = std::min<size_t>(size_t(frames) * 2, kRingFrames / 2);
        pushed_frames_ += frames;
        if (const auto now = std::chrono::steady_clock::now(); now - last_report_ > std::chrono::seconds(5)) {
            if (last_report_ != std::chrono::steady_clock::time_point{}) {
                const double secs = std::chrono::duration<double>(now - last_report_).count();
                std::fprintf(stderr,
                             "[armgt-audio] last %.1f s: produced %.0f frames/s (%.2fx real time), underruns %llu, "
                             "port %#x queued %zu\n",
                             secs, pushed_frames_ / secs, pushed_frames_ / secs / 48000.0,
                             static_cast<unsigned long long>(underruns_.exchange(0)), unsigned(port), ring.count);
                pushed_frames_ = 0;
            }
            last_report_ = now;
        }
        if (!ring.reported_signal) {
            const size_t n = size_t(frames) * channels;
            const bool signal = is_float
                ? std::any_of(static_cast<const float*>(samples), static_cast<const float*>(samples) + n,
                              [](float v) { return v != 0.0f; })
                : std::any_of(static_cast<const int16_t*>(samples), static_cast<const int16_t*>(samples) + n,
                              [](int16_t v) { return v != 0; });
            if (signal) {
                ring.reported_signal = true;
                std::fprintf(stderr, "[armgt-audio] port %#x: first non-silent buffer (%u frames, %u ch, %s)\n",
                             unsigned(port), frames, unsigned(channels), is_float ? "float" : "s16");
            }
        }
        const auto sample = [&](uint32_t frame, uint32_t ch) -> float {
            const size_t i = size_t(frame) * channels + ch;
            return is_float ? static_cast<const float*>(samples)[i]
                            : static_cast<const int16_t*>(samples)[i] * (1.0f / 32768.0f);
        };
        for (uint32_t f = 0; f < frames; ++f) {
            float l, r;
            if (channels == 1) {
                l = r = sample(f, 0);
            } else if (channels == 2) {
                l = sample(f, 0);
                r = sample(f, 1);
            } else {
                // 8ch (L R C LFE + two surround pairs; both PS4 orders keep left on even slots).
                const float c = 0.7071f * sample(f, 2);
                l = sample(f, 0) + c + 0.5f * (sample(f, 4) + sample(f, 6));
                r = sample(f, 1) + c + 0.5f * (sample(f, 5) + sample(f, 7));
            }
            if (ring.count == kRingFrames) {  // Overrun: drop the oldest frame.
                ring.read = (ring.read + 1) % kRingFrames;
                --ring.count;
            }
            ring.data[ring.write * 2] = l * volume;
            ring.data[ring.write * 2 + 1] = r * volume;
            ring.write = (ring.write + 1) % kRingFrames;
            ++ring.count;
        }
    }
    void Remove(int32_t port) {
        std::lock_guard lock(mutex_);
        rings_.erase(port);
    }
    bool Running() const { return started_.load(std::memory_order_acquire); }
    bool ShouldWait(int32_t port, uint32_t frames) {
        std::lock_guard lock(mutex_);
        const auto it = rings_.find(port);
        return it != rings_.end() && it->second.count > it->second.pacing.QueueLimit(frames);
    }

private:
    static constexpr size_t kRingFrames = 48000 / 4;  // 250 ms per port
    struct Ring {
        std::vector<float> data;
        AudioOutputPacing pacing;
        size_t read = 0, write = 0, count = 0;
        size_t prime = 0;     // frames that must be queued before (re)starting playback
        bool primed = false;
        bool reported_signal = false;
    };

    bool Start() {
        if (started_.load(std::memory_order_acquire)) return true;
        std::lock_guard lock(start_mutex_);
        if (started_.load(std::memory_order_relaxed)) return true;
        if (failed_) return false;
        failed_ = true;
        if (const char* env = std::getenv("ARMGT_AUDIO"); env && std::strcmp(env, "0") == 0) return false;
        AudioComponentDescription desc{kAudioUnitType_Output, kAudioUnitSubType_DefaultOutput,
                                       kAudioUnitManufacturer_Apple, 0, 0};
        AudioComponent component = AudioComponentFindNext(nullptr, &desc);
        if (!component || AudioComponentInstanceNew(component, &unit_) != noErr) return Fail("open output unit");
        AudioStreamBasicDescription format{};
        format.mSampleRate = 48000;
        format.mFormatID = kAudioFormatLinearPCM;
        format.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
        format.mChannelsPerFrame = 2;
        format.mBitsPerChannel = 32;
        format.mFramesPerPacket = 1;
        format.mBytesPerFrame = format.mBytesPerPacket = 8;
        AURenderCallbackStruct callback{&HostAudioMixer::Render, this};
        if (AudioUnitSetProperty(unit_, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &format,
                                 sizeof(format)) != noErr ||
            AudioUnitSetProperty(unit_, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &callback,
                                 sizeof(callback)) != noErr ||
            AudioUnitInitialize(unit_) != noErr || AudioOutputUnitStart(unit_) != noErr) {
            return Fail("configure output unit");
        }
        failed_ = false;
        started_.store(true, std::memory_order_release);
        std::fprintf(stderr, "[armgt-audio] CoreAudio output started (48 kHz stereo)\n");
        return true;
    }
    bool Fail(const char* what) {
        std::fprintf(stderr, "[armgt-audio] Could not %s; audio stays silent\n", what);
        return false;
    }
    static OSStatus Render(void* self, AudioUnitRenderActionFlags*, const AudioTimeStamp*, UInt32, UInt32 frames,
                           AudioBufferList* io) {
        auto& mixer = *static_cast<HostAudioMixer*>(self);
        auto* out = static_cast<float*>(io->mBuffers[0].mData);
        std::fill(out, out + size_t(frames) * 2, 0.0f);
        std::lock_guard lock(mixer.mutex_);
        for (auto& [port, ring] : mixer.rings_) {
            // Hold a port until it has a jitter margin queued; re-prime after running dry.
            if (!ring.primed) {
                if (ring.count < ring.prime) continue;
                ring.primed = true;
            }
            ring.pacing.Rendered(ring.count, frames);
            if (ring.count < frames) {
                ring.primed = false;
                mixer.underruns_.fetch_add(1, std::memory_order_relaxed);
            }
            const size_t n = std::min<size_t>(frames, ring.count);
            for (size_t i = 0; i < n; ++i) {
                out[i * 2] += ring.data[ring.read * 2];
                out[i * 2 + 1] += ring.data[ring.read * 2 + 1];
                ring.read = (ring.read + 1) % kRingFrames;
            }
            ring.count -= n;
        }
        for (size_t i = 0; i < size_t(frames) * 2; ++i) out[i] = std::clamp(out[i], -1.0f, 1.0f);
        return noErr;
    }

    std::mutex mutex_;
    std::unordered_map<int32_t, Ring> rings_;
    std::mutex start_mutex_;
    std::atomic<bool> started_{false};
    std::atomic<uint64_t> underruns_{0};
    double pushed_frames_ = 0;
    std::chrono::steady_clock::time_point last_report_{};
    bool failed_ = false;
    AudioComponentInstance unit_ = nullptr;
};
constexpr int32_t kAudioPortTypePadSpeaker = 4;
std::mutex g_audio_mutex;
std::unordered_map<int32_t, AudioPort> g_audio_ports;
std::atomic<int32_t> g_audio_port_id{0};

ARMGT_SERVICE(sceAudioOutInit) { call.result(0); return true; }
ARMGT_SERVICE(sceAudioOutOpen) {
    int32_t port_type = call.i32(1);
    uint32_t length = static_cast<uint32_t>(call.arg(3));
    uint32_t rate = static_cast<uint32_t>(call.arg(4));
    uint32_t param = static_cast<uint32_t>(call.arg(5));
    uint32_t fmt = param & 0xffu;
    uint8_t ch = (fmt == 0 || fmt == 3) ? 1 : (fmt == 1 || fmt == 4) ? 2 : 8;
    const bool is_float = fmt == 3 || fmt == 4 || fmt == 5 || fmt == 7;
    int32_t id = g_audio_port_id.fetch_add(1) & 0xff;
    int32_t handle = 0x20000000 | ((port_type & 0xff) << 16) | id;
    {
        std::lock_guard lock(g_audio_mutex);
        g_audio_ports[handle] = AudioPort{
            handle, port_type, length ? length : 256u, rate ? rate : 48000u, ch,
            std::chrono::steady_clock::now(), is_float
        };
    }
    call.status(handle);
    return true;
}
ARMGT_SERVICE(sceAudioOutClose) {
    HostAudioMixer::Instance().Remove(call.i32(0));
    std::lock_guard lock(g_audio_mutex);
    g_audio_ports.erase(call.i32(0));
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceAudioOutSetVolume) {
    // flag bit n selects channel n; 32768 is 0 dB. One gain per port (from the first channel set).
    const auto flag = static_cast<uint32_t>(call.arg(1));
    if (const auto* vol = call.pointer<const int32_t>(2); vol && flag) {
        uint32_t ch = 0;
        while (!(flag & (1u << ch))) ++ch;
        std::lock_guard lock(g_audio_mutex);
        if (auto it = g_audio_ports.find(call.i32(0)); it != g_audio_ports.end()) {
            it->second.volume = std::clamp(vol[ch] / 32768.0f, 0.0f, 1.0f);
        }
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceAudioOutSetMixLevelPadSpk) { call.result(0); return true; }
ARMGT_SERVICE(sceAudioOutGetPortState) {
    struct PortState {
        uint16_t output;
        uint8_t channel;
        uint8_t reserved8;
        int16_t volume;
        uint16_t rerouteCounter;
        uint64_t flag;
        uint64_t reserved64[2];
    };
    auto* st = call.pointer<PortState>(1);
    if (!st) { call.status(int32_t(0x80260004)); return true; }
    std::memset(st, 0, sizeof(*st));
    st->output = 1;  // CONNECTED_PRIMARY
    st->channel = 2;
    st->volume = -1;
    call.result(0);
    return true;
}
static int32_t pace_audio_port(int32_t handle) {
    uint32_t frames = 256;
    uint32_t rate = 48000;
    uint8_t ch = 2;
    std::chrono::steady_clock::time_point due;
    {
        std::lock_guard lock(g_audio_mutex);
        auto it = g_audio_ports.find(handle);
        if (it != g_audio_ports.end()) {
            frames = it->second.frames;
            rate = it->second.sample_rate;
            ch = it->second.channels;
            auto now = std::chrono::steady_clock::now();
            auto period = std::chrono::microseconds(uint64_t(frames) * 1000000ull / rate);
            if (it->second.next_due < now) it->second.next_due = now + period;
            else it->second.next_due += period;
            due = it->second.next_due;
        } else {
            due = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
        }
    }
    auto now = std::chrono::steady_clock::now();
    if (due > now) std::this_thread::sleep_until(due);
    return static_cast<int32_t>(frames * ch);
}
static void queue_audio_port(int32_t handle, const void* samples) {
    if (!samples) return;
    AudioPort port{};
    {
        std::lock_guard lock(g_audio_mutex);
        auto it = g_audio_ports.find(handle);
        if (it == g_audio_ports.end()) return;
        port = it->second;
    }
    if (port.type == kAudioPortTypePadSpeaker || port.sample_rate != 48000) return;
    HostAudioMixer::Instance().Push(handle, samples, port.frames, port.channels, port.is_float, port.volume);
}
// The device clock paces the producer. After a dry callback allow up to one
// extra packet in the existing ring, capped at 10.67 ms. Initial priming and
// the fallback for silent output are independent of this margin.
static int32_t pace_audio_output(int32_t handle) {
    static thread_local bool boosted = false;
    if (!boosted) {
        boosted = true;
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
    auto& mixer = HostAudioMixer::Instance();
    if (!mixer.Running()) return pace_audio_port(handle);
    uint32_t frames = 256;
    uint8_t ch = 2;
    {
        std::lock_guard lock(g_audio_mutex);
        if (auto it = g_audio_ports.find(handle); it != g_audio_ports.end()) {
            frames = it->second.frames;
            ch = it->second.channels;
        }
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    while (mixer.ShouldWait(handle, frames) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    return static_cast<int32_t>(frames * ch);
}
ARMGT_SERVICE(sceAudioOutOutput) {
    queue_audio_port(call.i32(0), call.pointer<const void>(1));
    call.status(pace_audio_output(call.i32(0)));
    return true;
}
ARMGT_SERVICE(sceAudioOutOutputs) {
    struct OutputParam { int32_t handle; void* ptr; };
    const auto* params = call.pointer<OutputParam>(0);
    uint32_t num = static_cast<uint32_t>(call.arg(1));
    if (!params || num == 0) { call.result(0); return true; }
    for (uint32_t i = 0; i < num; ++i) queue_audio_port(params[i].handle, params[i].ptr);
    call.status(pace_audio_output(params[0].handle));
    return true;
}

// Audio3d stubs
ARMGT_SERVICE(sceAudio3dInitialize) { call.result(0); return true; }
ARMGT_SERVICE(sceAudio3dTerminate) { call.result(0); return true; }
ARMGT_SERVICE(sceAudio3dPortOpen) {
    if (auto* out = call.pointer<uint32_t>(2)) *out = 1;
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceAudio3dPortClose) { call.result(0); return true; }
ARMGT_SERVICE(sceAudio3dPortSetAttribute) { call.result(0); return true; }
ARMGT_SERVICE(sceAudio3dPortGetQueueLevel) {
    if (auto* out = call.pointer<uint32_t>(1)) *out = 0;
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceAudio3dPortPush) { call.result(0); return true; }
ARMGT_SERVICE(sceAudio3dPortAdvance) { call.result(0); return true; }
ARMGT_SERVICE(sceAudio3dObjectReserve) {
    static std::atomic<uint32_t> next_obj{1};
    if (auto* out = call.pointer<uint32_t>(1)) *out = next_obj.fetch_add(1);
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceAudio3dObjectUnreserve) { call.result(0); return true; }
ARMGT_SERVICE(sceAudio3dObjectSetAttributes) { call.result(0); return true; }
ARMGT_SERVICE(sceAudio3dBedWrite) {
    // (port, num_channels, format S16=0/FLOAT=1, buffer, num_samples): channel-based mix bed.
    const auto channels = static_cast<uint32_t>(call.arg(1));
    const bool is_float = call.arg(2) == 1;
    const auto frames = static_cast<uint32_t>(call.arg(4));
    if ((channels == 2 || channels == 8) && frames && frames <= 4096) {
        HostAudioMixer::Instance().Push(0x30000000 | (call.i32(0) & 0xffff), call.pointer<const void>(3), frames,
                                        static_cast<uint8_t>(channels), is_float, 1.0f);
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceAudio3dBedWrite2) { call.result(0); return true; }

// --- libSceSystemService ---
ARMGT_SERVICE(sceSystemServiceHideSplashScreen) { call.result(0); return true; }
ARMGT_SERVICE(sceSystemServiceGetHdrToneMapLuminance) { call.result(0); return true; }
ARMGT_SERVICE(sceSystemServicePowerTick) { call.result(0); return true; }
ARMGT_SERVICE(sceSystemServiceGetDisplaySafeAreaInfo) {
    if (auto* p = call.pointer<float>(0)) *p = 1.0f;
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceSystemServiceGetStatus) {
    struct SysStatus {
        int32_t event_num;
        uint8_t is_system_ui_overlaid;
        uint8_t is_in_background_execution;
        uint8_t is_cpu_mode7_cpu_normal;
        uint8_t is_game_live_streaming_on_air;
        uint8_t is_out_of_vr_play_area;
        uint8_t reserved[3];
    };
    auto* st = call.pointer<SysStatus>(0);
    if (!st) { call.status(int32_t(0x80A10002)); return true; }
    std::memset(st, 0, sizeof(*st));
    st->is_cpu_mode7_cpu_normal = 1;
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceSystemServiceReceiveEvent) {
    call.status(int32_t(0x80A10005));  // ORBIS_SYSTEM_SERVICE_ERROR_NO_EVENT
    return true;
}
// The PS4's system language, from 0 (Japanese) to 29 (Indonesian). GT7 reads it at every start.
int32_t system_language() {
    const char* v = std::getenv("ARMGT_LANGUAGE");
    if (!v || *v < '0' || *v > '9') return 1;  // English (US)
    char* end = nullptr;
    const long id = std::strtol(v, &end, 10);
    return *end || id > 29 ? 1 : int32_t(id);
}
ARMGT_SERVICE(sceSystemServiceParamGetInt) {
    int32_t id = call.i32(0);
    auto* val = call.pointer<int32_t>(1);
    if (!val) { call.status(int32_t(0x80A10002)); return true; }
    switch (id) {
    case 1: *val = system_language(); break;
    case 2: *val = 1; break;      // DateFormat: DDMMYYYY
    case 3: *val = 1; break;      // TimeFormat: 24h
    case 4: *val = 60; break;     // TimeZone: UTC+1
    case 5: *val = 0; break;      // Summertime
    case 7: *val = 0; break;      // ParentalLevel: Off
    case 1000: *val = 1; break;   // EnterButtonAssign: Cross
    default: *val = 0; break;
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceSystemServiceParamGetString) {
    char* buf = call.pointer<char>(1);
    size_t sz = call.arg(2);
    if (buf && sz > 0) {
        std::strncpy(buf, "armGT", sz - 1);
        buf[sz - 1] = '\0';
    }
    call.result(0);
    return true;
}

// --- libSceRtc ---
constexpr uint64_t kUnixEpochTicks = 62135596800000000ull;

struct OrbisRtcDateTime {
    uint16_t year, month, day, hour, minute, second;
    uint32_t microsecond;
};
static_assert(sizeof(OrbisRtcDateTime) == 16);

static uint64_t current_utc_ticks() {
    timespec ts{};
    ::clock_gettime(CLOCK_REALTIME, &ts);
    return kUnixEpochTicks + uint64_t(ts.tv_sec) * 1000000ull + uint64_t(ts.tv_nsec) / 1000ull;
}

static void ticks_to_datetime(uint64_t ticks, OrbisRtcDateTime* out) {
    uint64_t unix_us = ticks >= kUnixEpochTicks ? (ticks - kUnixEpochTicks) : 0;
    time_t sec = static_cast<time_t>(unix_us / 1000000ull);
    struct tm t{};
    ::gmtime_r(&sec, &t);
    out->year = static_cast<uint16_t>(t.tm_year + 1900);
    out->month = static_cast<uint16_t>(t.tm_mon + 1);
    out->day = static_cast<uint16_t>(t.tm_mday);
    out->hour = static_cast<uint16_t>(t.tm_hour);
    out->minute = static_cast<uint16_t>(t.tm_min);
    out->second = static_cast<uint16_t>(t.tm_sec);
    out->microsecond = static_cast<uint32_t>(unix_us % 1000000ull);
}

ARMGT_SERVICE(sceRtcGetCurrentTick) {
    if (auto* p = call.pointer<uint64_t>(0)) *p = current_utc_ticks();
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceRtcGetCurrentNetworkTick) {
    if (auto* p = call.pointer<uint64_t>(0)) *p = current_utc_ticks();
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceRtcGetCurrentClock) {
    auto* dt = call.pointer<OrbisRtcDateTime>(0);
    int32_t tz_min = call.i32(1);
    if (dt) {
        int64_t ticks = static_cast<int64_t>(current_utc_ticks()) + int64_t(tz_min) * 60ll * 1000000ll;
        ticks_to_datetime(ticks > 0 ? uint64_t(ticks) : 0ull, dt);
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceRtcGetCurrentClockLocalTime) {
    auto* dt = call.pointer<OrbisRtcDateTime>(0);
    if (dt) {
        timespec ts{};
        ::clock_gettime(CLOCK_REALTIME, &ts);
        struct tm t{};
        ::localtime_r(&ts.tv_sec, &t);
        dt->year = static_cast<uint16_t>(t.tm_year + 1900);
        dt->month = static_cast<uint16_t>(t.tm_mon + 1);
        dt->day = static_cast<uint16_t>(t.tm_mday);
        dt->hour = static_cast<uint16_t>(t.tm_hour);
        dt->minute = static_cast<uint16_t>(t.tm_min);
        dt->second = static_cast<uint16_t>(t.tm_sec);
        dt->microsecond = static_cast<uint32_t>(ts.tv_nsec / 1000);
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceRtcSetTick) {
    auto* dt = call.pointer<OrbisRtcDateTime>(0);
    const auto* tk = call.pointer<uint64_t>(1);
    if (dt && tk) ticks_to_datetime(*tk, dt);
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceRtcConvertUtcToLocalTime) {
    const auto* utc = call.pointer<uint64_t>(0);
    auto* loc = call.pointer<uint64_t>(1);
    if (utc && loc) {
        time_t now = ::time(nullptr);
        struct tm t{};
        ::localtime_r(&now, &t);
        *loc = static_cast<uint64_t>(static_cast<int64_t>(*utc) + int64_t(t.tm_gmtoff) * 1000000ll);
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceRtcConvertLocalTimeToUtc) {
    const auto* loc = call.pointer<uint64_t>(0);
    auto* utc = call.pointer<uint64_t>(1);
    if (loc && utc) {
        time_t now = ::time(nullptr);
        struct tm t{};
        ::localtime_r(&now, &t);
        *utc = static_cast<uint64_t>(static_cast<int64_t>(*loc) - int64_t(t.tm_gmtoff) * 1000000ll);
    }
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceRtcTickAddTicks) {
    auto* dst = call.pointer<uint64_t>(0);
    const auto* src = call.pointer<uint64_t>(1);
    int64_t delta = static_cast<int64_t>(call.arg(2));
    if (dst && src) *dst = static_cast<uint64_t>(static_cast<int64_t>(*src) + delta);
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceRtcTickAddSeconds) {
    auto* dst = call.pointer<uint64_t>(0);
    const auto* src = call.pointer<uint64_t>(1);
    int64_t delta = static_cast<int64_t>(call.arg(2));
    if (dst && src) *dst = static_cast<uint64_t>(static_cast<int64_t>(*src) + delta * 1000000ll);
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceRtcTickAddMinutes) {
    auto* dst = call.pointer<uint64_t>(0);
    const auto* src = call.pointer<uint64_t>(1);
    int64_t delta = static_cast<int64_t>(call.arg(2));
    if (dst && src) *dst = static_cast<uint64_t>(static_cast<int64_t>(*src) + delta * 60ll * 1000000ll);
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceRtcGetTickResolution) { call.result(1000000ull); return true; }

// --- libSceZlib (native hardware-zlib offload using macOS libz) ---
struct ZlibResult { uint32_t length; int32_t status; };
std::mutex g_zlib_mutex;
std::condition_variable g_zlib_cv;
std::queue<uint64_t> g_zlib_done;
std::unordered_map<uint64_t, ZlibResult> g_zlib_results;
uint64_t g_zlib_next_id = 1;
bool g_zlib_init = false;

ARMGT_SERVICE(sceZlibInitialize) {
    std::lock_guard lock(g_zlib_mutex);
    g_zlib_init = true;
    g_zlib_next_id = 1;
    g_zlib_results.clear();
    while (!g_zlib_done.empty()) g_zlib_done.pop();
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceZlibFinalize) {
    std::lock_guard lock(g_zlib_mutex);
    g_zlib_init = false;
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceZlibInflate) {
    const auto* src = call.pointer<Bytef>(0);
    uint32_t src_len = static_cast<uint32_t>(call.arg(1));
    auto* dst = call.pointer<Bytef>(2);
    uint32_t dst_len = static_cast<uint32_t>(call.arg(3));
    auto* req_id_out = call.pointer<uint64_t>(4);
    if (!src || !src_len || !dst || !dst_len || !req_id_out) {
        call.status(int32_t(0x80F80002));
        return true;
    }
    uLongf out_len = dst_len;
    int ret = ::uncompress(dst, &out_len, src, src_len);
    static std::atomic<uint32_t> s_zlib_calls{0}, s_zlib_errs{0};
    uint32_t n = s_zlib_calls.fetch_add(1, std::memory_order_relaxed);
    if (ret != Z_OK) {
        uint32_t e = s_zlib_errs.fetch_add(1, std::memory_order_relaxed);
        if (e < 20) {
            std::fprintf(stderr, "[armgt-zlib] ERR ret=%d src=%p(%u) dst=%p(%u) out=%lu b0=%02x b1=%02x\n",
                         ret, (const void*)src, src_len, (void*)dst, dst_len, (unsigned long)out_len,
                         src[0], src_len > 1 ? src[1] : 0);
        }
    } else if (n < 5) {
        std::fprintf(stderr, "[armgt-zlib] ok #%u src=%u dst=%u out=%lu\n",
                     n, src_len, dst_len, (unsigned long)out_len);
    }
    int32_t status = (ret == Z_OK) ? 0 : (ret == Z_BUF_ERROR ? int32_t(0x80F80005) : int32_t(0x80F80001));
    {
        std::lock_guard lock(g_zlib_mutex);
        uint64_t id = g_zlib_next_id++;
        *req_id_out = id;
        g_zlib_results[id] = ZlibResult{static_cast<uint32_t>(out_len), status};
        g_zlib_done.push(id);
    }
    g_zlib_cv.notify_one();
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceZlibWaitForDone) {
    auto* req_id_out = call.pointer<uint64_t>(0);
    const auto* timeout_ms = call.pointer<uint32_t>(1);
    if (!req_id_out) { call.status(int32_t(0x80F80002)); return true; }
    std::unique_lock lock(g_zlib_mutex);
    auto pred = [] { return !g_zlib_done.empty(); };
    if (timeout_ms) {
        if (!g_zlib_cv.wait_for(lock, std::chrono::milliseconds(*timeout_ms), pred)) {
            call.status(int32_t(0x80F80007));  // TIMEDOUT
            return true;
        }
    } else {
        g_zlib_cv.wait(lock, pred);
    }
    *req_id_out = g_zlib_done.front();
    g_zlib_done.pop();
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceZlibGetResult) {
    uint64_t req_id = call.arg(0);
    auto* dst_len = call.pointer<uint32_t>(1);
    auto* st = call.pointer<int32_t>(2);
    if (!dst_len || !st) { call.status(int32_t(0x80F80002)); return true; }
    std::lock_guard lock(g_zlib_mutex);
    auto it = g_zlib_results.find(req_id);
    if (it == g_zlib_results.end()) { call.status(int32_t(0x80F80006)); return true; }
    *dst_len = it->second.length;
    *st = it->second.status;
    g_zlib_results.erase(it);
    call.result(0);
    return true;
}

// --- libSceJpegDec (native JPEG decoding via stb_image) ---
struct SceJpegDecParseParam {
    const uint8_t* jpegMemAddr;
    uint32_t jpegMemSize;
    uint32_t decodeMode;
};
static_assert(sizeof(SceJpegDecParseParam) == 16);

struct SceJpegDecImageInfo {
    uint32_t imageWidth;
    uint32_t imageHeight;
    uint16_t colorSpace;
    uint16_t colorSpaceType;
    uint32_t imageFlag;
    uint32_t outputWidth;
    uint32_t coeffMemSize;
    uint32_t decodeAttribute;
    uint32_t maxImageWidth;
    uint32_t outputHeight;
};
static_assert(sizeof(SceJpegDecImageInfo) == 36);

struct SceJpegDecCreateParam {
    uint32_t thisSize;
    uint32_t attribute;
    uint32_t maxImageWidth;
};
static_assert(sizeof(SceJpegDecCreateParam) == 12);

struct SceJpegDecDecodeParam {
    const uint8_t* jpegMemAddr;
    uint8_t* imageMemAddr;
    void* coeffMemAddr;
    uint32_t jpegMemSize;
    uint32_t imageMemSize;
    uint32_t coeffMemSize;
    uint32_t decodeMode;
    uint16_t pixelFormat;
    uint16_t alphaValue;
    uint32_t imagePitch;
};
static_assert(sizeof(SceJpegDecDecodeParam) == 48);

constexpr int32_t kSceJpegDecErrorInvalidAddr = static_cast<int32_t>(0x80650001u);
constexpr int32_t kSceJpegDecErrorInvalidSize = static_cast<int32_t>(0x80650002u);
constexpr int32_t kSceJpegDecErrorInvalidData = static_cast<int32_t>(0x80650011u);

void fill_jpeg_image_info(SceJpegDecImageInfo* info, int w, int h, int comp) {
    std::memset(info, 0, sizeof(*info));
    info->imageWidth = static_cast<uint32_t>(w);
    info->imageHeight = static_cast<uint32_t>(h);
    // PS4 SceJpegDecColorSpace: 2 = Grayscale, 3 = YCbCr (non-zero required by GT7).
    info->colorSpace = (comp == 1) ? 2u : 3u;
    info->colorSpaceType = 0;
    info->imageFlag = 0;
    info->outputWidth = static_cast<uint32_t>(w);
    info->coeffMemSize = 0;
    info->decodeAttribute = 0;
    info->maxImageWidth = static_cast<uint32_t>(w);
    info->outputHeight = static_cast<uint32_t>(h);
}

ARMGT_SERVICE(sceJpegDecParseHeader) {
    const auto* param = call.pointer<const SceJpegDecParseParam>(0);
    auto* info = call.pointer<SceJpegDecImageInfo>(1);
    if (!param || !info || !param->jpegMemAddr) {
        call.status(kSceJpegDecErrorInvalidAddr);
        return true;
    }
    if (param->jpegMemSize == 0 || param->jpegMemSize > 0x10000000u) {
        call.status(kSceJpegDecErrorInvalidSize);
        return true;
    }
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(param->jpegMemAddr, static_cast<int>(param->jpegMemSize), &w, &h, &comp) ||
        w <= 0 || h <= 0) {
        std::fprintf(stderr, "[armgt-jpeg] ParseHeader FAIL sz=%u mode=%#x reason=%s head=%02x%02x%02x%02x\n",
                     param->jpegMemSize, param->decodeMode,
                     stbi_failure_reason() ? stbi_failure_reason() : "?",
                     param->jpegMemSize > 0 ? param->jpegMemAddr[0] : 0,
                     param->jpegMemSize > 1 ? param->jpegMemAddr[1] : 0,
                     param->jpegMemSize > 2 ? param->jpegMemAddr[2] : 0,
                     param->jpegMemSize > 3 ? param->jpegMemAddr[3] : 0);
        call.status(kSceJpegDecErrorInvalidData);
        return true;
    }
    std::fprintf(stderr, "[armgt-jpeg] ParseHeader ok %dx%d comp=%d sz=%u mode=%#x\n",
                 w, h, comp, param->jpegMemSize, param->decodeMode);
    fill_jpeg_image_info(info, w, h, comp);
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceJpegDecQueryMemorySize) {
    const auto* param = call.pointer<const SceJpegDecCreateParam>(0);
    if (!param) {
        call.status(kSceJpegDecErrorInvalidAddr);
        return true;
    }
    call.result(16384);
    return true;
}

ARMGT_SERVICE(sceJpegDecCreate) {
    const auto* param = call.pointer<const SceJpegDecCreateParam>(0);
    void* mem_addr = call.pointer<void>(1);
    const uint32_t mem_size = static_cast<uint32_t>(call.arg(2));
    auto** handle_out = call.pointer<void*>(3);
    if (!param || !handle_out) {
        call.status(kSceJpegDecErrorInvalidAddr);
        return true;
    }
    (void)mem_size;
    *handle_out = mem_addr ? mem_addr : reinterpret_cast<void*>(0x4a504547ull);
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceJpegDecDecode) {
    (void)call.arg(0);  // handle
    const auto* param = call.pointer<const SceJpegDecDecodeParam>(1);
    auto* info_out = call.pointer<SceJpegDecImageInfo>(2);
    if (!param || !param->jpegMemAddr || !param->imageMemAddr) {
        call.status(kSceJpegDecErrorInvalidAddr);
        return true;
    }
    if (param->jpegMemSize == 0 || param->jpegMemSize > 0x10000000u || param->imageMemSize == 0) {
        call.status(kSceJpegDecErrorInvalidSize);
        return true;
    }
    int w = 0, h = 0, comp = 0;
    stbi_uc* pixels = stbi_load_from_memory(
        param->jpegMemAddr, static_cast<int>(param->jpegMemSize), &w, &h, &comp, 4);
    if (!pixels || w <= 0 || h <= 0) {
        std::fprintf(stderr, "[armgt-jpeg] Decode FAIL sz=%u reason=%s\n",
                     param->jpegMemSize, stbi_failure_reason() ? stbi_failure_reason() : "?");
        if (pixels) stbi_image_free(pixels);
        call.status(kSceJpegDecErrorInvalidData);
        return true;
    }
    std::fprintf(stderr, "[armgt-jpeg] Decode ok %dx%d dst=%p dst_sz=%u pitch=%u fmt=%u alpha=%#x\n",
                 w, h, static_cast<void*>(param->imageMemAddr), param->imageMemSize,
                 param->imagePitch, param->pixelFormat, param->alphaValue);
    const uint32_t row_bytes = static_cast<uint32_t>(w) * 4u;
    const uint32_t pitch = param->imagePitch >= row_bytes ? param->imagePitch : row_bytes;
    const uint8_t alpha = static_cast<uint8_t>(param->alphaValue & 0xffu);
    const bool bgra = (param->pixelFormat == 1u);
    const uint64_t max_bytes = param->imageMemSize;
    for (int y = 0; y < h; ++y) {
        const uint64_t dst_off = static_cast<uint64_t>(y) * pitch;
        if (dst_off >= max_bytes) break;
        const uint32_t avail_px = static_cast<uint32_t>(
            std::min<uint64_t>(row_bytes, max_bytes - dst_off) / 4u);
        const uint8_t* src = pixels + static_cast<size_t>(y) * row_bytes;
        uint8_t* dst = param->imageMemAddr + dst_off;
        if (!bgra) {
            for (uint32_t x = 0; x < avail_px; ++x) {
                dst[x * 4 + 0] = src[x * 4 + 0];
                dst[x * 4 + 1] = src[x * 4 + 1];
                dst[x * 4 + 2] = src[x * 4 + 2];
                dst[x * 4 + 3] = alpha;
            }
        } else {
            for (uint32_t x = 0; x < avail_px; ++x) {
                dst[x * 4 + 0] = src[x * 4 + 2];
                dst[x * 4 + 1] = src[x * 4 + 1];
                dst[x * 4 + 2] = src[x * 4 + 0];
                dst[x * 4 + 3] = alpha;
            }
        }
    }
    stbi_image_free(pixels);
    if (info_out) {
        fill_jpeg_image_info(info_out, w, h, comp);
    }
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceJpegDecDelete) {
    call.result(0);
    return true;
}

// --- Usbd / Mouse / Remoteplay / Streaming / DeviceService / SystemGesture ---
ARMGT_SERVICE(sceUsbdInit) { call.result(0); return true; }
ARMGT_SERVICE(sceUsbdHandleEventsTimeout) {
    // The driver's TRUEFORCE thread polls with a zero timeout. Wait a little instead of spinning.
    const auto* time = call.pointer<int64_t>(0);
    const int64_t asked = time ? time[0] * 1'000'000 + time[1] : 10'000;
    wheel::handle_usb_events(std::chrono::microseconds(std::clamp<int64_t>(asked, 500, 10'000)));
    if (server::poll) server::poll();
    call.result(0);
    return true;
}
ARMGT_SERVICE(sceMouseInit) { call.result(0); return true; }
ARMGT_SERVICE(sceMouseOpen) { call.status(int32_t(0x80B00003)); return true; }  // no mouse attached
ARMGT_SERVICE(sceDeviceServiceInitialize) { call.result(0); return true; }
ARMGT_SERVICE(sceSystemGestureInitializePrimitiveTouchRecognizer) { call.result(0); return true; }
ARMGT_SERVICE(sceRemoteplayInitialize) { call.result(0); return true; }
ARMGT_SERVICE(sceGameLiveStreamingInitialize) { call.result(0); return true; }
ARMGT_SERVICE(sceSharePlayInitialize) { call.result(0); return true; }
ARMGT_SERVICE(sceBluetoothHidStub) { call.result(0); return true; }

const NamedService services[] = {
#define S(name) {#name, name},
    S(sceKernelMapFlexibleMemory) S(sceKernelMapNamedFlexibleMemory)
    S(sceKernelMprotect) S(sceKernelMtypeprotect)
    S(sceKernelSetVirtualRangeName) S(sceKernelClearVirtualRangeName)
    S(scePadInit) S(scePadOpen) S(scePadOpenExt) S(scePadClose) S(scePadGetHandle)
    S(scePadReadState) S(scePadRead) S(scePadGetControllerInformation)
    S(scePadGetExtControllerInformation) S(scePadSetTiltCorrectionState)
    S(scePadSetAngularVelocityDeadbandState) S(scePadSetMotionSensorState)
    S(scePadSetLightBar) S(scePadResetLightBar) S(scePadResetOrientation)
    S(scePadSetVibration) S(scePadSetVibrationMode) S(scePadSetProcessPrivilege)
    S(scePadDeviceClassGetExtendedInformation) S(scePadDeviceClassParseData)
    S(scePadOutputReport) S(scePadGetFeatureReport) S(scePadSetFeatureReport)
    S(sceAudioOutInit) S(sceAudioOutOpen) S(sceAudioOutClose) S(sceAudioOutSetVolume)
    S(sceAudioOutSetMixLevelPadSpk) S(sceAudioOutGetPortState) S(sceAudioOutOutput)
    S(sceAudioOutOutputs)
    S(sceAudio3dInitialize) S(sceAudio3dTerminate) S(sceAudio3dPortOpen) S(sceAudio3dPortClose)
    S(sceAudio3dPortSetAttribute) S(sceAudio3dPortGetQueueLevel) S(sceAudio3dPortPush)
    S(sceAudio3dPortAdvance) S(sceAudio3dObjectReserve) S(sceAudio3dObjectUnreserve)
    S(sceAudio3dObjectSetAttributes) S(sceAudio3dBedWrite) S(sceAudio3dBedWrite2)
    S(sceSystemServiceHideSplashScreen) S(sceSystemServiceGetHdrToneMapLuminance)
    S(sceSystemServicePowerTick) S(sceSystemServiceGetDisplaySafeAreaInfo)
    S(sceSystemServiceGetStatus) S(sceSystemServiceReceiveEvent)
    S(sceSystemServiceParamGetInt) S(sceSystemServiceParamGetString)
    S(sceRtcGetCurrentTick) S(sceRtcGetCurrentNetworkTick) S(sceRtcGetCurrentClock)
    S(sceRtcGetCurrentClockLocalTime) S(sceRtcSetTick) S(sceRtcConvertUtcToLocalTime)
    S(sceRtcConvertLocalTimeToUtc) S(sceRtcTickAddTicks) S(sceRtcTickAddSeconds)
    S(sceRtcTickAddMinutes) S(sceRtcGetTickResolution)
    S(sceZlibInitialize) S(sceZlibFinalize) S(sceZlibInflate) S(sceZlibWaitForDone) S(sceZlibGetResult)
    S(sceUsbdInit) S(sceUsbdHandleEventsTimeout)
    S(sceMouseInit) S(sceMouseOpen) S(sceDeviceServiceInitialize)
    S(sceSystemGestureInitializePrimitiveTouchRecognizer)
    S(sceRemoteplayInitialize) S(sceGameLiveStreamingInitialize) S(sceSharePlayInitialize)
#undef S
};

ARMGT_SERVICE(scePthreadEqual) {
    call.result(call.arg(0) == call.arg(1) ? 1 : 0);
    return true;
}

const bool registered = [] {
    ime::install();
    register_services(std::begin(services), std::end(services));
    // BluetoothHid init/callback NIDs observed in GT7 boot
    register_nid_service("tul3-GzejQc", sceBluetoothHidStub);
    register_nid_service("4Ypfo9RIwfM", sceBluetoothHidStub);
    register_nid_service("4FUZ+c52d2k", sceBluetoothHidStub);
    register_nid_service("rVjRvHJ0X6c", sceKernelVirtualQuery);
    register_nid_service("C0f7TJcbfac", sceKernelAvailableDirectMemorySize);
    register_nid_service("3PtV6p3QNX4", scePthreadEqual);
    // libSceJpegDec NIDs (used by GT7 World Circuits / banners / UI JPEGs)
    register_nid_service("LSinoSQH790", sceJpegDecParseHeader);
    register_nid_service("uNAUmANZMEw", sceJpegDecQueryMemorySize);
    register_nid_service("JPh3Zgg0Zwc", sceJpegDecCreate);
    register_nid_service("1kzQRoWEgSA", sceJpegDecDecode);
    register_nid_service("Hwh11+m5KoI", sceJpegDecDelete);
    image_encode::registerServices();
    return true;
}();

}  // namespace
}  // namespace armgt::aot
