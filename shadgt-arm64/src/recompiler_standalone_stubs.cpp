// Standalone runtime stubs for lightweight recompiler-only unit tests (test_arm64_moltenvk, test_arm64_srt_walker).
// Not linked into armgt_shadgt_renderer, which uses real shadGT COMMON + armgt_core_shims.cpp.

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/path_util.h"
#include "common/read_capture.h"
#include "common/recoverable.h"
#include "common/srt_preflight.h"
#include "core/emulator_settings.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <memory>

namespace Core::RytyMemory {
bool GuardedCopy(void* dest, const void* source, size_t size) {
    if (!dest || !source) {
        return false;
    }
    if (size > 0) {
        std::memcpy(dest, source, size);
    }
    return true;
}
} // namespace Core::RytyMemory

namespace Common {
thread_local const ReadCapture* t_read_capture = nullptr;

int& RecoverableDepth() {
    static thread_local int depth = 0;
    return depth;
}

const u8* ReadCapture::Find(VAddr, u64*) const noexcept {
    return nullptr;
}

SrtPreflightScope::SrtPreflightScope(const u8*, size_t) noexcept {}
SrtPreflightScope::~SrtPreflightScope() {}

namespace Log {
std::array<Level, NUM_LOG_CLASSES> g_class_levels = [] {
    std::array<Level, NUM_LOG_CLASSES> levels{};
    levels.fill(Level::Off);
    return levels;
}();

void VLog(Class, Level, const char*, int, const char*, fmt::string_view, fmt::format_args) {}
} // namespace Log

namespace FS {
const std::filesystem::path& GetUserPath(PathType) {
    static const std::filesystem::path path = std::filesystem::temp_directory_path() / "armgt_user";
    return path;
}

std::string PathToUTF8String(const std::filesystem::path& path) {
    const auto u8s = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8s.data()), u8s.size());
}
} // namespace FS
} // namespace Common

void report_fatal_assertion(const char* file,
                            int line,
                            const char*,
                            fmt::string_view format,
                            fmt::format_args args) noexcept {
    // Formatting can itself assert: e.g. an ASSERT_MSG naming an invalid DataFormat calls
    // NameOf(), whose UNREACHABLE throws RecoverableFailure inside a RecoverableScope. Letting
    // that escape this noexcept function terminates the daemon instead of failing the compile.
    std::string message;
    try {
        message = fmt::vformat(format, args);
    } catch (...) {
        message = std::string(format.data(), format.size()) + " (message arguments unformattable)";
    }
    std::fprintf(stderr, "[armGT/shadGT ASSERT] %s:%d %s\n", file, line, message.c_str());
}

void assert_fail_impl() {
    if (Common::RecoverableDepth() > 0) {
        throw Common::RecoverableFailure("shader translation assertion failed");
    }
    std::abort();
}

[[noreturn]] void unreachable_impl() {
    assert_fail_impl();
    std::abort();
}

EmulatorSettingsImpl::EmulatorSettingsImpl() = default;
EmulatorSettingsImpl::~EmulatorSettingsImpl() = default;

std::shared_ptr<EmulatorSettingsImpl> EmulatorSettingsImpl::GetInstance() {
    static auto instance = std::make_shared<EmulatorSettingsImpl>();
    return instance;
}
