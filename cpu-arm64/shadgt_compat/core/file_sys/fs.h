#pragma once
#include "common/singleton.h"
#include "common/types.h"
#include "core/emulator_settings.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Core::FileSys {

class MntPoints {
public:
    struct Handle {
        std::filesystem::path host_path;
        std::optional<std::filesystem::path> GetHostPath() const {
            if (host_path.empty()) return std::nullopt;
            return host_path;
        }
    };

    std::filesystem::path GetHostPath(std::string_view guest_path) const {
        if (guest_path.empty()) return {};
        auto strip_prefix = [](std::string_view s, std::string_view prefix) -> std::optional<std::string_view> {
            if (s.starts_with(prefix)) {
                s.remove_prefix(prefix.size());
                while (!s.empty() && s.front() == '/') s.remove_prefix(1);
                return s;
            }
            return std::nullopt;
        };
        if (auto rel = strip_prefix(guest_path, "/app0")) {
            if (const char* app0 = std::getenv("ARMGT_APP0"); app0 && *app0) {
                return std::filesystem::path(app0) / *rel;
            }
        }
        if (auto rel = strip_prefix(guest_path, "/hostapp")) {
            if (const char* app0 = std::getenv("ARMGT_APP0"); app0 && *app0) {
                return std::filesystem::path(app0) / *rel;
            }
        }
        if (auto rel = strip_prefix(guest_path, "/system/common/font")) {
            return EmulatorSettings.GetFontsDir() / *rel;
        }
        if (auto rel = strip_prefix(guest_path, "/system_ex/common_ex/font")) {
            return EmulatorSettings.GetFontsDir() / *rel;
        }
        if (auto rel = strip_prefix(guest_path, "/system_ex/common_ex/font2")) {
            return EmulatorSettings.GetFontsDir() / *rel;
        }
        return std::filesystem::path(guest_path);
    }

    std::optional<Handle> Open(std::string_view guest_path, bool /*writable*/ = false) const {
        auto host = GetHostPath(guest_path);
        std::error_code ec;
        if (!host.empty() && std::filesystem::is_regular_file(host, ec)) {
            return Handle{std::move(host)};
        }
        return std::nullopt;
    }

    std::optional<std::vector<u8>> ReadFile(std::string_view guest_path) const {
        auto host = GetHostPath(guest_path);
        if (host.empty()) return std::nullopt;
        std::ifstream f(host, std::ios::binary | std::ios::ate);
        if (!f) return std::nullopt;
        auto sz = f.tellg();
        if (sz < 0) return std::nullopt;
        std::vector<u8> data(static_cast<std::size_t>(sz));
        f.seekg(0, std::ios::beg);
        if (sz > 0 && !f.read(reinterpret_cast<char*>(data.data()), sz)) {
            return std::nullopt;
        }
        return data;
    }
};

}  // namespace Core::FileSys
