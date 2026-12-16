#pragma once
#include "common/types.h"

#include <cstdlib>
#include <filesystem>

class EmulatorSettingsProxy {
public:
    u32 GetInternalScreenWidth() const noexcept { return 1280; }
    u32 GetInternalScreenHeight() const noexcept { return 720; }
    u32 GetWindowWidth() const noexcept { return 1280; }
    u32 GetWindowHeight() const noexcept { return 720; }
    bool IsCopyGpuBuffers() const noexcept { return false; }
    bool IsNeoMode() const noexcept { return false; }
    u32 GetVblankFrequency() const noexcept { return 60; }

    std::filesystem::path GetFontsDir() const {
        if (const char* env = std::getenv("ARMGT_FONTS_DIR"); env && *env) {
            return std::filesystem::path(env);
        }
        static const std::filesystem::path kDefaultFontsDir =
            "external/shadGT/src/imgui/renderer/fonts";
        return kDefaultFontsDir;
    }

    std::filesystem::path GetSysModulesDir() const {
        if (const char* env = std::getenv("ARMGT_SYS_MODULES_DIR"); env && *env) {
            return std::filesystem::path(env);
        }
        return {};
    }
};

inline EmulatorSettingsProxy EmulatorSettings;
