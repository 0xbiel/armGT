#pragma once
#include "common/types.h"

class EmulatorSettingsProxy {
public:
    u32 GetInternalScreenWidth() const noexcept { return 1280; }
    u32 GetInternalScreenHeight() const noexcept { return 720; }
    u32 GetWindowWidth() const noexcept { return 1280; }
    u32 GetWindowHeight() const noexcept { return 720; }
    bool IsCopyGpuBuffers() const noexcept { return false; }
    bool IsNeoMode() const noexcept { return false; }
    u32 GetVblankFrequency() const noexcept { return 60; }
};

inline EmulatorSettingsProxy EmulatorSettings;
