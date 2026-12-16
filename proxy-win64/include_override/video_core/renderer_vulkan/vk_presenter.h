#pragma once
#include "common/types.h"

namespace Frontend {
class WindowSDL;
}

namespace AmdGpu {
struct Liverpool;
}

namespace Vulkan {

namespace HostPasses::PostProcessingPass {
struct Settings {
    float gamma = 1.0f;
    s32 hdr = 0;
};
} // namespace HostPasses::PostProcessingPass

class Presenter {
public:
    Presenter(Frontend::WindowSDL&, AmdGpu::Liverpool*) {}
    ~Presenter() = default;

    bool IsHDRSupported() const noexcept { return false; }
    void SetHDR(bool) noexcept {}
    HostPasses::PostProcessingPass::Settings& GetPPSettingsRef() noexcept { return pp_settings_; }

private:
    HostPasses::PostProcessingPass::Settings pp_settings_{};
};

} // namespace Vulkan
