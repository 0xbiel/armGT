#pragma once

#include <cstdint>
#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace armgt {

enum class MetalFxUpscalerMode : std::uint8_t {
    Off = 0,
    Spatial = 1,
    Temporal = 2,
};

struct MetalFxConfig {
    MetalFxUpscalerMode upscaler = MetalFxUpscalerMode::Off;
    bool frame_interpolation = false;
    // Desired base/internal MetalFX input resolution. 0 means use guest scanout size.
    std::uint32_t base_width = 0;
    std::uint32_t base_height = 0;
};

struct MetalFxStats {
    bool spatial_supported = false;
    bool temporal_supported = false;
    bool frame_interp_supported = false;
    std::uint32_t active_input_width = 0;
    std::uint32_t active_input_height = 0;
    std::uint32_t active_output_width = 0;
    std::uint32_t active_output_height = 0;
    std::uint64_t upscaled_frames = 0;
    std::uint64_t interpolated_frames = 0;
    std::uint64_t scene_cuts = 0;
};

#ifdef __OBJC__
struct MetalFxFrameOutput {
    // Final upscaled (or native) color texture for the current real frame N.
    id<MTLTexture> primary_texture = nil;
    // Optional interpolated midpoint frame (N - 0.5) when frame interpolation is active.
    id<MTLTexture> interpolated_texture = nil;
    bool scene_cut = false;
};

class MetalFxPipeline {
public:
    MetalFxPipeline();
    ~MetalFxPipeline();

    MetalFxPipeline(const MetalFxPipeline&) = delete;
    MetalFxPipeline& operator=(const MetalFxPipeline&) = delete;

    bool Initialize(id<MTLDevice> device, const MetalFxConfig& config, std::string& out_error);
    void Shutdown();
    void ResetHistory();

    bool IsEnabled() const noexcept;
    bool IsFrameInterpolationEnabled() const noexcept;
    const MetalFxConfig& Config() const noexcept { return config_; }
    MetalFxStats Stats() const noexcept;

    // Encodes MetalFX upscaling and/or frame interpolation into `cmd`.
    // Returns false only on fatal error; when disabled or bypassed, sets out.primary_texture = source.
    bool EncodeFrame(id<MTLCommandBuffer> cmd,
                     id<MTLTexture> source,
                     std::uint32_t output_width,
                     std::uint32_t output_height,
                     double delta_time_sec,
                     bool is_repeated_frame,
                     MetalFxFrameOutput& out,
                     std::string& out_error,
                     bool allow_frame_interp = true);

private:
    struct Impl;
    MetalFxConfig config_{};
    Impl* impl_ = nullptr;
};
#endif

} // namespace armgt
