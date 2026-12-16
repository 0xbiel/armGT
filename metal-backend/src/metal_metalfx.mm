#import "metal_metalfx.h"
#import "metal_metalfx_flow_source.h"

#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace armgt {

namespace {

struct PrepParams {
    std::uint32_t dst_width;
    std::uint32_t dst_height;
};

struct FlowParams {
    std::uint32_t width;
    std::uint32_t height;
    std::int32_t search_radius;
    float prev_scale;
    float max_motion_px;
};

constexpr std::uint32_t kMinDimension = 64;
constexpr std::uint32_t kMaxFlowWidth = 480;
constexpr std::uint32_t kMaxFlowHeight = 270;

std::pair<std::uint32_t, std::uint32_t> ComputeEffectiveInputSize(
    const MetalFxConfig& cfg,
    std::uint32_t src_w,
    std::uint32_t src_h,
    std::uint32_t out_w,
    std::uint32_t out_h,
    float max_scale) {
    std::uint32_t in_w = cfg.base_width > 0 ? cfg.base_width : src_w;
    std::uint32_t in_h = cfg.base_height > 0 ? cfg.base_height : src_h;

    in_w = std::max(kMinDimension, in_w);
    in_h = std::max(kMinDimension, in_h);

    if (in_w > out_w) in_w = out_w;
    if (in_h > out_h) in_h = out_h;

    if (max_scale > 1.0f) {
        const auto min_w = static_cast<std::uint32_t>(std::ceil(static_cast<double>(out_w) / max_scale));
        const auto min_h = static_cast<std::uint32_t>(std::ceil(static_cast<double>(out_h) / max_scale));
        if (in_w < min_w) in_w = min_w;
        if (in_h < min_h) in_h = min_h;
    }
    in_w = std::max(kMinDimension, (in_w + 1u) & ~1u);
    in_h = std::max(kMinDimension, (in_h + 1u) & ~1u);
    if (in_w > out_w) in_w = out_w;
    if (in_h > out_h) in_h = out_h;
    return {in_w, in_h};
}

id<MTLTexture> MakePrivateTex(id<MTLDevice> device,
                              MTLPixelFormat fmt,
                              std::uint32_t w,
                              std::uint32_t h,
                              MTLTextureUsage usage) {
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                    width:w
                                                                                   height:h
                                                                                mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = usage;
    return [device newTextureWithDescriptor:desc];
}

void Dispatch2D(id<MTLComputeCommandEncoder> enc,
                id<MTLComputePipelineState> pso,
                std::uint32_t width,
                std::uint32_t height) {
    constexpr std::uint32_t tg_w = 8;
    constexpr std::uint32_t tg_h = 8;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake((width + tg_w - 1) / tg_w,
                                          (height + tg_h - 1) / tg_h, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_w, tg_h, 1)];
}

} // namespace

struct MetalFxPipeline::Impl {
    id<MTLDevice> device = nil;
    bool initialized = false;
    bool spatial_supported = false;
    bool temporal_supported = false;
    bool frame_interp_supported = false;
    float temporal_max_scale = 3.0f;

    // Compute pipelines for input prep + lightweight pyramidal optical flow
    id<MTLComputePipelineState> prep_pso = nil;
    id<MTLComputePipelineState> luma_pso = nil;
    id<MTLComputePipelineState> downsample_pso = nil;
    id<MTLComputePipelineState> flow_pso = nil;
    id<MTLComputePipelineState> finalize_pso = nil;

    // Active dimensions
    std::uint32_t in_w = 0;
    std::uint32_t in_h = 0;
    std::uint32_t out_w = 0;
    std::uint32_t out_h = 0;
    std::uint32_t motion_w = 0;
    std::uint32_t motion_h = 0;

    // MetalFX objects
    id<MTLFXSpatialScaler> spatial_scaler = nil;
    id<MTLFXTemporalScaler> temporal_scaler = nil;
    id<NSObject> frame_interpolator = nil; // id<MTLFXFrameInterpolator> on macOS 26+

    // Working textures (ping-pong for input, 3-slot ring for output so async real_cmd never races)
    id<MTLTexture> input_color[2] = {nil, nil};
    id<MTLTexture> output_color[3] = {nil, nil, nil};
    id<MTLTexture> interp_output = nil;
    std::uint32_t hist_idx = 0;
    std::uint32_t out_hist_idx = 0;
    bool has_prev_input = false;
    bool has_prev_output = false;

    // Fast bounded optical flow pyramid (<= 480x270 fine, <= 240x135 coarse)
    id<MTLTexture> luma_curr[2] = {nil, nil}; // [0]=flow_w x flow_h, [1]=flow_w/2 x flow_h/2
    id<MTLTexture> luma_prev[2] = {nil, nil};
    id<MTLTexture> dummy_flow_tex = nil;      // 1x1 read-only placeholder to avoid read/write alias
    id<MTLTexture> flow_coarse = nil;         // flow_w/2 x flow_h/2
    id<MTLTexture> flow_fine = nil;           // flow_w x flow_h
    id<MTLTexture> motion_tex = nil;          // motion_w x motion_h
    id<MTLTexture> reactive_tex = nil;        // motion_w x motion_h
    id<MTLTexture> depth_tex = nil;           // motion_w x motion_h

    // Ping-pong scene-cut stats buffers (avoids CPU/GPU race on async command buffers)
    id<MTLBuffer> diff_stats_buf[2] = {nil, nil};
    bool diff_stats_valid[2] = {false, false};
    bool logged_active_config = false;

    std::uint64_t upscaled_frames = 0;
    std::uint64_t interpolated_frames = 0;
    std::uint64_t scene_cuts = 0;

    bool BuildFlowShaders(std::string& out_error) {
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kMetalFxFlowSource];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            out_error = err ? err.localizedDescription.UTF8String : "Failed to compile MetalFX flow library";
            return false;
        }
        auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) return nil;
            return [device newComputePipelineStateWithFunction:fn error:&err];
        };
        prep_pso = make_pso(@"armgt_metalfx_prep_input");
        luma_pso = make_pso(@"armgt_metalfx_luma");
        downsample_pso = make_pso(@"armgt_metalfx_downsample_luma");
        flow_pso = make_pso(@"armgt_metalfx_optical_flow");
        finalize_pso = make_pso(@"armgt_metalfx_finalize_motion");
        if (!prep_pso || !luma_pso || !downsample_pso || !flow_pso || !finalize_pso) {
            out_error = err ? err.localizedDescription.UTF8String : "Failed to create MetalFX flow compute PSOs";
            return false;
        }
        dummy_flow_tex = MakePrivateTex(device, MTLPixelFormatRG16Float, 1, 1, MTLTextureUsageShaderRead);
        for (int i = 0; i < 2; ++i) {
            diff_stats_buf[i] = [device newBufferWithLength:sizeof(std::uint32_t) * 4
                                                    options:MTLResourceStorageModeShared];
            if (!diff_stats_buf[i]) return false;
            std::memset(diff_stats_buf[i].contents, 0, sizeof(std::uint32_t) * 4);
        }
        return dummy_flow_tex != nil;
    }

    void ReleaseSizedResources() {
        spatial_scaler = nil;
        temporal_scaler = nil;
        frame_interpolator = nil;
        for (int i = 0; i < 2; ++i) {
            input_color[i] = nil;
            luma_curr[i] = nil;
            luma_prev[i] = nil;
        }
        for (int i = 0; i < 3; ++i) {
            output_color[i] = nil;
        }
        out_hist_idx = 0;
        interp_output = nil;
        flow_coarse = nil;
        flow_fine = nil;
        motion_tex = nil;
        reactive_tex = nil;
        depth_tex = nil;
        has_prev_input = false;
        has_prev_output = false;
        in_w = in_h = out_w = out_h = motion_w = motion_h = 0;
        logged_active_config = false;
    }

    bool EnsureResources(const MetalFxConfig& cfg,
                         std::uint32_t new_in_w,
                         std::uint32_t new_in_h,
                         std::uint32_t new_out_w,
                         std::uint32_t new_out_h,
                         std::string& out_error) {
        if (in_w == new_in_w && in_h == new_in_h &&
            out_w == new_out_w && out_h == new_out_h &&
            input_color[0] != nil && output_color[0] != nil) {
            return true;
        }

        ReleaseSizedResources();
        in_w = new_in_w;
        in_h = new_in_h;
        out_w = new_out_w;
        out_h = new_out_h;

        MTLTextureUsage input_usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        MTLTextureUsage output_usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                                       MTLTextureUsageRenderTarget;
        MTLTextureUsage depth_usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        MTLTextureUsage motion_usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        MTLTextureUsage reactive_usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

        const bool want_spatial = (cfg.upscaler == MetalFxUpscalerMode::Spatial) && spatial_supported;
        const bool want_temporal = (cfg.upscaler == MetalFxUpscalerMode::Temporal) && temporal_supported;
        const bool want_fi = cfg.frame_interpolation && frame_interp_supported;

        // Keep optical flow lightweight (<= 480x270). For standalone/Spatial Frame Interpolation,
        // feed depth & motion directly at this compact resolution; for Temporal Scaler, match in_w x in_h.
        const std::uint32_t flow_w = std::max(32u, (std::min(in_w, kMaxFlowWidth) + 1u) & ~1u);
        const std::uint32_t flow_h = std::max(32u, (std::min(in_h, kMaxFlowHeight) + 1u) & ~1u);
        motion_w = want_temporal ? in_w : flow_w;
        motion_h = want_temporal ? in_h : flow_h;

        if (want_spatial) {
            MTLFXSpatialScalerDescriptor* sd = [MTLFXSpatialScalerDescriptor new];
            sd.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
            sd.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
            sd.inputWidth = in_w;
            sd.inputHeight = in_h;
            sd.outputWidth = out_w;
            sd.outputHeight = out_h;
            sd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
            spatial_scaler = [sd newSpatialScalerWithDevice:device];
            if (spatial_scaler) {
                input_usage |= spatial_scaler.colorTextureUsage;
                output_usage |= spatial_scaler.outputTextureUsage;
            } else {
                std::fprintf(stderr,
                             "[armgt-metalfx] Spatial scaler unavailable for %ux%u -> %ux%u; using direct copy\n",
                             in_w, in_h, out_w, out_h);
            }
        } else if (want_temporal) {
            MTLFXTemporalScalerDescriptor* td = [MTLFXTemporalScalerDescriptor new];
            td.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
            td.depthTextureFormat = MTLPixelFormatR32Float;
            td.motionTextureFormat = MTLPixelFormatRG16Float;
            td.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
            td.inputWidth = in_w;
            td.inputHeight = in_h;
            td.outputWidth = out_w;
            td.outputHeight = out_h;
            td.autoExposureEnabled = YES;
            td.requiresSynchronousInitialization = NO;
            if (@available(macOS 14.4, *)) {
                td.reactiveMaskTextureEnabled = YES;
                td.reactiveMaskTextureFormat = MTLPixelFormatR8Unorm;
            }
            temporal_scaler = [td newTemporalScalerWithDevice:device];
            if (!temporal_scaler) {
                out_error = "Failed to create MTLFXTemporalScaler";
                return false;
            }
            input_usage |= temporal_scaler.colorTextureUsage;
            depth_usage |= temporal_scaler.depthTextureUsage;
            motion_usage |= temporal_scaler.motionTextureUsage;
            output_usage |= temporal_scaler.outputTextureUsage;
            if (@available(macOS 27.0, *)) {
                reactive_usage |= temporal_scaler.reactiveMaskTextureUsage;
            } else if (@available(macOS 14.4, *)) {
                reactive_usage |= temporal_scaler.reactiveTextureUsage;
            }
        }

        if (want_fi) {
            if (@available(macOS 26.0, *)) {
                MTLFXFrameInterpolatorDescriptor* fd = [MTLFXFrameInterpolatorDescriptor new];
                fd.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
                fd.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
                fd.depthTextureFormat = MTLPixelFormatR32Float;
                fd.motionTextureFormat = MTLPixelFormatRG16Float;
                fd.inputWidth = motion_w;
                fd.inputHeight = motion_h;
                fd.outputWidth = out_w;
                fd.outputHeight = out_h;
                if (temporal_scaler) {
                    fd.scaler = temporal_scaler;
                }
                id<MTLFXFrameInterpolator> fi = [fd newFrameInterpolatorWithDevice:device];
                if (!fi) {
                    out_error = "Failed to create MTLFXFrameInterpolator";
                    return false;
                }
                output_usage |= fi.colorTextureUsage | fi.outputTextureUsage;
                depth_usage |= fi.depthTextureUsage;
                motion_usage |= fi.motionTextureUsage;
                frame_interpolator = fi;
            }
        }

        for (int i = 0; i < 2; ++i) {
            input_color[i] = MakePrivateTex(device, MTLPixelFormatBGRA8Unorm, in_w, in_h, input_usage);
            if (!input_color[i]) {
                out_error = "Failed to allocate MetalFX input color textures";
                return false;
            }
        }
        for (int i = 0; i < 3; ++i) {
            output_color[i] = MakePrivateTex(device, MTLPixelFormatBGRA8Unorm, out_w, out_h, output_usage);
            if (!output_color[i]) {
                out_error = "Failed to allocate MetalFX output color textures";
                return false;
            }
        }
        if (frame_interpolator) {
            interp_output = MakePrivateTex(device, MTLPixelFormatBGRA8Unorm, out_w, out_h, output_usage);
            if (!interp_output) {
                out_error = "Failed to allocate MetalFX interpolated output texture";
                return false;
            }
        }

        if (want_temporal || want_fi) {
            const std::uint32_t coarse_w = std::max(16u, (flow_w + 1u) / 2u);
            const std::uint32_t coarse_h = std::max(16u, (flow_h + 1u) / 2u);
            const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

            luma_curr[0] = MakePrivateTex(device, MTLPixelFormatR16Float, flow_w, flow_h, rw);
            luma_curr[1] = MakePrivateTex(device, MTLPixelFormatR16Float, coarse_w, coarse_h, rw);
            luma_prev[0] = MakePrivateTex(device, MTLPixelFormatR16Float, flow_w, flow_h, rw);
            luma_prev[1] = MakePrivateTex(device, MTLPixelFormatR16Float, coarse_w, coarse_h, rw);
            flow_coarse = MakePrivateTex(device, MTLPixelFormatRG16Float, coarse_w, coarse_h, rw);
            flow_fine = MakePrivateTex(device, MTLPixelFormatRG16Float, flow_w, flow_h, rw);
            motion_tex = MakePrivateTex(device, MTLPixelFormatRG16Float, motion_w, motion_h, motion_usage);
            reactive_tex = MakePrivateTex(device, MTLPixelFormatR8Unorm, motion_w, motion_h, reactive_usage);
            depth_tex = MakePrivateTex(device, MTLPixelFormatR32Float, motion_w, motion_h, depth_usage);

            if (!luma_curr[0] || !luma_curr[1] || !luma_prev[0] || !luma_prev[1] ||
                !flow_coarse || !flow_fine || !motion_tex || !reactive_tex || !depth_tex) {
                out_error = "Failed to allocate MetalFX optical flow textures";
                return false;
            }
        }

        if (!logged_active_config) {
            logged_active_config = true;
            const char* mode_name =
                want_temporal ? "Temporal+AA" : (want_spatial ? "Spatial" : "Off");
            std::fprintf(stderr,
                         "[armgt-metalfx] Active: upscaler=%s frame_interp=%s input=%ux%u output=%ux%u flow=%ux%u\n",
                         mode_name,
                         frame_interpolator ? "on" : "off",
                         in_w, in_h, out_w, out_h, motion_w, motion_h);
        }
        return true;
    }

    void EncodeOpticalFlow(id<MTLCommandBuffer> cmd,
                           id<MTLTexture> curr_tex,
                           id<MTLTexture> prev_tex,
                           std::uint32_t buf_idx) {
        // Zero this frame's stats buffer on the GPU timeline (no CPU/GPU race).
        id<MTLBlitCommandEncoder> clear_enc = [cmd blitCommandEncoder];
        if (clear_enc) {
            [clear_enc fillBuffer:diff_stats_buf[buf_idx] range:NSMakeRange(0, sizeof(std::uint32_t) * 4) value:0];
            [clear_enc endEncoding];
        }

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return;
        enc.label = @"metalfx-optical-flow";

        const auto flow_w = static_cast<std::uint32_t>(flow_fine.width);
        const auto flow_h = static_cast<std::uint32_t>(flow_fine.height);
        const auto coarse_w = static_cast<std::uint32_t>(flow_coarse.width);
        const auto coarse_h = static_cast<std::uint32_t>(flow_coarse.height);

        // 1. Extract luma directly at compact flow resolution (<= 480x270)
        [enc setTexture:curr_tex atIndex:0];
        [enc setTexture:luma_curr[0] atIndex:1];
        Dispatch2D(enc, luma_pso, flow_w, flow_h);

        [enc setTexture:prev_tex atIndex:0];
        [enc setTexture:luma_prev[0] atIndex:1];
        Dispatch2D(enc, luma_pso, flow_w, flow_h);

        // 2. Downsample 2x to coarse level (<= 240x135)
        [enc setTexture:luma_curr[0] atIndex:0];
        [enc setTexture:luma_curr[1] atIndex:1];
        Dispatch2D(enc, downsample_pso, coarse_w, coarse_h);

        [enc setTexture:luma_prev[0] atIndex:0];
        [enc setTexture:luma_prev[1] atIndex:1];
        Dispatch2D(enc, downsample_pso, coarse_w, coarse_h);

        // 3. Coarse optical flow at <= 240x135 (radius 2; read dummy_flow_tex to avoid R/W alias!)
        {
            const FlowParams fp{coarse_w, coarse_h, 2, 0.0f, 8.0f};
            [enc setTexture:luma_curr[1] atIndex:0];
            [enc setTexture:luma_prev[1] atIndex:1];
            [enc setTexture:dummy_flow_tex atIndex:2];
            [enc setTexture:flow_coarse atIndex:3];
            [enc setBytes:&fp length:sizeof(fp) atIndex:0];
            Dispatch2D(enc, flow_pso, coarse_w, coarse_h);
        }

        // 4. Refined optical flow at <= 480x270 (radius 1 around 2x coarse prior)
        {
            const FlowParams fp{flow_w, flow_h, 1, 2.0f, 18.0f};
            [enc setTexture:luma_curr[0] atIndex:0];
            [enc setTexture:luma_prev[0] atIndex:1];
            [enc setTexture:flow_coarse atIndex:2];
            [enc setTexture:flow_fine atIndex:3];
            [enc setBytes:&fp length:sizeof(fp) atIndex:0];
            Dispatch2D(enc, flow_pso, flow_w, flow_h);
        }

        // 5. Smooth & write motion/reactive/depth at motion_w x motion_h
        {
            const float scale[2] = {
                static_cast<float>(motion_w) / static_cast<float>(flow_w),
                static_cast<float>(motion_h) / static_cast<float>(flow_h),
            };
            [enc setTexture:flow_fine atIndex:0];
            [enc setTexture:luma_curr[0] atIndex:1];
            [enc setTexture:luma_prev[0] atIndex:2];
            [enc setTexture:motion_tex atIndex:3];
            [enc setTexture:reactive_tex atIndex:4];
            [enc setTexture:depth_tex atIndex:5];
            [enc setBuffer:diff_stats_buf[buf_idx] offset:0 atIndex:0];
            [enc setBytes:scale length:sizeof(scale) atIndex:1];
            Dispatch2D(enc, finalize_pso, motion_w, motion_h);
        }

        [enc endEncoding];
    }
};

MetalFxPipeline::MetalFxPipeline() : impl_(new Impl()) {}
MetalFxPipeline::~MetalFxPipeline() {
    Shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool MetalFxPipeline::Initialize(id<MTLDevice> device,
                                 const MetalFxConfig& config,
                                 std::string& out_error) {
    Shutdown();
    config_ = config;
    impl_->device = device;
    if (!device) {
        out_error = "MetalFxPipeline requires a valid MTLDevice";
        return false;
    }

    impl_->spatial_supported = [MTLFXSpatialScalerDescriptor supportsDevice:device];
    impl_->temporal_supported = [MTLFXTemporalScalerDescriptor supportsDevice:device];
    if (@available(macOS 14.0, *)) {
        if (impl_->temporal_supported) {
            impl_->temporal_max_scale =
                [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
            if (impl_->temporal_max_scale < 1.0f) impl_->temporal_max_scale = 3.0f;
        }
    }
    if (@available(macOS 26.0, *)) {
        impl_->frame_interp_supported = [MTLFXFrameInterpolatorDescriptor supportsDevice:device];
    }

    if (IsEnabled()) {
        if (!impl_->BuildFlowShaders(out_error)) {
            return false;
        }
    }
    impl_->initialized = true;
    return true;
}

void MetalFxPipeline::Shutdown() {
    if (!impl_) return;
    impl_->ReleaseSizedResources();
    impl_->prep_pso = nil;
    impl_->luma_pso = nil;
    impl_->downsample_pso = nil;
    impl_->flow_pso = nil;
    impl_->finalize_pso = nil;
    impl_->dummy_flow_tex = nil;
    impl_->diff_stats_buf[0] = nil;
    impl_->diff_stats_buf[1] = nil;
    impl_->diff_stats_valid[0] = false;
    impl_->diff_stats_valid[1] = false;
    impl_->device = nil;
    impl_->initialized = false;
}

void MetalFxPipeline::ResetHistory() {
    if (!impl_) return;
    impl_->has_prev_input = false;
    impl_->has_prev_output = false;
    impl_->diff_stats_valid[0] = false;
    impl_->diff_stats_valid[1] = false;
}

bool MetalFxPipeline::IsEnabled() const noexcept {
    if (!impl_) return false;
    const bool up = (config_.upscaler == MetalFxUpscalerMode::Spatial && impl_->spatial_supported) ||
                    (config_.upscaler == MetalFxUpscalerMode::Temporal && impl_->temporal_supported);
    const bool fi = config_.frame_interpolation && impl_->frame_interp_supported;
    return up || fi;
}

bool MetalFxPipeline::IsFrameInterpolationEnabled() const noexcept {
    return impl_ && impl_->initialized && config_.frame_interpolation && impl_->frame_interp_supported;
}

MetalFxStats MetalFxPipeline::Stats() const noexcept {
    MetalFxStats s{};
    if (!impl_) return s;
    s.spatial_supported = impl_->spatial_supported;
    s.temporal_supported = impl_->temporal_supported;
    s.frame_interp_supported = impl_->frame_interp_supported;
    s.active_input_width = impl_->in_w;
    s.active_input_height = impl_->in_h;
    s.active_output_width = impl_->out_w;
    s.active_output_height = impl_->out_h;
    s.upscaled_frames = impl_->upscaled_frames;
    s.interpolated_frames = impl_->interpolated_frames;
    s.scene_cuts = impl_->scene_cuts;
    return s;
}

bool MetalFxPipeline::EncodeFrame(id<MTLCommandBuffer> cmd,
                                  id<MTLTexture> source,
                                  std::uint32_t output_width,
                                  std::uint32_t output_height,
                                  double delta_time_sec,
                                  bool is_repeated_frame,
                                  MetalFxFrameOutput& out,
                                  std::string& out_error,
                                  bool allow_frame_interp) {
    out = {};
    out.primary_texture = source;
    if (!impl_ || !impl_->initialized || !cmd || !source || !IsEnabled()) {
        return true;
    }

    const std::uint32_t src_w = static_cast<std::uint32_t>(source.width);
    const std::uint32_t src_h = static_cast<std::uint32_t>(source.height);
    const std::uint32_t out_w = std::max(kMinDimension, output_width > 0 ? output_width : src_w);
    const std::uint32_t out_h = std::max(kMinDimension, output_height > 0 ? output_height : src_h);

    const float max_scale = (config_.upscaler == MetalFxUpscalerMode::Temporal)
                                ? impl_->temporal_max_scale
                                : 4.0f;
    const auto [in_w, in_h] =
        ComputeEffectiveInputSize(config_, src_w, src_h, out_w, out_h, max_scale);

    if (!impl_->EnsureResources(config_, in_w, in_h, out_w, out_h, out_error)) {
        return false;
    }

    const std::uint32_t curr_idx = impl_->hist_idx;
    const std::uint32_t prev_idx = curr_idx ^ 1u;
    const std::uint32_t curr_out_idx = impl_->out_hist_idx;
    const std::uint32_t prev_out_idx = (curr_out_idx + 2u) % 3u;
    id<MTLTexture> curr_in = impl_->input_color[curr_idx];
    id<MTLTexture> prev_in = impl_->input_color[prev_idx];
    id<MTLTexture> curr_out = impl_->output_color[curr_out_idx];
    id<MTLTexture> prev_out = impl_->output_color[prev_out_idx];

    // Check scene-cut metric from the previous completed slot.
    bool scene_cut = false;
    if (impl_->has_prev_input && impl_->diff_stats_valid[prev_idx] && impl_->diff_stats_buf[prev_idx]) {
        const auto* stats = static_cast<const std::uint32_t*>(impl_->diff_stats_buf[prev_idx].contents);
        if (stats[1] > 0) {
            const float mean_diff =
                static_cast<float>(stats[0]) / (1024.0f * static_cast<float>(stats[1]));
            if (mean_diff > 0.24f) {
                scene_cut = true;
                ++impl_->scene_cuts;
            }
        }
    }
    if (delta_time_sec > 0.15) {
        scene_cut = true;
    }
    out.scene_cut = scene_cut;

    // 1. Prepare private BGRA8Unorm input at (in_w x in_h)
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            out_error = "Failed to create MetalFX prep compute encoder";
            return false;
        }
        enc.label = @"metalfx-prep-input";
        const PrepParams pp{in_w, in_h};
        [enc setTexture:source atIndex:0];
        [enc setTexture:curr_in atIndex:1];
        [enc setBytes:&pp length:sizeof(pp) atIndex:0];
        Dispatch2D(enc, impl_->prep_pso, in_w, in_h);
        [enc endEncoding];
    }

    // 2. Compute lightweight optical flow (<= 480x270) when Temporal or active Frame Interpolation needs it
    const bool need_flow =
        (impl_->temporal_scaler != nil) ||
        (impl_->frame_interpolator != nil && allow_frame_interp && !is_repeated_frame);
    impl_->diff_stats_valid[curr_idx] = need_flow;
    if (need_flow) {
        impl_->EncodeOpticalFlow(cmd, curr_in, impl_->has_prev_input ? prev_in : curr_in, curr_idx);
    }

    // 3. Upscaling pass -> curr_out (out_w x out_h)
    if (impl_->spatial_scaler) {
        impl_->spatial_scaler.colorTexture = curr_in;
        impl_->spatial_scaler.inputContentWidth = in_w;
        impl_->spatial_scaler.inputContentHeight = in_h;
        impl_->spatial_scaler.outputTexture = curr_out;
        [impl_->spatial_scaler encodeToCommandBuffer:cmd];
        ++impl_->upscaled_frames;
    } else if (impl_->temporal_scaler) {
        impl_->temporal_scaler.colorTexture = curr_in;
        impl_->temporal_scaler.depthTexture = impl_->depth_tex;
        impl_->temporal_scaler.motionTexture = impl_->motion_tex;
        if (@available(macOS 14.4, *)) {
            impl_->temporal_scaler.reactiveMaskTexture = impl_->reactive_tex;
        }
        impl_->temporal_scaler.outputTexture = curr_out;
        impl_->temporal_scaler.inputContentWidth = in_w;
        impl_->temporal_scaler.inputContentHeight = in_h;
        impl_->temporal_scaler.jitterOffsetX = 0.0f;
        impl_->temporal_scaler.jitterOffsetY = 0.0f;
        impl_->temporal_scaler.motionVectorScaleX = 1.0f;
        impl_->temporal_scaler.motionVectorScaleY = 1.0f;
        impl_->temporal_scaler.depthReversed = YES;
        impl_->temporal_scaler.reset = (!impl_->has_prev_input || scene_cut) ? YES : NO;
        [impl_->temporal_scaler encodeToCommandBuffer:cmd];
        ++impl_->upscaled_frames;
    } else {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            out_error = "Failed to create MetalFX output copy compute encoder";
            return false;
        }
        const PrepParams pp{out_w, out_h};
        [enc setTexture:source atIndex:0];
        [enc setTexture:curr_out atIndex:1];
        [enc setBytes:&pp length:sizeof(pp) atIndex:0];
        Dispatch2D(enc, impl_->prep_pso, out_w, out_h);
        [enc endEncoding];
    }

    out.primary_texture = curr_out;

    // 4. Frame Interpolation pass -> interp_output (midpoint between prev_out and curr_out)
    if (impl_->frame_interpolator && allow_frame_interp && !is_repeated_frame) {
        if (@available(macOS 26.0, *)) {
            id<MTLFXFrameInterpolator> fi =
                static_cast<id<MTLFXFrameInterpolator>>(impl_->frame_interpolator);
            const bool reset_fi = !impl_->has_prev_output || scene_cut;
            fi.colorTexture = curr_out;
            fi.prevColorTexture = impl_->has_prev_output ? prev_out : curr_out;
            fi.depthTexture = impl_->depth_tex;
            fi.motionTexture = impl_->motion_tex;
            fi.outputTexture = impl_->interp_output;
            fi.motionVectorScaleX = 1.0f;
            fi.motionVectorScaleY = 1.0f;
            fi.jitterOffsetX = 0.0f;
            fi.jitterOffsetY = 0.0f;
            fi.depthReversed = YES;
            fi.nearPlane = 0.1f;
            fi.farPlane = 1000.0f;
            fi.fieldOfView = 60.0f;
            fi.aspectRatio = static_cast<float>(out_w) / static_cast<float>(out_h);
            fi.deltaTime = static_cast<float>(std::clamp(delta_time_sec, 0.004, 0.1));
            fi.shouldResetHistory = reset_fi ? YES : NO;
            [fi encodeToCommandBuffer:cmd];

            if (!reset_fi) {
                out.interpolated_texture = impl_->interp_output;
                ++impl_->interpolated_frames;
            }
        }
    }

    if (!is_repeated_frame) {
        impl_->has_prev_input = true;
        impl_->has_prev_output = true;
        impl_->hist_idx = prev_idx;
        impl_->out_hist_idx = (curr_out_idx + 1u) % 3u;
    }
    return true;
}

} // namespace armgt
