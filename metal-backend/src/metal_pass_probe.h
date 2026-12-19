#pragma once

#include "armgt/metal_backend.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "metal_raster_pipeline.h"

#include <filesystem>
#include <set>
#include <unistd.h>

namespace armgt {

// A one-flip capture of the actual shader inputs and render targets. Optical samples
// are a 32x18 grid of linear half4, in pixel order, including sample 0 for MSAA.
class MetalPassProbe {
    static constexpr unsigned width = 32, height = 18;
    static constexpr unsigned sample_bytes = width * height * 8;
    std::filesystem::path root;
    std::shared_ptr<FILE> index;
    std::shared_ptr<FILE> payload;
    NSUInteger next_offset = 0;
    unsigned pass = 0;
    bool frame_png_saved = false;
    std::set<std::size_t> programs;
    id<MTLLibrary> library = nil;
    NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* pipelines = nil;

    void Image(id<MTLCommandBuffer> commands, id<MTLTexture> tex, unsigned slice, const char* role,
               unsigned slot, std::uint64_t guest) {
        if (!tex || next_offset >= 64u * 1024u * 1024u) return;
        const bool depth = tex.pixelFormat == MTLPixelFormatDepth32Float ||
                           tex.pixelFormat == MTLPixelFormatDepth16Unorm ||
                           tex.pixelFormat == MTLPixelFormatDepth32Float_Stencil8;
        NSString* name = nil;
        switch (tex.textureType) {
        case MTLTextureType2D: name = depth ? @"dep2" : @"col2"; break;
        case MTLTextureType2DArray: name = depth ? @"depA" : @"colA"; break;
        case MTLTextureType2DMultisample: name = depth ? @"depM" : @"colM"; break;
        default: break;
        }
        switch (tex.pixelFormat) {
        case MTLPixelFormatR8Uint: case MTLPixelFormatRGBA8Uint: case MTLPixelFormatR16Uint:
        case MTLPixelFormatRGBA16Uint: case MTLPixelFormatRG32Uint: case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint: case MTLPixelFormatStencil8: name = nil; break;
        default: break;
        }
        id<MTLComputePipelineState> pipeline = name ? pipelines[name] : nil;
        if (!pipeline && name && library) {
            NSError* error = nil;
            auto function = [library newFunctionWithName:name];
            if (function) pipeline = [commands.device newComputePipelineStateWithFunction:function error:&error];
            if (pipeline) pipelines[name] = pipeline;
        }
        bool readable = pipeline && !tex.framebufferOnly &&
            (tex.usage == MTLTextureUsageUnknown || (tex.usage & MTLTextureUsageShaderRead));
        auto out = readable ? [commands.device newBufferWithLength:sample_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLComputeCommandEncoder> encoder = out ? [commands computeCommandEncoder] : nil;
        std::fprintf(index.get(),"image %u %s %u %llx %llu %lu %lu %lu %lu %u %lld\n", pass, role, slot, guest,
            tex.gpuResourceID._impl, tex.width, tex.height, tex.pixelFormat, tex.textureType, slice,
            encoder ? static_cast<long long>(next_offset) : -1ll);
        if (!encoder) return;
        [encoder setComputePipelineState:pipeline];
        [encoder setTexture:tex atIndex:0];
        [encoder setBuffer:out offset:0 atIndex:0];
        [encoder setBytes:&slice length:sizeof(slice) atIndex:1];
        [encoder dispatchThreads:MTLSizeMake(width,height,1) threadsPerThreadgroup:MTLSizeMake(8,6,1)];
        [encoder endEncoding];
        auto file = payload;
        const auto offset = next_offset;
        next_offset += sample_bytes;
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusCompleted) pwrite(fileno(file.get()),out.contents,sample_bytes,offset);
        }];
    }

    void Buffer(id<MTLCommandBuffer> commands, const MetalTessellationBuffer& input, unsigned slot) {
        const auto len = std::min<NSUInteger>(input.length, 4096);
        if (!len || next_offset + len > 64u * 1024u * 1024u) return;
        auto out = [commands.device newBufferWithLength:len options:MTLResourceStorageModeShared];
        auto copy = out ? [commands blitCommandEncoder] : nil;
        if (!copy) return;
        [copy copyFromBuffer:input.buffer sourceOffset:input.offset toBuffer:out destinationOffset:0 size:len];
        [copy endEncoding];
        auto file = payload;
        const auto offset = next_offset;
        next_offset += len;
        std::fprintf(index.get(),"buffer %u %u %lu %lu %lu\n",pass,slot,input.length,len,offset);
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusCompleted) pwrite(fileno(file.get()),out.contents,len,offset);
        }];
    }

public:
    static std::shared_ptr<MetalPassProbe> Open(const std::filesystem::path& dir, std::uint64_t flip, id<MTLDevice> device) {
        std::error_code ec;
        if (!std::filesystem::remove(dir / "capture",ec)) return {};
        auto p = std::make_shared<MetalPassProbe>();
        p->root = dir / ("flip-" + std::to_string(flip));
        if (!std::filesystem::create_directory(p->root,ec)) return {};
        p->index.reset(std::fopen((p->root/"index.txt").c_str(),"w"),[](FILE* f){if(f) std::fclose(f);});
        p->payload.reset(std::fopen((p->root/"pixels.bin").c_str(),"wb"),[](FILE* f){if(f) std::fclose(f);});
        if (!p->index || !p->payload) return {};
        NSString* source = @R"msl(
#include <metal_stdlib>
using namespace metal;
#define PROBE(NAME,TYPE,VALUE) \
kernel void NAME(TYPE<float,access::read> img [[texture(0)]], device half4* result [[buffer(0)]], \
constant uint& layer [[buffer(1)]], uint2 p [[thread_position_in_grid]]) { \
uint2 uv=(2*p+1)*uint2(img.get_width(),img.get_height())/uint2(64,36); \
result[p.y*32+p.x]=half4(VALUE); }
PROBE(col2,texture2d,img.read(uv))
PROBE(colA,texture2d_array,img.read(uv,layer))
PROBE(colM,texture2d_ms,img.read(uv,0))
PROBE(dep2,depth2d,img.read(uv))
PROBE(depA,depth2d_array,img.read(uv,layer))
PROBE(depM,depth2d_ms,img.read(uv,0))
)msl";
        NSError* error = nil;
        p->library = [device newLibraryWithSource:source options:nil error:&error];
        if (!p->library) {
            std::fprintf(stderr,"[armgt-pass-probe] %s\n",error.localizedDescription.UTF8String);
            return {};
        }
        p->pipelines = [NSMutableDictionary new];
        std::fprintf(stderr,"[armgt-pass-probe] capture after presented=%llu into %s\n",flip,p->root.c_str());
        return p;
    }

    const std::filesystem::path& Root() const { return root; }
    unsigned Passes() const { return pass; }
    bool FramePngSaved() const { return frame_png_saved; }
    void MarkFramePngSaved() { frame_png_saved = true; }

    void RecordSkipped(const MetalGuestDraw& draw, std::size_t draw_count, const char* kind,
                       unsigned site, std::string_view reason,
                       const MetalVerifiedShaderStage* vs_stage = nullptr,
                       const MetalVerifiedShaderStage* ps_stage = nullptr) {
        if (!index || ++pass > 8192) return;
        const auto& state = draw.state;
        const auto vs = state.Program(MetalGuestGraphicsStage::Vs).Address();
        const auto ps_addr = state.Program(MetalGuestGraphicsStage::Ps).Address();
        const auto ps_hash = ps_stage && ps_stage->program.orb_hash ? *ps_stage->program.orb_hash : ps_addr;
        const auto vs_hash = vs_stage && vs_stage->program.orb_hash ? *vs_stage->program.orb_hash : vs;
        const auto vsw = vs_stage ? vs_stage->program.gcn.Get().size() : 0u;
        const auto psw = ps_stage ? ps_stage->program.gcn.Get().size() : 0u;
        std::fprintf(index.get(),
            "skip %u %llx %llx %llx %u n=%zu %x %x %x %x kind=%s site=%u vsh=%llx vsw=%zu psw=%zu "
            "cb=%x cm=%x/%x ce=%x prim=%u st=%x reason=%.*s",
            pass, static_cast<unsigned long long>(vs), static_cast<unsigned long long>(ps_addr),
            static_cast<unsigned long long>(ps_hash), draw.count, draw_count,
            state.depth.control, state.depth.render_control, state.shaders.color_control,
            state.shaders.blend_control[0], kind ? kind : "skip", site,
            static_cast<unsigned long long>(vs_hash), vsw, psw,
            state.color.info, state.color_target_mask, state.shaders.color_shader_mask,
            state.color_export, state.primitive, state.stage_enable,
            static_cast<int>(reason.size()), reason.data());
        if (state.primitive == 9) {
            const auto& ls = state.Program(MetalGuestGraphicsStage::Ls);
            const auto& hs = state.Program(MetalGuestGraphicsStage::Hs);
            const auto& ds = state.Program(MetalGuestGraphicsStage::Vs);
            std::fprintf(index.get(),
                " lshs=%x tc=%x ls=%x/%x hs=%x/%x ds=%x/%x hs6=%x idx=%u itype=%u fidx=%u ioff=%u init=%x cap=%u rst=%u inst=%u",
                state.ls_hs_config, state.tess_config, ls.Resources1(), ls.Resources2(),
                hs.Resources1(), hs.Resources2(), ds.Resources1(), ds.Resources2(), hs.UserData()[6],
                unsigned(draw.ExplicitlyIndexed()), state.index_type,
                draw.indices ? draw.indices->first_index : 0u, state.index_offset,
                draw.initiator, draw.indices ? draw.indices->capacity : 0u,
                state.primitive_restart, state.instances);
        }
        std::fputc('\n', index.get());
        std::fflush(index.get());
    }

    void Record(id<MTLCommandBuffer> commands, const MetalGuestDraw& draw, const MetalRasterTarget& target,
                const MetalVerifiedShaderStage* ps, std::span<const MetalTessellationResource> resources,
                const char* kind = "raster", const MetalVerifiedShaderStage* vs_stage = nullptr,
                std::size_t draw_count = 1) {
        if (++pass > 8192) return;
        const auto& state = draw.state;
        const auto vs = state.Program(MetalGuestGraphicsStage::Vs).Address();
        const auto ps_addr = state.Program(MetalGuestGraphicsStage::Ps).Address();
        const auto hash = ps && ps->program.orb_hash ? *ps->program.orb_hash : ps_addr;
        const auto vs_hash = vs_stage && vs_stage->program.orb_hash ? *vs_stage->program.orb_hash : vs;
        const auto vsw = vs_stage ? vs_stage->program.gcn.Get().size() : 0u;
        const auto psw = ps ? ps->program.gcn.Get().size() : 0u;
        std::fprintf(index.get(),"draw %u %llx %llx %llx %u %x %x %x %x kind=%s vsh=%llx poly=%x clip=%x dro=%x prim=%u po=%.4g/%.4g/%.4g/%.4g/%.4g n=%zu vsw=%zu psw=%zu cb=%x cm=%x/%x ce=%x\n",
            pass,vs,ps_addr,hash,draw.count,
            state.depth.control,state.depth.render_control,state.shaders.color_control,state.shaders.blend_control[0],
            kind, static_cast<unsigned long long>(vs_hash), state.polygon_control, state.shaders.clipper_control,
            state.depth_render_override, state.primitive,
            state.poly_offset.front_offset, state.poly_offset.front_scale,
            state.poly_offset.back_offset, state.poly_offset.back_scale, state.poly_offset.clamp,
            draw_count, vsw, psw, state.color.info, state.color_target_mask,
            state.shaders.color_shader_mask, state.color_export);
        const bool new_shader = ps && programs.insert(hash).second;
        if (new_shader && !ps->program.spirv.empty()) {
            if (auto* file = std::fopen((root/(std::to_string(hash)+".spv")).c_str(),"wb")) {
                std::fwrite(ps->program.spirv.data(),4,ps->program.spirv.size(),file);
                std::fclose(file);
            }
        }
        if (vs_stage && programs.insert(vs_hash ^ 0x56535653ull).second && !vs_stage->program.spirv.empty()) {
            if (auto* file = std::fopen((root/("vs_"+std::to_string(vs_hash)+".spv")).c_str(),"wb")) {
                std::fwrite(vs_stage->program.spirv.data(),4,vs_stage->program.spirv.size(),file);
                std::fclose(file);
            }
        }
        if (new_shader || draw.count <= 6) {
            for (unsigned slot = 0; slot < resources.size(); ++slot) {
                const auto& value = resources[slot];
                if (const auto* tex = std::get_if<id<MTLTexture>>(&value)) Image(commands,*tex,0,"input",slot,0);
                else if (const auto* pair = std::get_if<MetalTessellationSampledTexture>(&value)) Image(commands,pair->texture,0,"input",slot,0);
                else if (const auto* buffer = std::get_if<MetalTessellationBuffer>(&value)) Buffer(commands,*buffer,slot);
            }
        }
        for (unsigned slot = 0; slot < kMetalColorAttachments; ++slot) {
            const auto color = target.ColorAttachment(slot);
            Image(commands,color.texture,color.slices.first,"color",slot,std::uint64_t{state.ColorTarget(slot).base} << 8);
        }
        if (target.depth && (new_shader || draw.count <= 6 || !target.color))
            Image(commands,target.depth,target.depth_slices.first,"depth",0,std::uint64_t{state.depth.z_read_base} << 8);
        std::fflush(index.get());
    }

    void RecordTessMeta(id<MTLCommandBuffer> commands, const MetalGuestDraw& draw, const MetalRasterTarget& target,
                        const std::array<const MetalVerifiedShaderStage*, 4>& verified,
                        std::span<const MetalTessellationResource> hs_resources) {
        const auto hs_hash = verified[1] && verified[1]->program.orb_hash
            ? *verified[1]->program.orb_hash : draw.state.Program(MetalGuestGraphicsStage::Hs).Address();
        const auto ls_hash = verified[0] && verified[0]->program.orb_hash
            ? *verified[0]->program.orb_hash : draw.state.Program(MetalGuestGraphicsStage::Ls).Address();
        if (verified[1] && programs.insert(hs_hash ^ 0x48534853ull).second) {
            if (auto* f = std::fopen((root / ("hs_" + std::to_string(hs_hash) + ".spv")).c_str(), "wb")) {
                std::fwrite(verified[1]->program.spirv.data(), 4, verified[1]->program.spirv.size(), f);
                std::fclose(f);
            }
        }
        std::fprintf(index.get(), "tess_meta %u ls=%llx hs=%llx ds=%llx ps=%llx lshs=%x tess=%x nres=%zu",
                     pass,
                     static_cast<unsigned long long>(ls_hash),
                     static_cast<unsigned long long>(hs_hash),
                     static_cast<unsigned long long>(verified[2] && verified[2]->program.orb_hash ? *verified[2]->program.orb_hash : 0ull),
                     static_cast<unsigned long long>(verified[3] && verified[3]->program.orb_hash ? *verified[3]->program.orb_hash : 0ull),
                     draw.state.ls_hs_config, draw.state.tess_config, hs_resources.size());
        for (std::size_t ri = 0; ri < hs_resources.size(); ++ri) {
            const auto& r = hs_resources[ri];
            if (const auto* st = std::get_if<MetalTessellationSampledTexture>(&r)) {
                id<MTLTexture> t = st->texture;
                std::fprintf(index.get(), " hs_tex[%zu]=%lux%lu_m%lu_fmt%lu",
                             ri, static_cast<unsigned long>(t.width), static_cast<unsigned long>(t.height),
                             static_cast<unsigned long>(t.mipmapLevelCount), static_cast<unsigned long>(t.pixelFormat));
            } else if (const auto* t = std::get_if<id<MTLTexture>>(&r)) {
                std::fprintf(index.get(), " hs_img[%zu]=%lux%lu_m%lu_fmt%lu",
                             ri, static_cast<unsigned long>((*t).width), static_cast<unsigned long>((*t).height),
                             static_cast<unsigned long>((*t).mipmapLevelCount), static_cast<unsigned long>((*t).pixelFormat));
            }
        }
        std::fprintf(index.get(), "\n");
        std::fflush(index.get());
        if (target.color && target.color.width == 1920 && target.color.height == 1080) {
            for (unsigned slot = 0; slot < hs_resources.size(); ++slot) {
                const auto& val = hs_resources[slot];
                if (const auto* st = std::get_if<MetalTessellationSampledTexture>(&val)) {
                    Image(commands, st->texture, 0, "hs_tex", slot, 0);
                } else if (const auto* buf = std::get_if<MetalTessellationBuffer>(&val)) {
                    if (buf->length <= 1024) Buffer(commands, *buf, 100 + slot);
                }
            }
        }
    }

    void RecordCompute(id<MTLCommandBuffer> commands, std::uint64_t shader_addr, std::uint64_t hash,
                       std::array<std::uint32_t, 3> dims, std::array<std::uint32_t, 3> wg,
                       const MetalShaderStageInputs& inputs, const MetalShaderStageLayout& layout,
                       std::span<const MetalTessellationResource> resources,
                       const MetalVerifiedShaderStage* cs) {
        if (++pass > 8192) return;
        std::fprintf(index.get(), "cs %u %llx %llx %ux%ux%u %ux%ux%u\n", pass, shader_addr, hash,
                     dims[0], dims[1], dims[2], wg[0], wg[1], wg[2]);
        if (cs && programs.insert(hash ^ 0xc5c5c5c5ull).second && !cs->program.spirv.empty()) {
            if (auto* file = std::fopen((root / ("cs_" + std::to_string(hash) + ".spv")).c_str(), "wb")) {
                std::fwrite(cs->program.spirv.data(), 4, cs->program.spirv.size(), file);
                std::fclose(file);
            }
        }
        for (unsigned slot = 0; slot < resources.size() && slot < inputs.bindings.size(); ++slot) {
            const auto& value = resources[slot];
            const bool wr = slot < layout.arguments.size() && layout.arguments[slot].writable;
            if (const auto* buf = std::get_if<MetalTessellationBuffer>(&value)) {
                std::uint64_t guest = 0;
                if (const auto* bi = std::get_if<std::size_t>(&inputs.bindings[slot])) {
                    if (*bi < inputs.guest_buffers.size()) guest = inputs.guest_buffers[*bi].address;
                }
                const auto len = std::min<NSUInteger>(buf->length, 512);
                if (len && next_offset + len <= 64u * 1024u * 1024u) {
                    auto out = [commands.device newBufferWithLength:len options:MTLResourceStorageModeShared];
                    auto copy = out ? [commands blitCommandEncoder] : nil;
                    if (copy) {
                        [copy copyFromBuffer:buf->buffer sourceOffset:buf->offset toBuffer:out destinationOffset:0 size:len];
                        [copy endEncoding];
                        auto file = payload;
                        const auto offset = next_offset;
                        next_offset += len;
                        std::fprintf(index.get(), "csbuf %u %u %llx %lu %lu %d %lu\n",
                                     pass, slot, guest, buf->length, len, wr ? 1 : 0, offset);
                        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
                            if (done.status == MTLCommandBufferStatusCompleted)
                                pwrite(fileno(file.get()), out.contents, len, offset);
                        }];
                    }
                }
            } else if (const auto* tex = std::get_if<id<MTLTexture>>(&value)) {
                std::uint64_t guest = 0;
                if (const auto* img = inputs.GetTexture(inputs.bindings[slot])) guest = img->address;
                else if (const auto* dep = std::get_if<MetalGuestSampledDepth>(&inputs.bindings[slot])) guest = dep->surface.address;
                Image(commands, *tex, 0, wr ? "csout" : "csin", slot, guest);
            } else if (const auto* pair = std::get_if<MetalTessellationSampledTexture>(&value)) {
                std::uint64_t guest = 0;
                if (const auto* img = inputs.GetTexture(inputs.bindings[slot])) guest = img->address;
                else if (const auto* dep = std::get_if<MetalGuestSampledDepth>(&inputs.bindings[slot])) guest = dep->surface.address;
                Image(commands, pair->texture, 0, wr ? "csout" : "csin", slot, guest);
            }
        }
        std::fflush(index.get());
    }
};

} // namespace armgt
