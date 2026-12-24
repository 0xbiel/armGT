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
    // ARMGT_PASS_PROBE_GRID=N samples N columns (a multiple of 16) instead of 32.
    static unsigned GridWidth() {
        static const unsigned n = [] {
            const char* text = std::getenv("ARMGT_PASS_PROBE_GRID");
            return text ? std::clamp(static_cast<unsigned>(std::atoi(text)) / 16u, 2u, 60u) * 16u : 32u;
        }();
        return n;
    }
    const unsigned width = GridWidth(), height = width * 9 / 16;
    const unsigned sample_bytes = width * height * 8;
    const NSUInteger limit = width > 32 ? 900u * 1024u * 1024u : 64u * 1024u * 1024u;
    std::filesystem::path root;
    std::shared_ptr<FILE> index;
    std::shared_ptr<FILE> payload;
    NSUInteger next_offset = 0;
    unsigned pass = 0;
    std::set<std::size_t> programs;
    id<MTLLibrary> library = nil;
    NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* pipelines = nil;

    void Image(id<MTLCommandBuffer> commands, id<MTLTexture> tex, unsigned slice, const char* role,
               unsigned slot, std::uint64_t guest) {
        if (!tex || next_offset >= limit) return;
        const bool depth = tex.pixelFormat == MTLPixelFormatDepth32Float || tex.pixelFormat == MTLPixelFormatDepth16Unorm;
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
        const auto bytes = sample_bytes;
        next_offset += bytes;
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusCompleted) pwrite(fileno(file.get()),out.contents,bytes,offset);
        }];
    }

    void Buffer(id<MTLCommandBuffer> commands, const MetalTessellationBuffer& input, unsigned slot) {
        const auto len = std::min<NSUInteger>(input.length, 4096);
        if (!len || next_offset + len > limit) return;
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
constant uint& layer [[buffer(1)]], uint2 size [[threads_per_grid]], uint2 p [[thread_position_in_grid]]) { \
uint2 uv=(2*p+1)*uint2(img.get_width(),img.get_height())/(2*size); \
result[p.y*size.x+p.x]=half4(VALUE); }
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

    // ARMGT_PASS_PROBE_PS=hash[,hash]: keep every texture those pixel shaders use, whole, once.
    struct Kept { std::uint64_t hash; std::size_t slot; id<MTLTexture> texture; std::array<std::uint32_t, 8> words; };
    std::vector<Kept> kept;
    std::set<std::uint64_t> kept_hashes;
    static bool Wants(std::uint64_t hash) {
        static const std::vector<std::uint64_t> list = [] {
            std::vector<std::uint64_t> out;
            for (const char* p = std::getenv("ARMGT_PASS_PROBE_PS"); p && *p;) {
                char* end = nullptr;
                const auto v = std::strtoull(p, &end, 16);
                if (end == p) break;
                out.push_back(v);
                p = *end ? end + 1 : end;
            }
            return out;
        }();
        return std::ranges::find(list, hash) != list.end();
    }
    void Keep(std::uint64_t hash, std::size_t slot, id<MTLTexture> texture, const std::array<std::uint32_t, 8>& words) {
        if (texture && !kept_hashes.contains(hash)) kept.push_back({hash, slot, texture, words});
    }
    void KeepBuffer(std::uint64_t hash, std::size_t slot, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger length) {
        if (kept_hashes.contains(hash)) return;
        char name[96];
        std::snprintf(name, sizeof(name), "buf_%llx_%zu", static_cast<unsigned long long>(hash), slot);
        std::fprintf(index.get(), "keepbuf %s %lu\n", name, length);
        if (auto* file = std::fopen((root / name).c_str(), "wb")) {
            std::fwrite(static_cast<const std::byte*>(buffer.contents) + offset, 1,
                        std::min<NSUInteger>(length, buffer.length - offset), file);
            std::fclose(file);
        }
    }
    void Note(std::size_t slot, id<MTLSamplerState> sampler) {
        std::fprintf(index.get(), "sampler %zu %s\n", slot, sampler.debugDescription.UTF8String);
    }
    void Words(std::uint64_t hash, std::span<const std::uint32_t> flat, std::span<const std::uint32_t> user) {
        std::fprintf(index.get(), "words %llx flat", static_cast<unsigned long long>(hash));
        for (const auto w : flat) std::fprintf(index.get(), " %08x", w);
        std::fprintf(index.get(), " user");
        for (const auto w : user) std::fprintf(index.get(), " %08x", w);
        std::fprintf(index.get(), "\n");
    }
    void WriteKept(id<MTLCommandBuffer> commands) {
        for (const auto& k : kept) {
            kept_hashes.insert(k.hash);
            auto t = k.texture;
            const auto f = t.pixelFormat;
            unsigned block = 1, bytes = 4;
            if (f >= MTLPixelFormatBC1_RGBA && f <= MTLPixelFormatBC7_RGBAUnorm_sRGB) {
                block = 4;
                bytes = f <= MTLPixelFormatBC1_RGBA_sRGB || f == MTLPixelFormatBC4_RUnorm || f == MTLPixelFormatBC4_RSnorm ? 8 : 16;
            } else if (f < MTLPixelFormatR16Unorm) bytes = 1;
            else if (f < MTLPixelFormatR32Uint) bytes = 2;
            else if (f >= MTLPixelFormatRG32Uint && f <= MTLPixelFormatRGBA16Float) bytes = 8;
            else if (f >= MTLPixelFormatRGBA32Uint && f <= MTLPixelFormatRGBA32Float) bytes = 16;
            const bool depth16 = f == MTLPixelFormatDepth16Unorm;
            if (depth16) bytes = 2;
            const NSUInteger slices = t.textureType == MTLTextureTypeCube ? 6 :
                t.textureType == MTLTextureTypeCubeArray ? t.arrayLength * 6 : t.arrayLength;
            char name[96];
            std::snprintf(name, sizeof(name), "tex_%llx_%zu", static_cast<unsigned long long>(k.hash), k.slot);
            std::fprintf(index.get(), "keep %s %lux%lux%lu slices=%lu mips=%lu fmt=%lu type=%lu block=%u bytes=%u words=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
                name, t.width, t.height, t.depth, slices, t.mipmapLevelCount, f, t.textureType, block, bytes, k.words[0], k.words[1],
                k.words[2], k.words[3], k.words[4], k.words[5], k.words[6], k.words[7]);
            if (t.sampleCount > 1) continue;
            for (NSUInteger level = 0; level < t.mipmapLevelCount; ++level) {
                const auto at = [level](NSUInteger v) { return std::max<NSUInteger>(v >> level, 1); };
                const NSUInteger w = at(t.width), h = at(t.height), d = at(t.depth);
                const NSUInteger row = (w + block - 1) / block * bytes, size = row * ((h + block - 1) / block);
                if (size * slices * d > 256u * 1024u * 1024u) continue;
                auto out = [commands.device newBufferWithLength:size * slices * d options:MTLResourceStorageModeShared];
                auto copy = [commands blitCommandEncoder];
                for (NSUInteger s = 0; s < slices; ++s) {
                    [copy copyFromTexture:t sourceSlice:s sourceLevel:level sourceOrigin:MTLOriginMake(0, 0, 0)
                               sourceSize:MTLSizeMake(w, h, d) toBuffer:out destinationOffset:s * size * d
                        destinationBytesPerRow:row destinationBytesPerImage:size];
                }
                [copy endEncoding];
                const auto suffix = level ? ".mip" + std::to_string(level) : std::string(".bin");
                const auto path = (root / (std::string(name) + suffix)).string();
                [commands addCompletedHandler:^(id<MTLCommandBuffer>) {
                    if (auto* file = std::fopen(path.c_str(), "wb")) {
                        std::fwrite(out.contents, 1, out.length, file);
                        std::fclose(file);
                    }
                }];
            }
        }
        kept.clear();
    }

    void Record(id<MTLCommandBuffer> commands, const MetalGuestDraw& draw, const MetalRasterTarget& target,
                const MetalVerifiedShaderStage* ps, std::span<const MetalTessellationResource> resources,
                const char* kind = "raster", const MetalVerifiedShaderStage* vs_stage = nullptr) {
        if (++pass > 4096) return;
        WriteKept(commands);
        const auto& state = draw.state;
        const auto vs = state.Program(MetalGuestGraphicsStage::Vs).Address();
        const auto ps_addr = state.Program(MetalGuestGraphicsStage::Ps).Address();
        const auto hash = ps && ps->program.orb_hash ? *ps->program.orb_hash : ps_addr;
        const auto vs_hash = vs_stage && vs_stage->program.orb_hash ? *vs_stage->program.orb_hash : vs;
        std::fprintf(index.get(),"draw %u %llx %llx %llx %u %x %x %x %x kind=%s vsh=%llx poly=%x clip=%x dro=%x prim=%u po=%.4g/%.4g/%.4g/%.4g/%.4g\n",
            pass,vs,ps_addr,hash,draw.count,
            state.depth.control,state.depth.render_control,state.shaders.color_control,state.shaders.blend_control[0],
            kind, static_cast<unsigned long long>(vs_hash), state.polygon_control, state.shaders.clipper_control,
            state.depth_render_override, state.primitive,
            state.poly_offset.front_offset, state.poly_offset.front_scale,
            state.poly_offset.back_offset, state.poly_offset.back_scale, state.poly_offset.clamp);
        const bool new_shader = ps && programs.insert(hash).second;
        if (new_shader) {
            if (auto* file = std::fopen((root/(std::to_string(hash)+".spv")).c_str(),"wb")) {
                std::fwrite(ps->program.spirv.data(),4,ps->program.spirv.size(),file);
                std::fclose(file);
            }
        }
        if (vs_stage && programs.insert(vs_hash ^ 0x56535653ull).second) {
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
        if (++pass > 4096) return;
        std::fprintf(index.get(), "cs %u %llx %llx %ux%ux%u %ux%ux%u\n", pass, shader_addr, hash,
                     dims[0], dims[1], dims[2], wg[0], wg[1], wg[2]);
        if (cs && programs.insert(hash ^ 0xc5c5c5c5ull).second) {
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
