#pragma once
// Included inside namespace armgt after DirectMetalBackend::Impl is complete.
namespace metal {

struct DirectMipChain {
    static constexpr unsigned kLevels = 12;
    static constexpr unsigned kBytes = 16u << 20;
    const MetalDirectImageRequirement* req{};
    struct Owner {
        GuestMemoryRange range{};
        const NativeRasterFrame::Color* color{};
        std::uint64_t generation{};
        std::size_t compute_index = SIZE_MAX;
    };
    std::array<Owner, kLevels> owners{};
    std::array<MetalGuestTextureSliceSource, kLevels> slices{};
    id<MTLTexture> view = nil;
    unsigned colors{}, computes{};

    bool Covers(GuestMemoryRange range) const {
        if (!view) return false;
        for (unsigned i = 0; i < req->native.levels; ++i) {
            if (range.address != owners[i].range.address || range.size != owners[i].range.size) continue;
            return !slices[i].texture || RootMetalTexture(view) != RootMetalTexture(slices[i].texture);
        }
        return false;
    }
};

// The LOD can change at every pixel. Accept explicitly sampled single-layer
// images and complete implicit pyramids, retaining the entire descriptor and every mip, including the
// small tail whose storage layout can differ from the top level.
inline bool DirectMipSample(const direct::FragmentInfo& info, std::size_t descriptor,
                            const MetalDirectImageRequirement& req) {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_MIP_CHAIN");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    using Format = MetalGuestTextureFormat;
    const auto& s = req.native;
    if (!enabled || !DirectMipViewEnabled() || descriptor >= info.bindings.size() ||
        req.prt || req.status || req.lod_warning || req.sparse_depth_status || req.comparison ||
        req.first_cube_only || req.first_layer || req.backing_layers != 1 || !req.guest_bytes ||
        req.guest_bytes > DirectMipChain::kBytes || req.backing != MetalGuestTextureType::Texture2D ||
        s.kind != direct::ImageKind::D2 || s.scalar != direct::ImageScalar::Float ||
        (s.format != Format::R32Float && s.format != Format::Rg16Float && s.format != Format::Rg11b10Float &&
         s.format != Format::Rgba16Float && s.format != Format::Rgba8Srgb && s.format != Format::Rgba8Unorm) ||
        s.depth != 1 || s.layers != 1 || s.samples != 1 || s.levels < 2 || s.levels > DirectMipChain::kLevels ||
        (req.words[3] >> 28) != 9 || ((req.words[3] >> 12) & 255) != ((s.levels - 1) << 4))
        return false;
    const auto& b = info.bindings[descriptor];
    if (b.metadata_only || b.resource.kind != direct::ResourceKind::Image || b.resource.word_count != 8)
        return false;
    if (s.format == Format::R32Float) return DirectSurfaceMipSample(info, descriptor, req);
    if (s.format == Format::Rg16Float || s.format == Format::Rgba16Float ||
        ((s.format == Format::Rgba8Unorm || s.format == Format::Rgba8Srgb) &&
         b.resource.words[0].source == direct::WordSource::RootWord))
        return DirectRootMipSample(info, descriptor, req);
    for (unsigned j = 0; j < 8; ++j)
        if (b.resource.words[j].source != direct::WordSource::UserSGPR) return false;
    bool seen = false;
    for (const auto& op : info.images) {
        if (op.resource != descriptor) continue;
        const auto& i = op.instruction;
        if ((i.opcode != 36 && i.opcode != 32) || (i.dmask != 15 && i.dmask != 7) || i.unorm || i.da != req.array ||
            !i.needs_sampler || i.tfe || i.r128 || i.lwe || op.sampler >= info.bindings.size()) return false;
        seen = true;
    }
    return seen;
}

// A target-only hazard can be copied before opening the first render pass.
// Require a single, exact child mip. Reject crops, shifted bases, depth,
// alternate tiling, and multisampled or metadata-backed destinations.
inline const MetalColorSurface* DirectCpuMipTarget(const MetalGuestDepthPass& depth,
                                                  const DrawColorSurfaces& colors) {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_CPU_MIP_TARGET");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    if (!enabled || depth.surface || depth.stencil || !colors[0] ||
        std::ranges::count_if(colors, [](const auto& c) { return bool(c); }) != 1) return nullptr;
    const auto& c = *colors[0];
    if (c.cmask || c.fmask || c.sample_count != 1 || c.fragment_count != 1 ||
        c.order != MetalColorOrder::Rgba || c.encoding != MetalColorEncoding::Unorm ||
        c.slices.first || c.slices.count != 1) return nullptr;
    return &c;
}

inline bool DirectCpuMipAlias(const MetalColorSurface* target, const MetalGuestTexture& image) {
    if (!target || image.format != MetalGuestTextureFormat::Rgba8Unorm) return false;
    for (unsigned i = 1; i < image.mips.size(); ++i) {
        const auto mip = DirectSampleMip(image, i);
        if (mip && target->address == mip->address && target->GuestBackingBytes() == mip->GuestReadBytes() &&
            AliasesMetalColorBacking(*target, *mip)) return true;
    }
    return false;
}

// Bind the exact bytes that established a constant vertex LOD. A later UMA
// read of the same address would allow guest changes to invalidate the proof.
template<class Readable>
inline std::optional<unsigned> CaptureDirectMipVertex(
        const GuestMemoryMap& memory, const MetalGuestDraw& draw, const direct::air::VertexEntry& vs,
        std::span<const MetalTessellationBinding> rows, DirectVertexUpload& upload,
        std::span<const std::uint32_t> vertex, std::span<const std::uint32_t> pixel, unsigned taps,
        DirectBufferBudget& budget, const Readable& readable, const char*& why) {
    using Upload = DirectBufferUpload;
    const auto& s = draw.state;
    why = "draw";
    const auto& sh = s.shaders;
    const bool fan = draw.count == 4 && s.primitive == 5 && sh.num_interp == 1 &&
                     sh.ps_input_ena == 2 && sh.ps_input_addr == 2;
    const bool pair = draw.count == 6 && s.primitive == 4 && sh.num_interp == 2 &&
                      sh.ps_input_ena == 1 && sh.ps_input_addr == 1 && sh.ps_inputs[1] == 1;
    if ((!fan && !pair) || draw.indices || draw.indirect_args_address || draw.first_instance ||
        draw.initiator != 2 || s.instances != 1 || s.index_offset ||
        sh.ps_inputs[0] != 0 || sh.barycentric_control ||
        !upload.plan || !upload.Stable(memory) || rows.size() != upload.slices.size() ||
        !vs.fetch || vs.fetch->adjust || vs.fetch_begin > upload.plan->resources.size()) return {};
    why = "flow";
    const auto layout = pair ? vertex_mip::Layout::TrianglePair : vertex_mip::Layout::Fan;
    const auto z = vertex_mip::Vertex(vertex, layout);
    if (!z || !vertex_mip::Taps(pixel, taps, layout)) return {};
    why = "fetch";
    const auto resources = std::span(upload.plan->resources).subspan(vs.fetch_begin);
    if (!direct::air::vertex::MatchesFetch(*vs.fetch, resources)) return {};
    std::size_t which = SIZE_MAX;
    for (std::size_t j = 0; j < vs.fetch->attributes.size(); ++j) {
        const auto& a = vs.fetch->attributes[j];
        if (!a.destination) return {};
        if (*z < a.destination || *z - a.destination >= a.count) continue;
        if (which != SIZE_MAX) return {};
        which = j;
    }
    if (which >= resources.size()) return {};
    const auto& a = vs.fetch->attributes[which];
    const auto& v = resources[which];
    const auto& params = upload.plan->parameters;
    if (!v.buffer || v.dummy || v.bounded_open_ended || v.words[3] != a.control ||
        v.slot >= direct::kBufferSlots || v.byte_length != v.buffer->byte_length ||
        params.bytes[v.slot] != v.byte_length || params.stride[v.slot] != v.buffer->stride) return {};
    const auto row = std::ranges::find_if(rows, [&](const auto& r) {
        return r.descriptor_binding == vs.fetch_begin + which;
    });
    if (row == rows.end() || upload.slices[row - rows.begin()].length) return {};
    // Both layouts consume unindexed vertices from zero. Snapshot the whole
    // approved V# to keep Metal bounds and the constant parameters identical.
    why = "range";
    const std::size_t bytes = v.byte_length;
    constexpr auto align = [](std::size_t n) { return (n + Upload::kAlignment - 1) & ~(Upload::kAlignment - 1); };
    const auto offset = align(upload.bytes.size());
    const GuestMemoryRange range{v.address, bytes};
    if (!bytes || bytes > 4096 || offset > Upload::kPerDraw - bytes || !memory.HasUniqueBacking(range) ||
        memory.RangeMayFileAlias(v.address, bytes) || memory.IsSubresourceGpuWritten(v.address, bytes) ||
        !readable(range) || !upload.Stable(memory)) return {};
    why = "budget";
    if (!budget.Take(align(bytes))) return {};
    std::array<std::byte, 4096> snapshot;
    bool gpu = false;
    why = "read";
    if (!memory.ReadSubresource(v.address, snapshot.data(), bytes, &gpu) || gpu || !upload.Stable(memory))
        return {};
    why = "varying";
    auto level = vertex_mip::Constant(a, *z, v.buffer->stride, std::span(snapshot).first(bytes), layout);
    if (!level) return {};
    upload.bytes.resize(offset + bytes);
    std::memcpy(upload.bytes.data() + offset, snapshot.data(), bytes);
    upload.slices[row - rows.begin()] = {offset, bytes};
    return level;
}

// One normalized texture, only explicit samples, one verified integer LOD.
// Derive a one-level view and compare its physical layout to the original
// level before using the existing single-level GPU/CPU ownership checks.
template<class Capture>
inline std::optional<MetalDirectImageRequirement> DirectVertexMip(
        const direct::FragmentInfo& info, const MetalDirectImagePlan& plan,
        const Capture& capture, const char*& why) {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_VERTEX_MIP");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    if (!enabled || plan.images.size() != 1 || plan.requirements.size() != 1 || !plan.omitted.empty() ||
        plan.samplers.size() != 1 || plan.sampler_words.size() != 1) return {};
    const auto& req = plan.requirements.front();
    const auto resource = plan.images.front().descriptor_binding;
    if (req.native.levels < 2 ||
        (req.native.format != MetalGuestTextureFormat::Rg11b10Float &&
         req.native.format != MetalGuestTextureFormat::Rgba8Unorm) ||
        !DirectMipSample(info, resource, req)) return {};
    if (std::ranges::any_of(info.images, [&](const auto& op) {
        return op.resource != resource || op.sampler != plan.samplers.front().descriptor_binding ||
               op.instruction.opcode != 36 ||
               (op.instruction.dmask != 15 && op.instruction.dmask != 7) ||
               op.instruction.auxiliary_bit || op.instruction.offset;
    })) return {};
    why = "sampler";
    const auto sampler = DecodeMetalGuestSampler(plan.sampler_words.front(), false);
    if (!sampler || sampler->depth_compare || sampler->anisotropy != 1 ||
        sampler->reduction != MetalGuestReduction::WeightedAverage || sampler->lod_bias ||
        !std::isfinite(sampler->min_lod) || !std::isfinite(sampler->max_lod) ||
        (plan.sampler_words.front()[0] & (1u << 15))) {
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            const auto& sw = plan.sampler_words.front();
            std::fprintf(stderr,
                "[vertex-mip-sampler] fmt=%u %ux%u lv=%u sw=%08x %08x %08x %08x ok=%u cmp=%u aniso=%u lin=%u/%u red=%u bias=%.3f lod=[%.3f,%.3f]\n",
                unsigned(req.native.format), req.native.width, req.native.height, req.native.levels,
                sw[0], sw[1], sw[2], sw[3], unsigned(bool(sampler)),
                sampler ? unsigned(sampler->depth_compare.has_value()) : 0u,
                sampler ? sampler->anisotropy : 0u,
                sampler ? unsigned(sampler->min_linear) : 0u,
                sampler ? unsigned(sampler->mag_linear) : 0u,
                sampler ? unsigned(sampler->reduction) : 0u,
                sampler ? sampler->lod_bias : 0.0f,
                sampler ? sampler->min_lod : 0.0f,
                sampler ? sampler->max_lod : 0.0f);
        }
        return {};
    }
    const auto level = capture(why);
    if (!level) return {};
    const auto l = *level;
    why = "bounds";
    if (l >= req.native.levels || l < sampler->min_lod || l > sampler->max_lod ||
        (l && sampler->mip_filter == MetalGuestMipFilter::None))
        return {};
    why = "layout";
    auto result = req;
    result.words[3] = (req.words[3] & ~0xff000u) | (l << 12) | (l << 16);
    const auto full = DecodeMetalGuestTexture(req.words, req.native.format, req.backing);
    const auto view = DecodeMetalGuestTexture(result.words, req.native.format, req.backing);
    if (!full || full->address != req.address || full->GuestReadBytes() != req.guest_bytes ||
        full->mips.size() != req.native.levels || !view || view->mips.size() != 1 ||
        view->address != req.address || view->GuestReadBytes() > req.guest_bytes ||
        full->mips[l].guest_offset != view->mips.front().guest_offset) return {};
    const auto selected = DirectSampleMip(*full, l);
    if (!selected || selected != DirectSampleMip(*view)) return {};
    result.native.width = view->mips.front().width;
    result.native.height = view->mips.front().height;
    result.native.levels = 1;
    result.guest_bytes = view->GuestReadBytes();
    why = nullptr;
    return result;
}

// Preparing the first child can publish up to three dirty sibling tiles
// in the observed L0 fan. Bound the cursor drift to that case, recheck
// the entire interval for every input and re-resolve the L0 producer.
template<class Backend, class Samples>
bool RevalidateDirectVertexMip(Backend& b, NativeRasterFrame& frame, const Samples& samples,
                               const DirectBufferUpload& ps, const DirectVertexUpload& vs,
                               const MetalGuestDraw& draw, const MetalVerifiedRasterPrograms& verified,
                               const MetalRasterTarget& target) {
    using Stage = MetalGuestGraphicsStage;
    const auto& memory = *b.memory_map;
    const auto end = memory.RendererWriteSequence();
    const auto& saved = *samples.mip_color;
    if (!b.config.compile_graphics_programs.direct_only || !verified.direct || !verified.fragment ||
        !verified.direct->link || !verified.direct->link->fetch_words || !samples.selected_mip.size ||
        samples.mip_level || samples.mip_owner != 1 || !samples.compute.empty() || !samples.cubes.empty() ||
        !target.color || target.depth || target.stencil || target.multisample_color ||
        std::ranges::any_of(target.extra_colors, [](const auto& c) { return c.texture != nil; }) ||
        !saved.texture || !saved.submission || !saved.generation || saved.binding >= samples.textures.size() ||
        RootMetalTexture(saved.texture) == RootMetalTexture(target.color) ||
        RootMetalTexture(saved.texture) != RootMetalTexture(samples.textures[saved.binding]) ||
        end <= samples.writes || end - samples.writes > 3 || samples.command != frame.command_id ||
        samples.mapping != memory.MappingGeneration() || ps.mapping != samples.mapping ||
        ps.writes != samples.writes || !ps.images || !*ps.images || !ps.views.empty() ||
        vs.writes != samples.writes || !vs.plan || !vs.Stable(memory) ||
        memory.WrittenSince(samples.writes, samples.selected_mip)) return false;

    const auto unchanged = [&](GuestMemoryRange r) {
        return r.size && memory.IsValidMapping(r.address, r.size) && memory.HasUniqueBacking(r) &&
               !memory.RangeMayFileAlias(r.address, r.size) && b.DirectCpuSampleSource(&frame, r) &&
               !memory.IsSubresourceGpuWritten(r.address, r.size) && !memory.WrittenSince(samples.writes, r);
    };
    // VS capture tracks the table, constants and vertex streams. PS capture
    // does not track descriptor reads: require embedded descriptors only.
    if (!std::ranges::all_of(vs.reads, unchanged)) return false;
    for (const auto& r : ps.images->resources) {
        if (r.dummy || r.bounded_open_ended || !r.word_count || r.word_count > r.provenance.words.size() ||
            r.provenance.word_count != r.word_count || r.provenance.kind == direct::ResourceKind::RootMemory)
            return false;
        for (unsigned j = 0; j < r.word_count; ++j)
            if (r.provenance.words[j].source == direct::WordSource::RootWord) return false;
        if (r.provenance.kind == direct::ResourceKind::Buffer &&
            (!r.buffer || !unchanged({r.address, r.byte_length}))) return false;
    }
    const auto shader = [&](Stage stage, const MetalVerifiedShaderProgram& program) {
        const auto address = draw.state.Program(stage).Address();
        const auto live = ReadMetalGuestShader(memory, address, kMaxMetalGraphicsShaderWords);
        return live && program.gcn == live->code && (!program.orb_hash || *program.orb_hash == live->hash) &&
               unchanged({address, live->record_offset + live->record.size()});
    };
    const auto user = draw.state.Program(Stage::Vs).UserData();
    const auto fetch = std::uint64_t{user[0]} | (std::uint64_t{user[1]} << 32);
    if (!unchanged({fetch, verified.direct->link->fetch_words * sizeof(std::uint32_t)}) ||
        !shader(Stage::Vs, verified.vertex.program) || !shader(Stage::Ps, verified.fragment->program)) return false;

    const auto image = DecodeMetalGuestTexture(saved.words, MetalGuestTextureFormat::Rg11b10Float,
                                                MetalGuestTextureType::Texture2D);
    const auto mip = image ? DirectSampleMip(*image) : std::nullopt;
    const auto* color = mip ? b.DirectColorSource(frame, samples.selected_mip, *mip) : nullptr;
    return color && color->texture == saved.texture && color->submission == saved.submission &&
           color->write_gen == saved.generation && samples.command == frame.command_id &&
           samples.mapping == memory.MappingGeneration() && end == memory.RendererWriteSequence();
}

inline bool DirectMipStorage(id<MTLTexture> texture, MetalGuestTextureFormat format) {
    if (!texture || texture.hazardTrackingMode != MTLHazardTrackingModeTracked ||
        texture.textureType != MTLTextureType2D || texture.arrayLength != 1 ||
        texture.sampleCount != 1 || texture.isSparse || !(texture.usage & MTLTextureUsageShaderRead))
        return false;
    const auto f = texture.pixelFormat;
    if (format == MetalGuestTextureFormat::R32Float) return f == MTLPixelFormatR32Float;
    if (format == MetalGuestTextureFormat::Rgba16Float) return f == MTLPixelFormatRGBA16Float;
    if (format == MetalGuestTextureFormat::Rg16Float) return f == MTLPixelFormatRG16Float;
    if (format == MetalGuestTextureFormat::Rg11b10Float) return f == MTLPixelFormatRG11B10Float;
    if (f != MTLPixelFormatRGBA8Unorm && f != MTLPixelFormatRGBA8Unorm_sRGB) return false;
    return (format == MetalGuestTextureFormat::Rgba8Srgb) == (f == MTLPixelFormatRGBA8Unorm_sRGB) ||
           (texture.usage & MTLTextureUsagePixelFormatView);
}

} // namespace metal
