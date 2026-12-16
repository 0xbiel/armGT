#pragma once

// Included inside armgt after the renderer and retained textures are complete.
namespace {

struct DirectCubeSnapshot {
    static constexpr unsigned kMaxLevels = 9, kFaces = 6, kMaxCached = 8, kMaxPerDraw = 4;
    struct Shape {
        unsigned side, levels;
        bool reverse, padded;
    };
    struct Source {
        std::shared_ptr<AttachmentProducer> writer;
        id<MTLTexture> texture = nil;
        std::uint32_t mip{}, slice{};
        bool operator==(const Source&) const = default;
    };
    struct Run {
        unsigned level, first, count;
        Source source;
    };
    std::vector<Run> runs;
    using Owners = std::vector<RetainedComputeTexture*>;
    using Sources = std::array<Source, kMaxLevels>;
    MetalDirectImageRequirement req;
    MetalGuestTexture image; // Only visible faces. Keep the original padded mip offsets.
    Sources sources{};
    std::uint64_t mapping{}, writes{}, gfx_epoch{};
    bool has_cpu_faces = true;
    unsigned levels{}, gpu{};
    id<MTLTexture> backing = nil, view = nil;
    std::shared_ptr<AttachmentProducer> copied_by;

    unsigned LevelMask() const noexcept { return levels ? ((1u << levels) - 1u) : 0u; }

    static bool Enabled() {
        static const bool enabled = [] {
            const auto one = [](const char* name) {
                const auto* v = std::getenv(name);
                return v && !std::strcmp(v, "1");
            };
            return one("ARMGT_DIRECT_COMPUTE_SOURCE") && one("ARMGT_DIRECT_COMPUTE_CUBE");
        }();
        return enabled;
    }

    static bool SeparatePublication() {
        static const bool enabled = [] {
            const auto* v = std::getenv("ARMGT_DIRECT_CUBE_PUBLICATION");
            return v && !std::strcmp(v, "1");
        }();
        return enabled && Enabled() && DirectComputeOrder::Enabled();
    }

    // A single immutable cube and an optional sampler in registers can be
    // independent of guest writes outside the captured image.
    bool Embedded(const direct::BindingPlan& plan, std::span<const std::uint32_t, 16> user) const {
        using K = direct::ResourceKind;
        using W = direct::WordSource;
        bool image = false, sampler = false;
        for (const auto& r : plan.resources) {
            const auto& p = r.provenance;
            if (r.dummy || r.buffer || r.address || r.byte_length || !r.word_count ||
                p.word_count != r.word_count || p.word_count > p.words.size())
                return false;
            if (p.kind == K::Image) {
                if (image || r.word_count != req.words.size() || r.words != req.words) return false;
                image = true;
            } else {
                if (sampler || p.kind != K::Sampler || r.word_count != 4) return false;
                sampler = true;
            }
            for (std::size_t i = 0; i < p.word_count; ++i) {
                const auto& w = p.words[i];
                if (w.source == W::UserSGPR) {
                    if (w.value >= user.size() || user[w.value] != r.words[i]) return false;
                } else if (w.source != W::Constant || w.value != r.words[i]) return false;
            }
        }
        return image;
    }

    // A CPU writeback can retire after sample capture. Only the write
    // cursor can change, and only outside every byte read by this draw.
    template<class Backend, class Samples>
    bool Revalidate(Backend& b, NativeRasterFrame& frame, const Samples& samples,
                    const metal::DirectBufferUpload& buffers, std::span<const MetalTessellationBinding> rows,
                    const MetalGuestDraw& draw, const MetalVerifiedRasterPrograms& verified) const {
        using Stage = MetalGuestGraphicsStage;
        using Kind = MetalTessellationResourceKind;
        const auto& memory = *b.memory_map;
        const auto sequence = memory.RendererWriteSequence();
        if (!SeparatePublication() || !b.config.compile_graphics_programs.direct_only ||
            sequence <= samples.writes || sequence - samples.writes > 8 || samples.command != frame.command_id ||
            samples.mapping != memory.MappingGeneration() || buffers.mapping != samples.mapping ||
            buffers.writes != samples.writes || !buffers.images || !*buffers.images ||
            !buffers.bytes.empty() || !buffers.views.empty() || !samples.compute.empty() ||
            !verified.fragment || draw.indirect_args_address || draw.state.indirect_args_addr || !view ||
            !Embedded(*buffers.images, draw.state.Program(Stage::Ps).UserData())) return false;
        const auto count = buffers.images->resources.size();
        if (samples.textures.size() != count || samples.samplers.size() != count || rows.size() != count)
            return false;
        unsigned seen = 0;
        for (const auto& row : rows) {
            const auto i = row.descriptor_binding;
            if (i >= count || (seen & (1u << i))) return false;
            seen |= 1u << i;
            const auto kind = buffers.images->resources[i].provenance.kind;
            if (kind == direct::ResourceKind::Image) {
                if (row.kind != Kind::Texture || samples.textures[i] != view || samples.samplers[i]) return false;
            } else if (row.kind != Kind::Sampler || !samples.samplers[i] || samples.textures[i]) return false;
        }
        // Blend, depth, and stencil can read a retained attachment.
        auto cursor = samples.writes;
        std::vector<GuestMemoryRange> changes;
        if (!memory.RendererWritesSince(cursor, changes) || cursor != sequence || changes.empty()) return false;
        for (const auto r : changes) if (frame.OverlapsAttachment(r.address, r.size)) return false;
        const auto unchanged = [&](GuestMemoryRange r) {
            return memory.IsValidMapping(r.address, r.size) && memory.HasUniqueBacking(r) &&
                   !memory.RangeMayFileAlias(r.address, r.size) && b.DirectCpuSampleSource(&frame, r) &&
                   !memory.IsSubresourceGpuWritten(r.address, r.size) && !memory.WrittenSince(samples.writes, r);
        };
        const auto shader = [&](Stage stage, const MetalVerifiedShaderProgram& program) {
            const auto address = draw.state.Program(stage).Address();
            const auto live = ReadMetalGuestShader(memory, address, kMaxMetalGraphicsShaderWords);
            return live && program.gcn == live->code && (!program.orb_hash || *program.orb_hash == live->hash) &&
                   unchanged({address, live->record_offset + live->record.size()});
        };
        if (!shader(Stage::Vs, verified.vertex.program) || !shader(Stage::Ps, verified.fragment->program))
            return false;
        if (draw.indices) {
            std::string error;
            const auto geometry = PrepareMetalTriangleGeometry(draw, error);
            const auto* indices = geometry ? std::get_if<MetalGuestIndexedTriangles>(&*geometry) : nullptr;
            if (!indices || !unchanged({indices->address, indices->byte_size})) return false;
        }
        return Current(b, frame) && sequence == memory.RendererWriteSequence();
    }

    bool Describe(const MetalDirectImageRequirement& input) {
        using K = direct::ImageKind;
        constexpr std::array<Shape, 7> kShapes{{
            {256, 9, false, true},  // 256^2 9-mip RGB1 reflection cube (1 or 3 cubes)
            {32, 1, false, false},  // 32^2 1-mip RGB1 diffuse/irradiance cube (1 or 3 cubes)
            {64, 7, true, true},    // 64^2 7-mip BGR1 filtered sky cube
            {32, 1, true, false},   // 32^2 1-mip BGR1 diffuse sky irradiance cube
            {128, 8, true, true},   // 128^2 8-mip BGR1 sky cube
            {64, 2, true, true},    // 64^2 2-mip BGR1 sky/convolve cube
            {64, 1, true, false},   // 64^2 1-mip BGR1 sky/cloud cube
        }};
        const auto& w = input.words;
        const auto& s = input.native;
        if (s.kind != K::Cube && s.kind != K::CubeArray) return false;
        if (s.kind == K::Cube && (input.array || input.first_cube_only)) return false;
        if (s.kind == K::CubeArray && (input.array == input.first_cube_only)) return false;
        const bool atlas = s.kind == K::CubeArray && input.array && !input.first_cube_only &&
            !input.first_layer && s.layers == 205 && s.width == 64 && s.levels == 7 &&
            (w[4] & 8191u) == 204 && (w[5] & 0x3ffffffu) == (1229u << 13) &&
            MetalGuestArrayBackingLayers(w) == 2048;
        if (input.prt || input.comparison || input.sparse_depth_status ||
            input.status || input.lod_warning || input.UploadLayers() != (atlas ? 1230u : kFaces) ||
            input.backing != MetalGuestTextureType::Texture2DArray ||
            s.format != MetalGuestTextureFormat::Rg11b10Float || s.scalar != direct::ImageScalar::Float ||
            s.samples != 1 || (!atlas && s.layers != 1) || s.depth != 1 ||
            (w[3] >> 28) != 11 || input.first_layer % kFaces ||
            !input.address || input.address >= kLiverpoolGpuAddressLimit ||
            input.guest_bytes > kLiverpoolGpuAddressLimit - input.address) return false;
        const auto shape = std::ranges::find_if(kShapes, [&](const Shape& c) {
            if (s.width != c.side || s.height != c.side || s.levels != c.levels) return false;
            const unsigned data = c.reverse ? 7u : 6u;
            const unsigned selectors = c.reverse ? 0x32eu : 0x3acu;
            const unsigned expected_w3 = (c.padded ? (1u << 25) : 0u) | (13u << 20) |
                                         ((c.levels - 1u) << 16) | selectors;
            const unsigned cubes_m1 = w[4] & 8191u;
            return ((w[1] >> 20) & 1023u) == (data | (7u << 6)) &&
                   (w[3] & 0x3ffffffu) == expected_w3 &&
                   ((atlas && c.reverse) || cubes_m1 == 0 || (!c.reverse && cubes_m1 == 2));
        });
        if (shape == kShapes.end() || shape->levels > kMaxLevels) return false;
        bool oversized = false;
        auto* decoded = DecodeMetalGuestTextureCached(w, s.format, input.backing, &oversized);
        if (!decoded || oversized || decoded->format != s.format || decoded->type != input.backing ||
            decoded->address != input.address || decoded->GuestReadBytes() != input.guest_bytes ||
            decoded->layout != MetalGuestTextureLayout::Thin1D || decoded->sample_count != 1 ||
            decoded->guest_first_layer != input.first_layer || decoded->layers != input.backing_layers ||
            decoded->repack_11_11_10 != shape->reverse || decoded->min_lod_fixed ||
            decoded->swizzle != s.swizzle || decoded->mips.size() != shape->levels ||
            decoded->layers < kFaces || !MetalDirectCubeBacking(*decoded)) return false;
        req = input;
        image = *decoded;
        image.layers = input.UploadLayers();
        levels = shape->levels;
        for (unsigned i = 0; i < levels; ++i) {
            const auto& m = image.mips[i];
            const unsigned side = shape->side >> i;
            const auto layer = image.GuestLayerBytes(m);
            if (m.width != side || m.height != side || m.depth != 1 ||
                m.pitch_blocks != std::max(side, 8u) || image.MipLayout(m) != image.layout ||
                !layer || m.guest_offset >= req.guest_bytes ||
                layer > (req.guest_bytes - m.guest_offset) / req.backing_layers) return false;
        }
        return true;
    }

    GuestMemoryRange Range(unsigned i, bool full) const {
        const auto& m = image.mips[i];
        return {image.address + m.guest_offset, image.GuestLayerBytes(m) * (full ? req.backing_layers : image.layers)};
    }
    bool Covers(GuestMemoryRange r) const {
        for (unsigned i = 0; i < levels; ++i) {
            const auto full = Range(i, true);
            if (r.address == full.address && r.size == full.size) return true;
        }
        return false;
    }

    template<class Backend>
    bool Fresh(Backend& b) const {
        const auto& memory = *b.memory_map;
        return mapping == memory.MappingGeneration() &&
               (!has_cpu_faces || gfx_epoch == b.cpu_sampled_textures.GfxEpoch()) &&
               (writes == memory.RendererWriteSequence() ||
                !memory.WrittenSince(writes, {req.address, req.guest_bytes}));
    }

    // A snapshot is immutable once blitted. Keep it across command splits
    // only while the producer has succeeded or is ordered on this same queue.
    template<class Backend>
    bool Current(Backend& b, NativeRasterFrame& frame) const {
        if (!copied_by || copied_by->Failed() || !Fresh(b) || frame.retired_raster_error ||
            !frame.commands || frame.commands.commandQueue != b.queue || !frame.commands.retainedReferences ||
            frame.commands.status > MTLCommandBufferStatusEnqueued ||
            (frame.current_producer && frame.current_producer->Failed()) ||
            std::ranges::any_of(sources, [](const Source& s) { return s.writer && s.writer->Failed(); }))
            return false;
        for (const auto& run : runs)
            if (run.source.writer && run.source.writer->Failed()) return false;
        if (copied_by == frame.current_producer) return copied_by->gpu_commands == frame.commands;
        if (copied_by->has_publication_dependencies || !backing ||
            backing.hazardTrackingMode != MTLHazardTrackingModeTracked) return false;
        if (copied_by->finished.load(std::memory_order_acquire)) return !copied_by->Failed();
        id<MTLCommandBuffer> earlier = copied_by->gpu_commands;
        if (!earlier || earlier == frame.commands || earlier.commandQueue != b.queue) return false;
        const auto status = earlier.status;
        return status >= MTLCommandBufferStatusCommitted && status <= MTLCommandBufferStatusCompleted &&
               !copied_by->Failed();
    }

    // One writer must cover the complete face run at this level.
    // The projected T# retained by the compute copy/filter may have one mip.
    template<class Backend>
    bool Level(Backend& b, NativeRasterFrame& frame, unsigned i, Source& src,
               RetainedComputeTexture*& owner, std::string_view& why,
               unsigned first = 0, unsigned count = kFaces) const {
        const auto stride = image.GuestLayerBytes(image.mips[i]);
        const auto a = Range(i, false).address + first * stride, n = count * stride;
        const auto full = image.layers == kFaces ? Range(i, true) : GuestMemoryRange{a, n};
        auto& memory = *b.memory_map;
        why = "cube-conflict";
        if (!memory.IsValidMapping(a, full.size) || !memory.HasUniqueBacking(full) ||
            memory.RangeMayFileAlias(a, full.size) || frame.OverlapsAttachment(a, full.size) ||
            b.OverlapsRetainedAttachment(a, full.size) || b.OverlapsReboundFloatColor(a, full.size) ||
            b.OverlapsReboundComputeTexture(a, full.size) || b.OverlapsReboundDepth(a, full.size) ||
            b.OverlapsRetainedComputeBuffer(a, full.size) ||
            (b.pending_ace_release && b.AceReleaseConflicts(full)) ||
            b.pending_compute_batch.OverlapsDeferredFence(a, full.size) || b.HasPendingGuestWrites(full))
            return false;
        why = "cube-owner";
        for (auto hit : b.retained_compute_textures.Lookup(a, n)) {
            auto& e = *hit.position;
            if (!e.Overlaps(a, n)) continue;
            if (owner) return false;
            owner = &e;
        }
        if (!owner) {
            // CPU and GPU levels may coexist. A mixed level or a missing
            // GPU writer can never be repaired by reading guest memory.
            return !memory.IsSubresourceGpuWritten(a, n);
        }
        auto& e = *owner;
        if (!memory.IsRangeFullyGpuWritten(a, n) || !e.producer || !e.Available() || e.cpu_readback ||
            e.min_addr > a || e.max_addr < a + n || e.producer->has_publication_dependencies ||
            b.pending_compute_batch.producer == e.producer) return false;
        why = "cube-layout";
        auto level = image;
        level.mips.resize(1);
        level.mips[0] = image.mips[i];
        level.mips[0].guest_offset += first * stride;
        level.guest_first_layer += first;
        level.layers = count;
        const auto& parent = e.image;
        if (parent.type != image.type || parent.mips.empty() || parent.sample_count != 1 ||
            parent.repack_11_11_10 != image.repack_11_11_10 ||
            parent.min_lod_fixed || parent.layout != image.layout ||
            (!e.valid_layer_mask.empty() && (!e.SupportsPerLayerTracking() ||
             e.valid_layer_mask.size() != (parent.layers + 63u) / 64u))) return false;
        const auto sub = ResolveComputeImageView(parent, level);
        if (!sub || sub->mip >= 32 || !(e.dirty_levels & e.valid_levels & (1u << sub->mip)) ||
            parent.guest_first_layer + sub->slice != level.guest_first_layer ||
            !e.HasValidLayers(sub->slice, count)) return false;
        const auto& top = parent.mips.front();
        auto tex = e.texture;
        if (tex.device != b.device || tex.parentTexture || tex.buffer || tex.iosurface ||
            tex.textureType != MTLTextureType2DArray || tex.pixelFormat != MTLPixelFormatRG11B10Float ||
            tex.width != top.width || tex.height != top.height || tex.depth != 1 ||
            tex.arrayLength != parent.layers || tex.mipmapLevelCount != parent.mips.size() ||
            tex.sampleCount != 1 || tex.isSparse || tex.isFramebufferOnly ||
            tex.hazardTrackingMode != MTLHazardTrackingModeTracked || !(tex.usage & MTLTextureUsageShaderRead))
            return false;
        why = "cube-queue";
        if (!DirectComputeOrder::Check(b, frame, e, nullptr,
                                       metal::DirectPassStats::Enabled() ? &why : nullptr))
            return false;
        src = {e.producer, tex, static_cast<std::uint32_t>(sub->mip), sub->slice};
        return true;
    }

    template<class Backend>
    bool Resolve(Backend& b, NativeRasterFrame& frame, Owners& owners, std::string_view& why, bool capture) {
        why = "cube-frame";
        if (&frame != std::get_if<NativeRasterFrame>(&b.pending_raster) ||
            !frame.commands || frame.commands.commandQueue != b.queue || !frame.commands.retainedReferences ||
            frame.commands.status > MTLCommandBufferStatusEnqueued || frame.retired_raster_error ||
            (frame.current_producer && frame.current_producer->Failed()) || !Fresh(b)) return false;
        if (image.layers > kFaces) {
            // Compute updates one cube at a time. Split only where one owner
            // cannot prove a whole run; cache the resulting partition, never
            // a pointer into the mutable retained-texture container.
            if (capture) {
                const auto split = [&](auto&& self, unsigned i, unsigned first, unsigned count) -> bool {
                    Source src;
                    RetainedComputeTexture* owner = nullptr;
                    if (Level(b, frame, i, src, owner, why, first, count)) {
                        if (runs.size() >= 7 * 205) return false;
                        runs.push_back({i, first, count, src});
                        owners.push_back(owner);
                        if (owner) gpu |= 1u << i;
                        return true;
                    }
                    if (count == kFaces || why != "cube-owner") return false;
                    const unsigned half = (count / (2 * kFaces)) * kFaces;
                    return self(self, i, first, half) && self(self, i, first + half, count - half);
                };
                for (unsigned i = 0; i < levels; ++i)
                    if (!split(split, i, 0, image.layers)) return false;
            } else {
                for (const auto& r : runs) {
                    Source src;
                    RetainedComputeTexture* owner = nullptr;
                    if (!Level(b, frame, r.level, src, owner, why, r.first, r.count) ||
                        !(src == r.source)) return false;
                    owners.push_back(owner);
                }
            }
            why = "atlas-no-writer";
            return gpu && Fresh(b);
        }
        owners.resize(levels);
        for (unsigned i = 0; i < levels; ++i) {
            Source current;
            if (!Level(b, frame, i, current, owners[i], why)) return false;
            if (capture) {
                sources[i] = current;
                if (owners[i]) gpu |= 1u << i;
            } else if (!(current == sources[i])) {
                why = "cube-replaced";
                return false;
            }
        }
        why = "cube-no-writer";
        return gpu && Fresh(b);
    }

    static void Remember(NativeRasterFrame& frame, const std::shared_ptr<DirectCubeSnapshot>& snap) {
        if (!snap) return;
        auto& list = frame.direct_cubes;
        if (auto it = std::ranges::find(list, snap); it != list.end()) {
            std::rotate(it, it + 1, list.end());
            return;
        }
        if (list.size() >= kMaxCached) list.erase(list.begin());
        list.push_back(snap);
    }

    template<class Backend>
    static std::shared_ptr<DirectCubeSnapshot> Stage(Backend& b, NativeRasterFrame& frame,
        const MetalDirectImageRequirement& req, const auto& target_safe, const auto& readable,
        std::string_view& why) {
        if (!Enabled()) return {};
        why = "cube-shape";
        std::shared_ptr<DirectCubeSnapshot> p;
        auto cached_it = std::ranges::find_if(frame.direct_cubes, [&](const auto& entry) {
            return entry && entry->req.words == req.words && entry->req.array == req.array &&
                   entry->req.first_cube_only == req.first_cube_only && entry->Current(b, frame);
        });
        const bool cached = cached_it != frame.direct_cubes.end();
        if (cached) {
            p = *cached_it;
        } else {
            p = std::make_shared<DirectCubeSnapshot>();
            if (!p->Describe(req)) return {};
            p->mapping = b.memory_map->MappingGeneration();
            p->writes = b.memory_map->RendererWriteSequence();
            // ACE-only doorbells do not publish new CPU bytes to an existing GFX submission.
            p->gfx_epoch = b.cpu_sampled_textures.GfxEpoch();
        }
        Owners owners{};
        if (!p->Resolve(b, frame, owners, why, !cached)) {
            if (cached) {
                if (auto it = std::ranges::find(frame.direct_cubes, p); it != frame.direct_cubes.end())
                    frame.direct_cubes.erase(it);
            }
            return {};
        }
        // A mip bit only proves that *some* face has a writer. Mixed atlases
        // must still observe graphics acquires until every run is GPU-owned.
        if (!cached) p->has_cpu_faces = std::ranges::any_of(owners, [](auto* e) { return !e; });
        why = "cube-target";
        for (unsigned i = 0; i < p->levels; ++i) {
            if (!target_safe(p->Range(i, true)) ||
                (p->runs.empty() && !owners[i] && !readable(p->Range(i, false)))) return {};
        }
        for (const auto& r : p->runs) {
            if (r.source.texture) continue;
            const auto stride = p->image.GuestLayerBytes(p->image.mips[r.level]);
            if (!readable({p->Range(r.level, false).address + r.first * stride, r.count * stride})) return {};
        }
        why = {};
        return p;
    }

    template<class Backend>
    const char* PrepareFailure(Backend& b, NativeRasterFrame& frame) {
        if (view) return Fresh(b) ? nullptr : "cube-cache-stale";
        if (frame.shader_bytes >= kMaxTessellationBytes) return "cube-frame-budget";
        if (runs.empty() && frame.direct_cube_allocations >= 16) return "cube-copy-limit";
        const auto available = std::min<std::size_t>(kMaxTessellationBytes - frame.shader_bytes,
                                                      (runs.empty() ? 4u : 48u) << 20);
        auto remaining = available;
        std::string error;
        if (!runs.empty()) {
            if (frame.direct_atlas_allocations >= 2) return "atlas-copy-limit";
            Owners owners;
            std::string_view why;
            if (!Resolve(b, frame, owners, why, false)) return "atlas-recheck";
            if (!DirectComputeOrder::Encode(b, frame, owners)) return "atlas-order";
            std::vector<MetalGuestTextureSliceSource> slices(levels * image.layers);
            for (const auto& r : runs) if (r.source.texture) {
                for (unsigned j = 0; j < r.count; ++j)
                    slices[r.level * image.layers + r.first + j] =
                        {r.source.texture, r.source.slice + j, r.source.mip};
            }
            frame.EndActiveRenderPass();
            copied_by = frame.EnsureCurrentProducer();
            for (auto* e : owners) if (e) e->last_gfx_reader = copied_by;
            frame.commands_dirty = true;
            ++frame.direct_atlas_allocations;
            backing = UploadMixedGuestTexture(frame.commands, *b.memory_map, image, slices, remaining,
                error, true, LevelMask(), MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView);
            frame.shader_bytes += available - remaining;
            if (!backing) return "atlas-upload";
            view = MakeMetalDirectImageView(backing, req);
            if (!view) return "atlas-view";
            return Current(b, frame) ? nullptr : "atlas-stale";
        }
        // Only fully CPU-owned levels are detiled. The GPU levels remain
        // uninitialized until the final ownership check and ordered blit.
        backing = TrackedUpload(b.device, *b.memory_map, image, remaining, error,
                     MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView, LevelMask() ^ gpu, true);
        if (!backing) return "cube-upload";
        if (backing.allocatedSize > available) return "cube-copy-size";
        ++frame.direct_cube_allocations;
        frame.shader_bytes += std::max<std::size_t>(available - remaining, backing.allocatedSize);
        view = MakeMetalDirectImageView(backing, req);
        if (!view || view.parentTexture != backing) return "cube-copy-view";
        return Fresh(b) ? nullptr : "cube-copy-stale";
    }

    template<class Backend>
    bool Encode(Backend& b, NativeRasterFrame& frame) {
        if (!view || !Fresh(b)) return false;
        if (copied_by) return Current(b, frame);
        Owners owners{};
        std::string_view why;
        if (!Resolve(b, frame, owners, why, false)) return false;
        if (!DirectComputeOrder::Encode(b, frame, owners)) return false;
        frame.EndActiveRenderPass();
        auto blit = [frame.commands blitCommandEncoder];
        if (!blit) return false;
        const auto reader = frame.EnsureCurrentProducer();
        for (unsigned i = 0; i < levels; ++i) {
            if (!owners[i]) continue;
            const auto& s = sources[i];
            [blit copyFromTexture:s.texture sourceSlice:s.slice sourceLevel:s.mip
                        toTexture:backing destinationSlice:0 destinationLevel:i sliceCount:kFaces levelCount:1];
        }
        [blit endEncoding];
        // These are readers of the copy, not the later raster command.
        for (auto* entry : owners) if (entry) entry->last_gfx_reader = reader;
        frame.commands_dirty = true;
        copied_by = reader;
        return Current(b, frame);
    }
};
} // namespace
