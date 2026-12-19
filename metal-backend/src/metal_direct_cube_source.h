#pragma once

// Included inside armgt after the renderer and retained textures are complete.
namespace {

struct DirectCubeSnapshot : metal::DirectCubeView {
    // A race can address more than eight probes before revisiting the first.
    // Keep every already-budgeted snapshot reusable through this frame;
    // eviction must not spend a second copy on an unchanged probe.
    static constexpr unsigned kMaxCubeCopiesPerFrame = 32, kMaxAtlasCopiesPerFrame = 4;
    static constexpr unsigned kMaxCached = kMaxCubeCopiesPerFrame + kMaxAtlasCopiesPerFrame, kMaxPerDraw = 4;
    struct Source {
        std::shared_ptr<AttachmentProducer> writer;
        id<MTLTexture> texture = nil;
        std::uint32_t mip{}, slice{};
        // The index publication identifies the immutable guest layout, not
        // the mutable writer or texture backing within that publication.
        std::uint64_t publication{};
        bool operator==(const Source& other) const {
            return writer==other.writer && texture==other.texture && mip==other.mip && slice==other.slice;
        }
    };
    struct Run {
        unsigned level, first, count;
        Source source;
    };
    std::vector<Run> runs;
    using Owners = std::vector<RetainedComputeTexture*>;
    using Sources = std::array<Source, kMaxLevels>;
    Sources sources{};
    std::uint64_t mapping{}, writes{}, gfx_epoch{};
    std::uint64_t uma_mapping_id{};
    bool has_cpu_faces = true;
    bool cpu_write_watched = false;
    bool cpu_dirty = false;
    bool mapping_dirty = false;
    bool tracks_mapping = false;
    bool compute_dirty = false;
    unsigned gpu{};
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

    static bool EarlyAtlasBudget() {
        static const bool enabled = [] {
            const auto* v = std::getenv("ARMGT_DIRECT_EARLY_ATLAS_BUDGET");
            return !v || std::strcmp(v, "0") != 0;
        }();
        return enabled;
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
        const bool mapping_ok = mapping == memory.MappingGeneration() ||
            (tracks_mapping && !mapping_dirty && uma_mapping_id &&
             memory.HasUmaMapping(uma_mapping_id, req.address, req.guest_bytes) &&
             memory.HasUniqueBacking({req.address, req.guest_bytes}));
        const bool cpu_ok = !has_cpu_faces ||
            gfx_epoch == b.cpu_sampled_textures.GfxEpoch() ||
            (cpu_write_watched && !cpu_dirty);
        return mapping_ok && cpu_ok &&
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

    static bool BatchAtlasGpuOwnership() {
        static const bool enabled=[] {
            const auto* v=std::getenv("ARMGT_DIRECT_ATLAS_GPU_OWNERSHIP");
            return !v || std::strcmp(v,"0")!=0;
        }();
        return enabled;
    }

    static bool ReuseRetainedAtlasLayout() {
        static const bool enabled = [] {
            const auto* v = std::getenv("ARMGT_DIRECT_ATLAS_RETAINED_LAYOUT");
            return !v || std::strcmp(v, "0") != 0;
        }();
        return enabled;
    }

    static bool HoistAtlasRanges() {
        static const bool enabled = [] {
            const auto* v = std::getenv("ARMGT_DIRECT_HOIST_ATLAS_RANGES");
            return !v || std::strcmp(v, "0") != 0;
        }();
        return enabled;
    }

    template<class Backend>
    static bool AuthorizeRange(Backend& b, NativeRasterFrame& frame, std::uint64_t a,
                               GuestMemoryRange full) {
        auto& memory = *b.memory_map;
        return memory.IsValidMapping(a, full.size) && memory.HasUniqueBacking(full) &&
               !memory.RangeMayFileAlias(a, full.size) && !frame.OverlapsAttachment(a, full.size) &&
               !b.OverlapsRetainedAttachment(a, full.size) && !b.OverlapsReboundFloatColor(a, full.size) &&
               !b.OverlapsReboundComputeTexture(a, full.size) && !b.OverlapsReboundDepth(a, full.size) &&
               !b.OverlapsRetainedComputeBuffer(a, full.size) &&
               (!b.pending_ace_release || !b.AceReleaseConflicts(full)) &&
               !b.pending_compute_batch.OverlapsDeferredFence(a, full.size) && !b.HasPendingGuestWrites(full);
    }

    // One writer must cover the complete face run at this level.
    // The projected T# retained by the compute copy/filter may have one mip.
    template<class Backend>
    bool Level(Backend& b, NativeRasterFrame& frame, MetalGuestTexture& level, unsigned i, Source& src,
               RetainedComputeTexture*& owner, std::string_view& why,
               unsigned first = 0, unsigned count = kFaces, bool clean_parent = false,
               const Source* expected = nullptr,
               const std::vector<GuestMemoryRange>* atlas_writes = nullptr) const {
        const auto stride = image.GuestLayerBytes(image.mips[i]);
        const auto a = Range(i, false).address + first * stride, n = count * stride;
        const auto full = image.layers == kFaces ? Range(i, true) : GuestMemoryRange{a, n};
        auto& memory = *b.memory_map;
        why = "cube-conflict";
        if (!clean_parent && !AuthorizeRange(b, frame, a, full)) return false;
        const auto owner119 = [&](unsigned why119) {
            static const bool trace_owner = std::getenv("ARMGT_DIRECT_PROBE_SURFACE") != nullptr;
            static const bool trace_cube = std::getenv("ARMGT_DIRECT_CUBE_OWNER_TRACE") != nullptr;
            if (trace_owner || (trace_cube && image.layers == kFaces && count == kFaces)) {
                static thread_local std::map<std::array<unsigned,4>, unsigned> seen;
                unsigned k = seen.size()<256 ? ++seen[{why119,i,unsigned(image.layers),count}] : 0;
                if (k && !(k&(k-1))) {
                    std::fprintf(stderr,"[owner119] reason=%u i=%u first=%u count=%u k=%u w=%u layers=%u levels=%u full=%d sub=%d prod=%d ok=%d rd=%d bounds=%d dep=%d same=%d\n",
                       why119,i,first,count,k,image.mips[0].width,image.layers,levels,
                       int(memory.IsRangeFullyGpuWritten(a,n)),int(memory.IsSubresourceGpuWritten(a,n)),
                       int(owner && owner->producer),int(owner && owner->Available()),int(owner && owner->cpu_readback),
                       int(owner && owner->min_addr<=a && owner->max_addr>=a+n),
                       int(owner && owner->producer && owner->producer->has_publication_dependencies),
                       int(owner && owner->producer && b.pending_compute_batch.producer==owner->producer));
                }
            }
            return false;
        };
        why = "cube-owner";
        std::uint64_t publication{};
        if (!b.retained_compute_textures.FindUnique(a, n, owner, [&](const auto& entry) {
                return entry.Overlaps(a, n);
            }, &publication)) return owner119(1);
        if (!owner) {
            // CPU and GPU levels may coexist. A mixed level or a missing
            // GPU writer can never be repaired by reading guest memory.
            const bool cpu = atlas_writes ? metal::AtlasCoverageAt(*atlas_writes,{a,n})==metal::AtlasCoverage::Cpu :
                                           !memory.IsSubresourceGpuWritten(a,n);
            return cpu || owner119(2);
        }
        auto& e = *owner;
        const bool gpu_owned = atlas_writes ? metal::AtlasCoverageAt(*atlas_writes,{a,n})==metal::AtlasCoverage::Gpu :
                                             memory.IsRangeFullyGpuWritten(a,n);
        if (!gpu_owned || !e.producer || !e.Available() || e.cpu_readback ||
            e.min_addr > a || e.max_addr < a + n || e.producer->has_publication_dependencies ||
            b.pending_compute_batch.producer == e.producer) return owner119(3);
        why = "cube-layout";
        if (expected && publication && publication==expected->publication && e.texture==expected->texture &&
            e.producer==expected->writer) {
            const auto mip=expected->mip, slice=expected->slice;
            const auto& parent=e.image;
            if (mip>=parent.mips.size() || mip>=32 || !(e.dirty_levels & e.valid_levels & (1u<<mip)) ||
                (!e.valid_layer_mask.empty() && (!e.SupportsPerLayerTracking() ||
                 e.valid_layer_mask.size()!=(parent.layers+63u)/64u)) ||
                !e.HasValidLayers(slice,count)) return false;
            why = "cube-queue";
            if (!DirectComputeOrder::Check(b, frame, e, nullptr,
                                           metal::DirectPassStats::Enabled() ? &why : nullptr)) return false;
            src=*expected;
            return true;
        }
        level.mips[0] = image.mips[i];
        level.mips[0].guest_offset += first * stride;
        level.guest_first_layer = image.guest_first_layer + first;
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
        src = {e.producer, tex, static_cast<std::uint32_t>(sub->mip), sub->slice, publication};
        return true;
    }

    template<class Backend>
    bool Resolve(Backend& b, NativeRasterFrame& frame, Owners& owners, std::string_view& why, bool capture) {
        why = "cube-frame";
        if (&frame != std::get_if<NativeRasterFrame>(&b.pending_raster) ||
            !frame.commands || frame.commands.commandQueue != b.queue || !frame.commands.retainedReferences ||
            frame.commands.status > MTLCommandBufferStatusEnqueued || frame.retired_raster_error ||
            (frame.current_producer && frame.current_producer->Failed()) || !Fresh(b)) return false;
        auto level = image;
        level.mips.resize(1);
        const auto unit = OwnerUnit();
        if (image.layers > unit) {
            // With no alias, a valid mapping and no pending writers
            // over an entire mip also proves this for its contained runs.
            // Owner identity, slice contents and queue order stay per run.
            const bool hoist = image.layers > kFaces && !b.pending_ace_release && HoistAtlasRanges();
            const bool reuse_layout = image.layers > kFaces && ReuseRetainedAtlasLayout();
            const bool batch_writes = image.layers > kFaces && BatchAtlasGpuOwnership();
            const auto ownership_epoch = batch_writes ? b.memory_map->RendererWriteSequence() : 0;
            const auto atlas_writes = batch_writes ? b.memory_map->GpuWrittenRanges(req.address,req.guest_bytes)
                                                   : std::vector<GuestMemoryRange>{};
            const auto* coverage = batch_writes ? &atlas_writes : nullptr;
            // Split on cube (or weather face) boundaries only when one owner
            // cannot prove a whole run; cache the resulting partition, never
            // a pointer into the mutable retained-texture container.
            if (capture) {
                const auto split = [&](auto&& self, unsigned i, unsigned first, unsigned count,
                                       bool clean_parent) -> bool {
                    Source src;
                    RetainedComputeTexture* owner = nullptr;
                    if (Level(b, frame, level, i, src, owner, why, first, count, clean_parent, nullptr, coverage)) {
                        if (runs.size() >= levels * (image.layers / unit)) return false;
                        runs.push_back({i, first, count, src});
                        owners.push_back(owner);
                        if (owner) gpu |= 1u << i;
                        return true;
                    }
                    if (count == unit || why != "cube-owner") return false;
                    const unsigned half = (count / (2 * unit)) * unit;
                    // Only cube-owner can split: the preceding call passed
                    // AuthorizeRange, and no source state was changed.
                    return self(self, i, first, half, hoist) &&
                           self(self, i, first + half, count - half, hoist);
                };
                for (unsigned i = 0; i < levels; ++i)
                    if (!split(split, i, 0, image.layers, false)) return false;
            } else {
                std::array<std::optional<bool>, kMaxLevels> clean_mips{};
                for (const auto& r : runs) {
                    Source src;
                    RetainedComputeTexture* owner = nullptr;
                    bool clean = false;
                    if (hoist) {
                        auto& mip = clean_mips[r.level];
                        if (!mip) {
                            const auto full = Range(r.level, false);
                            mip = AuthorizeRange(b, frame, full.address, full);
                        }
                        clean = *mip;
                    }
                    if (!Level(b, frame, level, r.level, src, owner, why, r.first, r.count, clean,
                               reuse_layout ? &r.source : nullptr, coverage) ||
                        !(src == r.source)) return false;
                    owners.push_back(owner);
                }
            }
            // Keep the snapshot local to Resolve. Any renderer ownership
            // mutation invalidates the captured classification.
            if (batch_writes && ownership_epoch!=b.memory_map->RendererWriteSequence()) {
                why="atlas-ownership-changed";
                return false;
            }
            why = image.layers > kFaces ? "atlas-no-writer" : "cube-no-writer";
            return gpu && Fresh(b);
        }
        owners.resize(levels);
        for (unsigned i = 0; i < levels; ++i) {
            Source current;
            if (!Level(b, frame, level, i, current, owners[i], why)) return false;
            if (capture) {
                sources[i] = current;
                if (owners[i]) gpu |= 1u << i;
            } else if (!(current == sources[i])) {
                why = "cube-replaced";
                return false;
            }
        }
        why = "cube-no-writer";
        const bool prefix = !gpu && CpuPrefixWithGpuTail([&](auto a, auto n) {
            return b.memory_map->IsSubresourceGpuWritten(a, n) || b.OverlapsRetainedComputeTexture(a, n);
        });
        return (gpu || prefix) && Fresh(b);
    }

    static void Remember(NativeRasterFrame& frame, const std::shared_ptr<DirectCubeSnapshot>& snap) {
        if (!snap) return;
        snap->tracks_mapping = true;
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
        std::string_view& why, bool first_cube) {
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
            if (p->view && !p->compute_dirty &&
                !b.pending_compute_batch.OverlapsAnyWritten(p->req.address, p->req.guest_bytes)) {
                const GuestMemoryRange full{p->req.address, p->req.guest_bytes};
                if (AuthorizeRange(b, frame, full.address, full) && target_safe(full)) {
                    why = {};
                    return p;
                }
            }
        } else {
            p = std::make_shared<DirectCubeSnapshot>();
            if (!p->Describe(req)) {
                // Diagnostics: an unlisted cube layout (R502 car reflection
                // cubes). Descriptor fields only, never addresses.
                static std::atomic<unsigned> logged{};
                static thread_local std::array<std::array<std::uint32_t,5>,24> seen{};
                const auto& w = req.words;
                const std::array<std::uint32_t,5> key{(w[1] >> 20) & 1023u, w[3], w[4] & 8191u,
                    w[5] & 0x3ffffffu, unsigned(req.array) | unsigned(req.first_cube_only) << 1};
                const auto slot = std::ranges::find_if(seen, [&](const auto& k) { return !k[1] || k == key; });
                if (slot != seen.end() && !(*slot)[1] && logged.fetch_add(1, std::memory_order_relaxed) < 24) {
                    *slot = key;
                    const auto& n = req.native;
                    std::fprintf(stderr, "[armgt-direct-cube-shape] fmt=%u %ux%u levels=%u layers=%u kind=%u "
                        "array=%u first_cube=%u first_layer=%u backing_layers=%u upload_layers=%u backing=%u "
                        "data=%x w3=%x cubes_m1=%u w5=%x atlas=%u status=%u lod_warning=%u\n", unsigned(n.format),
                        n.width, n.height, n.levels, n.layers, unsigned(n.kind), unsigned(req.array),
                        unsigned(req.first_cube_only), unsigned(req.first_layer), unsigned(req.backing_layers),
                        unsigned(req.UploadLayers()), unsigned(req.backing), key[0], w[3], key[2], key[3],
                        unsigned(metal::FindDirectReflectionAtlas(n.width, n.levels,
                                 req.array ? n.layers : key[2] + 1u).has_value()),
                        unsigned(req.status), unsigned(req.lod_warning));
                }
                return {};
            }
            // An uncached atlas cannot reach PrepareFailure without a copy.
            // At the frame's hard limit this draw necessarily declines before
            // binding it. Do not skip any already-staged cube's publication.
            if (first_cube && p->image.layers > kFaces &&
                frame.direct_atlas_allocations >= kMaxAtlasCopiesPerFrame && EarlyAtlasBudget()) {
                why = "atlas-copy-limit-early";
                return {};
            }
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
        if (cached) p->compute_dirty = false;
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
        if (image.layers == kFaces && frame.direct_cube_allocations >= kMaxCubeCopiesPerFrame) return "cube-copy-limit";
        const auto available = std::min<std::size_t>(kMaxTessellationBytes - frame.shader_bytes, snapshot_limit);
        auto remaining = available;
        std::string error;
        if (!runs.empty()) {
            if (image.layers > kFaces && frame.direct_atlas_allocations >= kMaxAtlasCopiesPerFrame) {
                if (metal::TraceDirect()) {
                    for (const auto& other : frame.direct_cubes) {
                        if (!other || other->runs.empty() || other->req.address != req.address) continue;
                        if (other->req.words != req.words) return "atlas-copy-limit-descriptor";
                        if (other->req.first_cube_only != req.first_cube_only || other->req.array != req.array)
                            return "atlas-copy-limit-view";
                        if (other->mapping != b.memory_map->MappingGeneration() &&
                            !(other->tracks_mapping && !other->mapping_dirty && other->uma_mapping_id &&
                              b.memory_map->HasUmaMapping(other->uma_mapping_id, other->req.address, other->req.guest_bytes)))
                            return "atlas-copy-limit-mapping";
                        if (other->has_cpu_faces && other->gfx_epoch != b.cpu_sampled_textures.GfxEpoch() &&
                            !(other->cpu_write_watched && !other->cpu_dirty))
                            return "atlas-copy-limit-acquire";
                        if (!other->Fresh(b)) return "atlas-copy-limit-writes";
                        return "atlas-copy-limit-order";
                    }
                }
                return "atlas-copy-limit";
            }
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
            if (image.layers > kFaces) ++frame.direct_atlas_allocations;
            else ++frame.direct_cube_allocations;
            if (has_cpu_faces) {
                std::vector<GuestMemoryRange> cpu_ranges;
                for (const auto& r : runs) {
                    if (r.source.texture) continue;
                    const auto stride = image.GuestLayerBytes(image.mips[r.level]);
                    cpu_ranges.push_back({Range(r.level, false).address + r.first * stride, r.count * stride});
                }
                cpu_write_watched = b.ArmDirectCubeCpuWatch(cpu_ranges);
                cpu_dirty = false;
            }
            if (const auto reg = b.memory_map->FindUmaRegion(req.address, req.guest_bytes)) {
                uma_mapping_id = reg->mapping_id;
            }
            compute_dirty = false;
            static const bool reuse_cpu_planes = [] {
                const auto* v = std::getenv("ARMGT_DIRECT_ATLAS_CPU_TEMPLATE");
                return v && !std::strcmp(v, "1");
            }();
            auto* cpu_template = reuse_cpu_planes && has_cpu_faces && image.layers > kFaces ?
                (levels == 1 ? &b.irradiance_template : &b.reflection_template) : nullptr;
            backing = UploadMixedGuestTexture(frame.commands, *b.memory_map, image, slices, remaining,
                error, true, LevelMask(), MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView, {}, cpu_template);
            if (cpu_template && metal::TraceDirect()) {
                static thread_local unsigned probes{};
                if (std::has_single_bit(++probes))
                    std::fprintf(stderr, "[armgt-atlas-template] n=%u layers=%u levels=%u bytes=%zu reused=%u\n",
                        probes, image.layers, levels, cpu_template->bytes.size(), cpu_template->reused);
            }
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
