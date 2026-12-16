#pragma once
// Included inside namespace armgt after DirectMetalBackend::Impl is complete.
// The caller rejects overlap with the upcoming draw's target ranges and pins
// the selected MTLTexture before changing attachments or entering the encoder.

// The precheck runs before full image validation. Keep only the first
// shader and slot seen for each descriptor shape, never guest addresses.
static void ProbeUnavailableDirectDepth(const direct::FragmentInfo& info,
                                        const direct::BindingPlan& plan,
                                        std::uint32_t resource, std::size_t shader_words) {
    struct Shape {
        unsigned type, data, number, tile, width, height, pitch, first, last;
        unsigned op, da, comparison, tfe, lwe, sparse;
        bool operator==(const Shape&) const = default;
    };
    static std::array<Shape, 16> seen{};
    static std::atomic<unsigned> count{};
    static std::mutex mutex;
    if (count.load(std::memory_order_relaxed) >= seen.size()) return;
    const auto use = std::ranges::find_if(info.images, [&](const auto& u) {
        return u.resource == resource && u.instruction.comparison;
    });
    if (use == info.images.end()) return;
    const auto& op = use->instruction;
    const auto& view = info.bindings[resource].image;
    const auto& w = plan.resources[resource].words;
    const auto type = w[3] >> 28;
    const auto width = (w[2] & 0x3fffu) + 1;
    const auto pitch = (w[4] >> 13) & 0x3fffu;
    const Shape shape{type, (w[1] >> 20) & 63u, (w[1] >> 26) & 15u, (w[3] >> 20) & 31u,
                      width, ((w[2] >> 14) & 0x3fffu) + 1, pitch ? pitch + 1 : width,
                      type == 13 ? w[5] & 0x1fffu : 0u, type == 13 ? (w[5] >> 13) & 0x1fffu : 0u,
                      op.opcode, op.da, op.comparison, op.tfe, op.lwe, view && view->sparse_depth_status};
    {
        std::lock_guard lock(mutex);
        const auto n = count.load(std::memory_order_relaxed);
        if (n >= seen.size() || std::find(seen.begin(), seen.begin() + n, shape) != seen.begin() + n) return;
        seen[n] = shape;
        count.store(n + 1, std::memory_order_relaxed);
    }
    std::fprintf(stderr, "[armgt-direct-depth-unavailable] ps_words=%zu resource=%u type=%u fmt=%u.%u "
                 "tile=%u size=%ux%u pitch=%u first=%u last=%u op=%u da=%u comparison=%u tfe=%u lwe=%u sparse=%u\n",
                 shader_words, resource, shape.type, shape.data, shape.number, shape.tile,
                 shape.width, shape.height, shape.pitch, shape.first, shape.last, shape.op, shape.da,
                 shape.comparison, shape.tfe, shape.lwe, shape.sparse);
}

// A CPU rewrite of tiled depth metadata invalidates the sampled texels.
// Stage at most one exact, dense D32 shadow array per draw. The projected
// contents are private to the preflight and never published until Metal
// clears the proven slices. Unknown metadata cannot expose an older value.
struct DirectMetalBackend::Impl::DirectHtileRestore {
    using Depth = NativeRasterFrame::Depth;
    static constexpr std::uint64_t kStride = 1024 * 1024 * sizeof(float);
    static constexpr std::uint64_t kMetadata = 1024 * 1024 / 16;
    static constexpr MetalDepthSlices kLayers{0, 4};
    const Depth* source{};
    CpuHtileClear clear{};
    std::uint64_t generation{};
    MetalDepthContents restore{}, contents{}, pending{};
    unsigned count{};
    bool local{}, verified{};

    static bool Eligible(const Depth& d, const MetalGuestSampledDepth& sample) {
        static const bool on = [] {
            const auto* v = std::getenv("ARMGT_DIRECT_HTILE_ARRAY");
            return v && !std::strcmp(v, "1");
        }();
        return on && sample.type == MetalGuestTextureType::Texture2DArray &&
               !sample.crop && sample.slices == kLayers && d.surface.tile_mode == 0 &&
               d.surface.format == MetalGuestTextureFormat::Depth32 && d.surface.sample_count == 1 &&
               d.surface.width == 1024 && d.surface.height == 1024 && d.guest_slice_bytes == kStride &&
               d.guest_bytes == 4 * kStride && d.texture.arrayLength == 4 &&
               d.texture.width == 1024 && d.texture.height == 1024 && d.texture.sampleCount == 1 &&
               d.texture.storageMode == MTLStorageModePrivate && !d.texture.isFramebufferOnly &&
               (d.texture.usage & MTLTextureUsageRenderTarget) && (d.texture.usage & MTLTextureUsageShaderRead) &&
               d.texture.hazardTrackingMode != MTLHazardTrackingModeUntracked && d.depth_write_gen &&
               d.htile_clear && d.htile_clear->slice_bytes == kMetadata &&
               (d.htile_clear->word == 0 || d.htile_clear->word == 0xfffffff0u) &&
               d.htile_clear->address && !(d.htile_clear->address & 2047u) &&
               d.htile_clear->address <= kLiverpoolGpuAddressLimit - 4 * kMetadata;
    }

    DirectHtileRestore(const Depth& d, bool current)
        : source(&d), clear(*d.htile_clear), generation(d.depth_write_gen),
          contents(d.contents), pending(d.rewritten_htile_slices), local(current) {
        for (unsigned i = 0; i < kLayers.count; ++i) {
            if (!pending.HasSlice(i)) continue;
            restore.Initialize({i, 1});
            ++count;
        }
        contents.Merge(restore);
        pending.Remove(restore);
    }

    bool Matches(const Depth& d) const {
        if (!count || generation != d.depth_write_gen || d.htile_clear != clear) return false;
        for (unsigned i = 0; i < kLayers.count; ++i) {
            if (restore.HasSlice(i) != d.rewritten_htile_slices.HasSlice(i) ||
                (!restore.HasSlice(i) && !d.contents.HasSlice(i))) return false;
        }
        return true;
    }

    bool Verify(const GuestMemoryMap& map, const std::function<bool(GuestMemoryRange)>& safe,
                bool refresh = false) {
        if (verified && !refresh) return true;
        verified = false;
        if (!map.HasUniqueBacking({source->surface.address, source->guest_bytes})) return false;
        std::vector<std::uint32_t> words(kMetadata / sizeof(std::uint32_t));
        for (unsigned i = 0; i < kLayers.count; ++i) {
            if (!restore.HasSlice(i)) continue;
            const auto a = clear.address + i * kMetadata;
            bool gpu = false;
            if (!safe({a, kMetadata}) || !map.HasUniqueBacking({a, kMetadata}) ||
                !map.ReadSubresource(a, words.data(), kMetadata, &gpu) || gpu ||
                !std::ranges::all_of(words, [&](auto w) { return w == clear.word; })) return false;
        }
        verified = true;
        return true;
    }
};

MetalDirectDepthSource DirectMetalBackend::Impl::DirectDepthSource(
    const NativeRasterFrame* frame, const MetalDirectImageRequirement& req,
    const MetalGuestSampledDepth& sample, id<MTLTexture> __strong& pinned,
    std::unique_ptr<DirectHtileRestore>& restore) const {
    const auto reject = [&](const char* reason) -> MetalDirectDepthSource {
        static const bool probe = [] {
            const auto* path = std::getenv("ARMGT_DIRECT_PASS_PROBE");
            return path && *path;
        }();
        static std::atomic<unsigned> count{};
        if (probe && count.load(std::memory_order_relaxed) < 64 &&
            count.fetch_add(1, std::memory_order_relaxed) < 64) {
            const auto& s = sample.surface;
            const auto same_base = [&](const NativeRasterFrame::Depth& d) { return d.surface.address == s.address; };
            const bool local = frame && frame == std::get_if<NativeRasterFrame>(&pending_raster) &&
                               std::ranges::any_of(frame->depths, same_base);
            const bool retained = std::ranges::any_of(retained_depths, same_base, &RetainedDepth::attachment);
            std::fprintf(stderr, "[armgt-direct-depth-reject] reason=%s size=%ux%u bits=%u tile=%u "
                         "slices=%u+%u local=%u retained=%u\n",
                         reason, s.width, s.height, s.format == MetalGuestTextureFormat::Depth16 ? 16u : 32u,
                         s.tile_mode, sample.slices.first, sample.slices.count, unsigned(local), unsigned(retained));
        }
        return {};
    };
    if (!memory_map || !device || !queue || !req.comparison || !sample.slices.Valid() ||
        sample.surface.IsSparseDepth16() != req.prt || sample.surface.address != req.address ||
        frame != std::get_if<NativeRasterFrame>(&pending_raster) ||
        (frame && (frame->retired_raster_error || (frame->current_producer && frame->current_producer->Failed()))))
        return reject("context");

    // An unfinished producer is safe only if already ordered before this draw
    // on its own graphics queue. Never introduce a cross-queue wait here.
    const auto ordered = [&](const std::shared_ptr<AttachmentProducer>& producer) {
        if (!producer) return false;
        if (producer->finished.load(std::memory_order_acquire)) return !producer->Failed();
        id<MTLCommandBuffer> cmd = producer->gpu_commands;
        if (!cmd || cmd.commandQueue != queue || producer->Failed()) return false;
        const auto status = cmd.status;
        return status >= MTLCommandBufferStatusCommitted && status <= MTLCommandBufferStatusCompleted;
    };
    const auto matches = [&](const NativeRasterFrame::Depth& d) {
        return sample.MatchesBacking(d.surface, d.guest_slice_bytes);
    };
    const NativeRasterFrame::Depth* source = nullptr;
    if (frame) {
        const auto found = std::ranges::find_if(frame->depths, matches);
        if (found != frame->depths.end()) source = &*found;
    }
    const bool local = source != nullptr;
    if (!source) {
        // Mirror ImportDepth's newest-match rule without mutating the frame.
        // An invalid latest owner must not expose an older matching texture.
        const auto recent = std::views::reverse(retained_depths);
        const auto found = std::ranges::find_if(recent, matches, &RetainedDepth::attachment);
        if (found == recent.end()) return reject("missing");
        if (!ordered(found->producer)) return reject("owner-order");
        source = &found->attachment;
    }
    const auto& d = *source;
    const auto& submission = d.depth_submission;
    if (!submission || !d.texture || d.texture.device != device) return reject("owner");
    if (d.borrowed_backing) return reject("borrowed");
    if (!d.guest_slice_bytes || sample.slices.End() > d.guest_bytes / d.guest_slice_bytes ||
        d.texture.pixelFormat != DepthPixelFormat(req.native.format) ||
        d.texture.textureType != MTLTextureType2DArray ||
        d.texture.arrayLength < sample.slices.End() || bool(d.texture.isSparse) != req.prt) return reject("backing");
    const auto* contents = &d.contents;
    const auto* pending = &d.rewritten_htile_slices;
    if (pending->Intersects(sample.slices)) {
        if (!config.compile_graphics_programs.direct_only || !DirectHtileRestore::Eligible(d, sample))
            return reject("htile");
        if (!restore) restore = std::make_unique<DirectHtileRestore>(d, local);
        if (restore->source != &d || restore->local != local || !restore->Matches(d))
            return reject("htile-owner");
        contents = &restore->contents;
        pending = &restore->pending;
    }
    if (!contents->Has(sample.slices)) return reject("contents");
    if (id<MTLCommandBuffer> recording = submission->encoding) {
        if (!local || recording != frame->commands || recording.commandQueue != queue ||
            recording.status > MTLCommandBufferStatusEnqueued) return reject("recording");
    } else if (!ordered(submission->latest)) {
        return reject("submission");
    }
    // A full array view already is the backing. For a slice, prefer the
    // retained view, then try a new view with no copy or command submission.
    id<MTLTexture> view = nil;
    if (sample.crop) {
        // Reuse only a live crop made earlier in this frame. The writer
        // clears compare_sample on a slice-zero upload, clear, draw or
        // invalidation. Never initiate a blit during speculative preflight.
        view = d.compare_sample;
        if (!local || !view || view.device != device || view.parentTexture ||
            view.storageMode != MTLStorageModePrivate || view.hazardTrackingMode == MTLHazardTrackingModeUntracked ||
            view.width != sample.crop->width || view.height != sample.crop->height ||
            sample.slices != MetalDepthSlices{0,1} || sample.type != MetalGuestTextureType::Texture2D ||
            req.native.format != MetalGuestTextureFormat::Depth32) return reject("crop");
    } else if (sample.type == MetalGuestTextureType::Texture2DArray && !sample.slices.first &&
        sample.slices.count == d.texture.arrayLength) {
        view = d.texture;
    } else {
        view = pinned;
        if (!view) {
            for (const auto& v : d.sample_views) {
                if (v.first != sample.slices.first || v.count != sample.slices.count || v.type != sample.type)
                    continue;
                view = v.view;
                break;
            }
        }
        if (!view) {
            std::size_t remaining = 0;
            std::string error;
            view = MakeMetalSampledDepthView(nil, d.texture, sample, remaining, error);
        }
        if (!view || view.parentTexture != d.texture || view.parentRelativeSlice != sample.slices.first ||
            view.parentRelativeLevel) return reject("parent");
    }
    if ((pinned && pinned != view) || !MatchesMetalDirectImageView(view, req)) return reject("view");
    pinned = view;
    return {d.surface, d.guest_slice_bytes, d.guest_bytes, contents, pending,
            d.resident_depth_ranges, source, (__bridge const void*)view, sample.slices, sample.type,
            d.direct_depth_mapping.get(), sample.crop.has_value()};
}

bool DirectMetalBackend::Impl::DirectDepthHazardFree(
    const NativeRasterFrame* frame, const void* producer, GuestMemoryRange range,
    const DirectHtileRestore* restore, std::string_view* float_reason) const {
    const auto fail = [&](std::string_view reason) {
        if (float_reason) *float_reason = reason;
        return false;
    };
    const auto [address, size] = range;
    if (!memory_map || !producer || !size || address >= kLiverpoolGpuAddressLimit ||
        size > kLiverpoolGpuAddressLimit - address ||
        frame != std::get_if<NativeRasterFrame>(&pending_raster)) return fail("float-depth-context");
    // Avoid OverlapsInFlightUmaWrite, which may drain completed batches, and
    // avoid warming or rebuilding any hazard index during the read-only probe.
    const auto conflict = [&](std::uint64_t a, std::uint64_t n) -> const char* {
        if (memory_map->RangeMayFileAlias(a, n)) return "float-depth-alias";
        if (pending_compute_batch.OverlapsAnyWritten(a, n)) return "float-depth-pending-compute";
        if (pending_compute_batch.OverlapsDeferredFence(a, n)) return "float-depth-compute-fence";
        if (OverlapsInFlightWriteback(a, n)) return "float-depth-writeback";
        if (pending_ace_release && AceReleaseConflicts({a, n})) return "float-depth-ace";
        if (OverlapsPendingGpuFence(a, n) || OverlapsDeferredGpuFence(a, n)) return "float-depth-fence";
        if (OverlapsRetainedComputeTexture(a, n) || OverlapsRetainedComputeBuffer(a, n))
            return "float-depth-compute-owner";
        if (FindRetainedFloatColor(a, n) || OverlapsReboundFloatColor(a, n)) return "float-depth-color-owner";
        if (OverlapsReboundComputeTexture(a, n)) return "float-depth-archive-compute";
        if (OverlapsReboundDepth(a, n)) return "float-depth-archive-depth";
        if (frame && PendingComputeBatch::RangeListOverlaps(frame->uma_writes, a, n)) return "float-depth-local-uma";
        if (frame && std::ranges::any_of(frame->colors, [&](const auto& c) { return c.Overlaps(a, n); }))
            return "float-depth-local-color";
        if (std::ranges::any_of(in_flight_compute_cmds, [&](const auto& entry) {
                return PendingComputeBatch::RangeListOverlaps(entry.uma_writes, a, n);
            })) return "float-depth-compute-uma";
        return nullptr;
    };
    if (const auto* why = conflict(address, size)) return fail(why);
    const NativeRasterFrame::Depth* selected = nullptr;
    if (frame) {
        for (const auto& d : frame->depths) {
            if (d.OverlapsStencil(address, size)) return fail("float-depth-local-stencil");
            if (&d == producer) selected = &d;
            else if (d.Overlaps(address, size)) return fail("float-depth-local-overlap");
        }
    }
    const bool local = selected != nullptr;
    for (const auto& entry : retained_depths) {
        const auto& d = entry.attachment;
        if (d.OverlapsStencil(address, size)) return fail("float-depth-retained-stencil");
        if (&d == producer) {
            selected = &d;
        } else if (d.Overlaps(address, size)) {
            // ImportDepth copies the retained record. The only harmless
            // duplicate is that exact same attachment and submission.
            if (!local || d.texture != selected->texture ||
                d.depth_submission != selected->depth_submission || d.surface != selected->surface ||
                d.guest_slice_bytes != selected->guest_slice_bytes) return fail("float-depth-retained-overlap");
        }
    }
    if (!selected || !selected->guest_slice_bytes || address < selected->surface.address ||
        address - selected->surface.address >= selected->guest_bytes ||
        size > selected->guest_bytes - (address - selected->surface.address)) return fail("float-depth-range");
    const auto& d = *selected;
    const auto slices = d.OverlappingSlices(address, size);
    if (!slices.Valid()) return fail("float-depth-slices");
    const bool restoring = restore && restore->source == selected;
    if (restoring) {
        if (slices != DirectHtileRestore::kLayers || address != d.surface.address || size != d.guest_bytes ||
            restore->local != local || !restore->Matches(d) || !restore->contents.Has(slices)) return fail("float-depth-restore");
    } else {
        if (d.rewritten_htile_slices.Intersects(slices)) return fail("float-depth-htile-pending");
        if (!d.contents.Has(slices)) return fail("float-depth-contents");
    }
    for (auto slice = slices.first; slice < slices.End(); ++slice) {
        const auto start = d.surface.address + slice * d.guest_slice_bytes;
        const auto n = std::min(d.guest_slice_bytes, address + size - start);
        if (!d.owned.HasSlice(slice) && !d.writes.HasSlice(slice) &&
            memory_map->IsSubresourceGpuWritten(start, n)) return fail("float-depth-gpu-owner");
        if (!d.htile_slices.HasSlice(slice) && !(restoring && restore->restore.HasSlice(slice))) continue;
        if (!d.htile_clear || !d.htile_clear->slice_bytes ||
            d.htile_clear->address >= kLiverpoolGpuAddressLimit ||
            d.htile_clear->slice_bytes > (kLiverpoolGpuAddressLimit - d.htile_clear->address) / (slice + 1))
            return fail("float-depth-htile-layout");
        const auto bytes = d.htile_clear->slice_bytes;
        const auto a = d.htile_clear->address + slice * bytes;
        if (!memory_map->IsValidMapping(a, bytes)) return fail("float-depth-htile-unmapped");
        if (memory_map->IsSubresourceGpuWritten(a, bytes)) return fail("float-depth-htile-gpu");
        if (conflict(a, bytes)) return fail("float-depth-htile-conflict");
        if (OverlapsRetainedDepth(a, bytes) ||
            (restoring && std::ranges::any_of(native_scanouts, [&](const auto& slot) {
                return slot && slot->color.Overlaps(a, bytes);
            })) ||
            (frame && std::ranges::any_of(frame->depths, [&](const auto& q) {
                return q.Overlaps(a, bytes) || q.OverlapsStencil(a, bytes);
            }))) return fail("float-depth-htile-overlap");
    }
    return true;
}

// Non-comparison depth reads use a color texture in AIR. Only accept one
// real, owned D32 slice. The copy crops padded storage to the visible 2D
// rectangle and must be ordered after the producer on this graphics queue.
const NativeRasterFrame::Depth* DirectMetalBackend::Impl::DirectFloatDepthSource(
        const NativeRasterFrame& frame, const MetalGuestTexture& image, std::string_view* reason) const {
    using Depth = NativeRasterFrame::Depth;
    const auto fail = [&](std::string_view label) -> const Depth* {
        if (reason) *reason = label;
        return nullptr;
    };
    if (!memory_map || !device || !queue || !frame.commands || frame.commands.commandQueue != queue ||
        !frame.commands.retainedReferences || frame.commands.status > MTLCommandBufferStatusEnqueued ||
        &frame != std::get_if<NativeRasterFrame>(&pending_raster) || frame.retired_raster_error ||
        (frame.current_producer && frame.current_producer->Failed())) return fail("float-depth-frame");
    const auto layer = image.guest_first_layer;
    const bool array = image.type == MetalGuestTextureType::Texture2DArray &&
                       metal::DirectFloatArrayEnabled() && layer < 6;
    if (image.format != MetalGuestTextureFormat::R32Float || image.min_lod_fixed ||
        (!array && (image.type != MetalGuestTextureType::Texture2D || layer)) ||
        image.layout != MetalGuestTextureLayout::Depth2DThin64 || image.layers != 1 ||
        image.sample_count != 1 || image.mips.size() != 1) return fail("float-depth-shape");
    const auto& mip = image.mips.front();
    const auto n = image.GuestLayerBytes(mip);
    const auto offset = mip.guest_offset;
    if (!n || !IsAddressableMetalGuestTexture(image.address) ||
        n > (kLiverpoolGpuAddressLimit - image.address) / (layer + 1) ||
        offset != layer * n || image.GuestReadBytes() != offset + n) return fail("float-depth-extent");
    const auto a = image.address + offset;
    if (!memory_map->IsValidMapping(a, n) || !memory_map->HasUniqueBacking({a, n}))
        return fail("float-depth-memory");
    const auto matches = [&](const Depth& d) {
        return AliasesMetalDepthFloatBacking(d.surface, d.guest_slice_bytes, image);
    };
    const auto ordered = [&](const std::shared_ptr<AttachmentProducer>& writer) {
        if (!writer || writer->Failed() || writer->has_publication_dependencies) return false;
        if (writer->finished.load(std::memory_order_acquire)) return !writer->Failed();
        id<MTLCommandBuffer> cmd = writer->gpu_commands;
        return cmd && cmd.commandQueue == queue && cmd.status >= MTLCommandBufferStatusCommitted &&
               cmd.status <= MTLCommandBufferStatusCompleted;
    };
    const Depth* selected = nullptr;
    const auto local = std::ranges::find_if(frame.depths, matches);
    if (local != frame.depths.end()) {
        selected = &*local;
    } else {
        const auto recent = std::views::reverse(retained_depths);
        const auto it = std::ranges::find_if(recent, matches, &RetainedDepth::attachment);
        if (it == recent.end()) return fail("float-depth-layout");
        if (!ordered(it->producer)) return fail("float-depth-queue");
        selected = &it->attachment;
    }
    const auto& d = *selected;
    const auto& submit = d.depth_submission;
    if (!submit || d.borrowed_backing || !d.depth_write_gen || !d.texture ||
        d.texture.device != device || d.texture.isSparse || d.texture.isFramebufferOnly ||
        d.texture.pixelFormat != MTLPixelFormatDepth32Float || d.texture.textureType != MTLTextureType2DArray ||
        d.texture.storageMode != MTLStorageModePrivate || !(d.texture.usage & MTLTextureUsageShaderRead) ||
        d.texture.hazardTrackingMode == MTLHazardTrackingModeUntracked || d.texture.sampleCount != 1 ||
        d.texture.width != d.surface.width || d.texture.height != d.surface.height ||
        d.texture.arrayLength <= layer || d.guest_slice_bytes != n || d.guest_bytes < offset + n) return fail("float-depth-storage");
    if (id<MTLCommandBuffer> recording = submit->encoding) {
        if (local == frame.depths.end() || recording != frame.commands) return fail("float-depth-recording");
    } else if (!ordered(submit->latest)) return fail("float-depth-submit");
    const bool writing = d.writes.HasSlice(layer);
    const bool raw = writing ? d.raw_writes.HasSlice(layer) : d.raw_owned.HasSlice(layer);
    if ((raw && std::uint64_t{d.surface.width} * d.surface.height * sizeof(float) != n) ||
        (!writing && (!d.owned.HasSlice(layer) || !memory_map->IsRangeFullyGpuWritten(a, n))))
        return fail("float-depth-owner");
    if (!DirectDepthHazardFree(&frame, selected, {a, n}, nullptr, reason)) return nullptr;
    return selected;
}
