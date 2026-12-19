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

// Stage at most one exact, dense D32 shadow array per draw. The projected
// contents are private to the preflight and never published until Metal
// restores proven HTILE clears or uploads exact uncompressed layers.
struct DirectMetalBackend::Impl::DirectDepthRestore {
    using Depth = NativeRasterFrame::Depth;
    static constexpr std::uint64_t kStride = 1024 * 1024 * sizeof(float);
    static constexpr std::uint64_t kMetadata = metal::DirectHtileFills::bytes;
    static constexpr MetalDepthSlices kLayers{0, metal::DirectHtileFills::layers};
    const Depth* source{};
    CpuHtileClear clear{};
    std::uint64_t generation{};
    MetalDepthContents restore{}, contents{}, pending{};
    unsigned count{};
    MetalDepthSlices layers{kLayers};
    unsigned cpu_mask{};
    // Populated only by the immediately preceding hazard check. Never
    // inspect guest bytes while the matching metadata fill is in flight.
    metal::DirectHtileFills fills;
    std::vector<MetalDirectDepthSeed> seeds;
    bool local{}, verified{};

    MetalDepthSlices Layers() const { return layers; }
    GuestMemoryRange Range() const { return {source->surface.address, layers.count * source->guest_slice_bytes}; }

    static const char* Stage(id<MTLDevice> device, std::size_t charged,
                             std::span<const MetalDirectDepthSeed> seeds, DepthUpload& upload) {
        if (seeds.empty() || seeds.size() > MetalDirectDepthSeed::kMaxLayers) return "depth-seed-count";
        constexpr auto stride = MetalDirectDepthSeed::kBytes;
        const auto bytes = stride * std::ranges::count_if(seeds, [](const auto& s) {
            return !s.AllZero();
        });
        if (bytes) {
            if (charged > kMaxTessellationBytes - bytes) return "depth-seed-budget";
            upload.buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!upload.buffer) return "depth-seed-buffer";
        }
        for (const auto& seed : seeds) {
            if (seed.AllZero()) {
                upload.clears.emplace_back(seed.Slice(), 0.0);
                continue;
            }
            const auto index = upload.slices.size();
            auto* dest = static_cast<std::byte*>(upload.buffer.contents) + index * stride;
            if (!seed.Decode({dest, stride})) return "depth-seed-decode";
            upload.slices.push_back(seed.Slice());
            upload.staged_index.push_back(static_cast<unsigned>(index));
        }
        return nullptr;
    }

    static unsigned CpuMask(const Depth& d, MetalDepthSlices view) {
        using Seed = MetalDirectDepthSeed;
        if (!view.Valid() || view.first || view.count > Seed::kMaxLayers ||
            !d.cpu_uncompressed || !d.depth_write_gen || d.borrowed_backing ||
            d.surface.format != MetalGuestTextureFormat::Depth32 || d.surface.sample_count != 1 ||
            d.surface.tile_mode || d.surface.width != 256 || d.surface.height != 256 ||
            d.guest_slice_bytes != Seed::kBytes || d.guest_bytes < Seed::kBytes * view.count ||
            d.texture.arrayLength < view.count || d.texture.isSparse ||
            d.texture.width != 256 || d.texture.height != 256 || d.texture.sampleCount != 1 ||
            d.texture.storageMode != MTLStorageModePrivate || d.texture.isFramebufferOnly ||
            !(d.texture.usage & MTLTextureUsageRenderTarget) || !(d.texture.usage & MTLTextureUsageShaderRead) ||
            d.texture.hazardTrackingMode == MTLHazardTrackingModeUntracked ||
            d.htile_slices.Intersects(view) || d.rewritten_htile_slices.Intersects(view)) return 0;
        auto gpu = d.owned;
        gpu.Merge(d.writes);
        gpu.Merge(d.raw_owned);
        gpu.Merge(d.raw_writes);
        return Seed::MissingMask(view, d.contents, gpu);
    }

    DirectDepthRestore(const Depth& d, bool current, MetalDepthSlices view, unsigned missing)
        : source(&d), generation(d.depth_write_gen), contents(d.contents), pending(d.rewritten_htile_slices),
          count(std::popcount(missing)), layers(view), cpu_mask(missing), local(current) {
        for (unsigned i = 0; i < layers.count; ++i)
            if (cpu_mask & (1u << i)) contents.Initialize({i, 1});
    }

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

    DirectDepthRestore(const Depth& d, bool current)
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
        if (!count || generation != d.depth_write_gen) return false;
        if (cpu_mask) return CpuMask(d, layers) == cpu_mask;
        if (d.htile_clear != clear) return false;
        for (unsigned i = 0; i < kLayers.count; ++i) {
            if (restore.HasSlice(i) != d.rewritten_htile_slices.HasSlice(i) ||
                (!restore.HasSlice(i) && !d.contents.HasSlice(i))) return false;
        }
        return true;
    }

    bool Verify(const GuestMemoryMap& map, const std::function<bool(GuestMemoryRange)>& safe,
                bool refresh = false) {
        if (cpu_mask && verified && !refresh) return true;
        verified = false;
        if (!map.HasUniqueBacking(Range())) return false;
        if (cpu_mask) {
            if (!safe(Range())) return false;
            if (seeds.empty()) {
                if (refresh) return false;
                seeds.reserve(count);
                for (unsigned i = 0; i < layers.count; ++i) {
                    if (!(cpu_mask & (1u << i))) continue;
                    auto seed = MetalDirectDepthSeed::Capture(map, source->surface, i, layers.count);
                    if (!seed) return false;
                    seeds.emplace_back(std::move(*seed));
                }
            }
            verified = seeds.size() == count && std::ranges::all_of(seeds, [&](const auto& seed) {
                return seed.Matches(map);
            });
            return verified;
        }
        verified = fills.Verify(map, clear.address, clear.word, restore, safe);
        return verified;
    }
};

// A shadow array can be read before a DB pass on this camera. In that
// case there is no writer to import. Snapshot only a complete, CPU-owned
// D32 array, texture layout checked independently of the depth descriptor.
// Do not invent a clear or publish these samples as guest GPU writes.
bool DirectMetalBackend::Impl::StageDirectShadow(
    const MetalGuestSampledDepth& sample, const std::function<bool(GuestMemoryRange)>& target_safe) {
    using Seed = MetalDirectDepthSeed;
    const auto trace = [&](const char* why, bool ok = false) {
        if (metal::DirectPassStats::Enabled()) {
            static std::atomic<unsigned> number{};
            const auto n = number.fetch_add(1, std::memory_order_relaxed);
            if (n < 12 || !(n & (n - 1)))
                std::fprintf(stderr, "[armgt-direct-shadow-source] seq=%llu count=%u layers=%u event=%s\n",
                    (unsigned long long)direct_signal_seq, n, sample.slices.count, why);
        }
        return ok;
    };
    if (!device || !queue || !memory_map || !config.compile_graphics_programs.direct_only ||
        !sample.slices.Valid() || sample.slices.first || sample.slices.count > Seed::kMaxLayers ||
        sample.crop || sample.type != MetalGuestTextureType::Texture2DArray) return false;
    const auto address = sample.surface.address;
    const auto bytes = sample.slices.count * Seed::kBytes;
    const GuestMemoryRange data{address, bytes};
    const auto safe = [&] {
        return target_safe(data) && memory_map->HasUniqueBacking(data) &&
            !memory_map->RangeMayFileAlias(address, bytes) &&
            !memory_map->IsSubresourceGpuWritten(address, bytes) &&
            !OverlapsReboundDepth(address, bytes) && !OverlapsReboundFloatColor(address, bytes) &&
            !OverlapsReboundComputeTexture(address, bytes) &&
            std::ranges::none_of(native_scanouts, [&](const auto& slot) {
                return slot && slot->color.Overlaps(address, bytes);
            });
    };
    if (!safe()) return trace("owner");
    const auto mapping = memory_map->MappingGeneration();
    const auto writes = memory_map->RendererWriteSequence();
    auto& frame = BeginRasterFrame();
    if (frame.retired_raster_error || !frame.commands || frame.commands.commandQueue != queue ||
        frame.commands.status > MTLCommandBufferStatusEnqueued ||
        (frame.current_producer && frame.current_producer->Failed())) return trace("frame");
    DepthUpload upload;
    if (DirectCpuSampleSource(&frame, data)) {
        std::vector<Seed> seeds;
        seeds.reserve(sample.slices.count);
        for (unsigned i = 0; i < sample.slices.count; ++i) {
            auto seed = Seed::Capture(*memory_map, sample.surface, i, sample.slices.count);
            if (!seed) return trace("read");
            seeds.emplace_back(std::move(*seed));
        }
        if (const char* reason = DirectDepthRestore::Stage(device, frame.shader_bytes, seeds, upload))
            return trace(reason);
        if (!DirectCpuSampleSource(&frame, data) ||
            !std::ranges::all_of(seeds, [&](const auto& seed) { return seed.Matches(*memory_map); }))
            return trace("stale");
    } else {
        // A compute-only shadow array may have no DB draw at all. Read the
        // actual tiled bytes after its inline GPU writer, never via the CPU.
        if (!frame.command_id || frame.OverlapsAttachment(address,bytes) || OverlapsRetainedAttachment(address,bytes) ||
            OverlapsRetainedComputeBuffer(address,bytes) || OverlapsRetainedComputeTexture(address,bytes) ||
            pending_compute_batch.OverlapsDeferredFence(address,bytes) ||
            pending_compute_batch.OverlapsAnyWritten(address,bytes) || OverlapsInFlightWriteback(address,bytes) ||
            OverlapsPendingGpuFence(address,bytes) || OverlapsDeferredGpuFence(address,bytes) ||
            (pending_ace_release && AceReleaseConflicts(data))) return trace("pending");
        // A graphics command may have been submitted between the fill and
        // this draw. Require exactly one overlapping writer on this queue.
        if (PendingComputeBatch::RangeListOverlaps(frame.uma_writes,address,bytes))
            upload.shadow_writer = frame.command_id;
        for (const auto& entry : in_flight_compute_cmds) {
            if (!PendingComputeBatch::RangeListOverlaps(entry.uma_writes,address,bytes)) continue;
            const auto status = entry.cmd.status;
            if (status == MTLCommandBufferStatusCompleted) continue;
            if (upload.shadow_writer || !entry.raster_command || entry.cmd.commandQueue != queue ||
                status < MTLCommandBufferStatusCommitted || status >= MTLCommandBufferStatusError)
                return trace("unordered");
            upload.shadow_writer = entry.raster_command;
        }
        if (!upload.shadow_writer) return trace("retry");
        upload.shadow_command = frame.command_id;
        const auto* fill = FindCoveringKnownFillEntry(address,bytes);
        const bool uniform = fill && fill->inline_command == upload.shadow_writer && !fill->via_writeback &&
            fill->epoch == graphics_srt_epoch && (fill->word == 0 || fill->word == 0x3f800000u);
        if (!uniform && bytes > kMaxTessellationBytes-frame.shader_bytes) return trace("budget");
        for (unsigned i = 0; i < sample.slices.count; ++i) {
            if (uniform) {
                upload.clears.emplace_back(i, fill->word ? 1.0 : 0.0);
            } else {
                auto src = BindUmaGuestBuffer(address + i * Seed::kBytes, Seed::kBytes, frame.commands);
                if (!src || src->length != Seed::kBytes || frame.command_id != upload.shadow_command)
                    return trace("bind");
                upload.shadow_reads.push_back({i,*src});
            }
        }
        upload.shadow_fills.Set(sample.slices,true);
    }
    if (!safe() || mapping != memory_map->MappingGeneration() || writes != memory_map->RendererWriteSequence())
        return trace("stale");
    NativeRasterFrame::Depth depth{};
    depth.surface = sample.surface;
    depth.guest_slice_bytes = Seed::kBytes;
    depth.guest_bytes = bytes;
    depth.cpu_uncompressed = true;
    const auto saved = last_error;
    const auto prior = frame.depth_bytes;
    if (!GrowDepthTexture(frame, depth, sample.slices.End()) ||
        !EncodeDepthUpload(frame, depth, upload, frame.shader_bytes)) {
        frame.depth_bytes = prior;
        last_error = saved;
        return trace("upload");
    }
    // Track the local attachment for hazard detection. No writes/owned
    // bits: the guest bytes are still authoritative and the attachment
    // cannot be retained as a writer unless a later DB pass writes it.
    frame.depths.push_back(std::move(depth));
    frame.indexed_depths = SIZE_MAX;
    gpu_written_blocks.Add(address, bytes);
    ++perf.churn_cpu_depth_loads;
    perf.churn_cpu_depth_bytes += upload.buffer.length;
    return trace(upload.shadow_command ? "ordered" : upload.buffer ? "uploaded" : "zero", true);
}

struct DirectMetalBackend::Impl::DirectDepthCrop {
    std::array<std::uint32_t, 8> words{};
    MetalGuestDepthSurface surface{};
    std::uint64_t guest_slice_bytes{};
    id<MTLTexture> texture = nil;
    MetalGuestSampledDepth sample{};
    std::uint64_t generation{};
    bool local{};
};

MetalDirectDepthSource DirectMetalBackend::Impl::DirectDepthSource(
    const NativeRasterFrame* frame, const MetalDirectImageRequirement& req,
    const MetalGuestSampledDepth& sample, id<MTLTexture> __strong& pinned,
    std::unique_ptr<DirectDepthRestore>& restore, std::string_view* why,
    std::vector<DirectDepthCrop>* pending_crops) const {
    const auto reject = [&](const char* reason) -> MetalDirectDepthSource {
        if (why) *why = reason;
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
        if (!config.compile_graphics_programs.direct_only || !DirectDepthRestore::Eligible(d, sample))
            return reject("htile");
        if (!restore) restore = std::make_unique<DirectDepthRestore>(d, local);
        if (restore->source != &d || restore->local != local || !restore->Matches(d))
            return reject("htile-owner");
        contents = &restore->contents;
        pending = &restore->pending;
    }
    if (!contents->Has(sample.slices)) {
        const auto missing = DirectDepthRestore::CpuMask(d, sample.slices);
        if (CompactDirectProbe() && d.surface.width == 256 && d.surface.height == 256) {
            static std::atomic<unsigned> seen{};
            const unsigned k = seen.fetch_add(1, std::memory_order_relaxed);
            if (k < 4 || (k % 4096) == 0) {
                const auto mask = [](const auto& x) {
                    unsigned bits = 0;
                    for (unsigned i = 0; i < MetalDirectDepthSeed::kMaxLayers; ++i)
                        if (x.HasSlice(i)) bits |= 1u << i;
                    return bits;
                };
                std::fprintf(stderr, "[armgt-direct-depth-layers] seq=%llu n=%u want=%u+%u cpu=%u "
                             "valid=%u owned=%u write=%u htile=%u local=%u seed=%u stride=%llu\n",
                             (unsigned long long)direct_signal_seq, k, sample.slices.first, sample.slices.count,
                             unsigned(d.cpu_uncompressed), mask(d.contents), mask(d.owned), mask(d.writes),
                             mask(d.htile_slices), unsigned(local), missing,
                             (unsigned long long)d.guest_slice_bytes);
            }
        }
        if (!config.compile_graphics_programs.direct_only || !missing || sample.crop ||
            (sample.type != MetalGuestTextureType::Texture2DArray &&
             !(sample.type == MetalGuestTextureType::Texture2D && sample.slices.count == 1)))
            return reject("contents");
        if (std::ranges::any_of(native_scanouts, [&](const auto& slot) {
                return slot && slot->color.Overlaps(d.surface.address, sample.slices.count * d.guest_slice_bytes);
            })) return reject("cpu-scanout");
        if (!restore) restore = std::make_unique<DirectDepthRestore>(d, local, sample.slices, missing);
        if (restore->source != &d || restore->local != local || restore->cpu_mask != missing ||
            restore->layers != sample.slices || !restore->Matches(d)) return reject("cpu-owner");
        contents = &restore->contents;
    }
    if (id<MTLCommandBuffer> recording = submission->encoding) {
        if (!local || recording != frame->commands || recording.commandQueue != queue ||
            recording.status > MTLCommandBufferStatusEnqueued) return reject("recording");
    } else if (!ordered(submission->latest)) {
        return reject("submission");
    }
    // A full array view already is the backing. For a slice, prefer the
    // retained view, then try a new view with no copy or command submission.
    id<MTLTexture> view = nil;
    bool deferred_crop = false;
    if (sample.crop) {
        // Reuse a live crop made earlier in this frame. The writer clears
        // compare_sample on a slice-zero upload, clear, draw or invalidation.
        // Never initiate a blit during speculative preflight; when allowed in
        // direct_only staging, record a pending crop to materialize before Ready().
        if (sample.slices != MetalDepthSlices{0,1} || sample.type != MetalGuestTextureType::Texture2D ||
            req.native.format != MetalGuestTextureFormat::Depth32 ||
            !sample.crop->width || !sample.crop->height ||
            sample.crop->width > d.texture.width || sample.crop->height > d.texture.height)
            return reject("crop");
        view = d.compare_sample;
        const bool live = local && view && view.device == device && !view.parentTexture &&
            view.storageMode == MTLStorageModePrivate &&
            view.hazardTrackingMode != MTLHazardTrackingModeUntracked &&
            view.width == sample.crop->width && view.height == sample.crop->height;
        if (!live) {
            if (!pending_crops || !config.compile_graphics_programs.direct_only ||
                d.texture.width != sample.surface.width || d.texture.height != sample.surface.height ||
                d.texture.storageMode != MTLStorageModePrivate ||
                d.texture.hazardTrackingMode == MTLHazardTrackingModeUntracked)
                return reject("crop");
            const auto it = std::ranges::find(*pending_crops, req.words, &DirectDepthCrop::words);
            if (it == pending_crops->end()) {
                pending_crops->push_back({req.words, d.surface, d.guest_slice_bytes, d.texture,
                                          sample, d.depth_write_gen, local});
            } else if (it->texture != d.texture || it->generation != d.depth_write_gen ||
                       it->local != local || it->guest_slice_bytes != d.guest_slice_bytes ||
                       it->surface != d.surface) {
                return reject("crop");
            }
            view = d.texture;
            deferred_crop = true;
        }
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
    if (!deferred_crop) {
        if ((pinned && pinned != view) || !MatchesMetalDirectImageView(view, req)) return reject("view");
        pinned = view;
    } else if (pinned) {
        return reject("view");
    }
    return {d.surface, d.guest_slice_bytes, d.guest_bytes, contents, pending,
            d.resident_depth_ranges, source, (__bridge const void*)view, sample.slices, sample.type,
            d.direct_depth_mapping.get(), sample.crop.has_value()};
}

bool DirectMetalBackend::Impl::DirectDepthHazardFree(
    const NativeRasterFrame* frame, const void* producer, GuestMemoryRange range,
    DirectDepthRestore* restore, std::string_view* float_reason, bool comparison) const {
    const auto fail = [&](std::string_view reason) {
        if (float_reason) *float_reason = reason;
        return false;
    };
    const auto [address, size] = range;
    if (!memory_map || !producer || !size || address >= kLiverpoolGpuAddressLimit ||
        size > kLiverpoolGpuAddressLimit - address ||
        frame != std::get_if<NativeRasterFrame>(&pending_raster)) return fail("float-depth-context");
    // A same-frame UMA write (e.g. the readback of a transient linear color
    // that the depth later aliases) is harmless to a depth record this frame
    // created afterwards: its slices start empty, and uploads go through
    // MaterializeRasterSampleBacking. Any later overlapping write sets
    // uma_overwritten. Only the sampled range itself, never HTILE.
    // R425: enabling this unblocked the reflection-cube faces but put
    // saturated magenta on the helmet's cube reflection. Opt-in until the
    // aliasing sequence is understood (compare against shadGT).
    static const bool allow_fresh = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_FRESH_DEPTH_UMA");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    const NativeRasterFrame::Depth* fresh = nullptr;
    const NativeRasterFrame::Depth* shadow = nullptr;
    if (frame && (allow_fresh || comparison) && (!frame->uma_writes.empty() || !in_flight_compute_cmds.empty())) {
        const auto inspect = [&](const NativeRasterFrame::Depth& d, bool local) {
            if (address < d.surface.address || address-d.surface.address >= d.guest_bytes ||
                size > d.guest_bytes-(address-d.surface.address)) return;
            if (allow_fresh && local && d.uma_fresh && !d.uma_overwritten) fresh = &d;
            if (!comparison || !config.compile_graphics_programs.direct_only ||
                (restore && restore->source == producer) || d.borrowed_backing || d.restored_htile ||
                d.htile_clear || d.stencil_address || !d.depth_write_gen || !d.texture ||
                d.texture.storageMode != MTLStorageModePrivate || !frame->commands ||
                frame->commands.commandQueue != queue || frame->commands.status > MTLCommandBufferStatusEnqueued)
                return;
            shadow = &d;
            if (local && d.shadow_init.Covers(d.surface,d.guest_slice_bytes,range,d.contents,frame->command_id))
                fresh = &d;
        };
        for (const auto& d : frame->depths) if (&d == producer) { inspect(d,true); break; }
        if (!shadow && comparison && !in_flight_compute_cmds.empty()) {
            for (const auto& e : retained_depths) if (&e.attachment == producer) { inspect(e.attachment,false); break; }
        }
    }
    // Avoid OverlapsInFlightUmaWrite, which may drain completed batches, and
    // avoid warming or rebuilding any hazard index during the read-only probe.
    const auto conflict = [&](std::uint64_t a, std::uint64_t n, bool sampled = false) -> const char* {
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
        if (frame && !(sampled && fresh) && PendingComputeBatch::RangeListOverlaps(frame->uma_writes, a, n)) {
            // Diagnostic: identify which same-frame UMA write overlaps the
            // sampled depth (color readback, CMASK fill or fence). Relative
            // offsets and sizes only, deduplicated and capped.
            static const bool probe = std::getenv("ARMGT_DIRECT_PASS_PROBE") != nullptr;
            if (probe) {
                static std::mutex lock;
                static std::vector<std::array<std::int64_t, 4>> seen;
                for (const auto& w : frame->uma_writes) {
                    if (!(w.address < a + n && a < w.address + w.size)) continue;
                    const auto colors = std::ranges::count_if(frame->colors, [&](const auto& c) {
                        return c.surface.address == w.address && c.guest_bytes == w.size;
                    });
                    const auto overlap_colors = std::ranges::count_if(frame->colors, [&](const auto& c) {
                        return c.Overlaps(w.address, w.size);
                    });
                    const auto entry = std::size_t(&w - frame->uma_writes.data());
                    const NativeRasterFrame::Depth* local = nullptr;
                    for (const auto& d : frame->depths)
                        if (&d == producer) local = &d;
                    const auto claim = local ? std::size_t(local->uma_fresh) | std::size_t(local->uma_overwritten) << 1 : 0;
                    const auto retained = std::ranges::count_if(retained_depths, [&](const auto& e) {
                        return e.attachment.Overlaps(a, n);
                    });
                    const std::array<std::int64_t, 4> key{std::int64_t(w.address) - std::int64_t(a),
                        std::int64_t(w.size), std::int64_t(n),
                        std::int64_t(colors) | std::int64_t(claim) << 8 | std::int64_t(local != nullptr) << 12};
                    std::lock_guard guard(lock);
                    if (seen.size() >= 24 || std::ranges::find(seen, key) != seen.end()) continue;
                    seen.push_back(key);
                    std::fprintf(stderr, "[armgt-float-depth-uma] rel=%lld write=%llu depth=%llu exact_color=%lld "
                                 "overlap_colors=%lld frame_colors=%zu frame_depths=%zu writes=%zu entry=%zu "
                                 "local=%d claim=%zu retained=%lld comparison=%d init=%lu writing=%d\n",
                                 static_cast<long long>(key[0]), static_cast<unsigned long long>(w.size),
                                 static_cast<unsigned long long>(n), static_cast<long long>(colors),
                                 static_cast<long long>(overlap_colors), frame->colors.size(),
                                 frame->depths.size(), frame->uma_writes.size(), entry, local ? 1 : 0,
                                 claim, static_cast<long long>(retained), int(comparison),
                                 local ? local->shadow_init.initialized.to_ulong() : 0ul, local && local->writes.Any());
                }
            }
            return "float-depth-local-uma";
        }
        if (frame && std::ranges::any_of(frame->colors, [&](const auto& c) { return c.Overlaps(a, n); }))
            return "float-depth-local-color";
        bool computing = false;
        for (const auto& entry : in_flight_compute_cmds) {
            if (!PendingComputeBatch::RangeListOverlaps(entry.uma_writes, a, n)) continue;
            const auto status = entry.cmd.status;
            if (status == MTLCommandBufferStatusError) return "float-depth-failed-uma";
            if (status == MTLCommandBufferStatusCompleted) continue;
            // Only the very command that initialized these slices may still
            // have overlapping writes. Publication transfers writes to owned.
            if (sampled && shadow && entry.raster_command && entry.cmd.commandQueue == queue &&
                status >= MTLCommandBufferStatusCommitted && shadow->depth_submission &&
                shadow->shadow_init.Covers(shadow->surface,shadow->guest_slice_bytes,range,
                    shadow->depth_submission->encoding == frame->commands ? shadow->contents : shadow->owned,
                    entry.raster_command)) continue;
            computing = true;
            if (sampled && comparison && metal::DirectPassStats::Enabled()) {
                static std::atomic<unsigned> samples{};
                const auto k = samples.fetch_add(1,std::memory_order_relaxed);
                if (k < 8 || !(k & (k-1)))
                    std::fprintf(stderr,"[armgt-inflight-shadow] n=%u bytes=%llu gfx=%d same=%d init=%lu owned=%d "
                                 "writing=%d restore=%d queue=%d status=%d\n", k,(unsigned long long)n,
                                 !!entry.raster_command,shadow && shadow->shadow_init.command==entry.raster_command,
                                 shadow ? shadow->shadow_init.initialized.to_ulong() : 0ul,
                                 shadow && shadow->owned.Any(), shadow && shadow->writes.Any(),
                                 restore && restore->source==producer,entry.cmd.commandQueue==queue,int(status));
            }
        }
        if (computing) return "float-depth-compute-uma";
        return nullptr;
    };
    if (const auto* why = conflict(address, size, true)) return fail(why);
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
                d.guest_slice_bytes != selected->guest_slice_bytes) {
                if (trace_live_perf && d.surface.IsSparseDepth16()) {
                    static std::atomic<unsigned> samples{};
                    if (samples.load(std::memory_order_relaxed) < 12 && samples.fetch_add(1) < 12)
                        std::fprintf(stderr, "[armgt-depth-overlap] request=%llu rel=%lld old=%ux%u/%llu "
                            "live=%d owned=%d raw=%d local=%d stencil=%d htile=%d\n",
                            (unsigned long long)size, (long long)(d.surface.address-address),
                            d.surface.width, d.surface.height, (unsigned long long)d.guest_bytes,
                            d.contents.Any(), d.owned.Any(), d.raw_owned.Any(), local,
                            !!d.stencil_address, !!d.htile_clear);
                }
                return fail("float-depth-retained-overlap");
            }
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
        restore->fills = {};
        if (slices != restore->Layers() || address != d.surface.address || size != restore->Range().size ||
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
        if (const auto* hwhy = conflict(a, bytes)) {
            const auto* known = FindCoveringKnownFillEntry(a, bytes);
            const bool known_htile_fill = std::strcmp(hwhy, "float-depth-compute-uma") == 0 &&
                known && known->word == d.htile_clear->word &&
                (known->via_writeback || (!pending_compute_batch.OverlapsWritten(a, bytes) &&
                                          !OverlapsInFlightCpuWriteback(a, bytes))) &&
                (!restoring || (!known->via_writeback && !restore->cpu_mask &&
                                slice < DirectDepthRestore::kLayers.count));
            if (!known_htile_fill) {
                if (trace_live_perf) {
                    static std::uint32_t s_htile_conf = 0;
                    if (s_htile_conf < 16) {
                        ++s_htile_conf;
                        std::fprintf(stderr,
                            "[armgt-htile-conflict] why=%s htile=%#llx+%#llx slice=%u depth=%#llx %ux%u "
                            "restore=%d known=%d word=%#x expected=%#x writeback=%d\n",
                            hwhy, static_cast<unsigned long long>(a), static_cast<unsigned long long>(bytes),
                            slice, static_cast<unsigned long long>(d.surface.address),
                            d.surface.width, d.surface.height, restoring, known != nullptr,
                            known ? known->word : 0u, d.htile_clear->word, known && known->via_writeback);
                    }
                }
                return fail("float-depth-htile-conflict");
            }
            // Same proof as FindCpuHtileClears: every subsequent writer
            // invalidates this interval. Both preflight and final refresh
            // recheck coverage, ownership, the clear word and all aliases.
            if (restoring) restore->fills.pending[slice] = known->word;
        }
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
    {
        if (array && std::getenv("ARMGT_DIRECT_PASS_PROBE")) {
            static std::atomic<unsigned> seen155[6]{};
            auto& n155=seen155[layer];
            unsigned t=n155.fetch_add(1,std::memory_order_relaxed);
            if(t<6 || !(t%1024u)) {
                std::string_view why;
                const bool clean=DirectDepthHazardFree(&frame,selected,{a,n},nullptr,&why);
                std::fprintf(stderr,"[depth155] t=%u l=%u w=%u o=%u raw=%u has=%u htile=%u rew=%u gen=%u owned=%u gpu=%u local=%u rec=%u zero=%u n=%llu clean=%u why=%.*s\n",
                    t,unsigned(layer),unsigned(writing),unsigned(d.owned.HasSlice(layer)),unsigned(raw),unsigned(d.contents.HasSlice(layer)),
                    unsigned(d.htile_slices.HasSlice(layer)),unsigned(d.rewritten_htile_slices.HasSlice(layer)),unsigned(d.depth_write_gen),
                    unsigned(memory_map->IsRangeFullyGpuWritten(a,n)),unsigned(memory_map->IsSubresourceGpuWritten(a,n)),
                    unsigned(local!=frame.depths.end()),unsigned(submit->encoding!=nil),unsigned(d.htile_clear && !d.htile_clear->word),
                    static_cast<unsigned long long>(n),unsigned(clean),int(why.size()),why.empty()?"":why.data());
            }
        }
        return fail("float-depth-owner");
    }
    if (!DirectDepthHazardFree(&frame, selected, {a, n}, nullptr, reason)) return nullptr;
    return selected;
}
