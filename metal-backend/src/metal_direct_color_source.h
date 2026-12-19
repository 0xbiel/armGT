#pragma once
// Included inside namespace armgt after DirectMetalBackend::Impl is complete.
// The source must be a complete single-layer, single-mip texture. A smaller
// view requires an exact pitch, address and tiling match. For a previous
// frame, also prove the whole requested range is still owned by that GPU
// submission, and copy cropped views afresh on the producer queue.

const NativeRasterFrame::Color* DirectMetalBackend::Impl::DirectColorSource(
        NativeRasterFrame& frame, GuestMemoryRange range, const MetalGuestTexture& image,
        std::string_view* reject, bool* retained) {
    using Color = NativeRasterFrame::Color;
    const auto [a, n] = range;
    const auto fail = [reject](std::string_view label) -> const Color* {
        if (reject) *reject = label;
        return nullptr;
    };
    if (!memory_map || !device || !queue || !n || a != image.address ||
        image.type != MetalGuestTextureType::Texture2D || image.mips.size() != 1 ||
        image.sample_count != 1 || image.guest_first_layer || image.layers != 1 ||
        image.min_lod_fixed || image.GuestReadBytes() != n || IsSparsePrtLayout(image.layout) ||
        !memory_map->IsValidMapping(a, n) || !memory_map->HasUniqueBacking(range) ||
        memory_map->RangeMayFileAlias(a, n) || &frame != std::get_if<NativeRasterFrame>(&pending_raster) ||
        !frame.commands || frame.commands.commandQueue != queue ||
        frame.commands.status > MTLCommandBufferStatusEnqueued || frame.retired_raster_error ||
        (frame.current_producer && frame.current_producer->Failed())) return fail("mapping-or-frame");

    static const bool allow_region = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_COLOR_REGION");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    static const bool allow_retained = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_RETAINED_COLOR");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    static const bool allow_rebound = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_REBOUND_COLOR");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    static const bool allow_prior_compute = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_REBOUND_COMPUTE");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    static const bool allow_archived = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_ARCHIVED_COLOR");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    bool archived = false;
    const Color* selected = nullptr;
    for (const auto& c : frame.colors) {
        if (!c.Overlaps(a, n)) continue;
        if (selected) {
            if (trace_live_perf && image.mips.front().width == 150) {
                static std::atomic<unsigned> samples{};
                if (samples.load(std::memory_order_relaxed) < 16 && samples.fetch_add(1) < 16) {
                    for (const Color* entry : {selected, &c}) {
                        std::fprintf(stderr, "[armgt-color-overlap] request=%ux%u/%llu rel=%lld surface=%ux%u/%llu "
                            "gen=%llu valid=%d partial=%d writes=%d fresh=%d\n", image.mips.front().width,
                            image.mips.front().height, (unsigned long long)n, (long long)(entry->surface.address - a),
                            entry->surface.width, entry->surface.height, (unsigned long long)entry->guest_bytes,
                            (unsigned long long)entry->write_gen, entry->contents.Any(), entry->partial.Any(),
                            entry->writes.Any(), entry->uma_fresh);
                    }
                }
            }
            return fail("multiple");
        }
        selected = &c;
    }
    const bool local = selected != nullptr;
    if (retained) *retained = !local;
    if (!selected && allow_retained) {
        const auto* previous = FindRetainedFloatColor(a, n);
        if (!previous && allow_rebound && allow_archived &&
            (image.format == MetalGuestTextureFormat::R16Float ||
             image.format == MetalGuestTextureFormat::Rgba16Float ||
             image.format == MetalGuestTextureFormat::Rg11b10Float) &&
            rebound_fc_mask.MayOverlap(a, n)) {
            // A smaller target can evict a complete color by reusing its
            // padding. Never skip a newer overlapping owner in search of
            // an older layout that happens to match the T#.
            for (const auto& entry : rebound_float_colors) {
                const auto& c = entry.attachment;
                if (!c.Overlaps(a, n) || (!entry.owned_at_rebind.empty() &&
                    !OverlapsGuestRanges(entry.owned_at_rebind, a, n))) continue;
                if (!entry.archive_seq || (previous && entry.archive_seq <= previous->archive_seq))
                    return fail("archive-sequence");
                previous = &entry;
            }
            if (previous) {
                const auto& c = previous->attachment;
                if (!CoversGuestRange(previous->owned_at_rebind, a, n)) {
                    if (c.surface.address != a) return fail("archive-offset-partial");
                    if (c.guest_bytes < n) return fail("archive-short");
                    return fail("archive-coverage");
                }
                if (previous->cpu_readback || !previous->producer || !previous->Available())
                    return fail("archive-pending");
                if (!frame.commands.retainedReferences || !c.texture || c.texture.parentTexture ||
                    c.texture.buffer || c.texture.iosurface ||
                    c.texture.hazardTrackingMode != MTLHazardTrackingModeTracked ||
                    c.texture.pixelFormat != ColorPixelFormat(c.surface) ||
                    !(c.texture.usage & MTLTextureUsageShaderRead) || c.texture.mipmapLevelCount != 1 ||
                    c.texture.arrayLength != 1 || c.surface.IsMultisampled()) return fail("archive-texture");
                if (c.surface.address != a) return fail("archive-base");
                if (c.surface.pitch != image.mips.front().pitch_blocks) return fail("archive-pitch");
                if (!AliasesMetalColorSubregion(c.surface, image)) return fail("archive-layout");
                archived = true;
            }
        }
        if (!previous) return fail("no-local");
        const auto& c = previous->attachment;
        if (!previous->producer || !previous->Available() || !c.submission ||
            c.submission->latest != previous->producer ||
            c.unpublished_writes.Any() || previous->producer->has_publication_dependencies ||
            !memory_map->IsRangeFullyGpuWritten(a, n)) return fail("not-published");
        // PreserveReboundColors publishes dirty targets on the current
        // deferred producer after ending the writing render pass.
        if (c.submission->encoding && (!archived || c.submission->encoding != frame.commands ||
            previous->producer != frame.current_producer || previous->producer->gpu_commands != frame.commands))
            return fail("not-published");
        selected = &c;
    }
    if (!selected) return fail("no-local");
    {
        const auto& c = *selected;
        if (!c.texture) return fail("no-texture");
        if (c.surface.address != a) return fail("color-offset");
        if (c.guest_bytes < n) return fail("color-short");
        if (c.texture.device != device || c.texture.isSparse ||
            c.texture.textureType != MTLTextureType2D || c.texture.sampleCount != 1 ||
            c.surface.slices.first || c.surface.slices.count != 1 ||
            c.texture.width != c.surface.width || c.texture.height != c.surface.height)
            return fail("layout");
        if (!c.contents.Has({0, 1}) || c.partial.Any() || c.lost_local_gpu_backing) return fail("incomplete");
        if (!c.submission) return fail("no-submission");
        if (!c.writes.Has({0, 1}) || !c.write_gen) {
            if (!local || c.write_gen || c.writes.Any() || c.unpublished_writes.Any() ||
                !c.shared_padding_valid || !c.direct_seed.command) return fail("not-written");
            if (!c.direct_seed.Current(*memory_map, frame.command_id, graphics_srt_epoch, range))
                return fail("seed-stale");
            if (c.submission->encoding != frame.commands || c.submission->latest ||
                !frame.commands.retainedReferences || c.texture.parentTexture || c.texture.buffer ||
                c.texture.iosurface || c.texture.hazardTrackingMode != MTLHazardTrackingModeTracked ||
                !(c.texture.usage & MTLTextureUsageShaderRead) || c.texture.mipmapLevelCount != 1 ||
                c.texture.arrayLength != 1 || !metal::DirectSeedLayout(c.surface, image, c.guest_bytes))
                return fail("seed-layout");
        } else if (!AliasesMetalColorBacking(c.surface, image)) {
            const auto& mip = image.mips.front();
            if (!allow_region || mip.guest_offset ||
                (mip.width == c.surface.width && mip.height == c.surface.height) ||
                !AliasesMetalColorSubregion(c.surface, image) ||
                !memory_map->IsValidMapping(a, c.guest_bytes) ||
                !memory_map->HasUniqueBacking({a, c.guest_bytes}) ||
                memory_map->RangeMayFileAlias(a, c.guest_bytes)) return fail("region");
        }
    }
    const auto& submission = *selected->submission;
    if (id<MTLCommandBuffer> recording = submission.encoding) {
        if (recording != frame.commands) return fail("recording");
    } else {
        const auto& producer = submission.latest;
        if (!producer || producer->Failed()) return fail("producer");
        if (!producer->finished.load(std::memory_order_acquire)) {
            id<MTLCommandBuffer> cmd = producer->gpu_commands;
            if (!cmd || cmd.commandQueue != queue || cmd.status < MTLCommandBufferStatusCommitted ||
                cmd.status > MTLCommandBufferStatusCompleted) return fail("queue");
        }
    }
    if (std::ranges::any_of(frame.depths, [&](const auto& depth) {
            return depth.Overlaps(a, n) || depth.OverlapsStencil(a, n);
        })) return fail("depth-local");
    if (OverlapsRetainedDepth(a, n)) return fail("depth-retained");
    const bool older_depth = OverlapsReboundDepth(a, n);
    if (older_depth) {
        static const bool allow_prior_depth = [] {
            const auto* flag = std::getenv("ARMGT_DIRECT_COLOR_AFTER_DEPTH");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        if (!allow_prior_depth || !local) return fail("depth-archive");
        const bool exact_after_depth =
            selected->guest_bytes == n && metal::DirectColorAfterDepthLayout(selected->surface, image, n);
        const bool region_after_depth =
            allow_region && selected->guest_bytes >= n &&
            metal::DirectColorAfterDepthLayout(selected->surface, image, selected->guest_bytes, true);
        if (!exact_after_depth && !region_after_depth) return fail("depth-archive-layout");
        const auto expected = image.format == MetalGuestTextureFormat::Rg11b10Float ? MTLPixelFormatRG11B10Float
            : image.format == MetalGuestTextureFormat::Rgba16Float ? MTLPixelFormatRGBA16Float
            : MTLPixelFormatR16Float;
        if (selected->texture.parentTexture || selected->texture.buffer || selected->texture.iosurface ||
            selected->texture.pixelFormat != expected || !(selected->texture.usage & MTLTextureUsageShaderRead) ||
            selected->texture.mipmapLevelCount != 1 || selected->texture.arrayLength != 1)
            return fail("depth-archive-texture");
    }
    if (OverlapsRetainedComputeBuffer(a, n))
        return fail("compute-current");
    if (OverlapsRetainedComputeTexture(a, n)) {
        // FlushPendingComputeBatch always invalidates overlapping frame.colors
        // before retaining a compute texture, so an unpublished local raster write
        // is strictly newer than any overlapping retained compute texture.
        if (!allow_rebound || !allow_prior_compute || !local || !selected->write_gen ||
            !selected->writes.HasSlice(0) || !selected->unpublished_writes.HasSlice(0) ||
            submission.encoding != frame.commands || !frame.commands.retainedReferences ||
            selected->texture.hazardTrackingMode != MTLHazardTrackingModeTracked)
            return fail("compute-current");
        for (auto hit : retained_compute_textures.Lookup(a, n)) {
            const auto& entry = *hit.position;
            if (!entry.Overlaps(a, n) || !entry.Available()) continue;
            if (entry.cpu_readback || !entry.producer || pending_compute_batch.producer == entry.producer ||
                RootMetalTexture(entry.texture) == RootMetalTexture(selected->texture))
                return fail("compute-current");
            const bool finished = entry.producer->finished.load(std::memory_order_acquire);
            if (!finished) {
                if (entry.producer->has_publication_dependencies) return fail("compute-current");
                id<MTLCommandBuffer> earlier = entry.producer->gpu_commands;
                if (!(earlier == frame.commands && entry.producer == frame.current_producer) &&
                    (!earlier || earlier.commandQueue != queue ||
                     earlier.status < MTLCommandBufferStatusCommitted ||
                     earlier.status > MTLCommandBufferStatusCompleted))
                    return fail("compute-current");
            }
        }
    }
    const bool older_compute = OverlapsReboundComputeTexture(a, n);
    if (older_compute && (archived || !allow_prior_compute)) return fail("compute-rebound");
    const bool older_color = !archived && OverlapsReboundFloatColor(a, n);
    if (older_color || older_compute || older_depth) {
        // Rebinding a render target preserves old layouts for users of
        // their padding. The sampled rectangle is inside the complete
        // new surface. It must have a current write ordered after every
        // overlapping archive, on a distinct tracked Metal texture.
        const bool same_frame = submission.encoding == frame.commands;
        const bool current_write = selected->write_gen && selected->writes.HasSlice(0) &&
            (older_depth ? (local && same_frame && selected->unpublished_writes.HasSlice(0))
                         : (same_frame || (!submission.encoding && submission.latest)));
        if (!allow_rebound || !selected->prior_archives || !current_write ||
            !frame.commands.retainedReferences ||
            selected->texture.hazardTrackingMode != MTLHazardTrackingModeTracked)
            return fail("rebound");
        const auto ordered = [&](const auto& prior, id<MTLTexture> texture) -> std::string_view {
            return DirectArchiveOrder(frame, queue, prior, texture, selected->texture, selected->prior_archives,
                                      true, same_frame);
        };
        // A D32 producer may still own the old allocation outside the new
        // color target. The current attachment supplies every sampled texel.
        // Leave the archive intact for subsequent depth and padding reads.
        if (older_depth) for (const auto& prior : rebound_depths) {
            const auto& d = prior.attachment;
            if (!prior.owned_at_rebind.empty() && !OverlapsGuestRanges(prior.owned_at_rebind, a, n)) continue;
            const bool ov_depth = d.Overlaps(a, n) && d.owned.Any() && d.contents.Any();
            const bool ov_stencil = d.OverlapsStencil(a, n) && d.stencil_owned.Any() && d.stencil_contents.Any();
            if (!ov_depth && !ov_stencil) continue;
            if (prior.owned_at_rebind.empty() || prior.cpu_readback || !prior.producer ||
                pending_compute_batch.producer == prior.producer ||
                d.HasWrites() || d.raw_writes.Any() || d.htile_slices.Any() || d.rewritten_htile_slices.Any())
                return fail("archive-depth-pending");
            if (ov_depth) {
                if (!d.depth_submission || d.depth_submission->latest != prior.producer || d.depth_submission->encoding)
                    return fail("archive-depth-pending");
                const bool valid_depth_fmt = d.texture &&
                    (d.texture.pixelFormat == MTLPixelFormatDepth32Float ||
                     d.texture.pixelFormat == MTLPixelFormatDepth16Unorm ||
                     d.texture.pixelFormat == MTLPixelFormatDepth32Float_Stencil8);
                if (!valid_depth_fmt || d.texture.device != device || d.texture.isSparse || d.texture.parentTexture ||
                    d.texture.buffer || d.texture.iosurface ||
                    d.texture.hazardTrackingMode != MTLHazardTrackingModeTracked ||
                    (d.texture.sampleCount != 1 && d.texture.sampleCount != 2))
                    return fail("archive-depth-texture");
                if (auto reason = ordered(prior, d.texture); !reason.empty()) return fail(reason);
            }
            if (ov_stencil) {
                if (!d.stencil_submission || d.stencil_submission->latest != prior.producer ||
                    d.stencil_submission->encoding)
                    return fail("archive-depth-stencil");
                const bool valid_stencil_fmt = d.stencil_texture &&
                    (d.stencil_texture.pixelFormat == MTLPixelFormatStencil8 ||
                     d.stencil_texture.pixelFormat == MTLPixelFormatDepth32Float_Stencil8);
                if (!valid_stencil_fmt || d.stencil_texture.device != device || d.stencil_texture.isSparse ||
                    d.stencil_texture.parentTexture || d.stencil_texture.buffer || d.stencil_texture.iosurface ||
                    d.stencil_texture.hazardTrackingMode != MTLHazardTrackingModeTracked ||
                    (d.stencil_texture.sampleCount != 1 && d.stencil_texture.sampleCount != 2))
                    return fail("archive-depth-stencil");
                if (d.stencil_texture != d.texture || !ov_depth) {
                    if (auto reason = ordered(prior, d.stencil_texture); !reason.empty()) return fail(reason);
                }
            }
        }
        if (older_color) for (const auto& prior : rebound_float_colors) {
            const auto& c = prior.attachment;
            if (!c.contents.Any() || !c.Overlaps(a, n) ||
                (!prior.owned_at_rebind.empty() && !OverlapsGuestRanges(prior.owned_at_rebind, a, n))) continue;
            if (auto reason = ordered(prior, c.texture); !reason.empty()) return fail(reason);
        }
        // A compute image can remain archived for the padding around a
        // smaller color surface. It supplies no visible texels in this
        // case. Never extend this exception to a live compute writer.
        if (older_compute) for (const auto& prior : rebound_compute_textures) {
            if (!prior.dirty_levels || !prior.Overlaps(a, n) ||
                (!prior.owned_at_rebind.empty() && !OverlapsGuestRanges(prior.owned_at_rebind, a, n))) continue;
            if (prior.cpu_readback || !prior.producer || pending_compute_batch.producer == prior.producer)
                return fail("archive-compute-pending");
            if (auto reason = DirectArchiveOrder(frame, queue, prior, prior.texture, selected->texture,
                                                 selected->prior_archives, true, same_frame, ace_queue);
                !reason.empty()) return fail(reason);
        }
    }
    if (pending_ace_release && AceReleaseConflicts(range)) return fail("pending-ace");
    if (pending_compute_batch.OverlapsDeferredFence(a, n)) return fail("pending-cs-fence");
    if (HasPendingGuestWrites(range)) {
        // A local color attachment initialized by a complete clear or overwrite
        // supersedes earlier graphics-queue compute clears to its backing; only a
        // subsequent write (which clears uma_fresh) or non-graphics/writeback hazard
        // can invalidate it.
        const bool superseded_clear = local && selected->uma_fresh &&
            !OverlapsInFlightWriteback(a, n) && !OverlapsPendingGpuFence(a, n) &&
            !OverlapsDeferredGpuFence(a, n) &&
            (pending_compute_batch.Empty() || !pending_compute_batch.OverlapsAnyWritten(a, n)) &&
            std::ranges::all_of(in_flight_compute_cmds, [&](const auto& entry) {
                return !PendingComputeBatch::RangeListOverlaps(entry.uma_writes, a, n) ||
                       (entry.cmd && (entry.cmd.status == MTLCommandBufferStatusCompleted ||
                                      entry.cmd.commandQueue == queue));
            });
        if (!superseded_clear) {
            // Preserve the normal dependency guard. Classify just the failed
            // sampled reads for pass statistics, without waiting or retiring work.
            if (!reject) return nullptr;
            if (metal::TraceDirect() && image.format == MetalGuestTextureFormat::Rgba16Float &&
                image.mips.front().width <= 256) {
                static thread_local unsigned hits{};
                if (std::has_single_bit(++hits))
                    std::fprintf(stderr, "[armgt-color-uma] n=%u %ux%u src=%ux%u local=%d fresh=%d gen=%llu open=%d dirty=%d\n",
                        hits, image.mips.front().width, image.mips.front().height, selected->surface.width,
                        selected->surface.height, int(local), int(selected->uma_fresh),
                        (unsigned long long)selected->write_gen, int(submission.encoding == frame.commands),
                        int(selected->unpublished_writes.Any()));
            }
            if (PendingComputeBatch::RangeListOverlaps(frame.uma_writes, a, n)) return fail("pending-inline");
            if (!pending_compute_batch.Empty() && pending_compute_batch.OverlapsAnyWritten(a, n))
                return fail("pending-compute");
            if (OverlapsInFlightWriteback(a, n)) return fail("pending-writeback");
            if (OverlapsPendingGpuFence(a, n)) return fail("pending-gfx-fence");
            if (OverlapsDeferredGpuFence(a, n)) return fail("pending-deferred-fence");
            bool complete = false;
            for (const auto& entry : in_flight_compute_cmds) {
                if (!PendingComputeBatch::RangeListOverlaps(entry.uma_writes, a, n)) continue;
                if (!entry.cmd || entry.cmd.status != MTLCommandBufferStatusCompleted)
                    return fail(entry.cmd.commandQueue == queue ? "pending-uma-gfx" : "pending-uma-other");
                complete = true;
            }
            return fail(complete ? "pending-uma-done" : "pending");
        }
    }

    // An imported attachment can still have its own retained record. Any
    // other texture or submission claiming these bytes is ambiguous.
    for (const auto& prior : retained_float_colors) {
        const auto& c = prior.attachment;
        if (!c.Overlaps(a, n)) continue;
        if (!selected->write_gen || c.texture != selected->texture || c.submission != selected->submission ||
            c.surface != selected->surface || c.guest_bytes != selected->guest_bytes ||
            !prior.producer || prior.producer->Failed()) return fail("retained");
    }
    return selected;
}
