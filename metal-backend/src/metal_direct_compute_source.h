#pragma once

// Called inside the backend lock. Never flush pending work or materialize
// guest bytes here. A GPU ownership bit is not sufficient to select a writer.
RetainedComputeTexture* DirectMetalBackend::Impl::DirectComputeSource(
        NativeRasterFrame& frame, GuestMemoryRange range, std::size_t* level,
        bool volume, std::string_view* reject) {
    const auto [a, n] = range;
    // Keep the color lookup's reason if there is no compute owner at all.
    if (volume && reject) *reject = "volume-no-owner";
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_COMPUTE_SOURCE");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    if (!enabled || !config.compile_graphics_programs.direct_only || !memory_map || !device || !queue ||
        !n || !IsAddressableMetalGuestTexture(a) || n > kLiverpoolGpuAddressLimit - a ||
        !retained_compute_textures.Overlaps(a, n)) return nullptr;
    RetainedComputeTexture* selected = nullptr;
    std::size_t selected_level = 0;
    for (auto hit : retained_compute_textures.Lookup(a, n)) {
        auto& entry = *hit.position;
        if (!entry.Overlaps(a, n)) continue;
        const auto& image = entry.image;
        if (image.type != (volume ? MetalGuestTextureType::Texture3D : MetalGuestTextureType::Texture2D)) {
            if (reject) *reject = volume ? "volume-other-owner" : "compute-kind";
            return nullptr;
        }
        if (reject) *reject = volume ? "volume-ambiguous" : "compute-ambiguous";
        if (selected || !entry.producer || !entry.Available() || entry.cpu_readback) return nullptr;
        if (reject) *reject = volume ? "volume-extent" : "compute-extent";
        if (entry.min_addr > a || entry.max_addr < a + n) {
            return nullptr;
        }
        if (reject) *reject = volume ? "volume-layout" : "compute-layout";
        if (!entry.valid_layer_mask.empty() || image.mips.empty() || image.layers != 1) return nullptr;
        if ((volume || !metal::DirectMipViewEnabled()) &&
            (image.mips.size() != 1 || image.address != a || image.mips.front().guest_offset ||
             entry.min_addr != a || entry.max_addr != a + n ||
             entry.valid_levels != 1 || entry.dirty_levels != 1)) return nullptr;
        // A retained allocation may contain several independently published
        // levels. Only the exact bytes of one valid, dirty level qualify.
        for (std::size_t i = 0; i < image.mips.size(); ++i) {
            const auto bit = 1u << i;
            if (!((entry.valid_levels | entry.dirty_levels) & bit) || !entry.MipOverlaps(i, a, n)) continue;
            if (!volume && reject) *reject = "compute-mip";
            const auto mip = metal::DirectComputeSampleMip(image, i);
            if (selected || !(entry.valid_levels & entry.dirty_levels & bit) ||
                !mip || mip->address != a || mip->GuestReadBytes() != n) return nullptr;
            selected = &entry;
            selected_level = i;
        }
        if (!selected) return nullptr;
    }
    if (selected && reject) *reject = volume ? "volume-ownership" : "compute-command";
    if (!selected || &frame != std::get_if<NativeRasterFrame>(&pending_raster) ||
        !frame.commands || frame.commands.commandQueue != queue || !frame.commands.retainedReferences ||
        frame.commands.status > MTLCommandBufferStatusEnqueued || frame.retired_raster_error ||
        (frame.current_producer && frame.current_producer->Failed())) return nullptr;
    if (reject) *reject = volume ? "volume-mapping" : "compute-mapping";
    if (!memory_map->IsValidMapping(a, n) || !memory_map->HasUniqueBacking(range) ||
        memory_map->RangeMayFileAlias(a, n) || !memory_map->IsRangeFullyGpuWritten(a, n)) return nullptr;
    if (reject) *reject = volume ? "volume-attachment" : "compute-attachment";
    if ((!volume && (frame.OverlapsAttachment(a, n) || OverlapsRetainedAttachment(a, n))) ||
        OverlapsReboundDepth(a, n) || OverlapsRetainedComputeBuffer(a, n)) return nullptr;
    if (reject) *reject = volume ? "volume-pending" : "compute-pending";
    if ((pending_ace_release && AceReleaseConflicts(range)) ||
        pending_compute_batch.OverlapsDeferredFence(a, n) || HasPendingGuestWrites(range)) return nullptr;
    const bool older_color = OverlapsReboundFloatColor(a, n);
    const bool older_compute = OverlapsReboundComputeTexture(a, n);
    if (older_color || older_compute) {
        // A newly written volume can overlap the old tile padding. We only
        // sample the complete new texture. Never discard either archive or
        // infer overwrite coverage solely from a GPU-owned address range.
        if (reject) *reject = volume ? "volume-archive" : "compute-archive";
        if (!volume || !selected->overwrite_prior_archives || !metal::DirectVolumeArchiveEnabled() ||
            selected->texture.hazardTrackingMode != MTLHazardTrackingModeTracked) return nullptr;
        const auto ordered = [&](const auto& prior, id<MTLTexture> texture) {
            if (prior.cpu_readback || !prior.producer || pending_compute_batch.producer == prior.producer ||
                (prior.producer == frame.current_producer && prior.producer != selected->producer)) return false;
            auto reason = DirectArchiveOrder(frame, queue, prior, texture, selected->texture,
                                             selected->overwrite_prior_archives);
            if (!reason.empty() && reject) *reject = reason;
            return reason.empty();
        };
        if (older_color) for (const auto& prior : rebound_float_colors) {
            const auto& c = prior.attachment;
            if (!c.contents.Any() || !c.Overlaps(a, n) ||
                (!prior.owned_at_rebind.empty() && !OverlapsGuestRanges(prior.owned_at_rebind, a, n))) continue;
            if (!ordered(prior, c.texture)) return nullptr;
        }
        if (older_compute) for (const auto& prior : rebound_compute_textures) {
            if (!prior.dirty_levels || !prior.Overlaps(a, n) ||
                (!prior.owned_at_rebind.empty() && !OverlapsGuestRanges(prior.owned_at_rebind, a, n))) continue;
            if (!ordered(prior, prior.texture)) return nullptr;
        }
    }
    if (volume) {
        // Committing a color write invalidates every overlapping compute
        // mip. A retained or seeded color alone is not a newer writer.
        // Re-check the active slice masks before publishing the reader.
        // The frame index includes recycled allocations. Invalidate()
        // retires the affected slices, but leaves the allocation and its
        // old owned bits intact. Check both planes independently.
        const auto depth_conflict = [&](const NativeRasterFrame::Depth& d) {
            const auto ds = d.OverlappingSlices(a, n);
            if (ds.count && (d.contents.Intersects(ds) || d.writes.Intersects(ds) ||
                d.raw_writes.Intersects(ds) || d.raw_owned.Intersects(ds) ||
                d.htile_slices.Intersects(ds) || d.rewritten_htile_slices.Intersects(ds) ||
                d.restored_htile || (d.depth_submission && d.depth_submission->encoding) ||
                (d.texture && RootMetalTexture(d.texture) == selected->texture))) return true;
            const auto ss = d.OverlappingStencilSlices(a, n);
            if (ss.count && (d.stencil_contents.Intersects(ss) || d.stencil_writes.Intersects(ss) ||
                (d.stencil_submission && d.stencil_submission->encoding) ||
                (d.stencil_texture && RootMetalTexture(d.stencil_texture) == selected->texture))) {
                if (reject) *reject = "volume-stencil";
                return true;
            }
            return false;
        };
        if (frame.OverlapsDepth(a, n)) {
            if (reject) *reject = "volume-frame-depth";
            if (!metal::DirectVolumeArchiveEnabled() || std::ranges::any_of(frame.depths, depth_conflict))
                return nullptr;
        }
        if (OverlapsRetainedDepth(a, n)) {
            if (reject) *reject = "volume-retained-depth";
            if (!metal::DirectVolumeArchiveEnabled()) return nullptr;
            for (const auto& prior : retained_depths) {
                const auto& d = prior.attachment;
                if (!d.owned.Intersects(d.OverlappingSlices(a, n)) &&
                    !d.stencil_owned.Intersects(d.OverlappingStencilSlices(a, n))) continue;
                if (prior.cpu_readback || !prior.producer ||
                    !prior.producer->finished.load(std::memory_order_acquire) ||
                    prior.producer->Failed() || depth_conflict(d)) return nullptr;
            }
        }
        const auto competing = [&](const NativeRasterFrame::Color& color) {
            const auto slices = color.OverlappingSlices(a, n);
            return slices.count && (color.unpublished_writes.Intersects(slices) ||
                (color.submission && color.submission->encoding) ||
                (color.texture && RootMetalTexture(color.texture) == selected->texture));
        };
        if (reject) *reject = "volume-frame-color";
        if (std::ranges::any_of(frame.colors, competing)) return nullptr;
        if (reject) *reject = "volume-retained-color";
        if (std::ranges::any_of(retained_float_colors, [&](const auto& prior) {
                if (!prior.attachment.Overlaps(a, n)) return false;
                if (competing(prior.attachment) || !prior.producer || !prior.Available() ||
                    prior.producer->has_publication_dependencies) return true;
                if (prior.producer->finished.load(std::memory_order_acquire)) return false;
                id<MTLCommandBuffer> cmd = prior.producer->gpu_commands;
                return !cmd || cmd.commandQueue != queue || cmd.status < MTLCommandBufferStatusCommitted ||
                       cmd.status > MTLCommandBufferStatusCompleted;
            })) return nullptr;
    }
    if (reject) *reject = volume ? "volume-writer" : "compute-writer";
    id<MTLTexture> tex = selected->texture;
    const auto& producer = selected->producer;
    if (tex.device != device || tex.parentTexture || tex.buffer || tex.iosurface ||
        tex.textureType != (volume ? MTLTextureType3D : MTLTextureType2D) ||
        tex.depth != selected->image.mips.front().depth || tex.arrayLength != 1 ||
        tex.sampleCount != 1 || tex.isSparse || tex.isFramebufferOnly ||
        tex.mipmapLevelCount != selected->image.mips.size() ||
        tex.width != selected->image.mips.front().width || tex.height != selected->image.mips.front().height ||
        tex.pixelFormat != MetalGuestTexturePixelFormat(selected->image.format) ||
        tex.hazardTrackingMode == MTLHazardTrackingModeUntracked ||
        !(tex.usage & MTLTextureUsageShaderRead) || producer->has_publication_dependencies ||
        pending_compute_batch.producer == producer) return nullptr;
    if (!DirectComputeOrder::Check(*this, frame, *selected)) {
        if (reject) *reject = volume ? "volume-queue" : "compute-queue";
        return nullptr;
    }
    if (level) *level = selected_level;
    return selected;
}

static bool DirectComputeViewOf(id<MTLTexture> view, id<MTLTexture> texture, std::size_t level) {
    if (!view || view.mipmapLevelCount != 1) return false;
    if (view == texture) return level == 0;
    return view.parentTexture == texture && view.parentRelativeLevel == level && !view.parentRelativeSlice;
}

id<MTLTexture> DirectMetalBackend::Impl::DirectComputeView(const RetainedComputeTexture& entry,
        std::size_t level, const MetalGuestTexture& image, const MetalDirectImageRequirement& req,
        id<MTLTexture> pinned) {
    auto storage = metal::DirectComputeSampleMip(entry.image, level);
    if (!storage) return nil;
    // Swizzling a sampled view changes its channel mapping, never its
    // address, block pitch, tiling, slice size or packed representation.
    const bool allow_view = image.type == MetalGuestTextureType::Texture3D || metal::DirectMipViewEnabled();
    if (allow_view) storage->swizzle = image.swizzle;
    if (*storage != image) return nil;
    id<MTLTexture> view = pinned;
    if (!view) {
        view = entry.texture;
        if (!MatchesMetalDirectImageView(view, req)) {
            if (!allow_view) return nil;
            view = entry.GetOrCreateView(image, level, 0, false);
        }
    }
    return DirectComputeViewOf(view, entry.texture, level) && MatchesMetalDirectImageView(view, req)
        ? view : nil;
}

// Command-buffer splits may publish attachments after sampling was checked.
// Revalidate every writer before registering the new graphics reader. No
// earlier binding is published when a later one has become invalid.
bool DirectMetalBackend::Impl::TrackDirectComputeReads(
        NativeRasterFrame& frame, const DirectSamples& samples) {
    std::array<RetainedComputeTexture*, direct::kMaxBindingResources> owners;
    if (samples.compute.size() > owners.size() || samples.mapping != memory_map->MappingGeneration())
        return false;
    // Publishing the preceding render pass can update unrelated targets.
    // Only a write to this input (or a lost write log) invalidates its proof.
    const auto sequence = memory_map->RendererWriteSequence();
    std::size_t count = 0;
    for (const auto& read : samples.compute) {
        if (sequence != samples.writes && memory_map->WrittenSince(samples.writes, read.range)) return false;
        std::size_t level{};
        const bool volume = read.texture.textureType == MTLTextureType3D;
        auto* entry = DirectComputeSource(frame, read.range, &level, volume);
        if (!entry || entry->producer != read.writer || entry->texture != read.texture ||
            level != read.level || !DirectComputeViewOf(read.view, entry->texture, level)) return false;
        owners[count++] = entry;
    }
    if (sequence != memory_map->RendererWriteSequence() || samples.mapping != memory_map->MappingGeneration())
        return false;
    const bool reusing = frame.active_pass.encoder != nil;
    if (!DirectComputeOrder::Encode(*this, frame, std::span{owners}.first(count))) return false;
    // Ending a reused encoder can split the command buffer. The caller
    // revalidates before opening the new pass and only then records readers.
    if (reusing && !frame.active_pass.encoder) return true;
    const auto reader = frame.EnsureCurrentProducer();
    for (std::size_t i = 0; i < count; ++i) owners[i]->last_gfx_reader = reader;
    return true;
}
