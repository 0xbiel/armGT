#pragma once
// Included inside namespace armgt after DirectMetalBackend::Impl is complete.
// Current frame or published retained float color (when retained colors are
// enabled). Every sampled slice must already have been written and still be
// tracked by this exact producer, including nonzero base slices.
const NativeRasterFrame::Color*
DirectMetalBackend::Impl::DirectArrayColorSource(NativeRasterFrame& frame, GuestMemoryRange range,
                                                 const MetalGuestTexture& image, std::string_view* reject) {
    using Color = NativeRasterFrame::Color;
    const auto [a, n] = range;
    const auto fail = [&](std::string_view why) -> const Color* {
        if (reject) *reject = why;
        return nullptr;
    };
    if (!memory_map || !device || !queue || !n || image.type != MetalGuestTextureType::Texture2DArray ||
        image.format != MetalGuestTextureFormat::Rg11b10Float || image.sample_count != 1 ||
        image.mips.size() != 1 || !image.layers || image.guest_first_layer >= 6 ||
        image.layers > 6 - image.guest_first_layer || image.min_lod_fixed ||
        IsSparsePrtLayout(image.layout) || &frame != std::get_if<NativeRasterFrame>(&pending_raster) ||
        !frame.commands || frame.commands.commandQueue != queue || !frame.commands.retainedReferences ||
        frame.commands.status > MTLCommandBufferStatusEnqueued || frame.retired_raster_error ||
        (frame.current_producer && frame.current_producer->Failed()))
        return fail("array-frame");
    const auto& mip = image.mips.front();
    const auto stride = image.GuestLayerBytes(mip);
    if (!stride || mip.guest_offset != image.guest_first_layer * stride ||
        image.address + mip.guest_offset != a || n != stride * image.layers ||
        !memory_map->IsValidMapping(a, n) || !memory_map->HasUniqueBacking(range) ||
        memory_map->RangeMayFileAlias(a, n))
        return fail("array-mapping");
    const Color* selected = nullptr;
    for (const auto& c : frame.colors) {
        if (!c.Overlaps(a, n)) continue;
        if (selected) return fail("array-multiple");
        selected = &c;
    }
    static const bool allow_retained = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_RETAINED_COLOR");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    if (!selected && allow_retained) {
        const auto* previous = FindRetainedFloatColor(a, n);
        if (!previous) return fail("array-no-local");
        const auto& c = previous->attachment;
        if (!previous->producer || !previous->Available() || !c.submission ||
            c.submission->latest != previous->producer || c.submission->encoding ||
            c.unpublished_writes.Any() || previous->producer->has_publication_dependencies)
            return fail("array-not-published");
        selected = &c;
    }
    if (!selected) return fail("array-no-local");
    const auto& c = *selected;
    const auto slices = ResolveMetalColorSampleSlices(c.surface, image);
    if (!slices || slices->first != image.guest_first_layer || slices->count != image.layers ||
        c.surface.address != image.address || c.surface.width != mip.width ||
        c.surface.height != mip.height || c.surface.GuestSliceBytes() != stride ||
        c.surface.slices.End() > 6 || c.guest_bytes != c.surface.slices.End() * stride)
        return fail("array-layout");
    const auto tex = c.texture;
    if (!tex || tex.device != device || tex.isSparse || tex.sampleCount != 1 ||
        tex.textureType != (tex.arrayLength > 1 ? MTLTextureType2DArray : MTLTextureType2D) ||
        tex.pixelFormat != MTLPixelFormatRG11B10Float || tex.arrayLength != c.surface.slices.End() ||
        tex.hazardTrackingMode != MTLHazardTrackingModeTracked || tex.width != mip.width ||
        tex.height != mip.height)
        return fail("array-storage");
    const MetalDepthSlices covered{slices->first, slices->count};
    if (!c.contents.Has(covered) || c.partial.Intersects(covered) || c.lost_local_gpu_backing)
        return fail("array-incomplete");
    const auto required = metal::DirectArrayRequiredWrites(c.surface, covered);
    if (!c.writes.Has(required)) return fail("array-write");
    if (!c.submission || !c.write_gen) return fail("array-generation");
    const auto& submission = *c.submission;
    if (submission.encoding && (submission.encoding != frame.commands || submission.latest))
        return fail("array-recording");
    // A pass boundary may commit some or all of these slices. Publication
    // clears unpublished_writes and keeps a copy of the exact local backing.
    // Never use an independent retained texture as a substitute.
    const RetainedFloatColor* published = nullptr;
    for (const auto& prior : retained_float_colors) {
        const auto& previous = prior.attachment;
        if (!previous.Overlaps(a, n)) continue;
        if (published || previous.texture != tex || previous.submission != c.submission ||
            previous.surface != c.surface || previous.guest_bytes != c.guest_bytes ||
            previous.unpublished_writes.Any() || previous.lost_local_gpu_backing ||
            !prior.producer || prior.producer->has_publication_dependencies)
            return fail("array-retained");
        const auto& writer = prior.producer;
        if (!writer->finished.load(std::memory_order_acquire)) {
            id<MTLCommandBuffer> commands = writer->gpu_commands;
            if (!commands || commands.commandQueue != queue ||
                commands.status < MTLCommandBufferStatusCommitted ||
                commands.status > MTLCommandBufferStatusCompleted)
                return fail("array-queue");
        }
        if (writer->Failed()) return fail("array-producer");
        published = &prior;
    }
    if (!submission.encoding && (!published || submission.latest != published->producer ||
        c.unpublished_writes.Any())) return fail("array-submission");
    for (auto i = required.first; i < required.End(); ++i) {
        if (c.unpublished_writes.HasSlice(i)) continue;
        if (!published || !published->attachment.writes.HasSlice(i) ||
            !published->attachment.contents.HasSlice(i) || published->attachment.partial.HasSlice(i) ||
            !memory_map->IsRangeFullyGpuWritten(image.address + i * stride, stride))
            return fail("array-published");
    }
    if (std::ranges::any_of(frame.depths,
                            [&](const auto& d) { return d.Overlaps(a, n) || d.OverlapsStencil(a, n); }) ||
        OverlapsRetainedDepth(a, n) || OverlapsReboundDepth(a, n) || OverlapsRetainedComputeTexture(a, n) ||
        OverlapsRetainedComputeBuffer(a, n) || OverlapsReboundComputeTexture(a, n) ||
        OverlapsReboundFloatColor(a, n))
        return fail("array-alias");
    if ((pending_ace_release && AceReleaseConflicts(range)) ||
        pending_compute_batch.OverlapsDeferredFence(a, n) || HasPendingGuestWrites(range))
        return fail("array-pending");
    return selected;
}
