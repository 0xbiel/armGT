#pragma once

// Included inside armgt after the renderer and retained textures are complete.
namespace {

struct DirectComputeOrder {
    std::uint64_t required{};
    std::vector<id<MTLCommandBuffer>> writers;

    static bool Enabled() {
        static const bool enabled = [] {
            const auto* v = std::getenv("ARMGT_DIRECT_COMPUTE_ACE");
            return v && !std::strcmp(v, "1");
        }();
        return enabled;
    }

    // Only the GPU-only submission path publishes a direct writer, the
    // producer command, and its matching signal without a CPU writeback.
    template<class Backend>
    static bool Check(Backend& b, NativeRasterFrame& frame, const RetainedComputeTexture& e,
                      DirectComputeOrder* order = nullptr, std::string_view* reason = nullptr) {
        const auto fail = [&](std::string_view why) {
            if (reason) *reason = why;
            if (metal::TraceDirect()) {
                static std::atomic<unsigned> samples{};
                if (samples.load(std::memory_order_relaxed) < 8 &&
                    samples.fetch_add(1, std::memory_order_relaxed) < 8) {
                    id<MTLCommandBuffer> dbg_cmd = e.producer ? e.producer->gpu_commands : nil;
                    std::fprintf(stderr,
                        "[armgt-direct-cube-order] why=%.*s fin=%d fail=%d cmd=%d st=%ld q_ace=%d q_gfx=%d "
                        "f_st=%ld f_ev=%llu p_ace=%llu a2g=%llu inflight=%zu\n",
                        int(why.size()), why.data(),
                        e.producer ? int(e.producer->finished.load(std::memory_order_acquire)) : -1,
                        e.producer ? int(e.producer->Failed()) : -1,
                        dbg_cmd ? 1 : 0, dbg_cmd ? long(dbg_cmd.status) : -1L,
                        dbg_cmd && dbg_cmd.commandQueue == b.ace_queue ? 1 : 0,
                        dbg_cmd && dbg_cmd.commandQueue == b.queue ? 1 : 0,
                        frame.commands ? long(frame.commands.status) : -1L,
                        frame.current_producer ? static_cast<unsigned long long>(frame.current_producer->gfx_event_value) : 0ull,
                        static_cast<unsigned long long>(b.pending_ace_wait_value),
                        static_cast<unsigned long long>(b.ace_to_gfx_value),
                        b.in_flight_compute_cmds.size());
                }
            }
            return false;
        };
        const auto& p = e.producer;
        if (!p || p->has_publication_dependencies || b.pending_compute_batch.producer == p)
            return fail("cube-order-dep");
        const auto done = [&] { return p->finished.load(std::memory_order_acquire) && !p->Failed(); };
        if (done()) return true;
        if (p->Failed()) return fail("cube-order-failed");
        id<MTLCommandBuffer> cmd = p->gpu_commands;
        if (!cmd) {
            if (done()) return true;
            if (std::ranges::any_of(b.in_flight_writeback_batches,
                                    [&](const auto& batch) { return batch.producer == p; }))
                return fail("cube-writeback");
            return fail("cube-order-nocmd");
        }
        if (cmd == frame.commands) {
            if (cmd.commandQueue == b.queue && metal::DirectInlineColorWriter(
                    p == frame.current_producer, p->has_publication_dependencies, p->Failed(),
                    frame.commands, cmd, e.texture))
                return true;
            return fail("cube-order-inline");
        }
        const auto status = cmd.status;
        if (status < MTLCommandBufferStatusCommitted || status > MTLCommandBufferStatusCompleted)
            return fail("cube-order-status");
        // A GPU-only batch with no publication dependencies cannot fail once
        // Metal reports Completed, even before its completion callback runs.
        if (status == MTLCommandBufferStatusCompleted) return !p->Failed() || fail("cube-order-failed");
        if (cmd.commandQueue == b.queue) return !p->Failed() || fail("cube-order-failed");
        if (!Enabled() || !b.ace_queue || cmd.commandQueue != b.ace_queue || !b.ace_to_gfx_event ||
            (b.ace_to_gfx_event.device && b.ace_to_gfx_event.device != b.device))
            return fail("cube-order-queue");
        if (!frame.commands || frame.commands.commandQueue != b.queue ||
            !frame.commands.retainedReferences || frame.commands.status != MTLCommandBufferStatusNotEnqueued ||
            frame.retired_raster_error || (frame.current_producer &&
             (frame.current_producer->Failed() || frame.current_producer->gfx_event_value)) ||
            b.pending_compute_batch.cmd == frame.commands || !cmd.retainedReferences ||
            e.texture.hazardTrackingMode != MTLHazardTrackingModeTracked)
            return fail("cube-order-frame");
        // Never wait on an uncommitted command or on a queue-wide upper
        // bound. Only the exact writer's already-submitted event qualifies.
        for (const auto& flight : std::views::reverse(b.in_flight_compute_cmds)) {
            if (flight.cmd != cmd) continue;
            const auto value = flight.ace_event_value;
            if (!value || flight.gfx_event_value || value > b.pending_ace_wait_value ||
                value > b.ace_to_gfx_value || p->Failed())
                return fail("cube-order-event");
            if (order) {
                order->required = std::max(order->required, value);
                if (std::ranges::find(order->writers, cmd) == order->writers.end())
                    order->writers.push_back(cmd);
            }
            return true;
        }
        // Completed commands may already have retired from the flight list.
        return done() || (cmd.status == MTLCommandBufferStatusCompleted && !p->Failed()) ||
               fail("cube-order-retired");
    }

    template<class Backend, class Owners>
    static bool Encode(Backend& b, NativeRasterFrame& frame, const Owners& owners) {
        DirectComputeOrder order;
        for (auto* e : owners) if (e && !Check(b, frame, *e, &order)) return false;
        if (!order.required) return true;
        if (NativeRasterFrame::SeedWriterFailed(order.writers)) return false;
        if (metal::DirectPassStats::Enabled()) ++b.perf.direct_passes.ace_orders;
        b.gfx_wait_for_ace.Encode(frame.commands, b.ace_to_gfx_event, order.required, [&] {
            if (metal::DirectPassStats::Enabled()) ++b.perf.direct_passes.ace_waits;
            frame.EndActiveRenderPass();
            frame.commands_dirty = true;
        });
        // A failed command also signals its event to avoid blocking the
        // queues. Propagate that failure to the dependent raster publication.
        for (auto cmd : order.writers)
            if (std::ranges::find(frame.color_seed_writers, cmd) == frame.color_seed_writers.end())
                frame.color_seed_writers.push_back(cmd);
        return true;
    }
};
} // namespace
