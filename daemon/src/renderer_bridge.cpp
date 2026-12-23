#include "armgt/renderer_bridge.hpp"
#include "armgt/timeline_trace.hpp"
#include "armgt/pm4_parser.hpp"
#include "armgt/shm_ring.hpp"

#ifdef __APPLE__
#include <mach/thread_policy.h>
#endif
#ifdef __APPLE__
#include <mach/mach_time.h>
#endif
#ifdef __APPLE__
#include <mach/mach.h>
#endif
#include <algorithm>
#include <bitset>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

// Diagnostic live tunables for the bridge idle path (poked from outside for same-session A/B):
// spins before sleeping, sleep timeout with GPU work in flight, and without (microseconds).
extern "C" __attribute__((used, visibility("default"))) volatile std::uint32_t armgt_bridge_idle_spins = 512;
extern "C" __attribute__((used, visibility("default"))) volatile std::uint32_t armgt_bridge_idle_busy_us = 250;
extern "C" __attribute__((used, visibility("default"))) volatile std::uint32_t armgt_bridge_idle_us = 2000;
// Hang diagnostics: poke a mask to re-send GPU interrupts once (bit 31 = EndOfPipe, bits 0-7 =
// compute pipe idents); armgt_irq_counts counts interrupts sent per ident (index 8 = EOP).
extern "C" __attribute__((used, visibility("default"))) volatile std::uint32_t armgt_kick_irq = 0;
extern "C" __attribute__((used, visibility("default"))) volatile std::uint64_t armgt_irq_counts[10] = {};

namespace armgt {

namespace {

void ReportPendingRpc(const RpcMailbox& rpc, std::uint64_t elapsed_ns, const CommandPacket* prior) {
    if (elapsed_ns < 1'000'000'000 || rpc.state.load(std::memory_order_acquire) !=
                                      static_cast<std::uint32_t>(RpcState::RequestReady)) return;
    std::fprintf(stderr, "[armgt-daemon] RPC %u seq=%llu pending after %s seq=%llu opcode=%u took %.3fs\n",
                 static_cast<unsigned>(rpc.request.opcode), static_cast<unsigned long long>(rpc.request_seq),
                 prior ? "ring packet" : "completion poll",
                 static_cast<unsigned long long>(prior ? prior->seq : 0),
                 prior ? static_cast<unsigned>(prior->opcode) : 0, static_cast<double>(elapsed_ns) * 1e-9);
}

} // namespace

RendererBridge::~RendererBridge() {
    Stop();
}

Status RendererBridge::Start(const DaemonConfig& config) {
    config_ = config;
    if (config_.shm_path.empty()) {
        return Status::InvalidArg;
    }

#ifdef ARMGT_HAS_LEGACY_VULKAN
    if (config_.enable_vulkan && target_ == nullptr && config_.backend == "headless") {
        const Status vk_st = vk_.Initialize(config_.moltenvk_path);
        if (vk_st != Status::Ok) {
            std::fprintf(stderr, "[armgt-daemon] Vulkan init warning: %s (continuing headless)\n",
                         vk_.LastError().c_str());
        }
    }
#endif

    shm_fd_ = ::open(config_.shm_path.c_str(), O_CREAT | O_RDWR, 0600);
    if (shm_fd_ < 0) {
        return Status::IoError;
    }
    if (::ftruncate(shm_fd_, static_cast<off_t>(sizeof(SharedSessionLayout))) != 0) {
        ::close(shm_fd_);
        shm_fd_ = -1;
        return Status::IoError;
    }

    void* mapped = ::mmap(nullptr, sizeof(SharedSessionLayout), PROT_READ | PROT_WRITE, MAP_SHARED,
                          shm_fd_, 0);
    if (mapped == MAP_FAILED) {
        ::close(shm_fd_);
        shm_fd_ = -1;
        return Status::IoError;
    }

    session_ = static_cast<SharedSessionLayout*>(mapped);
    InitSharedSession(session_, static_cast<std::uint32_t>(::getpid()));
    return Status::Ok;
}

void RendererBridge::Stop() {
    memory_.UnmapAll();
    if (session_) {
        session_->daemon_ready.store(0, std::memory_order_release);
        ::munmap(session_, sizeof(SharedSessionLayout));
        session_ = nullptr;
    }
    if (shm_fd_ >= 0) {
        ::close(shm_fd_);
        shm_fd_ = -1;
    }
#ifdef ARMGT_HAS_LEGACY_VULKAN
    vk_.Shutdown();
#endif
}

bool RendererBridge::PushReversePacket(ReversePacket& pkt) {
    if (!session_) return false;
    std::scoped_lock lk{rev_mutex_};
    pkt.seq = next_rev_seq_++;
    for (int spins = 0; spins < 2000; ++spins) {
        if (ReverseRingTryPush(session_, pkt)) {
            return true;
        }
        if (session_->shutdown_requested.load(std::memory_order_acquire) != 0) {
            return false;
        }
        if (spins < 128) {
            CpuRelax();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(25));
        }
    }
    return false;
}

bool RendererBridge::TryPushReversePackets(std::span<ReversePacket> packets) {
    if (!session_) return false;
    if (!packets.empty()) TimelineEvent("V", static_cast<std::uint32_t>(packets.front().opcode), packets.size());
    std::scoped_lock lk{rev_mutex_};
    for (std::size_t i = 0; i < packets.size(); ++i) {
        packets[i].seq = next_rev_seq_ + i;
    }
    if (!ReverseRingTryPushBatch(session_, packets)) {
        return false;
    }
    next_rev_seq_ += packets.size();
    return true;
}

bool RendererBridge::TryEmitGraphicsFlip(std::uint64_t lock_address,
                                         std::optional<GuestLabelWrite> completion_label,
                                         bool interrupt) {
    std::array<ReversePacket, 4> packets{};
    std::size_t count = 0;
    const auto write = [&](GuestLabelWrite label, std::uint32_t flags = 0) {
        auto& pkt = packets[count++];
        pkt.opcode = ReverseOpcode::GuestWriteBack;
        pkt.flags = flags;
        pkt.payload.writeback.guest_vaddr = label.address;
        pkt.payload.writeback.size_bytes = sizeof(label.value);
        std::memcpy(pkt.payload.writeback.bytes, &label.value, sizeof(label.value));
    };
    const auto signal = [&](GraphicsInterrupt irq) {
        auto& pkt = packets[count++];
        pkt.opcode = ReverseOpcode::GuestEqueueTrigger;
        pkt.payload.equeue.eq_handle = kGpuIrqForwardEqueue;
        pkt.payload.equeue.ident = static_cast<std::uint64_t>(irq);
        if (irq == GraphicsInterrupt::Flip) {
            pkt.payload.equeue.data = static_cast<std::int64_t>(lock_address);
        }
    };
    write({lock_address, 1}, kReverseVideoOutLabelLock);
    signal(GraphicsInterrupt::Flip);
    if (completion_label) {
        write(*completion_label);
    }
    if (interrupt) {
        signal(GraphicsInterrupt::EndOfPipe);
    }
    return TryPushReversePackets({packets.data(), count});
}

bool RendererBridge::TryEmitGraphicsInterrupt(GraphicsInterrupt irq) {
    ReversePacket pkt{};
    pkt.opcode = ReverseOpcode::GuestEqueueTrigger;
    pkt.payload.equeue.eq_handle = kGpuIrqForwardEqueue;
    pkt.payload.equeue.ident = static_cast<std::uint64_t>(irq);
    const bool ok = TryPushReversePackets({&pkt, 1});
    if (ok) {
        const auto id = static_cast<std::uint64_t>(irq);
        const std::size_t slot = id < 8 ? id : id == static_cast<std::uint64_t>(GraphicsInterrupt::EndOfPipe) ? 8 : 9;
        armgt_irq_counts[slot] = armgt_irq_counts[slot] + 1;
    }
    return ok;
}

bool RendererBridge::TryEmitFlipCompleted(const VideoOutFlipPayload& flip) {
    ReversePacket pkt{};
    pkt.opcode = ReverseOpcode::VideoOutFlipCompleted;
    pkt.payload.video_flip = flip;
    return TryPushReversePackets({&pkt, 1});
}

bool RendererBridge::TryEmitQueuedFlipResult(const VideoOutFlipPayload& flip, Status status) {
    if (status != Status::Ok) {
        ReversePacket pkt{};
        pkt.opcode = ReverseOpcode::VideoOutFlipRejected;
        pkt.flags = static_cast<std::uint32_t>(status);
        pkt.payload.video_flip = flip;
        return TryPushReversePackets({&pkt, 1});
    }
    if (!TryEmitFlipCompleted(flip)) return false;
    ++flip_count_;
    last_flip_arg_ = flip.flip_arg;
    current_buffer_ = flip.buffer_index;
    return true;
}

bool RendererBridge::TryEmitVideoOutVblank() {
    ReversePacket pkt{};
    pkt.opcode = ReverseOpcode::GuestEqueueTrigger;
    pkt.payload.equeue.eq_handle = -3; // kVblankForwardEq in armgt_proxy_entry.cpp
    pkt.payload.equeue.ident = 0x7;    // OrbisVideoOutInternalEventId::Vblank
    pkt.payload.equeue.filter = -13;   // OrbisKernelEvent::Filter::VideoOut
    return TryPushReversePackets({&pkt, 1});
}

bool RendererBridge::EmitGuestProtect(std::uint64_t guest_vaddr, std::uint64_t size_bytes,
                                      std::uint32_t perms) {
    ReversePacket pkt{};
    pkt.opcode = ReverseOpcode::GuestProtect;
    pkt.payload.protect.guest_vaddr = guest_vaddr;
    pkt.payload.protect.size_bytes = size_bytes;
    pkt.payload.protect.perms = perms;
    return PushReversePacket(pkt);
}

std::uint64_t RendererBridge::TryEmitGuestProtectSeq(std::uint64_t guest_vaddr,
                                                     std::uint64_t size_bytes,
                                                     std::uint32_t perms) {
    ReversePacket pkt{};
    pkt.opcode = ReverseOpcode::GuestProtect;
    pkt.payload.protect.guest_vaddr = guest_vaddr;
    pkt.payload.protect.size_bytes = size_bytes;
    pkt.payload.protect.perms = perms;
    return TryPushReversePackets({&pkt, 1}) ? pkt.seq : 0;
}

std::uint64_t RendererBridge::ProtectAckSeq() const noexcept {
    return session_ ? session_->protect_ack_seq.load(std::memory_order_acquire) : 0;
}

bool RendererBridge::ComputeDoorbellPending() const noexcept {
    if (!session_) return false;
    const auto read = session_->ring_read_idx.load(std::memory_order_relaxed);
    if (read == session_->ring_write_idx.load(std::memory_order_acquire)) return false;
    const auto& next = session_->ring[read & kRingMask];
    if (next.opcode != Opcode::DingDong) return false;
    // Match RunLoop's ordering. A GPU fault between two compute packets
    // must end the batch before the renderer services the fault.
    const auto& rpc = session_->rpc;
    return rpc.state.load(std::memory_order_acquire) != static_cast<std::uint32_t>(RpcState::RequestReady) ||
           rpc.request_seq >= next.seq;
}

bool RendererBridge::EmitGuestPadInput(const PadInput& input) {
    ReversePacket pkt{};
    pkt.opcode = ReverseOpcode::GuestPadInput;
    pkt.payload.pad = input;
    return PushReversePacket(pkt);
}

bool RendererBridge::TryEmitGuestPadMotion(const PadMotion& motion) {
    // Sensor samples are frequent and replaceable. Never let them fill the ring ahead of a
    // guest that is not draining it yet, or crowd out protects and GPU events.
    if (!session_ || session_->client_connected.load(std::memory_order_acquire) == 0) return false;
    const auto used = session_->rev_ring_write_idx.load(std::memory_order_relaxed) -
                      session_->rev_ring_read_idx.load(std::memory_order_acquire);
    if (used >= kReverseRingCapacity / 4) return false;
    ReversePacket pkt{};
    pkt.opcode = ReverseOpcode::GuestPadMotion;
    pkt.payload.motion = motion;
    return TryPushReversePackets({&pkt, 1});
}

PadFeedback RendererBridge::ReadPadFeedback() const noexcept {
    if (!session_) return {};
    return UnpackPadFeedback(session_->pad_vibration.load(std::memory_order_relaxed),
                             session_->pad_light_bar.load(std::memory_order_relaxed),
                             session_->pad_orientation_resets.load(std::memory_order_relaxed));
}

bool RendererBridge::EmitGuestEqueueAdd(std::int64_t eq, std::uint64_t ident, std::int16_t filter,
                                        std::uint16_t flags, std::uint32_t fflags,
                                        std::int64_t data, std::uint64_t udata, int mode,
                                        int triggered) {
    ReversePacket pkt{};
    pkt.opcode = ReverseOpcode::GuestEqueueAdd;
    pkt.payload.equeue.eq_handle = eq;
    pkt.payload.equeue.ident = ident;
    pkt.payload.equeue.filter = filter;
    pkt.payload.equeue.ev_flags = flags;
    pkt.payload.equeue.fflags = fflags;
    pkt.payload.equeue.data = data;
    pkt.payload.equeue.udata = udata;
    pkt.payload.equeue.mode = mode;
    pkt.payload.equeue.triggered = triggered;
    return PushReversePacket(pkt);
}

bool RendererBridge::EmitGuestEqueueTrigger(std::int64_t eq, std::uint64_t ident,
                                            std::int16_t filter, std::uint64_t trigger_data) {
    ReversePacket pkt{};
    pkt.opcode = ReverseOpcode::GuestEqueueTrigger;
    pkt.payload.equeue.eq_handle = eq;
    pkt.payload.equeue.ident = ident;
    pkt.payload.equeue.filter = filter;
    pkt.payload.equeue.udata = trigger_data;
    return PushReversePacket(pkt);
}

bool RendererBridge::EmitGuestEqueueRemove(std::int64_t eq, std::uint64_t ident,
                                           std::int16_t filter) {
    ReversePacket pkt{};
    pkt.opcode = ReverseOpcode::GuestEqueueRemove;
    pkt.payload.equeue.eq_handle = eq;
    pkt.payload.equeue.ident = ident;
    pkt.payload.equeue.filter = filter;
    return PushReversePacket(pkt);
}

bool RendererBridge::EmitGuestWriteBack(std::uint64_t guest_vaddr, const void* data,
                                        std::uint64_t size_bytes) {
    if (!data || size_bytes == 0) return true;
    const auto* src = static_cast<const std::uint8_t*>(data);
    std::uint64_t offset = 0;
    while (offset < size_bytes) {
        const std::uint32_t chunk =
            static_cast<std::uint32_t>(std::min<std::uint64_t>(size_bytes - offset, 64));
        ReversePacket pkt{};
        pkt.opcode = ReverseOpcode::GuestWriteBack;
        pkt.payload.writeback.guest_vaddr = guest_vaddr + offset;
        pkt.payload.writeback.size_bytes = chunk;
        std::memcpy(pkt.payload.writeback.bytes, src + offset, chunk);
        if (!PushReversePacket(pkt)) {
            return false;
        }
        offset += chunk;
    }
    return true;
}

Status RendererBridge::HandleSubmit(const SubmitPayload& submit, bool is_flip) {
    const auto n = std::min<std::uint32_t>(submit.count, kMaxInlineCmdBuffers);
    const auto mode = target_ ? target_->PrepareGraphicsIngress({submit.buffers, n}, !is_flip)
                              : GraphicsSubmissionMode::Synchronous;
    ++stats_.submit_calls;
    if (is_flip) {
        ++stats_.flip_calls;
        ++flip_count_;
        last_flip_arg_ = submit.flip_arg;
        current_buffer_ = submit.buffer_index;
    }

    for (std::uint32_t i = 0; i < n; ++i) {
        const auto& desc = submit.buffers[i];
        const std::uint32_t* dcb_ptr = nullptr;
        std::uint32_t dcb_dw = 0;
        const std::uint32_t* ccb_ptr = nullptr;
        std::uint32_t ccb_dw = 0;

        if (desc.dcb_gpu_addr != 0 && desc.dcb_size_bytes >= 4) {
            const std::uint8_t* ptr = memory_.TranslateConst(desc.dcb_gpu_addr, desc.dcb_size_bytes);
            if (!ptr) {
                return Status::NotMapped;
            }
            dcb_ptr = reinterpret_cast<const std::uint32_t*>(ptr);
            dcb_dw = desc.dcb_size_bytes / 4u;
            if (!target_) {
                const auto summary = pm4::ParseCommandBuffer(dcb_ptr, dcb_dw);
                stats_.pm4_packets_parsed += summary.packets;
                stats_.pm4_draws += summary.draws;
                stats_.pm4_dispatches += summary.dispatches;
                stats_.pm4_eops += summary.eops;
            }
        }
        if (desc.ccb_gpu_addr != 0 && desc.ccb_size_bytes >= 4) {
            const std::uint8_t* ptr = memory_.TranslateConst(desc.ccb_gpu_addr, desc.ccb_size_bytes);
            if (ptr) {
                ccb_ptr = reinterpret_cast<const std::uint32_t*>(ptr);
                ccb_dw = desc.ccb_size_bytes / 4u;
            }
        }
        if (target_ && (dcb_dw > 0 || ccb_dw > 0)) {
            target_->SubmitGfxAt(desc.dcb_gpu_addr, dcb_ptr, dcb_dw, ccb_ptr, ccb_dw, mode);
        }
    }

    if (is_flip) {
        if (target_) {
            target_->VideoOutSubmitFlip(static_cast<int>(submit.video_out_handle),
                                        submit.buffer_index, submit.flip_arg, true);
            ++stats_.vk_submits;
#ifdef ARMGT_HAS_LEGACY_VULKAN
        } else if (vk_.IsInitialized()) {
            if (vk_.SubmitNoopAndWait() == Status::Ok) {
                ++stats_.vk_submits;
            }
#endif
        }
    }
    ++completed_tick_;
    return Status::Ok;
}

Status RendererBridge::HandleRegionBatch(const RegionBatchPayload& batch, bool mapping) {
    if (!session_ || !batch.count || batch.count > batch.slots.size()) return Status::InvalidArg;
    std::bitset<kMaxBackingRegions> seen;
    std::array<std::uint16_t, kMaxRegionBatch> slots{};
    std::size_t count = 0;
    for (std::size_t i = 0; i < batch.count; ++i) {
        const auto slot = batch.slots[i];
        if (slot >= kMaxBackingRegions) return Status::InvalidArg;
        const auto& d = session_->regions[slot];
        const bool active = d.active.load(std::memory_order_acquire);
        if (!mapping && (!active || seen[slot])) continue;
        if (mapping && (active || seen[slot] || !d.posix_path[0] ||
                        !std::memchr(d.posix_path, 0, sizeof(d.posix_path)) ||
                        d.file_offset > UINT64_MAX - d.size_bytes)) return Status::InvalidArg;
        if (!d.size_bytes || d.guest_vaddr > UINT64_MAX - d.size_bytes) return Status::InvalidArg;
        seen.set(slot);
        slots[count++] = slot;
    }

    // Synchronize exactly the contiguous virtual range, without fencing holes.
    // Unmap notifications use the old mappings. Map notifications see only the
    // installed prefix, including on an IO failure partway through a group.
    for (std::size_t first = 0; first < count;) {
        const auto& start = session_->regions[slots[first]];
        const auto base = start.guest_vaddr;
        auto end = base + start.size_bytes;
        auto last = first + 1;
        while (base && last < count) {
            const auto& d = session_->regions[slots[last]];
            if (d.guest_vaddr != end || (mapping && std::strcmp(start.posix_path, d.posix_path) != 0)) break;
            end += d.size_bytes;
            ++last;
        }
        const bool fresh = mapping && memory_.MappedRanges(base, end - base).empty();
        if (target_) {
            if (base) {
                target_->SynchronizeGuestMemoryRange(base, end - base, fresh);
            } else {
                target_->SynchronizeGuestMemory();
            }
            if (!mapping && base) target_->NotifyUnmapMemory(base, end - base);
        }
        Status st = Status::Ok;
        const auto group = std::span(slots).subspan(first, last - first);
        std::size_t done = 0;
        if (fresh && group.size() > 1) {
            std::array<RegionOpPayload, kMaxRegionBatch> maps;
            for (std::size_t i = 0; i < group.size(); ++i) {
                const auto& d = session_->regions[group[i]];
                maps[i] = {group[i], d.prot_flags, d.guest_vaddr, d.size_bytes, d.file_offset};
            }
            st = memory_.MapNewRegions(std::span(maps).first(group.size()), start.posix_path, done);
        } else if (!mapping && group.size() > 1 && memory_.UnmapContiguousRegions(group)) {
            done = group.size();
        } else {
            for (const auto slot : group) {
                const auto& d = session_->regions[slot];
                if (mapping) {
                    st = memory_.MapRegion(slot, d.guest_vaddr, d.size_bytes, d.file_offset,
                                           d.prot_flags, d.posix_path, true);
                } else {
                    st = memory_.UnmapRegion(slot);
                    if (st == Status::NotMapped) st = Status::Ok;
                }
                if (st != Status::Ok) break;
                ++done;
            }
        }
        auto installed = base;
        for (const auto slot : group.first(done)) {
            auto& d = session_->regions[slot];
            d.active.store(mapping, std::memory_order_release);
            installed += d.size_bytes;
        }
        if (mapping && target_ && base && installed != base) {
            target_->NotifyMapMemory(base, installed - base);
        }
        if (st != Status::Ok) return st;
        first = last;
    }
    return Status::Ok;
}

Status RendererBridge::ProcessPacket(const CommandPacket& pkt, RpcMailbox* rpc_reply) {
    const std::uint64_t t0 = MonotonicNowNs();
    Status st = Status::Ok;

    switch (pkt.opcode) {
    case Opcode::Noop:
        break;
    case Opcode::AttachSession:
        if (session_) {
            session_->client_connected.store(1, std::memory_order_release);
        }
        break;
    case Opcode::DetachSession:
        if (session_) {
            session_->client_connected.store(0, std::memory_order_release);
        }
        break;
    case Opcode::MapBackingRegions:
    case Opcode::UnmapBackingRegions:
        st = rpc_reply ? HandleRegionBatch(pkt.payload.regions, pkt.opcode == Opcode::MapBackingRegions)
                       : Status::InvalidArg;
        stats_.active_backing_regions = memory_.ActiveRegionCount();
        break;
    case Opcode::MapBackingRegion: {
        const std::uint32_t slot = pkt.payload.region.region_slot;
        if (!session_ || slot >= kMaxBackingRegions) {
            st = Status::InvalidArg;
            break;
        }
        auto& desc = session_->regions[slot];
        if (target_) {
            const bool is_new_map = (desc.guest_vaddr != 0 && desc.size_bytes != 0) &&
                memory_.MappedRanges(desc.guest_vaddr, desc.size_bytes).empty();
            if (desc.guest_vaddr != 0 && desc.size_bytes != 0) {
                target_->SynchronizeGuestMemoryRange(desc.guest_vaddr, desc.size_bytes, is_new_map);
            } else {
                target_->SynchronizeGuestMemory();
            }
        }
        st = memory_.MapRegion(slot, desc.guest_vaddr, desc.size_bytes, desc.file_offset,
                               desc.prot_flags, desc.posix_path, true);
        stats_.active_backing_regions = memory_.ActiveRegionCount();
        if (st == Status::Ok && target_ && desc.guest_vaddr != 0 && desc.size_bytes != 0) {
            target_->NotifyMapMemory(desc.guest_vaddr, desc.size_bytes);
        }
        desc.active.store(st == Status::Ok, std::memory_order_release);
        break;
    }
    case Opcode::UnmapBackingRegion: {
        const std::uint32_t slot = pkt.payload.region.region_slot;
        std::uint64_t va = pkt.payload.region.guest_vaddr;
        std::uint64_t sz = pkt.payload.region.size_bytes;
        if (session_ && slot < kMaxBackingRegions && (va == 0 || sz == 0)) {
            va = session_->regions[slot].guest_vaddr;
            sz = session_->regions[slot].size_bytes;
        }
        if (target_) {
            if (va != 0 && sz != 0) {
                target_->SynchronizeGuestMemoryRange(va, sz, false);
                target_->NotifyUnmapMemory(va, sz);
            } else {
                target_->SynchronizeGuestMemory();
            }
        }
        st = memory_.UnmapRegion(slot);
        if (st == Status::Ok && session_ && slot < kMaxBackingRegions) {
            session_->regions[slot].active.store(0, std::memory_order_release);
        }
        stats_.active_backing_regions = memory_.ActiveRegionCount();
        break;
    }
    case Opcode::ProtectGuestRegion:
        if (target_) {
            if (pkt.payload.region.guest_vaddr != 0 && pkt.payload.region.size_bytes != 0) {
                target_->SynchronizeGuestMemoryRange(pkt.payload.region.guest_vaddr,
                                                     pkt.payload.region.size_bytes, false);
            } else {
                target_->SynchronizeGuestMemory();
            }
        }
        if (pkt.payload.region.prot_flags == 0) {
            memory_.MarkGpuWritten(pkt.payload.region.guest_vaddr, pkt.payload.region.size_bytes);
        } else {
            memory_.ClearGpuWritten(pkt.payload.region.guest_vaddr, pkt.payload.region.size_bytes);
            if (target_ && pkt.payload.region.guest_vaddr != 0 && pkt.payload.region.size_bytes != 0) {
                target_->NotifyProtectionChanged(pkt.payload.region.guest_vaddr,
                                                 pkt.payload.region.size_bytes);
            }
        }
        break;
    case Opcode::InvalidateMemory:
        if (target_) {
            if (pkt.payload.fault.guest_vaddr != 0 && pkt.payload.fault.size_bytes != 0) {
                target_->SynchronizeGuestMemoryRange(pkt.payload.fault.guest_vaddr,
                                                     pkt.payload.fault.size_bytes, false);
            } else {
                target_->SynchronizeGuestMemory();
            }
        }
        if (target_) {
            target_->HandleGuestFault(pkt.payload.fault.guest_vaddr, pkt.payload.fault.size_bytes,
                                      true);
        }
        memory_.ClearGpuWritten(pkt.payload.fault.guest_vaddr, pkt.payload.fault.size_bytes);
        break;
    case Opcode::SubmitCommandBuffers:
        st = HandleSubmit(pkt.payload.submit, false);
        break;
    case Opcode::SubmitAndFlipCommandBuffers:
        st = HandleSubmit(pkt.payload.submit, true);
        break;
    case Opcode::QuerySubmissionIdle:
        if (rpc_reply) rpc_reply->response.submission_idle = !target_ || target_->SubmissionIdle();
        break;
    case Opcode::SubmitDone:
        idle_notification_pending_ |= (pkt.flags & 1u) != 0;
        if (target_) {
            target_->SubmitDone();
            ++stats_.vk_submits;
#ifdef ARMGT_HAS_LEGACY_VULKAN
        } else if (vk_.IsInitialized()) {
            if (vk_.SubmitNoopAndWait() == Status::Ok) {
                ++stats_.vk_submits;
            }
#endif
        }
        ++completed_tick_;
        if ((pkt.flags & 2u) != 0 && session_) {
            if (!target_ || target_->SubmissionIdle()) {
                session_->completed_submit_dones.fetch_add(1, std::memory_order_seq_cst);
                WakeSubmitDoneWaiterIfSleeping(session_);
            } else {
                ++pending_submit_done_completions_;
            }
        }
        break;
    case Opcode::MapComputeQueue:
        if (target_) {
            const auto& c = pkt.payload.compute;
            target_->MapComputeQueue(c.pipe_id, c.queue_id, c.ring_base_addr, c.read_ptr_addr,
                                     c.ring_size_dw);
        }
        break;
    case Opcode::UnmapComputeQueue:
        if (target_) target_->UnmapComputeQueue(pkt.payload.compute.vqueue_id);
        break;
    case Opcode::DingDong:
        ++stats_.dingdong_calls;
        if (target_) {
            const auto& c = pkt.payload.compute;
            if (c.ring_base_addr != 0 && c.ring_size_dw != 0) {
                const std::uint8_t* ptr =
                    memory_.TranslateConst(c.ring_base_addr,
                                           static_cast<std::size_t>(c.ring_size_dw) * sizeof(std::uint32_t));
                if (ptr) {
                    target_->SubmitAsc(c.vqueue_id, reinterpret_cast<const std::uint32_t*>(ptr),
                                       c.ring_size_dw, c.ring_base_addr);
                }
            } else {
                target_->DingDong(c.vqueue_id, c.next_offs_dw);
            }
        }
        break;
    case Opcode::VideoOutOpen: {
        const int h = target_ ? target_->VideoOutOpen() : 1;
        if (rpc_reply) {
            rpc_reply->response.video_out.handle = h;
            rpc_reply->response.video_out.result_code = h > 0 ? 0 : h;
        }
        break;
    }
    case Opcode::VideoOutRegisterBuffers: {
        const auto& r = pkt.payload.video_reg;
        const int rc = target_ ? target_->VideoOutRegisterBuffers(
                                     static_cast<int>(r.handle), static_cast<int>(r.start_index),
                                     r.addresses, static_cast<int>(r.buffer_num), r.width, r.height,
                                     r.pitch, r.pixel_format, r.tiling_mode)
                               : 0;
        if (rpc_reply) {
            rpc_reply->response.video_out.handle = static_cast<std::int32_t>(r.handle);
            rpc_reply->response.video_out.result_code = rc;
        }
        break;
    }
    case Opcode::VideoOutSubmitFlip: {
        const auto& f = pkt.payload.video_flip;
        ++stats_.flip_calls;
        if (target_ && !rpc_reply && !f.is_eop) {
            if (const auto queued = target_->QueueVideoOutFlip(f)) {
                st = *queued;
                break;
            }
        }
        if (target_ &&
            !target_->VideoOutSubmitFlip(static_cast<int>(f.handle), f.buffer_index, f.flip_arg,
                                         f.is_eop != 0)) {
            st = Status::Unsupported;
            break;
        }
        ++flip_count_;
        last_flip_arg_ = f.flip_arg;
        current_buffer_ = f.buffer_index;
        break;
    }
    case Opcode::VideoOutGetFlipStatus:
        if (rpc_reply) {
            rpc_reply->response.flip_status.flip_count = flip_count_;
            rpc_reply->response.flip_status.flip_arg = last_flip_arg_;
            rpc_reply->response.flip_status.tsc = MonotonicNowNs();
            rpc_reply->response.flip_status.current_buffer = current_buffer_;
            rpc_reply->response.flip_status.flips_in_queue = 0;
        }
        break;
    case Opcode::GuestFaultRead:
    case Opcode::GuestFaultWrite: {
        const auto& fp = pkt.payload.fault;
        if (target_) {
            if (fp.guest_vaddr != 0 && fp.size_bytes != 0) {
                target_->SynchronizeGuestMemoryRange(fp.guest_vaddr, fp.size_bytes, false);
            } else {
                target_->SynchronizeGuestMemory();
            }
        }
        ++stats_.fault_rpcs;
        const bool is_write = (pkt.opcode == Opcode::GuestFaultWrite) || (fp.is_write != 0);
        const bool dirty = memory_.IsRangeGpuWritten(fp.guest_vaddr, fp.size_bytes);
        if (target_) {
            target_->HandleGuestFault(fp.guest_vaddr, fp.size_bytes, is_write);
        }
        if (dirty) {
            ++stats_.fault_gpu_downloads;
#ifdef ARMGT_HAS_LEGACY_VULKAN
            if (!target_ && vk_.IsInitialized()) {
                if (vk_.SubmitNoopAndWait() == Status::Ok) {
                    ++stats_.vk_submits;
                }
            }
#endif
            memory_.ClearGpuWritten(fp.guest_vaddr, fp.size_bytes);
        } else {
            ++stats_.fault_clean_hits;
        }
        if (rpc_reply) {
            rpc_reply->response.fault_result.was_gpu_written = dirty ? 1u : 0u;
            rpc_reply->response.fault_result.downloaded_bytes =
                dirty ? static_cast<std::uint32_t>(fp.size_bytes) : 0u;
            rpc_reply->response.fault_result.completed_tick = completed_tick_;
        }
        break;
    }
    case Opcode::QueryStats:
        if (rpc_reply) {
            stats_.active_backing_regions = memory_.ActiveRegionCount();
            rpc_reply->response.stats = stats_;
        }
        break;
    case Opcode::ShutdownDaemon:
        if (session_) {
            session_->shutdown_requested.store(1, std::memory_order_release);
        }
        break;
    default:
        st = Status::Unsupported;
        break;
    }

    const std::uint64_t elapsed = MonotonicNowNs() - t0;
    ++stats_.commands_processed;
    stats_.total_handle_ns += elapsed;
    if (rpc_reply) {
        rpc_reply->daemon_elapsed_ns = elapsed;
    } else if (session_) {
        ReportPendingRpc(session_->rpc, elapsed, &pkt);
    }
    return st;
}

#ifdef __APPLE__
namespace {
// The whole frame waits for this thread. At user-interactive QoS it still competes with
// the guest's workers, and spent over a quarter of its cycles on efficiency cores in a
// race. A time constraint keeps it on performance cores. It sleeps whenever it is idle,
// and macOS returns it to normal scheduling if it overruns for long.
// ARMGT_RENDER_REALTIME=0 keeps the QoS class alone.
void KeepOnPerformanceCores() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const char* env = std::getenv("ARMGT_RENDER_REALTIME");
    if (env && std::strcmp(env, "0") == 0) return;
    mach_timebase_info_data_t base{};
    if (mach_timebase_info(&base) != KERN_SUCCESS || !base.numer) return;
    const auto ticks = [&](double ms) {
        return static_cast<std::uint32_t>(ms * 1e6 * double(base.denom) / double(base.numer));
    };
    thread_time_constraint_policy_data_t policy{};
    policy.period = ticks(1000.0 / 60.0);
    policy.computation = ticks(12.0);
    policy.constraint = policy.period;
    policy.preemptible = 1;
    const auto status = thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY,
                                          reinterpret_cast<thread_policy_t>(&policy),
                                          THREAD_TIME_CONSTRAINT_POLICY_COUNT);
    if (status != KERN_SUCCESS) std::fprintf(stderr, "[armgt-daemon] Render thread kept normal scheduling (%d)\n", status);
}
} // namespace
#endif

void RendererBridge::RunLoop(std::atomic<bool>& stop_flag) {
    if (!session_) return;
#ifdef __APPLE__
    KeepOnPerformanceCores();
#endif
    struct SingleThreadOwnerGuard {
        GuestMemoryMap& mem;
        explicit SingleThreadOwnerGuard(GuestMemoryMap& m) noexcept : mem(m) { mem.SetSingleThreadOwner(true); }
        ~SingleThreadOwnerGuard() { mem.SetSingleThreadOwner(false); }
    } owner_guard{memory_};
    struct CompletionWakeGuard {
        struct State {
            std::mutex mutex;
            SharedSessionLayout* session = nullptr;
        };
        IRendererTarget* target;
        std::shared_ptr<State> state;
        CompletionWakeGuard(IRendererTarget* t, SharedSessionLayout* s) : target(t) {
            if (target && s) {
                state = std::make_shared<State>();
                state->session = s;
                target->SetCompletionWakeCallback([wake = state]() {
                    std::lock_guard lock(wake->mutex);
                    if (wake->session) WakeDaemonIfSleeping(wake->session);
                });
            }
        }
        ~CompletionWakeGuard() {
            if (!state) return;
            target->SetCompletionWakeCallback({});
            // Submitted command buffers retain their own copy of the handler.
            // Wait out any current wake before Stop can unmap the session.
            std::lock_guard lock(state->mutex);
            state->session = nullptr;
        }
    } wake_guard{target_, session_};
    std::uint32_t idle_spins = 0;
    std::uint32_t polled_wake_seq = session_->daemon_wake_seq.load(std::memory_order_acquire);
    unsigned packets_since_poll = 0;
    const bool timeline = TimelineEnabled();
    const bool trace_loop = std::getenv("ARMGT_TRACE_LIVE_PERF") != nullptr;
    if (trace_loop) {
        std::fprintf(stderr, "[armgt-bridge-loop] idle tunables spins=%p busy_us=%p idle_us=%p\n",
                     static_cast<void*>(const_cast<std::uint32_t*>(&armgt_bridge_idle_spins)),
                     static_cast<void*>(const_cast<std::uint32_t*>(&armgt_bridge_idle_busy_us)),
                     static_cast<void*>(const_cast<std::uint32_t*>(&armgt_bridge_idle_us)));
    }
    std::uint64_t loop_win_t0 = trace_loop ? MonotonicNowNs() : 0;
    std::uint64_t loop_rpc_ns = 0, loop_ring_ns = 0, loop_poll_ns = 0, loop_idle_ns = 0;
    std::uint64_t loop_rpc_cnt = 0, loop_ring_cnt = 0, loop_poll_cnt = 0;
    // Sleeps that ended by timeout (no wake), and how many of those were followed by a poll that
    // made progress: work that only a timeout found (e.g. a queue wait on guest-written memory).
    std::uint64_t loop_sleeps = 0, loop_timeouts = 0, loop_timeout_progress = 0;
    std::uint64_t loop_idle_sub_idle = 0, loop_idle_sub_busy = 0, loop_idle_blocked = 0;
    std::array<std::uint64_t, 14> loop_idle_bits{};
    bool woke_by_timeout = false;
    std::array<std::uint64_t, 32> op_ns{};
    std::array<std::uint64_t, 32> op_cnt{};
    auto& rpc = session_->rpc;
    const auto rpc_ready = [&] {
        return rpc.state.load(std::memory_order_acquire) ==
               static_cast<std::uint32_t>(RpcState::RequestReady);
    };

    while (!stop_flag.load(std::memory_order_relaxed) &&
           session_->shutdown_requested.load(std::memory_order_acquire) == 0) {
        const auto read = session_->ring_read_idx.load(std::memory_order_relaxed);
        auto write = session_->ring_write_idx.load(std::memory_order_acquire);
        // A producer can publish a newer ring packet while a fault RPC still waits.
        // Acquire that packet before checking the mailbox, then observe any older ring
        // publication that raced an initially empty ring check.
        const bool ready = rpc_ready();
        if (ready && read == write) write = session_->ring_write_idx.load(std::memory_order_acquire);
        bool did_work = ready || read != write;
        if (ready && (read == write || rpc.request_seq < session_->ring[read & kRingMask].seq)) {
            if (target_) target_->SetDeferComputeFlush(false);
            const auto start = (timeline || trace_loop) ? MonotonicNowNs() : 0;
            const auto op = static_cast<std::uint32_t>(rpc.request.opcode);
            if (timeline && rpc.request.timestamp_ns && start >= rpc.request.timestamp_ns) {
                TimelineEvent("RPC_AGE", op, start - rpc.request.timestamp_ns);
            }
            rpc.status = static_cast<std::int32_t>(ProcessPacket(rpc.request, &rpc));
            rpc.state.store(static_cast<std::uint32_t>(RpcState::ResponseReady), std::memory_order_seq_cst);
            WakeRpcWaiterIfSleeping(session_);
            if (timeline || trace_loop) {
                const auto dt = MonotonicNowNs() - start;
                if (timeline) TimelineEvent("Q", op, dt);
                if (trace_loop) {
                    loop_rpc_ns += dt;
                    ++loop_rpc_cnt;
                    if (op < op_ns.size()) { op_ns[op] += dt; ++op_cnt[op]; }
                }
            }
        } else if (read != write) {
            CommandPacket packet;
            RingTryPop(session_, packet);
            const bool is_dingdong = packet.opcode == Opcode::DingDong;
            const bool next_is_dingdong = is_dingdong && ComputeDoorbellPending();
            if (target_) target_->SetDeferComputeFlush(is_dingdong);
            const auto start = (timeline || trace_loop) ? MonotonicNowNs() : 0;
            const auto op = static_cast<std::uint32_t>(packet.opcode);
            if (timeline && packet.timestamp_ns && start >= packet.timestamp_ns) {
                TimelineEvent("RING_AGE", op, start - packet.timestamp_ns);
            }
            ProcessPacket(packet, nullptr);
            if (is_dingdong && !next_is_dingdong && target_) target_->SetDeferComputeFlush(false);
            if (timeline || trace_loop) {
                const auto dt = MonotonicNowNs() - start;
                if (timeline) TimelineEvent("P", op, dt);
                if (trace_loop) {
                    loop_ring_ns += dt;
                    ++loop_ring_cnt;
                    if (op < op_ns.size()) { op_ns[op] += dt; ++op_cnt[op]; }
                }
            }
        }
        if (did_work) {
            if (config_.max_ops > 0 && stats_.commands_processed >= config_.max_ops) return;
            ++packets_since_poll;
        }
        if (target_ && ((!did_work && (idle_spins == 0 || (idle_spins & 127) == 0 || idle_spins >= armgt_bridge_idle_spins)) ||
                        packets_since_poll >= 64) && !rpc_ready()) {
            const bool measure = timeline || trace_loop || rpc_ready();
            const auto start = measure ? MonotonicNowNs() : 0;
            polled_wake_seq = session_->daemon_wake_seq.load(std::memory_order_acquire);
            const bool polled = target_->PollCompletions();
            if (polled && woke_by_timeout) ++loop_timeout_progress;
            woke_by_timeout = false;
            did_work |= polled;
            if (measure) {
                const auto poll_ns = MonotonicNowNs() - start;
                if (timeline && poll_ns > 500'000) TimelineEvent("C", 0, poll_ns);
                if (trace_loop) { loop_poll_ns += poll_ns; ++loop_poll_cnt; }
                ReportPendingRpc(rpc, poll_ns, nullptr);
            }
            packets_since_poll = 0;
        }

        if (idle_notification_pending_ && (!target_ || target_->SubmissionIdle()) &&
            TryEmitGraphicsInterrupt(GraphicsInterrupt::SubmissionIdle)) {
            idle_notification_pending_ = false;
            did_work = true;
        }
        if (pending_submit_done_completions_ > 0 && (!target_ || target_->SubmissionIdle())) {
            session_->completed_submit_dones.fetch_add(pending_submit_done_completions_,
                                                       std::memory_order_seq_cst);
            pending_submit_done_completions_ = 0;
            WakeSubmitDoneWaiterIfSleeping(session_);
            did_work = true;
        }
        if (const std::uint32_t kick = armgt_kick_irq) {
            armgt_kick_irq = 0;
            std::fprintf(stderr, "[armgt-irq-kick] mask=%#x\n", kick);
            if (kick & 0x80000000u) (void)TryEmitGraphicsInterrupt(GraphicsInterrupt::EndOfPipe);
            for (std::uint32_t pipe = 0; pipe < 8; ++pipe) {
                if (kick & (1u << pipe)) (void)TryEmitGraphicsInterrupt(static_cast<GraphicsInterrupt>(pipe));
            }
            did_work = true;
        }
        if (did_work) {
            idle_spins = 0;
        } else {
            const auto idle_t0 = trace_loop ? MonotonicNowNs() : 0;
            ++idle_spins;
            if (idle_spins < armgt_bridge_idle_spins) {
                CpuRelax();
            } else {
                const bool gpu_busy = target_ && target_->HasInFlightWork();
                if (trace_loop && target_) {
                    if (target_->SubmissionIdle()) {
                        ++loop_idle_sub_idle;
                        if (gpu_busy) ++loop_idle_sub_busy;
                    } else {
                        ++loop_idle_blocked;
                    }
                    const auto rmask = target_->IdleWaitReasonMask();
                    for (std::size_t b = 0; b < loop_idle_bits.size(); ++b) {
                        if (rmask & (1u << b)) ++loop_idle_bits[b];
                    }
                }
                const auto seq0 = target_ ? polled_wake_seq :
                    session_->daemon_wake_seq.load(std::memory_order_acquire);
                WaitDaemonWake(session_, 1000ull * (gpu_busy ? armgt_bridge_idle_busy_us : armgt_bridge_idle_us), seq0);
                if (trace_loop) {
                    ++loop_sleeps;
                    woke_by_timeout = session_->daemon_wake_seq.load(std::memory_order_acquire) == seq0 &&
                                      session_->ring_read_idx.load(std::memory_order_relaxed) ==
                                          session_->ring_write_idx.load(std::memory_order_acquire);
                    if (woke_by_timeout) ++loop_timeouts;
                }
            }
            if (trace_loop) loop_idle_ns += MonotonicNowNs() - idle_t0;
        }
        if (trace_loop) {
            const auto now = MonotonicNowNs();
            if (now - loop_win_t0 >= 5'000'000'000ull) {
                const double win_ms = double(now - loop_win_t0) * 1e-6;
                std::fprintf(stderr,
                             "[armgt-bridge-loop] win=%.0fms rpc=%.1f%%(%llu) ring=%.1f%%(%llu) poll=%.1f%%(%llu) idle=%.1f%%",
                             win_ms,
                             double(loop_rpc_ns) * 100.0 / double(now - loop_win_t0),
                             static_cast<unsigned long long>(loop_rpc_cnt),
                             double(loop_ring_ns) * 100.0 / double(now - loop_win_t0),
                             static_cast<unsigned long long>(loop_ring_cnt),
                             double(loop_poll_ns) * 100.0 / double(now - loop_win_t0),
                             static_cast<unsigned long long>(loop_poll_cnt),
                             double(loop_idle_ns) * 100.0 / double(now - loop_win_t0));
                std::fprintf(stderr, " irq(p0-7/eop/other)=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu/%llu/%llu kick=%p",
                             (unsigned long long)armgt_irq_counts[0], (unsigned long long)armgt_irq_counts[1],
                             (unsigned long long)armgt_irq_counts[2], (unsigned long long)armgt_irq_counts[3],
                             (unsigned long long)armgt_irq_counts[4], (unsigned long long)armgt_irq_counts[5],
                             (unsigned long long)armgt_irq_counts[6], (unsigned long long)armgt_irq_counts[7],
                             (unsigned long long)armgt_irq_counts[8], (unsigned long long)armgt_irq_counts[9],
                             static_cast<void*>(const_cast<std::uint32_t*>(&armgt_kick_irq)));
                std::fprintf(stderr, " sleeps=%llu timeouts=%llu timeout_progress=%llu",
                             static_cast<unsigned long long>(loop_sleeps),
                             static_cast<unsigned long long>(loop_timeouts),
                             static_cast<unsigned long long>(loop_timeout_progress));
                loop_sleeps = loop_timeouts = loop_timeout_progress = 0;
                if (loop_idle_sub_idle || loop_idle_blocked) {
                    std::fprintf(stderr,
                                 " idle_why(sub=%llu[busy=%llu]/blk=%llu gw=%llu gf=%llu wb=%llu df=%llu vo=%llu rw=%llu ar=%llu aw=%llu ad=%llu gfn=%llu cfn=%llu pr=%llu cs=%llu)",
                                 static_cast<unsigned long long>(loop_idle_sub_idle),
                                 static_cast<unsigned long long>(loop_idle_sub_busy),
                                 static_cast<unsigned long long>(loop_idle_blocked),
                                 static_cast<unsigned long long>(loop_idle_bits[0]),
                                 static_cast<unsigned long long>(loop_idle_bits[1]),
                                 static_cast<unsigned long long>(loop_idle_bits[2]),
                                 static_cast<unsigned long long>(loop_idle_bits[3]),
                                 static_cast<unsigned long long>(loop_idle_bits[5]),
                                 static_cast<unsigned long long>(loop_idle_bits[6]),
                                 static_cast<unsigned long long>(loop_idle_bits[7]),
                                 static_cast<unsigned long long>(loop_idle_bits[8]),
                                 static_cast<unsigned long long>(loop_idle_bits[9]),
                                 static_cast<unsigned long long>(loop_idle_bits[10]),
                                 static_cast<unsigned long long>(loop_idle_bits[11]),
                                 static_cast<unsigned long long>(loop_idle_bits[12]),
                                 static_cast<unsigned long long>(loop_idle_bits[13]));
                    loop_idle_sub_idle = loop_idle_sub_busy = loop_idle_blocked = 0;
                    loop_idle_bits.fill(0);
                }
                for (std::size_t i = 0; i < op_ns.size(); ++i) {
                    if (op_ns[i] >= 50'000'000ull) {
                        std::fprintf(stderr, " op%zu=%.1f%%(%llu)", i,
                                     double(op_ns[i]) * 100.0 / double(now - loop_win_t0),
                                     static_cast<unsigned long long>(op_cnt[i]));
                    }
                }
                std::fprintf(stderr, "\n");
                loop_win_t0 = now;
                loop_rpc_ns = loop_ring_ns = loop_poll_ns = loop_idle_ns = 0;
                loop_rpc_cnt = loop_ring_cnt = loop_poll_cnt = 0;
                op_ns.fill(0);
                op_cnt.fill(0);
            }
        }
    }
}

} // namespace armgt
