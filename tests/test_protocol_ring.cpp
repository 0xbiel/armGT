#include "armgt/protocol.hpp"
#include "armgt/shm_ring.hpp"
#include "test_check.hpp"

#include <atomic>
#include <cstdio>
#include <memory>
#include <thread>

int main() {
    auto session = std::make_unique<armgt::SharedSessionLayout>();
    armgt::InitSharedSession(session.get(), 12345u);
    ARMGT_CHECK(armgt::ValidateSharedSession(session.get()));

    // 1. Single-threaded FIFO & wrap-around check across 3x ring capacity.
    constexpr std::uint64_t kWrapCount = armgt::kRingCapacity * 3 + 137;
    std::uint64_t pushed = 0;
    std::uint64_t popped = 0;
    while (popped < kWrapCount) {
        for (int i = 0; i < 64 && pushed < kWrapCount; ++i) {
            armgt::CommandPacket pkt{};
            pkt.opcode = armgt::Opcode::SubmitCommandBuffers;
            pkt.seq = pushed + 1;
            pkt.payload.submit.count = 1;
            pkt.payload.submit.submit_id = pkt.seq;
            if (!armgt::RingTryPush(session.get(), pkt)) {
                break;
            }
            ++pushed;
        }
        armgt::CommandPacket out{};
        while (armgt::RingTryPop(session.get(), out)) {
            ARMGT_CHECK(out.seq == popped + 1);
            ARMGT_CHECK(out.payload.submit.submit_id == popped + 1);
            ++popped;
        }
    }
    ARMGT_CHECK(pushed == kWrapCount && popped == kWrapCount);

    // 2. Concurrent SPSC producer/consumer throughput test (200k packets).
    constexpr std::uint64_t kStressCount = 200'000;
    const std::uint64_t t0 = armgt::MonotonicNowNs();
    std::thread consumer([&] {
        std::uint64_t expected = 1;
        armgt::CommandPacket out{};
        while (expected <= kStressCount) {
            if (armgt::RingTryPop(session.get(), out)) {
                ARMGT_CHECK(out.seq == expected);
                ++expected;
            } else {
                armgt::CpuRelax();
            }
        }
    });

    for (std::uint64_t seq = 1; seq <= kStressCount; ++seq) {
        armgt::CommandPacket pkt{};
        pkt.opcode = armgt::Opcode::SubmitCommandBuffers;
        pkt.seq = seq;
        while (!armgt::RingTryPush(session.get(), pkt)) {
            armgt::CpuRelax();
        }
    }
    consumer.join();
    const std::uint64_t elapsed_ns = armgt::MonotonicNowNs() - t0;
    const double mops = (static_cast<double>(kStressCount) * 1000.0) / static_cast<double>(elapsed_ns);
    std::printf("[PASS] test_protocol_ring: %llu packets in %.2f ms (%.2f M packets/s)\n",
                static_cast<unsigned long long>(kStressCount),
                static_cast<double>(elapsed_ns) / 1e6,
                mops);
    return 0;
}
