#include "armgt/metal_compute_pm4.hpp"

#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <cstdio>

namespace {

using armgt::MetalComputeDispatch;
using armgt::MetalComputePm4Decoder;
using armgt::MetalComputePm4Error;
using armgt::MetalComputePm4Result;
using ErrorCode = armgt::MetalComputePm4ErrorCode;

constexpr std::array<std::uint32_t, 17> kSetProgram{
    0xc0027600, 0x20c, 0x12345678, 0x01ab,
    0xc0027600, 0x212, 0x000c0000, 0x00000384,
    0xc0037600, 0x207, 0x00040008, 0x00020004, 0x00010002,
    0xc0027602, 0x240, 0x11223344, 0x55667788,
};
constexpr std::array<std::uint32_t, 5> kDispatch{0xc0031502, 7, 3, 2, 1};
constexpr std::array<std::uint32_t, 7> kAcquireMem{0xc0055800, 0x28000000, 0, 0, 0, 0, 0x0a};

const auto& Dispatches(const MetalComputePm4Result& result) {
    ARMGT_CHECK(std::holds_alternative<std::vector<MetalComputeDispatch>>(result));
    return std::get<std::vector<MetalComputeDispatch>>(result);
}

void CheckError(const MetalComputePm4Result& result, ErrorCode code, std::size_t offset,
                std::uint32_t header, std::uint64_t address = 0) {
    ARMGT_CHECK(std::holds_alternative<MetalComputePm4Error>(result));
    const auto& failure = std::get<MetalComputePm4Error>(result);
    ARMGT_CHECK(failure.code == code);
    ARMGT_CHECK(failure.buffer_address == address);
    ARMGT_CHECK(failure.dword_offset == offset);
    ARMGT_CHECK(failure.packet_header == header);
}

void CheckRegisterState() {
    MetalComputePm4Decoder queue;
    ARMGT_CHECK(Dispatches(queue.Decode(kSetProgram)).empty());
    const std::array<std::uint32_t, 17> commands{
        0x80000000, 0xffff1000,
        0xc0031502, 7, 3, 2, 1,
        0xc0017602, 0x241, 0xdeadbeef,
        0xc0001000, 0xfeedface,
        0xc0031502, 2, 5, 8, 1,
    };
    const auto result = queue.Decode(commands);
    const auto& dispatches = Dispatches(result);
    ARMGT_CHECK(dispatches.size() == 2);
    ARMGT_CHECK(dispatches[0].shader_address == 0xab1234567800ull);
    ARMGT_CHECK((dispatches[0].workgroup_size == std::array{8u, 4u, 2u}));
    ARMGT_CHECK((dispatches[0].group_count == std::array{7u, 3u, 2u}));
    ARMGT_CHECK(dispatches[0].pgm_rsrc1 == 0x000c0000);
    ARMGT_CHECK(dispatches[0].pgm_rsrc2 == 0x00000384);
    ARMGT_CHECK(dispatches[0].user_data[0] == 0x11223344);
    ARMGT_CHECK(dispatches[0].user_data[1] == 0x55667788);
    ARMGT_CHECK(dispatches[0].user_data[15] == 0);
    ARMGT_CHECK((dispatches[1].group_count == std::array{2u, 5u, 8u}));
    ARMGT_CHECK(dispatches[1].user_data[1] == 0xdeadbeef);

    const auto next = queue.Decode(kDispatch);
    ARMGT_CHECK(Dispatches(next).at(0).user_data[1] == 0xdeadbeef);

    MetalComputePm4Decoder other_queue;
    CheckError(other_queue.Decode(kDispatch), ErrorCode::InvalidDispatchState, 0, kDispatch[0]);
    auto disabled = kDispatch;
    disabled[4] = 0;
    ARMGT_CHECK(Dispatches(other_queue.Decode(disabled)).empty());
    auto empty_grid = kDispatch;
    empty_grid[1] = 0;
    ARMGT_CHECK(Dispatches(other_queue.Decode(empty_grid)).empty());
}

void CheckFailedSubmissions() {
    MetalComputePm4Decoder queue;
    ARMGT_CHECK(Dispatches(queue.Decode(kSetProgram)).empty());
    const std::array<std::uint32_t, 6> truncated{
        0xc0017602, 0x240, 0xbad, 0xc0031502, 7, 3,
    };
    CheckError(queue.Decode(truncated), ErrorCode::TruncatedPacket, 3, kDispatch[0]);

    constexpr std::array<std::uint32_t, 2> kUnknownOpcode{0xc000fe00, 0};
    std::vector<std::uint32_t> blocked{0xc0017602, 0x240, 0xbad};
    blocked.insert(blocked.end(), kDispatch.begin(), kDispatch.end());
    blocked.insert(blocked.end(), kAcquireMem.begin(), kAcquireMem.end());
    blocked.insert(blocked.end(), kUnknownOpcode.begin(), kUnknownOpcode.end());
    blocked.insert(blocked.end(), kDispatch.begin(), kDispatch.end());
    CheckError(queue.Decode(blocked), ErrorCode::UnsupportedOpcode, 8 + kAcquireMem.size(),
               kUnknownOpcode[0]);

    const std::array<std::uint32_t, 4> overrun{0xc0027602, 0x24f, 1, 2};
    CheckError(queue.Decode(overrun), ErrorCode::UnsupportedRegisterRange, 0, overrun[0]);
    auto predicated = kDispatch;
    predicated[0] |= 1;
    CheckError(queue.Decode(predicated), ErrorCode::UnsupportedPacketFlags, 0, predicated[0]);
    auto partial = kDispatch;
    partial[4] |= 2;
    CheckError(queue.Decode(partial), ErrorCode::UnsupportedPacketFlags, 0, partial[0]);

    const auto result = queue.Decode(kDispatch);
    ARMGT_CHECK(Dispatches(result).at(0).user_data[0] == 0x11223344);
}

void CheckIndirectBuffers() {
    MetalComputePm4Decoder queue;
    constexpr std::uint64_t child_address = 0x12abcdef00ull;
    const std::array<std::uint32_t, 4> indirect{
        0xc0023f00, 0xabcdef00, 0x12, 0x00800000u | kSetProgram.size(),
    };
    auto reads = 0;
    const auto read_child = [&](std::uint64_t address, std::span<std::uint32_t> dst) {
        ++reads;
        if (address != child_address || dst.size() != kSetProgram.size()) {
            return false;
        }
        std::ranges::copy(kSetProgram, dst.begin());
        return true;
    };

    std::vector<std::uint32_t> commands(indirect.begin(), indirect.end());
    commands.insert(commands.end(), kDispatch.begin(), kDispatch.end());
    CheckError(queue.Decode(commands), ErrorCode::IndirectBufferReadFailed, 0, indirect[0]);
    const auto result = queue.Decode(commands, read_child);
    ARMGT_CHECK(reads == 1);
    ARMGT_CHECK(Dispatches(result).at(0).shader_address == 0xab1234567800ull);
    const auto next = queue.Decode(kDispatch);
    ARMGT_CHECK(Dispatches(next).at(0).user_data[1] == 0x55667788);

    constexpr std::array<std::uint32_t, 4> truncated_child{
        0xc0017602, 0x240, 0xbad, kDispatch[0],
    };
    auto truncated = indirect;
    truncated[3] = truncated_child.size();
    const auto read_truncated = [&](std::uint64_t address, std::span<std::uint32_t> dst) {
        ARMGT_CHECK(address == child_address && dst.size() == truncated_child.size());
        std::ranges::copy(truncated_child, dst.begin());
        return true;
    };
    CheckError(queue.Decode(truncated, read_truncated), ErrorCode::TruncatedPacket, 3, kDispatch[0],
               child_address);
    ARMGT_CHECK(Dispatches(queue.Decode(kDispatch)).at(0).user_data[0] == 0x11223344);

    auto chained = indirect;
    chained[3] |= (1u << 20) | (1u << 24);
    ARMGT_CHECK(Dispatches(queue.Decode(chained, read_child)).empty());
    ARMGT_CHECK(reads == 2);

    auto reserved = indirect;
    reserved[3] |= 1u << 21;
    CheckError(queue.Decode(reserved, read_child), ErrorCode::UnsupportedPacketFlags, 0,
               reserved[0]);
    ARMGT_CHECK(reads == 2);

    auto recursive = indirect;
    recursive[3] = recursive.size();
    const auto read_recursive = [&](std::uint64_t address, std::span<std::uint32_t> dst) {
        ARMGT_CHECK(address == child_address && dst.size() == recursive.size());
        ++reads;
        std::ranges::copy(recursive, dst.begin());
        return true;
    };
    CheckError(queue.Decode(recursive, read_recursive), ErrorCode::IndirectBufferLimit, 0,
               recursive[0], child_address);
    ARMGT_CHECK(reads == 6);

    // Compute ops mode: WAIT_REG_MEM + DISPATCH_INDIRECT + RELEASE_MEM.
    std::vector<armgt::MetalComputeOp> ops;
    std::vector<std::uint32_t> sync_compute(kSetProgram.begin(), kSetProgram.end());
    constexpr std::array extra{
        0xc0053c00u, 0x13u, 0x1176a000u, 0x80u, 0u, 0xffffffffu, 10u, // WAIT_REG_MEM
        0xc0021602u, 0x10e9fd00u, 0x80u, 1u,                          // DISPATCH_INDIRECT_MEC
        0xc0054900u, 0x500u, 0x43000000u, 0x1176a040u, 0x80u, 0u, 0u, // RELEASE_MEM (Data64 + IRQ)
    };
    sync_compute.insert(sync_compute.end(), extra.begin(), extra.end());
    ARMGT_CHECK(Dispatches(queue.Decode(sync_compute, {}, &ops)).empty());
    ARMGT_CHECK(ops.size() == 3);
    ARMGT_CHECK(std::holds_alternative<armgt::MetalComputeWait>(ops[0]));
    ARMGT_CHECK(std::holds_alternative<armgt::MetalComputeIndirectDispatch>(ops[1]));
    const auto* rel = std::get_if<armgt::MetalComputeFence>(&ops[2]);
    ARMGT_CHECK(rel && rel->address == 0x801176a040ull &&
                rel->data_kind == armgt::MetalComputeFence::DataKind::Data64 &&
                rel->signal_interrupt);
}

} // namespace

int main() {
    CheckRegisterState();
    CheckFailedSubmissions();
    CheckIndirectBuffers();
    std::puts("Metal compute PM4 fixture passed");
}
