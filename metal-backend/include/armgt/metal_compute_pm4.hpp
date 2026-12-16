#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <variant>
#include <vector>

namespace armgt {

struct MetalComputeDispatch {
    const std::uint64_t shader_address;
    const std::array<std::uint32_t, 16> user_data;
    const std::array<std::uint32_t, 3> workgroup_size;
    const std::array<std::uint32_t, 3> partial_workgroup_size;
    const std::array<std::uint32_t, 3> group_count;
    const std::uint32_t pgm_rsrc1;
    const std::uint32_t pgm_rsrc2;
};

struct MetalComputeIndirectDispatch {
    std::uint64_t shader_address = 0;
    std::uint64_t args_address = 0;
    std::array<std::uint32_t, 16> user_data{};
    std::array<std::uint32_t, 3> workgroup_size{};
    std::array<std::uint32_t, 3> partial_workgroup_size{};
    std::uint32_t pgm_rsrc1 = 0;
    std::uint32_t pgm_rsrc2 = 0;
};

struct MetalComputeFence {
    enum class DataKind : std::uint8_t { None, Data32, Data64, GpuClock64, PerfCounter };
    std::uint64_t address = 0;
    std::uint64_t value = 0;
    DataKind data_kind = DataKind::None;
    bool signal_interrupt = false;
};

struct MetalComputeWait {
    std::uint64_t address = 0;
    std::uint32_t reference = 0;
    std::uint32_t mask = 0xffffffffu;
    std::uint8_t function = 3;
};

struct MetalComputeDma {
    enum class SrcKind : std::uint8_t { Memory, Data, Gds };
    enum class DstKind : std::uint8_t { Memory, Gds };
    SrcKind src_kind = SrcKind::Memory;
    DstKind dst_kind = DstKind::Memory;
    std::uint64_t src_addr = 0;
    std::uint64_t dst_addr = 0;
    std::uint32_t fill_data = 0;
    std::uint32_t num_bytes = 0;
};

using MetalComputeOp = std::variant<MetalComputeDispatch, MetalComputeIndirectDispatch,
                                    MetalComputeFence, MetalComputeWait, MetalComputeDma>;

enum class MetalComputePm4ErrorCode {
    TruncatedPacket,
    InvalidPacketLength,
    UnsupportedPacketType,
    UnsupportedOpcode,
    UnsupportedPacketFlags,
    UnsupportedRegisterRange,
    InvalidDispatchState,
    InvalidIndirectBuffer,
    IndirectBufferReadFailed,
    IndirectBufferLimit,
};

struct MetalComputePm4Error {
    MetalComputePm4ErrorCode code;
    std::uint64_t buffer_address; // Zero for the root submission.
    std::size_t dword_offset;
    std::uint32_t packet_header;
};

struct MetalComputePm4PublicationPending {
    MetalComputeWait wait;
};

using MetalComputePm4Result = std::variant<std::vector<MetalComputeDispatch>, MetalComputePm4Error,
                                           MetalComputePm4PublicationPending>;
using MetalComputePm4DeferPublication = std::function<bool(const MetalComputeWait&)>;

// Fill the entire destination from mapped guest memory, or return false.
using MetalComputePm4ReadWords =
    std::function<bool(std::uint64_t guest_address, std::span<std::uint32_t> destination)>;

class MetalComputePm4Decoder {
public:
    // Keep one decoder per mapped queue. Pass complete packets, in queue order.
    // An error discards the submission's dispatches and register writes, including child writes.
    [[nodiscard]] MetalComputePm4Result Decode(std::span<const std::uint32_t> words,
                                              const MetalComputePm4ReadWords& read_words = {},
                                              std::vector<MetalComputeOp>* ops = nullptr,
                                              const MetalComputePm4DeferPublication& defer_publication = {});

private:
    std::array<std::uint32_t, 0x50> registers_{};
};

class MetalComputePm4Stream {
public:
    // The proxy can split the outer ring at any dword. Indirect buffers stay strict.
    [[nodiscard]] MetalComputePm4Result Push(std::span<const std::uint32_t> fragment,
                                            const MetalComputePm4ReadWords& read_words = {},
                                            std::vector<MetalComputeOp>* ops = nullptr,
                                            const MetalComputePm4DeferPublication& defer_publication = {});

private:
    MetalComputePm4Decoder decoder_;
    std::vector<std::uint32_t> tail_;
};

} // namespace armgt
