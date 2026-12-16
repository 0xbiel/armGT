#include "armgt/metal_compute_pm4.hpp"

#include "armgt/pm4_parser.hpp"

#include <algorithm>
#include <optional>
#include <utility>

namespace armgt {
namespace {

// Liverpool's ComputeProgram starts at SET_SH_REG offset 0x200.
constexpr std::uint32_t kComputeRegBase = 0x200;
constexpr std::size_t kStartX = 0x04;
constexpr std::size_t kNumThreadX = 0x07;
constexpr std::size_t kPgmLo = 0x0c;
constexpr std::size_t kPgmHi = 0x0d;
constexpr std::size_t kPgmRsrc1 = 0x12;
constexpr std::size_t kPgmRsrc2 = 0x13;
constexpr std::size_t kUserData0 = 0x40;
constexpr std::uint32_t kShaderType = 1u << 1;
constexpr std::uint32_t kShaderEnable = 1u << 0;
constexpr std::uint32_t kForceStartAtZero = 1u << 2;
constexpr std::uint32_t kIbSizeMask = 0xfffff;
constexpr std::uint32_t kIbChain = 1u << 20;
constexpr std::uint32_t kIbValid = 1u << 23;
constexpr std::uint32_t kIbVmidMask = 0xffu << 24;
constexpr std::uint32_t kItDispatchIndirect = 0x16;
constexpr std::uint32_t kItWriteData = 0x37;
constexpr std::uint32_t kItWaitRegMem = 0x3c;
constexpr std::uint32_t kItEventWrite = 0x46;
constexpr std::uint32_t kItReleaseMem = 0x49;
constexpr std::uint32_t kItDmaData = 0x50;
constexpr std::uint32_t kItAcquireMem = 0x58;
constexpr std::uint32_t kItRewind = 0x59;
constexpr std::uint32_t kItSetQueueReg = 0x78;
constexpr std::uint64_t kGuestAddressLimit = 1ull << 48;
constexpr std::size_t kMaxChildDwords = 4u << 20;
constexpr unsigned kMaxChildDepth = 4;
constexpr unsigned kMaxOpsChildDepth = 32;
constexpr std::size_t kMaxChildHops = 4096;

using ErrorCode = MetalComputePm4ErrorCode;
using DecodeStop = std::variant<MetalComputePm4Error, MetalComputePm4PublicationPending>;

struct Submission {
    std::span<std::uint32_t> regs;
    const MetalComputePm4ReadWords& read_words;
    const MetalComputePm4DeferPublication& defer_publication;
    std::vector<MetalComputeDispatch> dispatches;
    std::vector<MetalComputeOp> ops;
    bool allow_ops = false;
    std::size_t child_dwords_left = kMaxChildDwords;
    std::size_t child_hops_left = kMaxChildHops;

    std::optional<ErrorCode> DecodeDispatch(std::span<const std::uint32_t> body) {
        if (body.size() != 4) {
            return ErrorCode::InvalidPacketLength;
        }
        std::copy(body.begin(), body.end() - 1, regs.begin() + 1);
        const auto initiator = regs[0] = body[3];
        if ((initiator & kShaderEnable) == 0) {
            return {};
        }
        if ((initiator & ~(kShaderEnable | kForceStartAtZero)) != 0 ||
            ((initiator & kForceStartAtZero) == 0 &&
             std::ranges::any_of(regs.subspan(kStartX, 3), [](auto start) { return start != 0; }))) {
            return ErrorCode::UnsupportedPacketFlags;
        }

        const std::array group_count{body[0], body[1], body[2]};
        const auto is_zero = [](auto value) { return value == 0; };
        if (std::ranges::any_of(group_count, is_zero)) {
            return {};
        }

        const auto shader_address = ((std::uint64_t{regs[kPgmHi] & 0xff} << 32) | regs[kPgmLo]) << 8;
        const std::array workgroup_size{regs[kNumThreadX] & 0xffffu,
                                        regs[kNumThreadX + 1] & 0xffffu,
                                        regs[kNumThreadX + 2] & 0xffffu};
        const std::array partial_workgroup_size{regs[kNumThreadX] >> 16,
                                                regs[kNumThreadX + 1] >> 16,
                                                regs[kNumThreadX + 2] >> 16};
        if (shader_address == 0 || std::ranges::any_of(workgroup_size, is_zero)) {
            return ErrorCode::InvalidDispatchState;
        }

        std::array<std::uint32_t, 16> user_data;
        std::copy_n(regs.begin() + kUserData0, user_data.size(), user_data.begin());
        dispatches.push_back({shader_address, user_data, workgroup_size, partial_workgroup_size, group_count,
                              regs[kPgmRsrc1], regs[kPgmRsrc2]});
        if (allow_ops) {
            ops.emplace_back(dispatches.back());
        }
        return {};
    }

    std::optional<ErrorCode> DecodeDispatchIndirect(std::span<const std::uint32_t> body) {
        if (!allow_ops) {
            return ErrorCode::UnsupportedOpcode;
        }
        if (body.size() != 3) {
            return ErrorCode::InvalidPacketLength;
        }
        const auto args_address = (std::uint64_t{body[1] & 0xffffu} << 32) | body[0];
        const auto initiator = regs[0] = body[2];
        if ((initiator & kShaderEnable) == 0) {
            return {};
        }
        const auto shader_address = ((std::uint64_t{regs[kPgmHi] & 0xff} << 32) | regs[kPgmLo]) << 8;
        const std::array workgroup_size{regs[kNumThreadX] & 0xffffu,
                                        regs[kNumThreadX + 1] & 0xffffu,
                                        regs[kNumThreadX + 2] & 0xffffu};
        const std::array partial_workgroup_size{regs[kNumThreadX] >> 16,
                                                regs[kNumThreadX + 1] >> 16,
                                                regs[kNumThreadX + 2] >> 16};
        const auto is_zero = [](auto value) { return value == 0; };
        if (shader_address == 0 || args_address == 0 || (args_address & 3u) != 0 ||
            args_address > kGuestAddressLimit - 12 || std::ranges::any_of(workgroup_size, is_zero)) {
            return ErrorCode::InvalidDispatchState;
        }
        std::array<std::uint32_t, 16> user_data{};
        std::copy_n(regs.begin() + kUserData0, user_data.size(), user_data.begin());
        ops.emplace_back(MetalComputeIndirectDispatch{
            shader_address, args_address, user_data, workgroup_size, partial_workgroup_size,
            regs[kPgmRsrc1], regs[kPgmRsrc2]});
        return {};
    }

    std::optional<ErrorCode> SetRegisters(std::span<const std::uint32_t> body) {
        if (body.size() < 2) {
            return ErrorCode::InvalidPacketLength;
        }
        const auto first = body.front();
        const auto values = body.subspan(1);
        if (first < kComputeRegBase || first >= kComputeRegBase + regs.size() ||
            values.size() > regs.size() - (first - kComputeRegBase)) {
            return ErrorCode::UnsupportedRegisterRange;
        }
        std::copy(values.begin(), values.end(), regs.begin() + (first - kComputeRegBase));
        return {};
    }

    std::optional<DecodeStop> DecodeBuffer(std::span<const std::uint32_t> words,
                                                    std::uint64_t address, unsigned depth) {
        std::vector<std::uint32_t> owned_chain;
        for (std::size_t offset = 0; offset < words.size();) {
            const Pm4Type3Header header{words[offset]};
            const auto error = [&](ErrorCode code) {
                return MetalComputePm4Error{code, address, offset, header.raw};
            };
            if (header.PacketType() == pm4::kType2) {
                ++offset;
                continue;
            }
            if (header.PacketType() != pm4::kType3) {
                return error(ErrorCode::UnsupportedPacketType);
            }

            // Liverpool treats count 0x3fff as the header-only Type 3 NOP.
            const auto opcode = header.Opcode();
            const auto packet_size = header.Count() == 0x3fff ? 1u : header.TotalDwords();
            if (packet_size == 1 && opcode != pm4::kItNop) {
                return error(ErrorCode::InvalidPacketLength);
            }
            if (packet_size > words.size() - offset) {
                return error(ErrorCode::TruncatedPacket);
            }
            if ((header.raw & (0xffu & ~kShaderType)) != 0) {
                return error(ErrorCode::UnsupportedPacketFlags);
            }

            const auto body = words.subspan(offset + 1, packet_size - 1);
            std::optional<ErrorCode> packet_error;
            switch (opcode) {
            case pm4::kItNop:
                break;
            case kItEventWrite:
                if (body.size() != 1 && body.size() != 3) {
                    return error(ErrorCode::InvalidPacketLength);
                }
                break;
            case kItAcquireMem:
                if (body.size() != 6) {
                    return error(ErrorCode::InvalidPacketLength);
                }
                break;
            case kItRewind:
                if (!allow_ops) {
                    return error(ErrorCode::UnsupportedOpcode);
                }
                if (body.size() != 1) {
                    return error(ErrorCode::InvalidPacketLength);
                }
                break;
            case kItSetQueueReg:
                if (!allow_ops) {
                    return error(ErrorCode::UnsupportedOpcode);
                }
                break;
            case kItWaitRegMem: {
                if (!allow_ops) {
                    return error(ErrorCode::UnsupportedOpcode);
                }
                if (body.size() != 6) {
                    return error(ErrorCode::InvalidPacketLength);
                }
                const auto fn = static_cast<std::uint8_t>(body[0] & 0x7u);
                const bool mem_space = ((body[0] >> 4) & 1u) != 0;
                const auto wait_addr = (std::uint64_t{body[2] & 0xffffu} << 32) | (body[1] & ~3u);
                if (!mem_space || fn > 6u || wait_addr == 0 || wait_addr >= kGuestAddressLimit) {
                    return error(ErrorCode::UnsupportedPacketFlags);
                }
                const MetalComputeWait wait{wait_addr, body[3], body[4], fn};
                // A leading wait on bit 31 gates publication of the live indirect buffers.
                if (ops.empty() && defer_publication && body[0] == 0x13 &&
                    wait.reference == 0x80000000u && wait.mask == 0x80000000u &&
                    defer_publication(wait)) {
                    return MetalComputePm4PublicationPending{wait};
                }
                ops.emplace_back(wait);
                break;
            }
            case kItReleaseMem: {
                if (!allow_ops) {
                    return error(ErrorCode::UnsupportedOpcode);
                }
                if (body.size() != 6) {
                    return error(ErrorCode::InvalidPacketLength);
                }
                const auto data_control = body[1];
                const auto int_sel = (data_control >> 24) & 0x7u;
                const auto data_sel = (data_control >> 29) & 0x7u;
                if (data_sel > 4u) {
                    return error(ErrorCode::UnsupportedPacketFlags);
                }
                using Kind = MetalComputeFence::DataKind;
                const auto kind = data_sel == 0 ? Kind::None
                                 : data_sel == 1 ? Kind::Data32
                                 : data_sel == 2 ? Kind::Data64
                                 : data_sel == 3 ? Kind::GpuClock64
                                                 : Kind::PerfCounter;
                const auto target_addr = (std::uint64_t{body[3] & 0xffffu} << 32) | body[2];
                if (kind != Kind::None &&
                    (target_addr == 0 || (target_addr & 3u) != 0 ||
                     target_addr > kGuestAddressLimit - sizeof(std::uint64_t))) {
                    return error(ErrorCode::UnsupportedPacketFlags);
                }
                const auto val = (std::uint64_t{body[5]} << 32) | body[4];
                ops.emplace_back(MetalComputeFence{target_addr, val, kind, int_sel != 0});
                break;
            }
            case kItDmaData: {
                if (!allow_ops) {
                    return error(ErrorCode::UnsupportedOpcode);
                }
                if (body.size() != 6) {
                    return error(ErrorCode::InvalidPacketLength);
                }
                const auto control = body[0];
                const auto dst_sel = (control >> 20) & 3u;
                const auto src_sel = (control >> 29) & 3u;
                const auto src_lo = body[1];
                const auto src_hi = body[2];
                const auto dst_lo = body[3];
                const auto dst_hi = body[4];
                const auto cmd = body[5];
                const auto num_bytes = cmd & 0x1fffffu;
                const bool sas_reg = ((cmd >> 26) & 1u) != 0;
                const bool das_reg = ((cmd >> 27) & 1u) != 0;
                if (dst_lo == 0x3022Cu || sas_reg || das_reg || num_bytes == 0) {
                    break;
                }
                if (dst_sel == 2u) {
                    return error(ErrorCode::UnsupportedPacketFlags);
                }
                using SrcKind = MetalComputeDma::SrcKind;
                using DstKind = MetalComputeDma::DstKind;
                const auto src_kind = src_sel == 2u ? SrcKind::Data
                                     : src_sel == 1u ? SrcKind::Gds
                                                     : SrcKind::Memory;
                const auto dst_kind = dst_sel == 1u ? DstKind::Gds : DstKind::Memory;
                const auto src_addr = (std::uint64_t{src_hi} << 32) | src_lo;
                const auto dst_addr = (std::uint64_t{dst_hi} << 32) | dst_lo;
                ops.emplace_back(MetalComputeDma{
                    src_kind, dst_kind, src_addr, dst_addr, src_lo, num_bytes});
                break;
            }
            case kItWriteData: {
                if (!allow_ops) {
                    return error(ErrorCode::UnsupportedOpcode);
                }
                if (body.size() < 4) {
                    return error(ErrorCode::InvalidPacketLength);
                }
                const auto dst_sel = (body[0] >> 8) & 0xfu;
                const bool wr_one_addr = (body[0] & (1u << 16)) != 0;
                const auto dst_addr = (std::uint64_t{body[2]} << 32) | body[1];
                const auto word_count = body.size() - 3;
                if (wr_one_addr || (dst_sel != 2u && dst_sel != 5u) || dst_addr == 0 ||
                    (dst_addr & 3u) != 0 ||
                    word_count * sizeof(std::uint32_t) > kGuestAddressLimit - dst_addr) {
                    return error(ErrorCode::UnsupportedPacketFlags);
                }
                for (std::size_t i = 0; i < word_count; ++i) {
                    ops.emplace_back(MetalComputeFence{
                        dst_addr + i * sizeof(std::uint32_t), body[3 + i],
                        MetalComputeFence::DataKind::Data32, false});
                }
                break;
            }
            case pm4::kItSetShReg:
                packet_error = SetRegisters(body);
                break;
            case pm4::kItDispatchDirect:
                packet_error = DecodeDispatch(body);
                break;
            case kItDispatchIndirect:
                packet_error = DecodeDispatchIndirect(body);
                break;
            case pm4::kItIndirectBuffer: {
                if (body.size() != 3) {
                    return error(ErrorCode::InvalidPacketLength);
                }
                const auto child_size = body[2] & kIbSizeMask;
                const bool is_chain = (body[2] & kIbChain) != 0;
                const auto child_address = (std::uint64_t{body[1] & 0xffffu} << 32) | body[0];
                if (allow_ops && child_size == 0) {
                    break;
                }
                if (child_address == 0 || child_address % sizeof(std::uint32_t) != 0 ||
                    child_address >= kGuestAddressLimit || child_size == 0 ||
                    child_size * sizeof(std::uint32_t) > kGuestAddressLimit - child_address) {
                    return error(ErrorCode::InvalidIndirectBuffer);
                }
                if ((body[2] & ~(kIbSizeMask | kIbChain | kIbValid | kIbVmidMask)) != 0) {
                    return error(ErrorCode::UnsupportedPacketFlags);
                }
                const unsigned max_depth = allow_ops ? kMaxOpsChildDepth : kMaxChildDepth;
                const bool depth_exceeded = (!is_chain || !allow_ops) && depth >= max_depth;
                if (depth_exceeded || child_hops_left == 0 || child_size > child_dwords_left) {
                    return error(ErrorCode::IndirectBufferLimit);
                }
                if (!read_words) {
                    return error(ErrorCode::IndirectBufferReadFailed);
                }
                child_dwords_left -= child_size;
                --child_hops_left;
                if (is_chain && allow_ops && offset + packet_size == words.size() && depth > 0) {
                    std::vector<std::uint32_t> next_chain(child_size);
                    if (!read_words(child_address, next_chain)) {
                        return error(ErrorCode::IndirectBufferReadFailed);
                    }
                    owned_chain = std::move(next_chain);
                    words = owned_chain;
                    address = child_address;
                    offset = 0;
                    continue;
                }
                std::vector<std::uint32_t> child(child_size);
                if (!read_words(child_address, child)) {
                    return error(ErrorCode::IndirectBufferReadFailed);
                }
                if (auto child_error = DecodeBuffer(child, child_address,
                                                    (is_chain && allow_ops) ? depth : depth + 1)) {
                    return child_error;
                }
                break;
            }
            default:
                return error(ErrorCode::UnsupportedOpcode);
            }
            if (packet_error) {
                return error(*packet_error);
            }
            offset += packet_size;
        }
        return {};
    }
};

} // namespace

MetalComputePm4Result MetalComputePm4Decoder::Decode(std::span<const std::uint32_t> words,
                                                    const MetalComputePm4ReadWords& read_words,
                                                    std::vector<MetalComputeOp>* ops,
                                                    const MetalComputePm4DeferPublication& defer_publication) {
    auto registers = registers_;
    Submission submission{registers, read_words, defer_publication, {}, {}, ops != nullptr};
    if (const auto stop = submission.DecodeBuffer(words, 0, 0)) {
        return std::visit([](const auto& reason) -> MetalComputePm4Result { return reason; }, *stop);
    }
    registers_ = registers;
    if (ops) {
        *ops = std::move(submission.ops);
    }
    return std::move(submission.dispatches);
}

MetalComputePm4Result MetalComputePm4Stream::Push(std::span<const std::uint32_t> fragment,
                                                  const MetalComputePm4ReadWords& read_words,
                                                  std::vector<MetalComputeOp>* ops,
                                                  const MetalComputePm4DeferPublication& defer_publication) {
    std::vector<std::uint32_t> joined;
    if (!tail_.empty()) {
        joined.reserve(tail_.size() + fragment.size());
        joined.insert(joined.end(), tail_.begin(), tail_.end());
        joined.insert(joined.end(), fragment.begin(), fragment.end());
        fragment = joined;
    }

    std::size_t end = 0;
    while (end < fragment.size()) {
        const Pm4Type3Header header{fragment[end]};
        const auto type = header.PacketType();
        if (type != pm4::kType2 && type != pm4::kType3) {
            return MetalComputePm4Error{ErrorCode::UnsupportedPacketType, 0, end, header.raw};
        }
        const auto size = type == pm4::kType2 || header.Count() == 0x3fff ? 1u : header.TotalDwords();
        if (size > fragment.size() - end) {
            break;
        }
        end += size;
    }

    auto result = decoder_.Decode(fragment.first(end), read_words, ops, defer_publication);
    if (std::holds_alternative<std::vector<MetalComputeDispatch>>(result)) {
        const auto tail = fragment.subspan(end);
        tail_.assign(tail.begin(), tail.end());
    }
    return result;
}

} // namespace armgt
