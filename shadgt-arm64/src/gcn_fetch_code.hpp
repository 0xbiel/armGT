#pragma once

#include "common/recoverable.h"
#include "gcn_compile_memory.hpp"

#include <array>
#include <cstring>

namespace armgt {

class GcnFetchCode {
public:
    GcnFetchCode(GcnCompileMemoryScope& memory, std::span<const std::uint32_t> user_data,
                 std::uint32_t sgpr_base)
        : memory_{memory}, pointer_register_{sgpr_base} {
        if (sgpr_base >= user_data.size() || user_data.size() - sgpr_base < 2) {
            throw Common::RecoverableFailure{"invalid GCN fetch shader pointer register pair"};
        }
        std::memcpy(&base_, user_data.data() + sgpr_base, sizeof(base_));
        if (base_ == 0 || base_ >= GcnCompileMemoryScope::kGuestAddressLimit ||
            base_ % sizeof(std::uint32_t) != 0) {
            memory_.RecordFailure(base_);
            throw Common::RecoverableFailure{"invalid GCN fetch shader guest address"};
        }
    }

    std::uint32_t Peek32(std::size_t index) {
        if (index != 0) {
            throw Common::RecoverableFailure{"unsupported GCN fetch shader lookahead"};
        }
        if (!lookahead_) {
            std::uint32_t value;
            Copy(offset_, std::as_writable_bytes(std::span{&value, 1}));
            lookahead_ = value;
        }
        return *lookahead_;
    }

    std::uint32_t Read32() {
        const auto value = Peek32(0);
        lookahead_.reset();
        offset_ += sizeof(value);
        return value;
    }

    std::uint64_t Read64() {
        const std::array words{Read32(), Read32()};
        std::uint64_t value;
        std::memcpy(&value, words.data(), sizeof(value));
        return value;
    }

    std::size_t SizeBytes() const noexcept { return offset_; }

    void Copy(std::size_t offset, std::span<std::byte> destination) const {
        constexpr auto max_fetch_bytes = GcnCompileMemoryScope::kMaxFetchBytes;
        if (offset > max_fetch_bytes || destination.size() > max_fetch_bytes - offset) {
            throw Common::RecoverableFailure{"GCN fetch shader exceeds 4096 bytes"};
        }
        if (!memory_.Copy(base_ + offset, destination)) {
            throw Common::RecoverableFailure{"GCN fetch shader could not read guest code"};
        }
        if (!memory_.RecordFetch(pointer_register_, offset, destination)) {
            throw Common::RecoverableFailure{"GCN fetch shader changed during compilation"};
        }
    }

private:
    GcnCompileMemoryScope& memory_;
    std::uint32_t pointer_register_;
    std::uint64_t base_{};
    std::size_t offset_{};
    std::optional<std::uint32_t> lookahead_;
};

} // namespace armgt
