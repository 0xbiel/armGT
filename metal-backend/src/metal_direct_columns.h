#pragma once

#include "armgt/direct/buffer.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace armgt::metal {
// LS and HS often expose each member of an interleaved record as its own
// descriptor. Snapshot overlapping row spans once, without fetching even
// one extra byte of the final record. Separate streams stay separate.
class DirectSurfaceColumns {
    using U = std::uint32_t;
    using Address = std::uint64_t;
    struct Field {
        Address begin, end;
        U stride, rows, start, period, width;
    };
    std::array<Field, 6> fields{};
    std::size_t count{};
    std::span<U> words;
public:
    explicit DirectSurfaceColumns(std::span<U> dest) : words(dest) {}

    bool Add(const direct::BufferBinding& b, U start, U period, U slot, U width, U skip = 0) {
        constexpr Address limit = Address{1} << 40;
        if (count == fields.size() || !b.num_records || !width || width > b.stride ||
            skip > b.stride-width || !b.address || b.address >= limit || b.unbound ||
            slot >= period || width > Address{period-slot}*4 || start > words.size() ||
            b.num_records > (words.size()-start)/period) return false;
        const Address span = Address{b.stride}*(b.num_records-1) + skip + width;
        if (span > b.byte_length || span > limit-b.address) return false;
        fields[count++] = {b.address+skip,b.address+span,b.stride,b.num_records,start+slot,period,width};
        return true;
    }

    template<class Check, class Read>
    bool Gather(const Check& check, const Read& read) {
        auto pending = std::span(fields).first(count);
        std::ranges::sort(pending, {}, &Field::begin);
        for (const auto& f : pending)
            if (!check(f.begin, f.end-f.begin)) return false;
        std::vector<std::byte> bytes;
        while (!pending.empty()) {
            const auto& first = pending.front();
            auto end = first.end;
            std::size_t n = 1;
            for (; n < pending.size(); ++n) {
                const auto& f = pending[n];
                if (f.begin > end || f.begin-first.begin >= first.stride ||
                    f.stride != first.stride || f.rows != first.rows) break;
                end = std::max(end, f.end);
            }
            // Individually valid views may cross a backing boundary as a
            // group. Fall back before charging or reading the merged span.
            if (n > 1 && end != first.end && !check(first.begin,end-first.begin)) {
                n = 1;
                end = first.end;
            }
            bytes.resize(end-first.begin);
            if (!read(first.begin,std::span(bytes))) return false;
            for (const auto& f : pending.first(n)) {
                const auto* src = bytes.data() + (f.begin-first.begin);
                for (std::size_t k=0; k<f.rows; ++k)
                    std::memcpy(&words[f.start+k*f.period],src+k*f.stride,f.width);
            }
            pending = pending.subspan(n);
        }
        return true;
    }
};
} // namespace armgt::metal
