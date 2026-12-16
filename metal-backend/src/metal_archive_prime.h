#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string_view>

namespace armgt::pipeline_catalog {

// Hints refer to complete recipe digests, never to prior block positions,
// guest addresses, files or shader hashes. Only an exact current recipe
// can select a block, and its own full archive validation still runs.
struct ArchivePrimePlan {
    static constexpr std::size_t kLimit = 8;
    static constexpr std::size_t kBytes = 40u << 20;
    static constexpr std::size_t kEncoded = kLimit * 65 - 1;
    using Digest = std::array<unsigned char, 32>;
    std::array<Digest, kLimit> digests{};
    std::size_t count = 0;

    static std::optional<ArchivePrimePlan> Parse(std::string_view text) noexcept {
        if (text.empty() || text.size() > kEncoded) return {};
        constexpr std::string_view digits = "0123456789abcdef";
        ArchivePrimePlan out;
        for (;;) {
            if (text.size() < 64 || out.count == kLimit) return {};
            auto& item = out.digests[out.count];
            for (std::size_t i = 0; i < item.size(); ++i) {
                const auto a = digits.find(text[i * 2]);
                const auto b = digits.find(text[i * 2 + 1]);
                if (a == digits.npos || b == digits.npos) return {};
                item[i] = static_cast<unsigned char>((a << 4) | b);
            }
            for (std::size_t i = 0; i < out.count; ++i)
                if (item == out.digests[i]) return {};
            ++out.count;
            text.remove_prefix(64);
            if (text.empty()) return out;
            if (text.front() != ',') return {};
            text.remove_prefix(1);
        }
    }

    struct Stats {
        std::size_t matched = 0, attempts = 0, available = 0, bytes = 0;
    };

    template<class Fingerprint, class Size, class Load, class Active>
    Stats Run(std::size_t entries, std::size_t per_block, Fingerprint&& fingerprint,
              Size&& size, Load&& load, Active&& active) const {
        Stats result{};
        if (!per_block || !count || count > kLimit) return result;
        std::array<std::size_t, kLimit> index;
        index.fill(entries);
        for (std::size_t i = 0; i < entries && result.matched < count; ++i) {
            if (i % 64 == 0 && !active()) return result;
            const auto digest = fingerprint(i);
            for (std::size_t j = 0; j < count; ++j) {
                if (index[j] == entries && digests[j] == digest) {
                    index[j] = i;
                    ++result.matched;
                    break;
                }
            }
        }
        for (std::size_t i = 0; i < count && active(); ++i) {
            if (index[i] == entries) continue;
            const auto block = index[i] / per_block;
            // An updated catalog can put multiple requested stages together.
            if (std::any_of(index.begin(), index.begin() + i, [&](std::size_t previous) {
                    return previous != entries && previous / per_block == block;
                })) continue;
            const auto bytes = size(block);
            if (!bytes || bytes > kBytes - result.bytes || !active()) continue;
            ++result.attempts;
            result.bytes += bytes;
            result.available += unsigned(load(index[i], bytes));
        }
        return result;
    }
};

} // namespace armgt::pipeline_catalog
