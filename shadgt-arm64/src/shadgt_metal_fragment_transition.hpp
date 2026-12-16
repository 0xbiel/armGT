#pragma once

#include "armgt/metal_backend.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace armgt {

// Scores speculative prewarming candidates only. The selected stage retains
// its own compiled code, live descriptor checks and runtime specialization.
inline std::optional<std::size_t> ArrayToSingleImageTransition(const MetalVerifiedShaderStage& from,
                                                               const MetalVerifiedShaderStage& to) {
    const auto& before = from.program.quick_desc_words;
    const auto& after = to.program.quick_desc_words;
    if (before.size() < after.size()) return std::nullopt;
    // At a scene transition a fixed-format T# may also be replaced by a
    // descriptor validated at bind time. Only skip the format word if the
    // same read-only binding now has a dynamic float guard. Never skip
    // validity, addressing, type, or other specialization dependencies.
    const auto dynamic_format = [&](std::uint32_t offset) {
        const auto src = std::ranges::find_if(from.images, [&](const auto& image) {
            return !image.writable && !image.multi_load && !image.dynamic_float_format &&
                   image.descriptor_dword + 1 == offset;
        });
        if (src == from.images.end()) return false;
        return std::ranges::any_of(to.images, [&](const auto& image) {
            return !image.writable && !image.multi_load && image.dynamic_float_format &&
                   image.descriptor_set == src->descriptor_set && image.descriptor_binding == src->descriptor_binding &&
                   image.descriptor_dword == src->descriptor_dword && image.type == src->type &&
                   image.format == src->format && image.allow_null == src->allow_null;
        });
    };
    bool changed = false;
    std::size_t j = 0;
    for (const auto& a : before) {
        if (j == after.size()) return std::nullopt;
        const auto& b = after[j];
        if (a.mask != b.mask || a.offset != b.offset) {
            if (a.mask == 0x3ff00000u && b.mask == 0xf0000000u && a.offset + 2 == b.offset &&
                dynamic_format(a.offset)) continue;
            return std::nullopt;
        }
        ++j;
        if (a.value == b.value) continue;
        // GCN T# word 3 encodes Color2DArray as 13 and Color2D as 9.
        if (changed || a.mask != 0xf0000000u || a.value != 13u << 28 || b.value != 9u << 28)
            return std::nullopt;
        changed = true;
    }
    if (!changed || j != after.size()) return std::nullopt;
    return before.size() - after.size();
}

} // namespace armgt
