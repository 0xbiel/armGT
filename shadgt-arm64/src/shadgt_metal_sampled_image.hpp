#pragma once

#include "armgt/metal_backend.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace armgt {

// A specialization may accept different floating-point formats. A live
// descriptor with reserved selectors belongs on the unsupported-image path
// even when its data format and type match an already compiled pipeline.
struct MetalSampledImageGuard {
    std::array<std::uint32_t, 4> fields{};
    std::uint8_t load_mask = 0xf;
    bool null_only;
    MetalGuestTextureType type;
    std::uint16_t inline_mask = 0;
    std::uint32_t last_word = 0;

    MetalSampledImageGuard(const MetalVerifiedShaderImage& image, bool require_null)
        : null_only(require_null), type(image.type) {
        if (image.multi_load) {
            load_mask = image.multi_load->load_mask & 0xf;
            for (unsigned i = 0; i < 8; ++i) {
                if (image.multi_load->load_mask & (1u << i))
                    last_word = std::max(last_word, image.multi_load->offsets[i]);
            }
        } else {
            last_word = image.descriptor_dword <= UINT32_MAX - 7 ? image.descriptor_dword + 7 : UINT32_MAX;
        }
        for (std::uint32_t i = 0; i < fields.size(); ++i) {
            if (!(load_mask & (1u << i))) {
                fields[i] = image.multi_load->immediates[i];
                continue;
            }
            fields[i] = image.multi_load ? image.multi_load->offsets[i] : image.descriptor_dword + i;
            if (fields[i] < 16) inline_mask |= static_cast<std::uint16_t>(1u << fields[i]);
        }
    }

    bool Matches(std::span<const std::uint32_t> flat) const noexcept {
        if (last_word >= flat.size()) return false;
        const auto control = (load_mask & 8u) ? flat[fields[3]] : fields[3];
        if (!(control & 0x80000000u)) return true;
        if (!null_only && !HasReservedTextureSelector(control)) return true;
        if (!null_only && IsUnusableMsaaArray(control, type)) return true;
        std::array<std::uint32_t, 8> words{};
        words[3] = control;
        for (unsigned i = 0; i < 3; ++i) {
            words[i] = (load_mask & (1u << i)) ? flat[fields[i]] : fields[i];
        }
        return !IsAddressableMetalGuestTexture(MetalGuestTextureAddress(words[0], words[1])) ||
               HasNonSquareCubeFaces(words) ||
               (!null_only && (!(words[1] & 0x03f00000u) || HasInvalidMsaaArrayLevels(control)));
    }
};

} // namespace armgt
