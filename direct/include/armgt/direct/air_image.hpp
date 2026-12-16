#pragma once

#include <armgt/direct/image.hpp>

namespace armgt::direct::air {

class Builder;

[[nodiscard]] std::string ImageType(const ImageBinding&);
[[nodiscard]] std::string SamplerType();
// Address and result lanes are i32 values. Results are packed in ascending
// DMASK order, followed by a status value if TFE. Empty entries are unused.
[[nodiscard]] std::optional<std::array<std::string, 5>> BuildImage(
    Builder& out, const ImageInstruction&, const ImageBinding&,
    std::span<const std::string> address, bool repeat_pixels = false);

} // namespace armgt::direct::air
