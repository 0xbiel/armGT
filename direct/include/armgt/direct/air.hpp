#pragma once

#include <armgt/direct/compiler.hpp>

namespace armgt::direct::air {

// Physical lanes of one full color output. The dual-source variant
// supplies logical alpha for the reversed target blend. Native BGRA attachments
// already perform their own conversion and keep the default order.
enum class ColorOrder { Rgba, Abgr, Argb, AbgrSourceAlpha, AbgrOver, AbgrAddSrcAlpha };

struct Request {
    std::span<const std::uint32_t> code;
    FragmentState state;
    ColorOrder order{ColorOrder::Rgba};
    std::function<bool(const FragmentInfo&)> repeat_pixel_sampler{};
    // Independent lane reversal for two complete unblended FP16 targets.
    std::uint32_t reversed_float_targets{};
};

struct Entry : FragmentInfo {
    std::string name;
    ColorOrder order{ColorOrder::Rgba};
};

struct Module {
    std::vector<Entry> entries;
    std::string ir;
    explicit operator bool() const noexcept { return !ir.empty(); }
};

// A batch shares one module and its helper definitions. The entry array
// follows request order. Unsupported requests have no entry point and keep
// their normal compiler path. No Metal tool or device is opened here.
[[nodiscard]] Module Build(std::span<const Request> requests);
[[nodiscard]] Module Build(std::span<const std::uint32_t> code, const FragmentState& state);

} // namespace armgt::direct::air
