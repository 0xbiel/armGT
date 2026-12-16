#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace armgt::direct {

// Explicitly requested by the caller. No automatic discovery or compilation.
struct ToolLimits {
    std::size_t max_modules{32}; // hard limit 64 for inherited pipe descriptors
    std::size_t max_ir_bytes{8u << 20};  // total across the call
    std::size_t max_air_bytes{12u << 20};
    std::size_t max_library_bytes{16u << 20};
    std::size_t max_diagnostic_bytes{8192};
    std::chrono::milliseconds timeout{5000}; // wall clock across both tools, up to one minute
    bool overlap{true}; // launch both tools together for a single IR module
};

enum class ToolError : std::uint8_t {
    None, InvalidInput, Limit, Unavailable, System, Timeout, Assembler, Linker, InvalidOutput
};

struct ToolResult {
    std::vector<std::uint8_t> bytes;
    ToolError error{ToolError::None};
    std::string diagnostic; // bounded tool stderr. May contain input text. Never logged here.
    // Wall durations include process startup. Concurrent durations overlap.
    std::uint64_t assembler_ns{};
    std::uint64_t linker_ns{};
    std::uint64_t elapsed_ns{};
    std::size_t air_bytes{};
    [[nodiscard]] explicit operator bool() const noexcept {
        return error == ToolError::None && !bytes.empty();
    }
};

class MetalTools {
public:
    // Resolve once with Apple's public xcrun. Keep the returned object for reuse.
    [[nodiscard]] static std::optional<MetalTools> Discover() noexcept;

    // Each item is a complete UTF-8 textual AIR module. Use a single module
    // containing many entry points when possible. Errors return empty bytes.
    [[nodiscard]] ToolResult Assemble(std::string_view ir,
                                      const ToolLimits& limits = {}) const noexcept;
    [[nodiscard]] ToolResult Assemble(std::span<const std::string_view> modules,
                                      const ToolLimits& limits = {}) const noexcept;

private:
    MetalTools(std::string assembler, std::string linker);
    std::string assembler_, linker_;
};

} // namespace armgt::direct
