#pragma once

#include <armgt/direct/resources.hpp>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace armgt::direct {

struct BufferBinding {
    std::uint64_t address{};
    std::uint32_t byte_length{};
    std::uint32_t stride{};
    std::uint32_t num_records{};
    bool unbound{};
};

// A complete four-dword GCN descriptor. Does not dereference guest addresses.
// The caller validates and maps address separately. An all-zero descriptor
// requires a valid dummy binding with byte_length = 0.
[[nodiscard]] std::optional<BufferBinding> DecodeBuffer(
    std::span<const std::uint32_t> descriptor) noexcept;

// Only for programs proven to use checked MUBUF reads exclusively. Retains
// stride on a zero-record descriptor with no base and valid linear controls.
[[nodiscard]] std::optional<BufferBinding> DecodeCheckedRawBuffer(
    std::span<const std::uint32_t> descriptor) noexcept;

struct BufferLoad {
    std::uint32_t vdata{};
    std::uint32_t vaddr{};
    std::uint32_t lanes{};
    bool indexed{};
    bool offset{};
};

// Use the corresponding ResourceUse from a successful AnalyzeResources plan.
// With both address inputs present, vaddr is index and vaddr + 1 is offset.
[[nodiscard]] std::optional<BufferLoad> DecodeBufferLoad(
    const Instruction&, const ResourceUse&) noexcept;

// Insert this helper once after including metal_stdlib.
[[nodiscard]] std::string_view BufferLoadMSL() noexcept;

// Returns one uint4 expression with zero in inactive or out-of-range lanes.
// The inputs are trusted compiler expressions, never guest strings. Supply a
// four-byte-aligned const device uint*, byte_length = min(actual readable
// bytes, binding.byte_length), binding.stride and the required uint operands.
// scalar_offset is needed only for a dynamic use.offset_sgpr.
[[nodiscard]] std::optional<std::string> BufferExpression(
    const Instruction&, const ResourceUse&, std::string_view pointer,
    std::string_view byte_length, std::string_view stride,
    std::string_view index = {}, std::string_view vector_offset = {},
    std::string_view scalar_offset = {});

} // namespace armgt::direct
