#pragma once

#include <armgt/direct/decode.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace armgt::direct {

enum class ImageKind : std::uint8_t {
    D1, D1Array, D2, D2Array, D3, Cube, CubeArray, D2MS, D2MSArray
};
enum class ImageScalar : std::uint8_t { Float, UInt, SInt, Depth };
struct Program;

struct TexelOffset {
    std::int8_t x{}, y{};
};

struct ImageInstruction {
    std::uint8_t opcode{}, vaddr{}, vdata{};
    std::uint8_t srsrc{}, ssamp{}; // SGPR base indices in units of one register
    std::uint8_t dmask{};
    bool da{}, unorm{}, r128{};
    bool needs_sampler{}, comparison{};
    bool tfe{}, lwe{};
    bool auxiliary_bit{}; // bit 0 is observed only on implicit samples in R235
    // Proof of the packed constant in VADDR. Coordinates start at VADDR+1.
    std::optional<TexelOffset> offset{};
};

// Metal takes a signed, compile-time texel displacement. Only the 2D float
// IMAGE_SAMPLE_O form has a proven address layout here.
[[nodiscard]] constexpr bool ValidTexelOffset(const ImageInstruction& i, ImageKind kind, ImageScalar scalar) {
    if (i.opcode != 48) return !i.offset;
    return i.offset && i.offset->x >= -8 && i.offset->x <= 7 && i.offset->y >= -8 && i.offset->y <= 7 &&
           i.vaddr <= 253 && kind == ImageKind::D2 && scalar == ImageScalar::Float && i.needs_sampler &&
           !i.da && !i.unorm && !i.r128 && !i.comparison && !i.tfe && !i.lwe && !i.auxiliary_bit;
}

struct ImageBinding {
    std::string texture;
    std::string sampler;
    // Supply matching native views. A cube with DA must use CubeArray.
    ImageKind kind{ImageKind::D2};
    ImageScalar scalar{ImageScalar::Float};
    // Only set if PRT status is provably zero or its VGPR is provably dead.
    bool known_zero_status{};
    // Caller must first prove ImageView's runtime contract and status use.
    bool sparse_depth_status{};
};

[[nodiscard]] inline constexpr bool SparseDepthStatus(const ImageInstruction& i,
                                                       const ImageBinding& b) {
    return b.sparse_depth_status && !b.known_zero_status && b.kind == ImageKind::D2 &&
           b.scalar == ImageScalar::Depth && i.opcode == 40 && i.tfe && i.lwe &&
           i.auxiliary_bit && !i.da && !i.r128 && !i.unorm && i.dmask == 1;
}

struct ImageExpression {
    std::string expression; // evaluate once, then write packed lanes
    bool is_uint{};         // uint4 raw bits including signed integer results, else float4
    std::uint8_t address_count{}, result_count{};
    std::array<std::uint8_t, 4> lanes{};
    bool zero_status{}; // additionally write 0u to VDATA + result_count
    bool sparse_status{}; // expression returns sparse_color<float>, including residency
};

[[nodiscard]] std::optional<ImageInstruction> DecodeImage(const Instruction&) noexcept;
[[nodiscard]] std::optional<ImageInstruction> DecodeImage(const Program&, std::size_t index) noexcept;
[[nodiscard]] std::string TextureType(const ImageBinding&);
[[nodiscard]] std::string ImageHelpers();
// address[0] represents VADDR. All input expressions are raw uint register bits.
[[nodiscard]] std::optional<ImageExpression> EmitImage(
    const ImageInstruction&, const ImageBinding&, std::span<const std::string> address);

} // namespace armgt::direct
