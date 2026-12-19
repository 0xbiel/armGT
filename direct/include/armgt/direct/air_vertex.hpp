#pragma once

#include <armgt/direct/air_vertex_io.hpp>
#include <armgt/direct/compiler.hpp>
#include <armgt/direct/vertex_fetch.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace armgt::direct::air {

inline constexpr std::string_view kVertexEntry="armgt_direct_vertex";

struct VertexState {
    unsigned user_sgprs{}, vgprs{256}, sgprs{104};
    vertex::OutputState output{};
    vertex::VertexFetchState fetch{};
    // Optional resolution of control bits for typed V# loads in the VS body.
    // The callback sees only verified descriptor provenance.
    std::function<std::optional<std::uint32_t>(const Resource&)> buffer_control{};
    // The same GCN sample can read a 2D coordinate or a packed cube face.
    // The caller must specialize on and revalidate the resolved shape.
    std::function<std::optional<ImageView>(const Resource&, bool comparison)> image_view{};
    unsigned vgpr_comp_count{3}; // SPI_SHADER_PGM_RSRC1_VS[25:24]
    bool guarded_parameters{}; // requires per-draw immutable byte validation
    // Optional, exact paired fragment side. Read only during compilation.
    std::span<const std::uint32_t> pixel_code{};
    const IoState* pixel_io{};
    unsigned pixel_users{};
    bool allow_selector_guard{}; // caller enforces VertexEntry::requires_selector_guard
    bool allow_plain_array_address{}; // An actual 2D descriptor ignores the DA coordinate.
    bool allow_empty_image{}; // Caller verifies every word again before binding.
};

// Exact PS buffer descriptor. A table load uses a root SGPR pair plus
// a dword index. Direct descriptors occupy four consecutive user SGPRs.
struct PixelFlagSource {
    std::uint32_t base{kNoSgpr}, table_word{kNoSgpr};
    bool operator==(const PixelFlagSource&) const = default;
    [[nodiscard]] bool Valid() const {
        return table_word==kNoSgpr ? base<=12 :
               base<=14 && !(base&1u) && table_word<=0x3ffffffcu;
    }
    [[nodiscard]] bool Matches(const Resource& r) const {
        if (!Valid() || r.kind!=ResourceKind::Buffer || r.word_count!=4 || r.min_bytes<4) return false;
        for (unsigned j=0;j<4;++j) {
            const auto& w=r.words[j];
            if (table_word==kNoSgpr) {
                if (w.source!=WordSource::UserSGPR || w.value!=base+j) return false;
            } else if (w.source!=WordSource::RootWord || w.root_sgpr!=base || w.value!=table_word+j) {
                return false;
            }
        }
        return true;
    }
};

struct VertexControl {
    std::uint32_t resource{}, control{};
    bool explicit_float4{};
    std::uint32_t required_flags{}; // set bits in the first bound dword
    // When a matched PS reads an optional varying only under the same
    // flag, its immutable draw snapshot can rule out a missing VS value.
    std::uint32_t pixel_flags{kNoSgpr}, pixel_table_word{kNoSgpr};
    // Widest explicit typed load (bytes) the live V# must cover.
    std::uint32_t explicit_bytes{16};
    [[nodiscard]] PixelFlagSource PixelSource() const { return {pixel_flags,pixel_table_word}; }
    bool operator==(const VertexControl&) const = default;
};

struct VertexSections {
    // End offsets in the immutable canonical AIR. A complete declaration
    // can span many lines. Preserve its exact writer boundaries for linking.
    std::vector<std::uint32_t> declarations;
    std::uint32_t metadata{};
};

struct VertexEntry {
    Failure failure{Failure::None};
    std::uint32_t error_pc{}; // dwords
    std::string reason;
    std::string name;
    std::vector<Binding> bindings;
    bool uses_parameters{};
    vertex::OutputPlan output;
    std::optional<vertex::VertexFetchPlan> fetch{};
    std::uint32_t fetch_begin{}; // index in bindings, not a Metal slot
    std::vector<VertexControl> buffer_controls;
    std::uint32_t instruction_count{};
    VertexSections sections;
    // A scalar root or static unformatted buffer load copied to POS1.Z.
    // Validate the view-relative index from the very bytes the VS reads.
    struct LayerLoad { std::uint32_t resource{}, offset_bytes{}; };
    std::optional<LayerLoad> layer_load;
    // Validate fetch attribute 2 (zero-based), decoded Y in (-1,3),
    // for every vertex against the actual immutable upload on each draw.
    bool requires_selector_guard{};
    // The sole raw V# holds a byte displacement from SPI_SHADER_PGM_LO_VS.
    // Rebase at capture, never when creating a cacheable shader.
    bool program_relative{};
    // Nonzero: a general in-program constant table of this many bytes
    // (see LowerProgramConstants); zero for the fixed triangle table.
    std::uint32_t program_table_bytes{};
    // Immutable descriptor indices and instructions for the shared sampler
    // planner. Only present for shaders that read a texture.
    std::shared_ptr<const FragmentInfo> samples;
    bool quad_domain{}; // post-tessellation vertex signature, not vertex_id
};

struct VertexModule {
    std::string ir;
    VertexEntry entry;
    explicit operator bool() const noexcept {
        return entry.failure==Failure::None && !ir.empty();
    }
};

// The generated Metal function is immutable. Resolve the complete binding
// list on each draw and check the typed controls and fetch range before use.
[[nodiscard]] VertexModule BuildVertex(std::span<const std::uint32_t> code,
                                        const VertexState& state);

// Optional assembly on a joint cache miss. Does not mutate either stage,
// and never adds compilation or assembly work to a vertex cache hit.
[[nodiscard]] std::optional<std::string> CombineStages(std::string_view vertex_ir,
    const VertexEntry& vertex,std::string_view fragment_ir);

} // namespace armgt::direct::air
