#include <armgt/direct/air_vector.hpp>
#include <armgt/direct/vector.hpp>
#include "vector_order.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace armgt::direct::air {
namespace {

using Text = std::string;
using Inputs = std::array<std::string_view, 4>;

struct Step {
    std::string_view pattern;
    std::array<std::uint8_t, 3> operands;
    std::uint8_t declaration;
};
struct Recipe {
    std::uint16_t start{};
    std::uint8_t count{};
    std::uint8_t result{255};
    constexpr bool Valid() const noexcept { return result != 255; }
};
struct Programs {
    std::array<Recipe, 455> value, mask;
    std::array<Recipe, 4> input;
    std::array<Recipe, 8> output;
    std::array<Recipe, std::size_t(detail::OrderForm::Count)> order;
};

#include "air_vector_tables.inc"

constexpr unsigned Opcode(const Instruction& ins) noexcept {
    if (ins.format == Format::Vop1) return 384u + ins.opcode;
    if (ins.format == Format::Vop2) return 256u + ins.opcode;
    return ins.opcode;
}

// Parameters 0..2 are i32 sources. Parameter 3 is the incoming i1 mask.
// Steps refer only to parameters or earlier steps, indexed from 4.
template <std::size_t Capacity>
Text Execute(Builder& out, Recipe recipe, const Inputs& args) {
    std::array<Text, Capacity> values;
    Text line;
    for (unsigned i = 0; i < recipe.count; ++i) {
        const auto& step = kSteps[recipe.start + i];
        if (step.declaration) out.Declare(kIntrinsics[step.declaration]);
        auto rest = step.pattern;
        line.clear();
        unsigned slot = 0;
        for (auto at = rest.find('%'); at != rest.npos; at = rest.find('%')) {
            line.append(rest.substr(0, at));
            const auto reg = step.operands[slot++];
            if (reg < 4) line.append(args[reg]);
            else line.append(values[reg - 4]);
            rest.remove_prefix(at + 1);
        }
        line.append(rest);
        values[i] = out.Assign(line);
    }
    return std::move(values[recipe.result - 4]);
}

Text Run(Builder& out, Recipe recipe, const Inputs& args) {
    if (recipe.result < 4) return Text(args[recipe.result]);
    if (recipe.result == 253) return "false";
    if (recipe.result == 254) return "true";
    if (recipe.count <= 8) return Execute<8>(out, recipe, args);
    return Execute<kLargestProgram>(out, recipe, args);
}

} // namespace

std::optional<VectorResult> BuildVector(Builder& out, const Instruction& ins,
                                        const std::array<Text, 3>& src, const Text& mask) {
    const auto meta = DecodeVector(ins);
    if (!meta || meta->form != VectorForm::Normal) return std::nullopt;
    const auto op = Opcode(ins);
    if (op >= kPrograms.value.size()) return std::nullopt;
    const auto order = detail::OrderFor(ins, *meta);
    const auto value = order == detail::OrderForm::General ? kPrograms.value[op] :
                                                            kPrograms.order[std::size_t(order)];
    const auto predicate = kPrograms.mask[op];
    if (value.Valid() != (meta->dst != 0xffff) || predicate.Valid() != (meta->mask_dst != 0xffff) ||
        (meta->mask_src != 0xffff && mask.empty())) return std::nullopt;
    // Always-true/false comparisons have no data dependencies. Liveness
    // deliberately drops their encoded operands, including for CMPX.
    if (!value.Valid() && (predicate.result == 253 || predicate.result == 254))
        return VectorResult{{}, Run(out, predicate, {})};
    for (unsigned i = 0; i < meta->count; ++i)
        if (src[i].empty()) return std::nullopt;

    Inputs args{src[0], src[1], src[2], mask};
    std::array<Text, 3> modified;
    unsigned output = 0;
    if (ins.format == Format::Vop3) {
        const auto abs = ins.lo >> 8;
        const auto neg = ins.hi >> 29;
        for (unsigned i = 0; i < meta->count; ++i) {
            const auto mod = ((abs >> i) & 1) | (((neg >> i) & 1) << 1);
            if (!mod) continue;
            modified[i] = Run(out, kPrograms.input[mod], Inputs{args[i]});
            args[i] = modified[i];
        }
        output = ((ins.hi >> 27) & 3u) | ((ins.lo >> 9) & 4u);
    }
    VectorResult result;
    if (value.Valid()) {
        result.value = Run(out, value, args);
        if (output) result.value = Run(out, kPrograms.output[output], Inputs{result.value});
    }
    if (predicate.Valid()) result.mask = Run(out, predicate, args);
    return result;
}

} // namespace armgt::direct::air
