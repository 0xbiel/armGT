#include "bindings.hpp"
#include <armgt/direct/buffer.hpp>
#include <algorithm>
#include <utility>

namespace armgt::direct::lower {
namespace {

Text Num(U n) { return std::to_string(n); }
Text Memory(U slot) { return "mem" + Num(slot); }
Text Length(U slot) { return "args.bytes[" + Num(slot) + "]"; }
Text Stride(U slot) { return "args.stride[" + Num(slot) + "]"; }
Text Texture(U slot) { return "tex" + Num(slot); }
Text Sampler(U slot) { return "samp" + Num(slot); }
Text Attribute(const Text& kind, U slot) { return " [[" + kind + "(" + Num(slot) + ")]]"; }
constexpr char lanes[] = "xyzw";
} // namespace

Failure Bind(const FragmentState& state, const ResourcePlan& plan,
             const Program& program, Layout& out) {
    std::vector<bool> comparison(plan.resources.size());
    enum : unsigned char { raw = 1, other = 2, variable_offset = 4 };
    std::vector<unsigned char> buffer_uses(plan.resources.size());
    std::vector<bool> array(plan.resources.size());
    for (std::size_t i = 0; i < program.instructions.size(); ++i) {
        const auto& ins = program.instructions[i];
        const auto& use = plan.uses[i];
        if (use.resource < plan.resources.size() &&
            plan.resources[use.resource].kind == ResourceKind::Buffer) {
            const auto load = DecodeBufferLoad(ins, use);
            auto& flags = buffer_uses[use.resource];
            flags |= load ? raw : other;
            if (use.dynamic && (!load || !load->indexed || load->offset || use.offset_sgpr != kNoSgpr))
                flags |= variable_offset;
        }
        if (ins.format != Format::Mimg) continue;
        const auto image = DecodeImage(program, i);
        const U id = plan.uses[i].resource;
        if (!image || id >= comparison.size()) return Failure::Image;
        if (image->comparison) comparison[id] = true;
        if (image->da) array[id] = true;
    }
    out.bindings.reserve(plan.resources.size());
    std::vector<std::optional<ImageView>> views(plan.resources.size());
    std::vector<bool> live_sampler(plan.resources.size());
    for (std::size_t n = 0; n < plan.resources.size(); ++n) {
        const auto& r = plan.resources[n];
        if (r.kind != ResourceKind::Image) continue;
        if (!state.resolve_image) return Failure::Image;
        views[n] = state.resolve_image(r, comparison[n], array[n]);
        if (!views[n]) return Failure::Image;
    }
    for (const auto& use : plan.uses) {
        if (use.sampler == kNoResource) continue;
        if (use.resource >= views.size() || !views[use.resource] ||
            use.sampler >= live_sampler.size()) return Failure::Image;
        if (!views[use.resource]->IsInactive()) live_sampler[use.sampler] = true;
    }
    for (std::size_t n = 0; n < plan.resources.size(); ++n) {
        const auto& r = plan.resources[n];
        Binding b{r, 0, std::nullopt};
        if ((views[n] && views[n]->IsInactive()) ||
            (r.kind == ResourceKind::Sampler && !live_sampler[n])) {
            auto& count = views[n] ? out.textures : out.samplers;
            if (count >= (views[n] ? 128u : 16u)) return Failure::Limits;
            out.bindings.push_back({r,count++,views[n],true});
            continue;
        }
        if (!out.parameters.empty()) out.parameters += ",\n";
        switch (r.kind) {
        case ResourceKind::RootMemory: case ResourceKind::Buffer:
            if (++out.buffers >= kBufferSlots) return Failure::Limits;
            b.slot = out.buffers;
            b.require_r32_float = state.indexed_r32_float && r.formatted;
            b.checked_raw_only = !r.formatted && (buffer_uses[n] & (raw | other)) == raw;
            b.index_only = r.dynamic && buffer_uses[n] == raw;
            out.parameters += "const device uint* " + Memory(b.slot) + Attribute("buffer",b.slot);
            break;
        case ResourceKind::Image: {
            if (out.textures >= 128) return Failure::Limits;
            const auto& view = views[n];
            b.slot = out.textures++;
            b.image = *view;
            const auto type = TextureType(ImageBinding{{},{},view->kind,view->scalar,view->known_zero_status});
            if (type.empty()) return Failure::Image;
            out.parameters += type + " " + Texture(b.slot) + Attribute("texture",b.slot);
            out.images = true;
            break;
        }
        case ResourceKind::Sampler:
            if (out.samplers >= 16) return Failure::Limits;
            b.slot = out.samplers++;
            out.parameters += "sampler " + Sampler(b.slot) + Attribute("sampler",b.slot);
            break;
        }
        out.bindings.push_back(std::move(b));
    }
    return Failure::None;
}

bool ScalarLoad(const Instruction& ins, const ResourceUse& use, Layout& layout, Operation& op) {
    if (use.resource >= layout.bindings.size() || !use.reachable ||
        use.width_bytes == 0 || use.width_bytes > 64 || (use.width_bytes & 3u)) return false;
    const auto& binding = layout.bindings[use.resource];
    const U dst = (ins.lo >> 15) & 127, words = use.width_bytes / 4;
    if (dst+words > 104 || (use.offset_bytes & 3u)) return false;
    const auto ptr = Memory(binding.slot);
    if (use.dynamic) {
        if (use.offset_sgpr >= 104 || use.offset_bytes != 0) return false;
        layout.dynamic = true;
        op.setup = "const uint addr=" + Name(use.offset_sgpr) + "&~3u;\n";
        op.setup += "const bool ok=" + Length(binding.slot) + ">=" + Literal(use.width_bytes) +
                    "&&addr<=" + Length(binding.slot) + "-" + Literal(use.width_bytes) + ";\n";
        for (U k=0; k<words; ++k)
            op.Write(dst+k, "(ok?" + ptr + "[(addr>>2)+" + Literal(k) + "]:0u)");
    } else {
        // Static offsets are covered by the validated host minimum. Dynamic
        // reads use the runtime accessible length, never a guest pointer.
        if (std::uint64_t{use.offset_bytes} + use.width_bytes > binding.resource.min_bytes)
            return false;
        for (U k=0; k<words; ++k)
            op.Write(dst+k, ptr + "[" + Num(use.offset_bytes/4+k) + "]");
    }
    return true;
}

bool VectorLoad(const Instruction& ins, const ResourceUse& use, Layout& layout, Operation& op) {
    const auto load = DecodeBufferLoad(ins, use);
    if (!load || use.resource >= layout.bindings.size()) return false;
    const auto& binding = layout.bindings[use.resource];
    if (binding.resource.kind != ResourceKind::Buffer) return false;
    const U slot = binding.slot;
    const auto expr = BufferExpression(ins,use,Memory(slot),Length(slot),Stride(slot),
        load->indexed ? Name(vgpr+load->vaddr) : Text{},
        load->offset ? Name(vgpr+load->vaddr+load->indexed) : Text{},
        use.offset_sgpr == kNoSgpr ? Text{} : Name(use.offset_sgpr));
    if (!expr) return false;
    layout.loads = true;
    op.setup = "const uint4 data=" + *expr + ";\n";
    for (U i=0; i<load->lanes; ++i) op.Write(vgpr+load->vdata+i, Text("data.")+lanes[i]);
    return true;
}

bool Image(const ImageInstruction& instruction, const ResourceUse& use, const Layout& layout, Operation& op) {
    if (use.resource >= layout.bindings.size()) return false;
    const auto* image = &instruction;
    const auto& binding = layout.bindings[use.resource];
    const auto& view = binding.image;
    if (!view) return false;
    if (binding.metadata_only) {
        const U count = InactiveResultCount(*image,*view);
        if (!count) return false;
        if (image->needs_sampler) {
            if (use.sampler >= layout.bindings.size() ||
                layout.bindings[use.sampler].resource.kind != ResourceKind::Sampler) return false;
        } else if (use.sampler != kNoResource) return false;
        // The normal per-lane commit still preserves inactive destinations.
        for (U j=0; j<count; ++j) op.Write(vgpr+image->vdata+j, "0u");
        return true;
    }
    ImageBinding args{Texture(binding.slot),{},view->kind,view->scalar,view->known_zero_status,
                      view->sparse_depth_status};
    if (image->needs_sampler) {
        if (use.sampler >= layout.bindings.size() ||
            layout.bindings[use.sampler].resource.kind != ResourceKind::Sampler) return false;
        args.sampler = Sampler(layout.bindings[use.sampler].slot);
    }
    std::array<Text,16> addr;
    const U count = std::min(16u, 256u-image->vaddr);
    for (U j=0; j<count; ++j) addr[j] = Name(vgpr+image->vaddr+j);
    auto result = EmitImage(*image, args, std::span<const Text>(addr).first(count));
    if (!result || image->vdata + result->result_count + result->zero_status +
                   result->sparse_status > 256)
        return false;
    if (result->sparse_status) {
        op.setup = "const sparse_color<float> tap=" + result->expression + ";\n";
        op.Write(vgpr+image->vdata, "as_type<uint>(tap.value())");
        op.Write(vgpr+image->vdata+1, "uint(!tap.resident())");
        return true;
    }
    op.setup = "const uint4 pixel=" + (result->is_uint ? result->expression :
                                       "as_type<uint4>(" + result->expression + ")") + ";\n";
    for (U j=0; j<result->result_count; ++j)
        op.Write(vgpr+image->vdata+j, Text("pixel.")+lanes[result->lanes[j]]);
    if (result->zero_status) op.Write(vgpr+image->vdata+result->result_count, "0u");
    return true;
}

} // namespace armgt::direct::lower
