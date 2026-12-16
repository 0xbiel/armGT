#include "metal_direct.h"
#include "metal_direct_link.h"
#include "metal_direct_ui.h"
#include "metal_direct_color.h"
#include "metal_direct_image_snapshot.h"
#include "metal_direct_vertex_output.h"
#include "metal_direct_vertex_bindings.h"

#include "armgt/direct/air.hpp"
#include "armgt/direct/air_vertex.hpp"
#include "armgt/direct/bind.hpp"
#include "armgt/direct/tools.hpp"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_direct_images.hpp"
#include "armgt/metal_graphics_pm4.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace armgt {
namespace {

const direct::MetalTools* Tools() {
    // Do not attempt to feed a 2.9 module to an older runtime. No tool
    // discovery occurs unless the caller explicitly requested Direct.
    if (@available(macOS 27.2, *)) {
        static const auto tools = direct::MetalTools::Discover();
        if (tools) return &*tools;
    }
    return nullptr;
}

// Descriptor values select an image ABI. Actual images, samplers, buffer
// addresses and lengths are resolved against each draw again. In particular,
// a successful reader lookup says nothing about resident texels.
std::optional<direct::ResolvedResource> ResolveDescriptor(
    const MetalShaderInputMemory& memory, std::span<const std::uint32_t> users,
    const direct::Resource& resource, std::string* issue = nullptr, bool* raced = nullptr,
    bool vertex_fetch = false) {
    static const bool retry = [] {
        const char* flag = std::getenv("ARMGT_DIRECT_IMAGE_RETRY");
        return flag && std::strcmp(flag,"1")==0;
    }();
    const char* read_issue = nullptr;
    direct::BindingReader reader;
    reader.extent = [&](auto, auto, auto, std::uint64_t base) -> std::optional<std::uint64_t> {
        if (base >= direct::kBindingAddressLimit) return std::nullopt;
        const auto limit = std::min<std::uint64_t>(base + (64u << 10), direct::kBindingAddressLimit);
        const auto end = memory.map.MappedAreaEnd(base, limit);
        return end > base ? std::optional{end - base} : std::nullopt;
    };
    reader.read = [&](auto, auto, std::uint64_t base, std::span<std::uint32_t> out) -> std::size_t {
        if (!memory.map.HasUniqueBacking({base, out.size_bytes()})) {
            read_issue = "alias";
            return 0;
        }
        if (memory.map.IsSubresourceGpuWritten(base, out.size_bytes())) {
            read_issue = "gpu";
            return 0;
        }
        bool gpu = false;
        if (!memory.map.ReadSubresource(base, out.data(), out.size_bytes(), &gpu) || gpu) {
            read_issue = gpu ? "gpu" : "read";
            return 0;
        }
        return out.size();
    };
    return metal::ReadStableImageDescriptor(memory.map, retry, issue,
        [&]() -> std::optional<direct::ResolvedResource> {
            const auto resolved = direct::ResolveBinding(resource, users, reader,
                {.liverpool_raw_buffers = metal::DirectRawAddressEnabled()});
            if (!resolved || resolved.resources.size() != 1) {
                if (issue) *issue = read_issue ? read_issue : "binding-" + std::to_string(unsigned(resolved.error));
                return std::nullopt;
            }
            return resolved.resources.front();
        }, raced, vertex_fetch ? users : std::span<const std::uint32_t>{});
}

std::optional<direct::ImageView> ImageInterface(
    const MetalShaderInputMemory& memory, std::span<const std::uint32_t> users,
    const direct::Resource& resource, bool comparison, bool array, std::string& issue) {
    static const bool allow_null = [] {
        const char* flag = std::getenv("ARMGT_DIRECT_NULL_DEPTH");
        return flag && std::strcmp(flag,"1")==0;
    }();
    static const bool allow_null_images = [] {
        const char* flag = std::getenv("ARMGT_DIRECT_NULL_IMAGES");
        return flag && std::strcmp(flag,"1")==0;
    }();
    const bool allow_prt_color = !comparison && MetalDirectPrtColorEnabled();
    const char* label = nullptr;
    const MetalDirectImageOptions options{
        .allow_resident_prt = comparison || allow_prt_color, .sparse_depth_status = comparison,
        .null_depth_comparison = allow_null, .null_images = allow_null_images,
        .defer_prt_color = allow_prt_color, .rejection = &label};
    bool raced = false;
    const auto resolved = ResolveDescriptor(memory, users, resource, &issue, &raced);
    if (!resolved) {
        if (raced) metal::DirectImageFailureScope::ObserveRace(resource,comparison,array,options);
        return std::nullopt;
    }
    const auto result = ResolveMetalDirectImage(*resolved, comparison, array, {}, options);
    if (!result) {
        metal::DirectImageFailureScope::Observe(*resolved,comparison,array,options);
        // Report shape only, never contents, guest addresses or raw descriptor words.
        const auto& w = resolved->words;
        const auto type = w[3] >> 28;
        char detail[24]{}, message[96]{};
        const auto is = [&](const char* s) { return label && std::strcmp(label, s) == 0; };
        if (is("min-lod")) {
            std::snprintf(detail, sizeof(detail), " lod=%u", (w[1] >> 8) & 4095u);
        } else if (is("layers") || is("cube-layers")) {
            std::snprintf(detail, sizeof(detail), " l=%u-%u/%u", w[5] & 8191u, (w[5] >> 13) & 8191u,
                          ((w[4] & 8191u) + 1) * (type == 11 ? 6u : 1u));
        } else if (is("depth-channel")) {
            std::snprintf(detail, sizeof(detail), " ch=%u", w[3] & 7u);
        } else if (is("address")) {
            std::snprintf(detail, sizeof(detail), " null=%u", unsigned(!MetalGuestTextureAddress(w[0], w[1])));
        } else {
            std::snprintf(detail, sizeof(detail), " %ux%u m=%u-%u", (w[2] & 16383u) + 1,
                          ((w[2] >> 14) & 16383u) + 1, (w[3] >> 12) & 15u, (w[3] >> 16) & 15u);
        }
        std::snprintf(message, sizeof(message), "%s t=%u fmt=%u.%u tile=%u cmp=%u da=%u%s",
                      label ? label : "shape", type, (w[1] >> 20) & 63, (w[1] >> 26) & 15,
                      (w[3] >> 20) & 31, unsigned(comparison), unsigned(array), detail);
        issue = message;
    }
    return result;
}

} // namespace

bool MetalDirectAvailable() {
    return Tools() != nullptr;
}

// When one PS is shared between a null view and a live image (or two image
// types), selecting by code alone can hide the required variant indefinitely.
// Only compare the shader's image interface. Draw preparation still validates
// the current descriptor, sampler, backing, hazards and mip coverage.
bool MatchMetalDirectImages(const direct::FragmentInfo& info, const MetalShaderInputMemory& memory,
                            const MetalGuestGraphicsProgram& ps) {
    const auto users = (ps.Resources2() >> 1) & 31u;
    if (users > ps.UserData().size() || info.bindings.size() > direct::kMaxBindingResources) return false;
    if (info.repeat_pixels != MetalDirectPixelRepeat(info, ps.UserData().first(users))) return false;
    std::array<unsigned char, direct::kMaxBindingResources> usage{};
    for (const auto& op : info.images) {
        if (op.resource >= info.bindings.size()) return false;
        usage[op.resource] |= 1u | (unsigned(op.instruction.comparison) << 1) | (unsigned(op.instruction.da) << 2);
    }
    std::string issue;
    for (std::size_t i = 0; i < info.bindings.size(); ++i) {
        const auto& b = info.bindings[i];
        if (!usage[i]) continue;
        if (!b.image || b.resource.kind != direct::ResourceKind::Image) return false;
        const auto actual = ImageInterface(memory, ps.UserData().first(users), b.resource,
                                           (usage[i] & 2) != 0, (usage[i] & 4) != 0, issue);
        const auto& want = *b.image;
        if (!actual || actual->kind != want.kind || actual->scalar != want.scalar ||
            actual->inactive != want.inactive || actual->null_depth_comparison != want.null_depth_comparison ||
            actual->sparse_depth_status != want.sparse_depth_status ||
            actual->known_zero_status != want.known_zero_status) return false;
    }
    return true;
}

bool MatchMetalDirectVertex(const direct::air::VertexEntry& entry, const MetalShaderInputMemory& memory,
                            const MetalGuestGraphicsProgram& vs) {
    const auto users = (vs.Resources2() >> 1) & 31u;
    if (users > vs.UserData().size()) return false;
    if (!entry.fetch) return true;
    const auto& fetch = *entry.fetch;
    if (fetch.attributes.size() != fetch.bindings.size()) return false;
    for (std::size_t i = 0; i < fetch.attributes.size(); ++i) {
        const auto& r = fetch.bindings[i].resource;
        const auto value = ResolveDescriptor(memory, vs.UserData().first(users), r);
        if (!value) return false;
        if (!direct::air::vertex::MatchesFetchControl(fetch.attributes[i], *value)) {
            const auto& a = fetch.attributes[i];
            metal::ProbeDirectVertexShape("specialize", *value, a.control, a.count);
            return false;
        }
    }
    return true;
}

std::optional<MetalDirectAir> CompileMetalDirectVertex(
    std::span<const std::uint32_t> words, const MetalGraphicsState& state,
    const MetalShaderInputMemory& memory, const metal::DirectLink& link, std::string& error,
    std::span<const std::uint32_t> pixel_words) {
    const auto& vs = state.Program(MetalGuestGraphicsStage::Vs);
    const auto output = metal::DirectVertexOutput(state);
    const auto count = (vs.Resources2() >> 1) & 31u;
    if (!output || !vs.Address() || count > vs.UserData().size() || link.fetch_words > link.fetch.size()) {
        error = "Unsupported Direct vertex state";
        return {};
    }
    direct::air::VertexState input{};
    input.user_sgprs = count;
    input.vgprs = 4 * (1 + (vs.Resources1() & 63u));
    input.sgprs = std::min(104u, 8 * (1 + ((vs.Resources1() >> 6) & 15u)));
    input.vgpr_comp_count = (vs.Resources1() >> 24) & 3u;
    input.output = *output;
    input.fetch.words = std::span(link.fetch).first(link.fetch_words);
    const auto* guarded = std::getenv("ARMGT_DIRECT_VERTEX_GUARDED");
    input.guarded_parameters = guarded && std::strcmp(guarded,"1") == 0;
    input.allow_selector_guard = input.guarded_parameters;
    const auto* paired = std::getenv("ARMGT_DIRECT_VERTEX_PAIRED");
    if (input.guarded_parameters && !pixel_words.empty() && paired && std::strcmp(paired, "1") == 0) {
        input.pixel_code = pixel_words;
        input.pixel_io = &link.io;
        input.pixel_users = (state.Program(MetalGuestGraphicsStage::Ps).Resources2() >> 1) & 31u;
    }
    // Only format controls enter AIR. The live binding checks resolve the
    // same provenance again, including the descriptor length and stride.
    std::string vertex_issue;
    input.buffer_control = [&](const direct::Resource& resource) -> std::optional<std::uint32_t> {
        if (resource.kind != direct::ResourceKind::Buffer) return {};
        const auto resolved = ResolveDescriptor(memory, vs.UserData().first(count), resource, &vertex_issue);
        if (!resolved) return {};
        metal::ProbeDirectVertexShape("compile-body", *resolved);
        if (!resolved->buffer || resolved->dummy || resolved->word_count != 4) {
            vertex_issue = resolved->dummy ? "dummy" : "shape";
            return {};
        }
        return resolved->words[3];
    };
    static const bool empty_fetch = [] {
        const auto* option = std::getenv("ARMGT_DIRECT_VERTEX_EMPTY");
        return option && std::strcmp(option,"1") == 0;
    }();
    input.fetch.empty_fetch = empty_fetch;
    input.fetch.control = [&](std::uint32_t low, std::uint32_t offset) -> std::optional<std::uint32_t> {
        direct::Resource resource{direct::ResourceKind::Buffer, 4};
        for (unsigned i = 0; i < 4; ++i)
            resource.words[i] = {direct::WordSource::RootWord, offset + i, low};
        const auto resolved = ResolveDescriptor(memory, vs.UserData().first(count), resource, &vertex_issue, nullptr, true);
        if (!resolved) return {};
        metal::ProbeDirectVertexShape("compile-fetch", *resolved);
        if (empty_fetch && direct::air::vertex::EmptyFetch(*resolved)) return 0u;
        if (!resolved->buffer || resolved->dummy || resolved->word_count != 4 || !resolved->words[3]) {
            vertex_issue = resolved->dummy ? "dummy" : "shape";
            return {};
        }
        return resolved->words[3];
    };
    auto module = direct::air::BuildVertex(words, input);
    if (!module || module.entry.name != direct::air::kVertexEntry) {
        error = "VS pc=" + std::to_string(module.entry.error_pc) + " " + module.entry.reason;
        if (!vertex_issue.empty()) error += " control=" + vertex_issue;
        return {};
    }
    if (const char* why = metal::DirectVertexStaticError(module.entry)) {
        error = why;
        return {};
    }
    if (!metal::VerifyDirectVertexOutput(link, module.entry.output, error)) return {};
    auto entry = std::make_shared<const direct::air::VertexEntry>(std::move(module.entry));
    return MetalDirectAir{std::move(module.ir), entry->name, std::move(entry)};
}

bool PrepareMetalDirectVertexStage(const MetalDirectAir& air, MetalTessellationMslStage& stage,
                                   std::string& error) {
    using Kind = MetalTessellationResourceKind;
    const auto& entry = air.vertex;
    stage.resources.clear();
    stage.uses_buffer_sizes = false;
    if (!entry || entry->name != direct::air::kVertexEntry || air.entry_point != entry->name ||
        entry->failure != direct::Failure::None || entry->bindings.size() >= direct::kBufferSlots ||
        (!entry->bindings.empty() && !entry->uses_parameters)) {
        error = "Invalid Direct vertex interface";
        return false;
    }
    if (entry->uses_parameters)
        stage.resources.push_back({Kind::UniformBuffer, 0, MetalDirectFragment::kParametersBinding,
                                   0, std::nullopt, 1});
    for (std::uint32_t i = 0; i < entry->bindings.size(); ++i) {
        const auto& b = entry->bindings[i];
        if (b.slot != i + 1 || b.image || b.metadata_only ||
            (b.resource.kind != direct::ResourceKind::Buffer &&
             (b.resource.kind != direct::ResourceKind::RootMemory || b.resource.dynamic))) {
            error = "Invalid Direct vertex buffer";
            return false;
        }
        stage.resources.push_back({Kind::StorageBuffer, 0, i, b.slot, std::nullopt, 1});
    }
    return true;
}

std::uint32_t MetalDirectFragment::Outputs() const {
    return info ? info->outputs : 1u;
}

bool MetalDirectFragment::Valid() const {
    const auto valid = [](const std::string& text, const std::string& name, std::size_t limit) {
        return name == direct::kFragmentEntry && !text.empty() && text.size() <= limit &&
               text.find('\0') == std::string::npos;
    };
    if (const auto* msl = std::get_if<MetalMslSource>(&code)) {
        return !info && valid(msl->source, msl->entry_point, 64u << 10);
    }
    const auto* air = std::get_if<MetalDirectAir>(&code);
    return air && !air->vertex && valid(air->ir, air->entry_point, 8u << 20);
}

bool DescribeMetalDirectFragment(const MetalDirectFragment& fragment,
                                 MetalTessellationMslStage& stage, std::string& error) {
    using Kind = MetalTessellationResourceKind;
    stage.uses_buffer_sizes = false;
    stage.resources.clear();
    if (!fragment.info) return true;
    const auto& info = *fragment.info;
    const bool valid_raster_depth = info.raster_depth_only && !info.writes_depth && !info.outputs &&
        fragment.link && direct::IsRasterDepthOnly(fragment.link->io.z_export_format,
            fragment.link->io.depth_shader_control, fragment.link->io.target_mask);
    const bool four = info.outputs == 15 && !info.writes_depth && fragment.link &&
        fragment.link->float_info[3] && fragment.link->io.target_mask == 0x1337;
    if (info.failure != direct::Failure::None || info.approximate ||
        (info.raster_depth_only ? !valid_raster_depth :
            (info.outputs != 1 && info.outputs != 3 && !four && !(info.outputs == 0 && info.writes_depth))) ||
        info.bindings.size() > direct::kMaxBindingResources) {
        error = "Invalid Direct binding plan";
        return false;
    }
    // The compiler supplies byte extents and strides at b0. No SPIRV-Cross
    // implicit sizes table is present. Descriptor numbers are identities,
    // independent of the actual Metal index in each resource namespace.
    if (info.uses_parameters) {
        stage.resources.push_back({Kind::UniformBuffer, 0, MetalDirectFragment::kParametersBinding,
                                   0, std::nullopt, 1});
    }
    for (std::uint32_t i = 0; i < info.bindings.size(); ++i) {
        const auto& binding = info.bindings[i];
        if (binding.metadata_only) continue;
        if (binding.resource.kind == direct::ResourceKind::Image ||
            binding.resource.kind == direct::ResourceKind::Sampler) {
            const auto kind = binding.resource.kind == direct::ResourceKind::Image ? Kind::Texture : Kind::Sampler;
            stage.resources.push_back({kind, 0, i, binding.slot, std::nullopt, 1});
            continue;
        }
        if ((binding.resource.kind != direct::ResourceKind::RootMemory &&
             binding.resource.kind != direct::ResourceKind::Buffer) ||
            !binding.slot || binding.slot >= direct::kBufferSlots) {
            error = "Unbound Direct fragment resource";
            return false;
        }
        stage.resources.push_back({Kind::StorageBuffer, 0, i, binding.slot, std::nullopt, 1});
    }
    if (info.triplet) {
        using namespace direct::triangle;
        using Fragment = MetalDirectFragment;
        stage.resources.push_back({Kind::StorageBuffer, 0, Fragment::kIndicesBinding, IndexSlot, std::nullopt, 1});
        stage.resources.push_back({Kind::StorageBuffer, 0, Fragment::kVerticesBinding, VertexSlot, std::nullopt, 1});
        stage.resources.push_back({Kind::UniformBuffer, 0, Fragment::kTriangleBinding, ParamsSlot, std::nullopt, 1});
    }
    return true;
}

std::optional<MetalDirectFragment> CompileMetalDirectFragment(
    std::span<const std::uint32_t> words, const MetalGraphicsState& state, std::string& error,
    const MetalDirectInputs& inputs) {
    const auto& ps = state.Program(MetalGuestGraphicsStage::Ps);
    const auto& context = state.shaders;
    const auto mode = ps.Resources1() & ~0x3ffu;
    const bool rg_zero_alpha = inputs.link && inputs.link->rg_zero_alpha;
    const bool writes_depth = context.z_export_format != 0;
    const bool raster_depth = inputs.link && direct::IsRasterDepthOnly(
        context.z_export_format, context.depth_shader_control, state.color_target_mask);
    const bool depth_only = raster_depth || (writes_depth && !state.color_target_mask);
    const auto colors = metal::DirectColors(state, rg_zero_alpha, depth_only);
    const bool depth_matches = (writes_depth || raster_depth) ?
        (inputs.link && !rg_zero_alpha && colors &&
         inputs.link->io.z_export_format == context.z_export_format &&
         inputs.link->io.depth_shader_control == context.depth_shader_control &&
         (depth_only ? (raster_depth || direct::IsGreaterDepthExport(context.z_export_format, context.depth_shader_control)) :
            (colors->Dual() && colors->exports == 0x44 &&
             direct::IsLessDepthExport(context.z_export_format, context.depth_shader_control)))) :
        (!(context.depth_shader_control & 0x187u) && (!inputs.link || !inputs.link->io.z_export_format));
    if ((mode != 0x2c0000u && mode != 0) || (ps.Resources2() & ~0xff3eu) ||
        !ps.Address() || state.stage_enable || !metal::DirectRasterPrimitive(state) ||
        (state.primitive != 4 && (!inputs.link || inputs.link->io.triplet)) ||
        (inputs.link && inputs.link->io.assembly != metal::DirectAssembly(state)) ||
        !colors || colors->rg_zero_alpha != rg_zero_alpha ||
        (colors->float_info[0] && !inputs.link) ||
        (inputs.link && inputs.link->float_info != colors->float_info) ||
        (rg_zero_alpha && !metal::DirectPackedRgExports(words)) ||
        !depth_matches) {
        error = "Unsupported Direct program state";
        return std::nullopt;
    }

    const auto dual = colors->Dual();
    const auto outputs = colors->Outputs();
    direct::FragmentState input{};
    input.prove_root_alias = metal::DirectRootAliasEnabled();
    input.indexed_r32_float = true;
    input.vgprs = 4 * (1 + (ps.Resources1() & 63));
    input.sgprs = std::min(104u, 8 * (1 + ((ps.Resources1() >> 6) & 15)));
    input.user_sgprs = (ps.Resources2() >> 1) & 31;
    input.extra_lds_bytes = ((ps.Resources2() >> 8) & 255u) * 512u;
    if (input.user_sgprs > ps.UserData().size()) return std::nullopt;
    std::string image_issue;
    if (inputs.memory) {
        input.resolve_image = [&](const direct::Resource& resource, bool comparison, bool array) {
            return ImageInterface(*inputs.memory, ps.UserData().first(input.user_sgprs), resource,
                                  comparison, array, image_issue);
        };
    }
    auto& io = input.io;
    io.input_ena = context.ps_input_ena;
    io.input_addr = context.ps_input_addr;
    io.num_interp = context.num_interp;
    io.baryc = context.barycentric_control;
    io.input_cntl = context.ps_inputs;
    io.spi_color_format = colors->exports;
    io.target_mask = colors->target;
    io.shader_mask = colors->shader;
    std::fill_n(io.targets.begin(), colors->Count(), direct::IoTarget::Float);
    if (inputs.link) {
        if (((rg_zero_alpha || writes_depth || raster_depth || colors->float_info[0]) &&
             inputs.link->io.targets != io.targets) ||
            inputs.link->io.target_mask != io.target_mask || inputs.link->io.shader_mask != io.shader_mask ||
            inputs.link->io.spi_color_format != io.spi_color_format ||
            inputs.link->raw_colors != std::array{state.color_target_mask, context.color_shader_mask,
                                                  state.color_export}) {
            error = "Mismatched Direct color interface";
            return std::nullopt;
        }
        if (inputs.link->extra_lds_bytes != input.extra_lds_bytes) {
            error = "Mismatched Direct local data allocation";
            return std::nullopt;
        }
        io = inputs.link->io;
    }
    const bool eqaa = inputs.link && inputs.link->raster_samples == 2 && metal::DirectEqaaState(state);
    const auto order = depth_only || colors->float_info[0] ? std::optional{direct::air::ColorOrder::Rgba}
                                  : metal::DirectColorOrder(state.color.info, context.blend_control[0], dual, eqaa);
    if (!order) {
        error = "Unsupported Direct color order or blend";
        return std::nullopt;
    }
    const auto users = ps.UserData().first(input.user_sgprs);
    direct::air::Request request{words, std::move(input), *order,
        [users](const direct::FragmentInfo& info) { return MetalDirectPixelRepeat(info, users); }};
    for (unsigned i = 0; i < colors->Count(); ++i)
        if (colors->float_info[i] == 0x41730) request.reversed_float_targets |= 1u << i;
    auto module = direct::air::Build(std::span(&request, 1));
    if (!module || module.entries.size() != 1) {
        error = "Unsupported Direct fragment program";
        if (module.entries.size() == 1) {
            const auto& entry = module.entries.front();
            metal::DirectImageFailureScope::ObserveFailed2D(words,request.state,entry);
            error += " failure=" + std::to_string(unsigned(entry.failure)) +
                     " pc=" + std::to_string(entry.error_pc) + " " + entry.reason;
            if (!image_issue.empty()) error += "img=" + image_issue;
        }
        return std::nullopt;
    }
    auto& entry = module.entries.front();
    const auto interface_error = [&]() -> const char* {
        if (entry.failure != direct::Failure::None) return "compilation";
        else if (entry.outputs != outputs) return "outputs";
        else if (entry.approximate) return "approximate";
        else if (entry.writes_depth != writes_depth || entry.raster_depth_only != raster_depth) return "depth";
        else if (!direct::HasBoundedRoots(entry)) return "unbounded roots";
        else if (entry.may_discard && !(context.depth_shader_control & (1u << 6))) return "discard";
        else if (entry.name != direct::kFragmentEntry) return "entry";
        if (std::ranges::any_of(entry.bindings, [](const auto& b) {
            using Kind = direct::ResourceKind;
            if (b.resource.kind == Kind::Image) return !b.image;
            if (b.resource.kind == Kind::Sampler) return b.image.has_value();
            return b.image || b.resource.formatted != b.require_r32_float ||
                   (b.resource.kind != Kind::Buffer && b.resource.kind != Kind::RootMemory);
        })) return "binding";
        return nullptr;
    };
    if (const auto* reason = interface_error()) {
        error = std::string("Unsupported Direct fragment interface: ") + reason;
        return std::nullopt;
    }
    MetalDirectFragment program{MetalDirectAir{std::move(module.ir), std::move(entry.name)}};
    program.link = inputs.link;
    if (entry.uses_parameters || !entry.bindings.empty() || entry.triplet || entry.outputs != 1 ||
        entry.may_discard || entry.writes_depth || entry.abgr_source_alpha || entry.abgr_source_factors) {
        program.info = std::make_shared<const direct::FragmentInfo>(std::move(entry));
    }
    return program;
}

namespace {
id<MTLLibrary> DirectLibrary(id<MTLDevice> device, std::string_view ir, std::size_t maximum,
                             const char* stage, std::string& error) {
    const auto* tools = Tools();
    if (!tools || !device || ir.empty() || ir.size() > (8u << 20) ||
        ir.find('\0') != std::string_view::npos) {
        error = "Direct AIR runtime or toolchain unavailable";
        return nil;
    }
    direct::ToolLimits limits;
    limits.max_library_bytes = std::min(limits.max_library_bytes, maximum);
    const auto library = tools->Assemble(ir, limits);
    if (metal::TraceDirect()) {
        // Wall time includes overlapping assembler and linker work.
        std::fprintf(stderr, "[armgt-direct-tools] stage=%s us=%llu assembler_us=%llu linker_us=%llu "
                     "ir=%zu bytes=%zu error=%u\n", stage,
                     static_cast<unsigned long long>(library.elapsed_ns / 1000),
                     static_cast<unsigned long long>(library.assembler_ns / 1000),
                     static_cast<unsigned long long>(library.linker_ns / 1000),
                     ir.size(), library.bytes.size(), unsigned(library.error));
    }
    if (!library) {
        error = "Direct AIR tool error " + std::to_string(static_cast<unsigned>(library.error));
        return nil;
    }
    if (library.bytes.size() > maximum) {
        error = "Direct library exceeds retained byte budget";
        return nil;
    }
    dispatch_data_t data = dispatch_data_create(library.bytes.data(), library.bytes.size(),
                                                nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError* failure = nil;
    id<MTLLibrary> compiled = data ? [device newLibraryWithData:data error:&failure] : nil;
    if (!compiled) error = "Metal rejected Direct library";
    return compiled;
}
} // namespace

MetalDirectFunctions TryMetalDirectCombined(id<MTLDevice> device, const MetalDirectAir& vs,
    const MetalDirectAir& ps, std::size_t max_library_bytes) {
    if (!device || !vs.vertex || ps.vertex || vs.entry_point != direct::air::kVertexEntry ||
        ps.entry_point != direct::kFragmentEntry || !max_library_bytes) return {};
    const auto ir = direct::air::CombineStages(vs.ir, *vs.vertex, ps.ir);
    if (!ir) return {};
    std::string ignored;
    id<MTLLibrary> compiled = DirectLibrary(device, *ir, max_library_bytes, "pair", ignored);
    if (!compiled) return {};
    id<MTLFunction> vertex =
        [compiled newFunctionWithName:[NSString stringWithUTF8String:vs.entry_point.c_str()]];
    id<MTLFunction> fragment =
        [compiled newFunctionWithName:[NSString stringWithUTF8String:ps.entry_point.c_str()]];
    if (!vertex || vertex.device != device || vertex.functionType != MTLFunctionTypeVertex ||
        !fragment || fragment.device != device || fragment.functionType != MTLFunctionTypeFragment)
        return {};
    return {vertex,fragment};
}

id<MTLFunction> LoadMetalDirectFunction(id<MTLDevice> device, const MetalDirectAir& air,
                                        std::string& error) {
    const bool vertex = bool(air.vertex);
    if (air.entry_point != (vertex ? direct::air::kVertexEntry : direct::kFragmentEntry)) {
        error = "Direct AIR runtime or toolchain unavailable";
        return nil;
    }
    auto compiled = DirectLibrary(device, air.ir, direct::ToolLimits{}.max_library_bytes,
                                  vertex ? "vertex" : "fragment", error);
    if (!compiled) return nil;
    auto* name = [NSString stringWithUTF8String:air.entry_point.c_str()];
    id<MTLFunction> fn = [compiled newFunctionWithName:name];
    if (!fn || fn.functionType != (vertex ? MTLFunctionTypeVertex : MTLFunctionTypeFragment)) {
        error = vertex ? "Missing Direct vertex entry point" : "Missing Direct fragment entry point";
        return nil;
    }
    return fn;
}

} // namespace armgt
