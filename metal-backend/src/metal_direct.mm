#include "metal_direct.h"
#include "metal_direct_link.h"
#include "metal_direct_ui.h"
#include "metal_direct_color.h"
#include "metal_direct_image_snapshot.h"
#include "metal_direct_vertex_output.h"
#include "metal_direct_vertex_bindings.h"

#include "armgt/direct/air.hpp"
#include "armgt/direct/air_vertex.hpp"
#include "armgt/direct/air_quad.hpp"
#include "armgt/direct/bind.hpp"
#include "armgt/direct/tools.hpp"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_direct_images.hpp"
#include "armgt/metal_graphics_pm4.hpp"

#include <algorithm>
#include <bit>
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

// Descriptor reads and the typed extent check use the same mapped prefix.
std::optional<std::uint64_t> DirectDescriptorExtent(const GuestMemoryMap& map, std::uint64_t base) {
    if (base >= direct::kBindingAddressLimit) return std::nullopt;
    const auto limit = std::min<std::uint64_t>(base + (64u << 10), direct::kBindingAddressLimit);
    const auto end = map.MappedAreaEnd(base, limit);
    return end > base ? std::optional{end - base} : std::nullopt;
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
    std::array<std::uint32_t,4> fetch89{};
    direct::BindingReader reader;
    reader.extent = [&](auto, auto, auto, std::uint64_t base) {
        return DirectDescriptorExtent(memory.map, base);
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
        if (vertex_fetch && out.size()==4) std::copy_n(out.begin(),4,fetch89.begin());
        return out.size();
    };
    return metal::ReadStableImageDescriptor(memory.map, retry, issue,
        [&]() -> std::optional<direct::ResolvedResource> {
            direct::BindingError error;
            const auto resolved = direct::ResolveSingleBinding(resource, users, reader,
                {.liverpool_raw_buffers = metal::DirectRawAddressEnabled()}, &error);
            if (!resolved) {
                if (issue) *issue = read_issue ? read_issue : "binding-" + std::to_string(unsigned(error));
                if (issue && vertex_fetch && error==direct::BindingError::BadBuffer && std::getenv("ARMGT_DIRECT_PROBE_SURFACE")) {
                    char detail[146]{};
                    std::snprintf(detail,sizeof(detail)," [fetch89] ctrl=%x alignment=%u nil=%d stride=%x n=%u",fetch89[3],
                        fetch89[0]&3u,!(fetch89[0] || (fetch89[1]&0xffffu)),fetch89[1]>>16,fetch89[2]);
                    *issue+=detail;
                }
                return std::nullopt;
            }
            return resolved;
        }, raced, vertex_fetch || resource.kind == direct::ResourceKind::Image
                      ? users : std::span<const std::uint32_t>{});
}

std::string RejectedImageShape(const direct::ResolvedResource& resolved, const char* label,
                               bool comparison, bool array) {
    // Report shape only, never contents, guest addresses or raw descriptor words.
    const auto& w = resolved.words;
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
    return message;
}

std::optional<direct::ImageView> ImageInterface(
    const MetalShaderInputMemory& memory, std::span<const std::uint32_t> users,
    const direct::Resource& resource, bool comparison, bool array, std::string& issue) {
    const char* label = nullptr;
    const auto options = metal::DirectImageOptions(comparison, &label);
    bool raced = false;
    const auto resolved = ResolveDescriptor(memory, users, resource, &issue, &raced);
    if (!resolved) {
        if (raced) metal::DirectImageFailureScope::ObserveRace(resource,comparison,array,options);
        return std::nullopt;
    }
    const auto result = ResolveMetalDirectImage(*resolved, comparison, array, {}, options);
    if (!result) {
        metal::DirectImageFailureScope::Observe(*resolved,comparison,array,options);
        issue = RejectedImageShape(*resolved, label, comparison, array);
    }
    return result;
}

bool AllowEmptyFetch() {
    static const bool allow = [] {
        const auto* option = std::getenv("ARMGT_DIRECT_VERTEX_EMPTY");
        return option && std::strcmp(option,"1") == 0;
    }();
    return allow;
}

std::optional<std::uint32_t> FetchFormat(const MetalShaderInputMemory& memory,
    std::span<const std::uint32_t> users, std::uint32_t low, std::uint32_t offset, std::string* issue) {
    if (low != 2 || users.size() < 4 || (offset & 3) || offset > 252) return {};
    direct::Resource resource{direct::ResourceKind::Buffer, 4};
    for (unsigned i = 0; i < 4; ++i)
        resource.words[i] = {direct::WordSource::RootWord, offset + i, low};
    const auto resolved = ResolveDescriptor(memory, users, resource, issue, nullptr, true);
    if (!resolved) return {};
    metal::ProbeDirectVertexShape("compile-fetch", *resolved);
    if (AllowEmptyFetch() && direct::air::vertex::EmptyFetch(*resolved)) return 0u;
    if (!resolved->buffer || resolved->dummy || resolved->word_count != 4 || !resolved->words[3]) {
        if (issue) *issue = resolved->dummy ? "dummy" : "shape";
        return {};
    }
    return resolved->words[3];
}

} // namespace

std::vector<metal::DirectFetchFormat> metal::CaptureFetchFormats(const MetalShaderInputMemory& memory,
    std::span<const std::uint32_t> users, std::uint64_t slots) {
    std::vector<DirectFetchFormat> formats;
    if (!slots || std::popcount(slots) > 25) return formats;
    const auto mapping = memory.map.MappingGeneration(), writes = memory.map.RendererWriteSequence();
    formats.reserve(std::popcount(slots));
    for (; slots; slots &= slots - 1) {
        const auto offset = 4u * std::countr_zero(slots);
        const auto control = FetchFormat(memory,users,2,offset,nullptr);
        if (!control) return {};
        formats.push_back({offset,*control});
    }
    if (memory.map.MappingGeneration() != mapping || memory.map.RendererWriteSequence() != writes) return {};
    return formats;
}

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
    if (entry.samples) {
        for (const auto& b : entry.bindings) {
            if (b.resource.kind != direct::ResourceKind::Image) continue;
            const auto resolved = ResolveDescriptor(memory, vs.UserData().first(users), b.resource);
            if (!resolved || !b.image) return false;
            const auto view = ResolveMetalDirectImage(*resolved, b.image->scalar == direct::ImageScalar::Depth,
                                                       false, {}, {.null_images=b.metadata_only});
            if (!view || view->kind != b.image->kind || view->scalar != b.image->scalar ||
                view->IsInactive()!=b.metadata_only || view->inactive!=b.image->inactive ||
                view->null_depth_comparison || view->sparse_depth_status) return false;
        }
    }
    if (!entry.fetch) return true;
    const auto& fetch = *entry.fetch;
    if (fetch.attributes.size() != fetch.bindings.size()) return false;
    const auto n_attrs = fetch.attributes.size();
    if (n_attrs > 1) {
        // Fast path: all fetch V# descriptors come from a single RootWord table.
        // Read the contiguous root span once under a single mapping/write epoch check.
        std::uint32_t common_sgpr = UINT32_MAX;
        std::uint32_t min_word = UINT32_MAX, max_word = 0;
        bool single_root = true;
        for (std::size_t i = 0; i < n_attrs && single_root; ++i) {
            const auto& r = fetch.bindings[i].resource;
            if (r.kind != direct::ResourceKind::Buffer || r.word_count != 4) {
                single_root = false;
                break;
            }
            for (unsigned w = 0; w < 4; ++w) {
                if (r.words[w].source != direct::WordSource::RootWord) {
                    single_root = false;
                    break;
                }
                if (common_sgpr == UINT32_MAX) common_sgpr = r.words[w].root_sgpr;
                else if (r.words[w].root_sgpr != common_sgpr) {
                    single_root = false;
                    break;
                }
                if (r.words[w].value < min_word) min_word = r.words[w].value;
                if (r.words[w].value > max_word) max_word = r.words[w].value;
            }
        }
        if (single_root && common_sgpr < users && users - common_sgpr >= 2 &&
            !(common_sgpr & 1u) && min_word <= max_word &&
            (max_word - min_word) < 256u) {
            const auto user_span = vs.UserData().first(users);
            const auto root_base = std::uint64_t{user_span[common_sgpr]} |
                                   (std::uint64_t{user_span[common_sgpr + 1]} << 32);
            const auto span_off = std::uint64_t{min_word} * 4u;
            const auto span_bytes = std::uint64_t{max_word - min_word + 1u} * 4u;
            if (root_base && !(root_base & 3u) &&
                root_base <= direct::kBindingAddressLimit - span_off - span_bytes) {
                const auto table_addr = root_base + span_off;
                const auto mapping = memory.map.MappingGeneration();
                const auto writes = memory.map.RendererWriteSequence();
                if (memory.map.HasUniqueBacking({table_addr, span_bytes}) &&
                    !memory.map.IsSubresourceGpuWritten(table_addr, span_bytes)) {
                    if (const auto* raw = memory.map.TranslateConst(table_addr, span_bytes)) {
                        std::array<std::uint32_t, 256> table_words;
                        std::memcpy(table_words.data(), raw, span_bytes);
                        direct::BindingReader fast_reader{};
                        fast_reader.batch_adjacent_words = true;
                        fast_reader.extent = [&](auto, direct::ResourceKind kind, auto low, auto address) {
                            if (kind == direct::ResourceKind::RootMemory &&
                                (low != common_sgpr || address != root_base))
                                return std::optional<std::uint64_t>{};
                            return DirectDescriptorExtent(memory.map, address);
                        };
                        fast_reader.read = [&](auto, std::uint32_t low, std::uint64_t address,
                                               std::span<std::uint32_t> out) -> std::size_t {
                            if (low != common_sgpr || address < table_addr || out.size_bytes() > span_bytes ||
                                address - table_addr > span_bytes - out.size_bytes()) return 0;
                            std::memcpy(out.data(),
                                        reinterpret_cast<const std::byte*>(table_words.data()) +
                                            (address - table_addr),
                                        out.size_bytes());
                            return out.size();
                        };
                        const auto resolved = direct::ResolveBindings(fetch.bindings, user_span, fast_reader,
                            {.liverpool_raw_buffers = metal::DirectRawAddressEnabled()});
                        if (resolved && resolved.resources.size() == n_attrs &&
                            memory.map.MappingGeneration() == mapping && memory.map.RendererWriteSequence() == writes) {
                            for (std::size_t i = 0; i < n_attrs; ++i) {
                                const auto& value = resolved.resources[i];
                                const auto& attr = fetch.attributes[i];
                                if (!direct::air::vertex::MatchesFetchControl(attr, value)) {
                                    metal::ProbeDirectVertexShape("specialize", value, attr.control, attr.count);
                                    return false;
                                }
                            }
                            return true;
                        }
                    }
                }
            }
        }
    }
    for (std::size_t i = 0; i < n_attrs; ++i) {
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
    const auto output = metal::DirectVertexOutput(state, link.io.first_vertex_param, link.io.replay_endpoints);
    const auto count = (vs.Resources2() >> 1) & 31u;
    if (!output || !vs.Address() || count > vs.UserData().size() || link.fetch_words > link.fetch.size()) {
        if (std::getenv("ARMGT_DIRECT_PASS_PROBE")) {
            static std::atomic<unsigned> seen155[2]{};
            auto& bucket=seen155[state.color.view==0xa000];
            if(bucket.fetch_add(1,std::memory_order_relaxed)<45) {
                const auto& v=state.viewport;
                if (const auto clip=state.shaders.clipper_control & 0x3fu) {
                    unsigned provided=0, nonzero=0;
                    for (unsigned i=0;i<6;++i) if (clip & (1u<<i)) {
                        if ((state.user_clip_plane_written >> (4*i) & 15u)==15u) provided |= 1u<<i;
                        for (unsigned c=0;c<4;++c)
                            if (state.user_clip_plane_words[4*i+c]&0x7fffffffu) nonzero |= 1u<<i;
                    }
                    std::fprintf(stderr,"[armgt-direct-user-clip] words=%zu active=%x vsout=%x coefficients=%x nonzero=%x\n",
                        words.size(),clip,state.shaders.vs_output_control,provided,nonzero);
                }
                std::fprintf(stderr,"[vp155] v=%x/%x p=%x n=%zu b=%x view=%x ctrl=%x clip=%x xy=%a/%a/%a/%a z=%a/%a prog=%d geom=%x stream=%x prim=%x output=%d count=%u\n",
                  vs.Resources1(),vs.Resources2(),state.Program(MetalGuestGraphicsStage::Ps).Resources1(),words.size(),state.color.info,state.color.view,
                  v.control,state.shaders.clipper_control,v.xscale,v.xoffset,v.yscale,v.yoffset,v.zscale,v.zoffset,int(v.programmed),
                  state.stage_enable,state.geometry.streamout_config,state.primitive,int(bool(output)),count);
            }
        }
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
    const auto* plain_array = std::getenv("ARMGT_DIRECT_VS_PLAIN_ARRAY_ADDRESS");
    input.allow_plain_array_address = !plain_array || std::strcmp(plain_array,"0") != 0;
    const auto* empty_image = std::getenv("ARMGT_DIRECT_VS_EMPTY_IMAGE");
    input.allow_empty_image = empty_image && std::strcmp(empty_image,"1") == 0;
    const auto* paired = std::getenv("ARMGT_DIRECT_VERTEX_PAIRED");
    if (input.guarded_parameters && !pixel_words.empty() && paired && std::strcmp(paired, "1") == 0) {
        input.pixel_code = pixel_words;
        input.pixel_io = &link.io;
        input.pixel_users = (state.Program(MetalGuestGraphicsStage::Ps).Resources2() >> 1) & 31u;
    }
    // Only format controls enter AIR. The live binding checks resolve the
    // same provenance again, including the descriptor length and stride.
    std::string vertex_issue;
    input.image_view = [&](const direct::Resource& r, bool comparison) -> std::optional<direct::ImageView> {
        const auto resolved = ResolveDescriptor(memory, vs.UserData().first(count), r, &vertex_issue);
        if (!resolved) return {};
        const char* label = nullptr;
        const auto view = ResolveMetalDirectImage(*resolved, comparison, false, {},
                                                   {.null_images=input.allow_empty_image, .rejection = &label});
        if (!view) vertex_issue = RejectedImageShape(*resolved, label, comparison, false);
        return view;
    };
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
    input.fetch.empty_fetch = AllowEmptyFetch();
    input.fetch.control = [&](std::uint32_t low, std::uint32_t offset) -> std::optional<std::uint32_t> {
        if (const auto captured = metal::DirectImageFailureScope::CapturedFetch(low,offset))
            return captured;
        return FetchFormat(memory,vs.UserData().first(count),low,offset,&vertex_issue);
    };
    auto module = direct::air::BuildVertex(words, input);
    if (!module || module.entry.name != direct::air::kVertexEntry) {
        if (module.entry.reason == "Unresolved vertex descriptor format")
            metal::DirectImageFailureScope::ObserveFetch(input.fetch.words);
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
        if (b.resource.kind == direct::ResourceKind::Image || b.resource.kind == direct::ResourceKind::Sampler) {
            const bool image = b.resource.kind == direct::ResourceKind::Image;
            if (!entry->samples || b.image.has_value() != image ||
                (image && b.image->IsInactive()!=b.metadata_only) ||
                b.slot >= (image ? 128u : 16u)) {
                error = "Invalid Direct vertex sample";
                return false;
            }
            if (!b.metadata_only)
                stage.resources.push_back({image ? Kind::Texture : Kind::Sampler, 0, i, b.slot, std::nullopt, 1});
            continue;
        }
        if (b.slot != i + 1 || b.image || b.metadata_only ||
            (b.resource.kind != direct::ResourceKind::Buffer &&
             (b.resource.kind != direct::ResourceKind::RootMemory || b.resource.dynamic))) {
            error = "Invalid Direct vertex buffer";
            return false;
        }
        stage.resources.push_back({Kind::StorageBuffer, 0, i, b.slot, std::nullopt, 1});
    }
    if (entry->quad_domain) {
        if (entry->bindings.size() >= direct::air::kQuadRows || entry->samples || entry->fetch) {
            error = "Unsupported quad domain interface";
            return false;
        }
        stage.resources.push_back({Kind::StorageBuffer, 0, MetalDirectFragment::kQuadRowsBinding,
                                   direct::air::kQuadRows, std::nullopt, 1});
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
    static const bool deferred_merges = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_DEFERRED_MERGES");
        return !flag || std::strcmp(flag, "0") != 0;
    }();
    input.deferred_merges = deferred_merges;
    input.prove_root_alias = metal::DirectRootAliasEnabled();
    input.indexed_r32_float = true;
    input.vgprs = 4 * (1 + (ps.Resources1() & 63));
    input.sgprs = std::min(104u, 8 * (1 + ((ps.Resources1() >> 6) & 15)));
    input.user_sgprs = (ps.Resources2() >> 1) & 31;
    input.extra_lds_bytes = ((ps.Resources2() >> 8) & 255u) * 512u;
    if (input.user_sgprs > ps.UserData().size()) return std::nullopt;
    std::string image_issue;
    if (inputs.memory) {
        input.resolve_image = [&](const direct::Resource& resource, bool comparison, bool array)
            -> std::optional<direct::ImageView> {
            // Compilation only. MatchMetalDirectImages must always read the live draw.
            if (const auto captured = metal::DirectImageFailureScope::Captured(resource, comparison, array))
                return captured;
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
            std::span<const std::uint32_t> fetch;
            if (inputs.link && inputs.link->fetch_words <= inputs.link->fetch.size())
                fetch = std::span(inputs.link->fetch).first(inputs.link->fetch_words);
            metal::DirectImageFailureScope::ObserveTable(words,request.state.user_sgprs,fetch);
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

id<MTLFunction> LoadMetalDirectQuadKernel(id<MTLDevice> device, const MetalDirectAir& air,
                                             std::string& error) {
    if (!air.vertex || air.entry_point != air.vertex->name ||
        (air.entry_point != direct::air::kQuadLocalEntry && air.entry_point != direct::air::kQuadHullEntry)) {
        error = "Invalid Direct quad kernel";
        return nil;
    }
    auto library = DirectLibrary(device, air.ir, direct::ToolLimits{}.max_library_bytes, "kernel", error);
    if (!library) return nil;
    auto function = [library newFunctionWithName:[NSString stringWithUTF8String:air.entry_point.c_str()]];
    if (!function || function.functionType != MTLFunctionTypeKernel || function.device != device) {
        error = "Missing Direct quad kernel";
        return nil;
    }
    return function;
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
