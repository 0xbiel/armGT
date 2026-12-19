#include "metal_direct_columns.h"
#include "metal_direct_quad.h"
#include "metal_direct_mesh.h"
#include <armgt/direct/buffer.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>

namespace armgt::metal {
namespace {
using U = std::uint32_t;
using Words = std::span<const U>;
using Stage = MetalGuestGraphicsStage;
using Kernel = MetalDirectQuadPrograms::Kernel;
using Groups = direct::QuadGroups;
using namespace direct::air;

std::optional<Groups> Plan(const MetalShaderInputMemory& memory, const MetalGuestDraw& draw,
                           Words hs, Words ds) {
    const auto& s = draw.state;
    const auto layout = ReadDirectQuadLayout(memory, s, hs, ds);
    if (!layout) return {};
    return Groups::Plan(*layout, s.ls_hs_config, draw.count, Groups::row_bytes,
                        (s.Program(Stage::Ls).Resources2() >> 8) * 1024);
}

VertexState Registers(const MetalGuestGraphicsProgram& live) {
    VertexState input{};
    input.user_sgprs = (live.Resources2() >> 1) & 31u;
    input.vgprs = 4 * (1 + (live.Resources1() & 63u));
    input.sgprs = std::min(104u, 8 * (1 + ((live.Resources1() >> 6) & 15u)));
    input.vgpr_comp_count = (live.Resources1() >> 24) & 3u;
    return input;
}

bool CompileSurface(id<MTLDevice> device, const std::string& code, MetalDirectQuadPrograms& kernels) {
    NSError* error = nil;
    MTLCompileOptions* options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
    else options.fastMathEnabled = NO;
    auto source = [[NSString alloc] initWithBytes:code.data() length:code.size() encoding:NSUTF8StringEncoding];
    id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
    auto function = [library newFunctionWithName:@"indexed_surface"];
    MTLComputePipelineReflection* reflection = nil;
    if (function) kernels.indexed = [device newComputePipelineStateWithFunction:function
        options:MTLPipelineOptionBindingInfo reflection:&reflection error:&error];
    if (!kernels.indexed || kernels.indexed.maxTotalThreadsPerThreadgroup < 4 ||
        kernels.indexed.threadExecutionWidth < 4 || !reflection) {
        TraceDirectQuad("surface-compile", error.localizedDescription.UTF8String ?: "missing bindings");
        return false;
    }
    U mask = 0;
    for (id<MTLBinding> arg in reflection.bindings) {
        if (!arg.isArgument || !arg.isUsed) continue;
        const bool input = arg.access == MTLBindingAccessReadOnly;
        if (arg.type == MTLBindingTypeTexture && input && !arg.index) mask |= 1;
        else if (arg.type == MTLBindingTypeBuffer && input && !arg.index) mask |= 2;
        else if (arg.type == MTLBindingTypeBuffer && !input && arg.index == kQuadRows) mask |= 4;
        else if (arg.type == MTLBindingTypeBuffer && !input && arg.index == kQuadFactors) mask |= 8;
        else return false;
    }
    return mask == 15;
}

bool CompileKernel(id<MTLDevice> device, const MetalDirectAir& air, Kernel& kernel, bool hull) {
    using Kind = MetalTessellationResourceKind;
    if (!air.vertex || air.entry_point != (hull ? kQuadHullEntry : kQuadLocalEntry) ||
        air.vertex->bindings.size() >= kQuadRows || !air.vertex->uses_parameters ||
        air.vertex->samples || air.vertex->quad_domain || bool(air.vertex->fetch) == hull)
        return false;
    kernel.entry = air.vertex;
    kernel.slots.push_back({Kind::UniformBuffer, 0, MetalDirectFragment::kParametersBinding, 0, {}, 1});
    for (U i = 0; i < kernel.entry->bindings.size(); ++i)
        kernel.slots.push_back({Kind::StorageBuffer, 0, i, i+1, {}, 1});
    if (!DirectVertexShape(*kernel.entry, kernel.slots)) return false;
    std::string error;
    auto function = LoadMetalDirectQuadKernel(device, air, error);
    if (!function) {
        TraceDirectQuad("kernel", error);
        return false;
    }
    MTLComputePipelineReflection* reflection = nil;
    NSError* failure = nil;
    kernel.pipeline = [device newComputePipelineStateWithFunction:function
        options:MTLPipelineOptionBindingInfo reflection:&reflection error:&failure];
    if (!kernel.pipeline || !reflection) {
        TraceDirectQuad("pipeline", failure.localizedDescription.UTF8String ?: "missing reflection");
        return false;
    }
    bool rows = false, factors = false;
    for (id<MTLBinding> arg in reflection.bindings) {
        if (!arg.isArgument || !arg.isUsed) continue;
        if (arg.type != MTLBindingTypeBuffer) return false;
        if (arg.index == kQuadRows) {
            if (rows || (arg.access == MTLBindingAccessReadOnly) != hull) return false;
            rows = true;
        } else if (arg.index == kQuadFactors) {
            if (!hull || factors || arg.access == MTLBindingAccessReadOnly) return false;
            factors = true;
        } else if (arg.index >= kernel.slots.size() || arg.access != MTLBindingAccessReadOnly) {
            return false;
        }
    }
    return rows && factors == hull;
}
} // namespace

void TraceDirectQuad(const char* stage, const std::string& detail) {
    if (!TraceDirect()) return;
    static std::atomic<unsigned> events{}, successes{}, surfaces{}, indexed{};
    const auto name = std::string_view(stage);
    const auto id = (name == "encoded" ? successes : name == "encoded-surface" ? indexed :
                     name.starts_with("surface-") ? surfaces : events)
                         .fetch_add(1, std::memory_order_relaxed);
    if (id < 40 || (!(id % 32768) && id < 64 * 32768))
        std::fprintf(stderr, "[armgt-direct-quad] stage=%s detail=%.160s\n", stage, detail.c_str());
}

std::size_t DirectQuadSource::OwnedBytes() const {
    const auto size = [](const MetalDirectAir& air) {
        const auto& e = *air.vertex;
        const auto bytes = [](const auto& v) { return v.capacity() * sizeof(v[0]); };
        return sizeof(e) + air.ir.capacity() + air.entry_point.capacity() + e.name.capacity() +
            e.reason.capacity() + bytes(e.bindings) + bytes(e.buffer_controls) +
            (e.fetch ? bytes(e.fetch->bindings) + bytes(e.fetch->attributes) : 0u);
    };
    return sizeof(*stages) + (indexed.empty() ? size(local) + size(hull) : indexed.capacity()) + sizeof(U) *
        (stages->ls.gcn.size() + stages->hs.gcn.size() + fetch.capacity() + controls.capacity());
}

std::optional<MetalDirectAir> CaptureDirectQuad(const MetalShaderInputMemory& memory,
        const MetalGuestDraw& draw, Words ds, const DirectLink& link, DirectQuadSource& source,
        std::string& error) {
    if (!DirectQuadCandidate(draw) || link.io.triplet || link.fetch_words || link.io.first_vertex_param)
        return {};
    const auto& s = draw.state;
    const auto read = [&](Stage stage, MetalVerifiedShaderProgram& out) {
        const auto& live = s.Program(stage);
        if (!live.Address()) return false;
        auto shader = ReadMetalGuestShader(memory, live.Address(), kMaxMetalGraphicsShaderWords);
        if (!shader) return false;
        out.gcn = MetalShaderWords(std::move(shader->code));
        out.orb_hash = shader->hash;
        out.resources1 = live.Resources1();
        out.resources2 = live.Resources2();
        out.spec_reg_mask = 0;
        return true;
    };
    source.stages = std::make_shared<MetalDirectQuadStages>();
    auto& stages = *source.stages;
    if (!read(Stage::Ls, stages.ls) || !read(Stage::Hs, stages.hs)) {
        error = "Missing Direct quad shader";
        return {};
    }
    const auto mesh = direct::IndexedMesh::ForDomain(s.ls_hs_config,ds);
    const bool indexed = DirectIndexedSurface(s);
    const auto group = indexed ? std::optional<Groups>{} : Plan(memory, draw, stages.hs.gcn.Get(), ds);
    const auto output = DirectVertexOutput(DirectQuadRaster(draw).state);
    source.fetch = DirectLocalFetchCode(memory, s, stages.ls.gcn.Get(), &source.controls);
    if (!output || (indexed ? (!ReadDirectQuadLayout(memory, s, stages.hs.gcn.Get(), ds) ||
            !(mesh ? surface::MeshLocal(*mesh,stages.ls.gcn.Get(),source.fetch,source.controls,stages.hs.gcn.Get()) :
                     surface::IndexedLocal(stages.ls.gcn.Get(),source.fetch,source.controls))) :
            (!group || source.fetch.size() != 14 || source.controls.size() != 3))) {
        error = !output ? "output" : indexed ? "indexed layout or fetch" : !group ? "layout" : "fetch";
        return {};
    }
    const auto prepare = [&](VertexModule module, MetalDirectAir& air) {
        if (!module) {
            error = std::to_string(module.entry.error_pc) + " " + module.entry.reason;
            return false;
        }
        if (const auto* why = DirectVertexStaticError(module.entry)) {
            error = why;
            return false;
        }
        air.ir = std::move(module.ir);
        air.entry_point = module.entry.name;
        air.vertex = std::make_shared<const VertexEntry>(std::move(module.entry));
        return true;
    };
    const vertex::VertexFetchState fetch{source.fetch, [&](U root,U offset) -> std::optional<U> {
        if (root != 2 || offset % 4 || offset/4 >= source.controls.size()) return {};
        return source.controls[offset/4];
    }};
    auto domain = Registers(s.Program(Stage::Vs));
    domain.output = *output;
    auto hull = Registers(s.Program(Stage::Hs));
    MetalDirectAir native;
    if (indexed) {
        U pc{};
        source.indexed_config = s.ls_hs_config;
        if (mesh) {
            // Validate every DS read against the exact set of HS row writes.
            auto reads = direct::PlanQuadAccess(ds,direct::QuadStage::IndexedDomain,
                {0,mesh->capacity,mesh->capacity},error,mesh->config);
            if (!reads) return {};
            source.indexed = surface::MeshHull(*mesh).Build(stages.hs.gcn.Get(), *reads, pc);
        } else source.indexed = surface::Hull{}.Build(stages.hs.gcn.Get(), pc);
        if (source.indexed.empty()) {
            error = "indexed HS instruction " + std::to_string(pc);
            return {};
        }
        if (!mesh) domain.buffer_control = [](const direct::Resource& r) -> std::optional<U> {
            if (r.words[0].root_sgpr == 2 && r.words[0].value == 28) return 0x20055facu;
            return {};
        };
        if (!prepare(BuildIndexedDomain(ds, domain, s.ls_hs_config), native) || !native.vertex->quad_domain ||
            !VerifyDirectVertexOutput(link, native.vertex->output, error)) return {};
        return native;
    }
    if (!prepare(BuildQuadLocal(stages.ls.gcn.Get(), stages.ls.resources1, stages.ls.resources2,
                                fetch), source.local) ||
        !prepare(BuildQuadStage(stages.hs.gcn.Get(), hull, direct::QuadStage::Hull, *group), source.hull) ||
        !prepare(BuildQuadStage(ds, domain, direct::QuadStage::Domain, *group), native) ||
        !native.vertex->quad_domain || !VerifyDirectVertexOutput(link, native.vertex->output, error)) return {};
    return native;
}

bool CompileDirectQuad(id<MTLDevice> device, DirectQuadSource& source) {
    auto programs = std::make_shared<MetalDirectQuadPrograms>();
    if (!source.indexed.empty()) {
        const auto mesh = direct::IndexedMesh::ForHull(source.indexed_config,source.stages->hs.gcn.Get());
        if (!mesh && source.indexed_config != direct::IndexedQuad::config) return false;
        programs->config = source.indexed_config;
        programs->points = mesh ? mesh->points : direct::IndexedQuad::points;
        programs->patch_bytes = mesh ? mesh->PatchBytes() : direct::IndexedQuad::patch_bytes;
        if (!CompileSurface(device,source.indexed,*programs)) return false;
    } else if (!CompileKernel(device, source.local, programs->local, false) ||
        !CompileKernel(device, source.hull, programs->hull, true)) {
        TraceDirectQuad(programs->local.pipeline ? "hull-interface" : "local-interface");
        return false;
    }
    programs->fetch = std::move(source.fetch);
    programs->controls = std::move(source.controls);
    source.stages->programs = std::move(programs);
    TraceDirectQuad(source.stages->programs->indexed ? "surface-compiled" : "compiled");
    return true;
}

bool MatchDirectQuad(const MetalShaderInputMemory& memory, const MetalGuestDraw& draw,
                     const MetalVerifiedRasterPrograms& verified) {
    if (!verified.direct_quad || !verified.direct_quad->programs || !DirectQuadCandidate(draw) ||
        !verified.matches_context || !verified.matches_context(draw.state)) return false;
    const auto& stages = *verified.direct_quad;
    if (stages.programs->indexed) {
        if (draw.state.ls_hs_config != stages.programs->config ||
            !ReadDirectQuadLayout(memory,draw.state,stages.hs.gcn.Get(),verified.vertex.program.gcn.Get()))
            return false;
    } else if (!Plan(memory, draw, stages.hs.gcn.Get(), verified.vertex.program.gcn.Get())) return false;
    std::vector<U> controls;
    const auto fetch = DirectLocalFetchCode(memory, draw.state, stages.ls.gcn.Get(), &controls);
    return fetch == stages.programs->fetch && controls == stages.programs->controls;
}

// Gather just the columns consumed by the proven LS/HS pair. All guest
// reads happen before encoding and remain subject to the raster epoch,
// pending-writer, backing and byte-budget checks used by ordinary VS data.
const char* DirectQuadCommands::CaptureSurface(const MetalShaderInputMemory& mem, const MetalGuestDraw& draw,
        std::span<const std::uint32_t> hull_code, DirectBufferBudget& budget,
        const std::function<bool(GuestMemoryRange)>& ready,
        const std::function<std::optional<MetalTessellationBuffer>(std::size_t)>& allocate) {
    DirectSurfaceBudget packet{budget};
    using Address = std::uint64_t;
    using Input = surface::Input;
    using Layout = direct::IndexedQuad;
    constexpr Address limit = Address{1} << 40;
    const auto& state = draw.state;
    const auto& ls = state.Program(Stage::Ls);
    const auto& hs = state.Program(Stage::Hs);
    const auto mesh = direct::IndexedMesh::ForHull(state.ls_hs_config,hull_code);
    const U points = mesh ? mesh->points : Layout::points;
    const U base_patch = mesh ? 0u : hs.UserData()[6];
    if (!mem.HasReader() || !draw.ExplicitlyIndexed() || !patches || patches > Layout::limit ||
        (!mesh && state.ls_hs_config != Layout::config) || patches * points != draw.count ||
        (mesh && hs.UserData()[6])) return "surface-context";
    auto& out = hull.upload;
    out.mapping = mem.map.MappingGeneration();
    out.writes = mem.map.RendererWriteSequence();
    const auto check = [&](Address base, Address size) {
        const GuestMemoryRange range{base,size};
        return base && base < limit && size && size <= limit-base && out.Stable(mem.map) &&
               mem.map.HasUniqueBacking(range) && !mem.map.IsSubresourceGpuWritten(base,size) && ready(range);
    };
    const auto read = [&](Address base, std::span<std::byte> bytes) {
        if (!out.Stable(mem.map) || !packet.Read(bytes.size()) || !mem.Read(base,bytes)) return false;
        out.reads.push_back({base,bytes.size()});
        return out.Stable(mem.map);
    };
    const auto copy = [&](Address base, std::span<std::byte> bytes) {
        return check(base,bytes.size()) && read(base,bytes);
    };
    const auto root = [](Words sg, U low) { return sg[low] | (Address{sg[low+1]} << 32); };
    const auto common = root(hs.UserData(),0), table = root(hs.UserData(),2);
    const auto constants = root(hs.UserData(),4), local_root = root(ls.UserData(),2);
    for (auto base : {common,table,constants,local_root})
        if (!base || (base & 3) || base >= limit) return "surface-root";
    const auto buffer = [&](Address base, U stride, U control) -> std::optional<direct::BufferBinding> {
        std::array<U,4> words{};
        if (!copy(base, std::as_writable_bytes(std::span(words))) || words[3] != control) return {};
        auto b = direct::DecodeBuffer(words);
        if (!b || b->unbound || !b->byte_length || b->stride != stride || !b->num_records ||
            Address{b->num_records} * stride != b->byte_length) return {};
        return b;
    };
    const bool tail_tangent = mesh && direct::IndexedMesh::TailTangent(mesh->config,hull_code);
    const bool local_zw = mesh && direct::IndexedMesh::LocalZW(mesh->config,hull_code);
    const U local_stride = local_zw ? 28 : mesh ? mesh->local_stride - 4 : 12;
    const auto positions = buffer(local_root+(mesh ? 16 : 0),local_stride,0x2006f3ac);
    const U column_count = mesh ? (mesh->Extra() ? 5 : 4) : 6;
    const U physical_columns = column_count + (tail_tangent ? 1u : 0u);
    const U corner_stride = mesh ? (physical_columns == 5 ? 28 : 24) : 44;
    const auto ranges = buffer(table + 16 * physical_columns,4,0x2002c22c);
    const auto roots = surface::CommonTable::For(state.ls_hs_config,hull_code);
    if (!roots) return "surface-common-table";
    const auto& params = *roots;
    const auto weights = buffer(common+params.weights*4,24,0x20027204);
    const bool scalar_matrix = mesh && mesh->Eight();
    const auto matrices = [&]() -> std::optional<direct::BufferBinding> {
        const Address at=common+params.matrices*4;
        if (!scalar_matrix) return buffer(at,32,0x20027204);
        std::array<U,4> words{};
        if (!copy(at,std::as_writable_bytes(std::span(words)))) return {};
        auto raw=direct::DecodeBuffer(words);
        if (!raw || raw->unbound || raw->byte_length<64) return {};
        return raw;
    }();
    if (!positions || !ranges || base_patch > ranges->num_records ||
        ranges->num_records - base_patch < patches ||
        Address{base_patch} * 4 > limit - ranges->address || !weights || !matrices)
        return "surface-descriptor";
    const U matrix_rows = scalar_matrix ? 2 : matrices->num_records;
    const auto vertices = positions->num_records;
    const auto corners = mesh ? buffer(table,corner_stride,0x20008204) : std::nullopt;
    if (mesh && !corners) return "surface-corners";
    Input input;
    const auto storage = [&](std::size_t words) -> std::span<U> {
        const auto size = words*sizeof(U);
        if (!packet.Allocate(size)) return {};
        const auto data = allocate(size);
        if (!data || !data->buffer.contents || data->length != size || data->offset % 256 ||
            data->offset > data->buffer.length || size > data->buffer.length-data->offset) return {};
        surface = *data;
        return {static_cast<U*>(surface.buffer.contents)+surface.offset/sizeof(U),words};
    };
    if (!input.Plan(vertices,weights->num_records,matrix_rows,patches,
                    state.ls_hs_config,mesh ? corners->num_records : 0,hull_code,storage))
        return "surface-size";
    auto& d = input.words;
    d[Input::BasePatch] = base_patch;
    const auto data = [&](U start,U count) {
        return std::as_writable_bytes(std::span(d).subspan(start,count));
    };
    if (params.auxiliary) {
        // BUFFER_LOAD_DWORD uses a 16-byte record stride, not a packed array.
        const auto table8 = buffer(common + params.auxiliary*4,16,0x20027204u);
        DirectSurfaceColumns aux(d);
        if (!table8 || table8->num_records != 8 || !aux.Add(*table8,Input::aux,1,0,4) || !aux.Gather(check,read))
            return "surface-auxiliary";
    }
    if (mesh) {
        const U stride = mesh->local_stride/4;
        const auto attr = buffer(local_root,local_stride,stride==6 && !local_zw ? 0x2005f22c : 0x20077fac);
        DirectSurfaceColumns local_fields(d);
        if (!attr || attr->num_records != vertices ||
            !local_fields.Add(*attr,d[Input::Positions],stride,0,(stride-4)*4,local_zw ? 8u : 0u) ||
            !local_fields.Add(*positions,d[Input::Positions],stride,stride-4,12) ||
            !local_fields.Gather(check,read)) return "mesh-local";
        for (U k=0;k<vertices;++k) d[d[Input::Positions]+stride*k+stride-1]=k;
    } else if (!copy(positions->address,data(d[Input::Positions],vertices*3))) return "surface-positions";
    if (!copy(ranges->address + Address{base_patch} * 4, data(d[Input::Ranges],patches)) ||
        !copy(weights->address, data(d[Input::Weights],weights->num_records * 6)) ||
        !copy(matrices->address, data(d[Input::Matrices],matrix_rows * 8)))
        return "surface-payload";
    std::vector<std::uint16_t> indices(draw.count);
    if (!copy(draw.indices->address, std::as_writable_bytes(std::span(indices)))) return "surface-indices";
    std::copy(indices.begin(), indices.end(), d.begin()+d[Input::Indices]);
    if (!input.Valid(state.ls_hs_config,hull_code)) {
        for(U j=0;j<draw.count;++j) if(d[d[Input::Indices]+j]>=vertices) return "surface-index-range";
        for(U j=0;j<patches;++j) {
            auto packed=d[d[Input::Ranges]+j],first=packed & 65535,count=packed>>16;
            if(!count||count>Input::max_neighbors||first+4*count>d[Input::WeightCount]){
                TraceDirectQuad("surface-count",std::to_string(first)+"/"+std::to_string(count)+"/"+std::to_string(d[Input::WeightCount]));
                return "surface-metadata-range";
            }
            for(U k=first;k<first+4*count;++k) if (auto q=d[d[Input::Weights]+6*k];q>=points) {
                TraceDirectQuad("surface-point",std::to_string(q));
                return "surface-point-range";
            }
        }
        return "surface-gather";
    }

    // Different views into the same interleaved rows may have unaligned
    // starts. Copy no padding after the final row and never alias as float.
    struct Column { U control, slot, width; };
    static constexpr Column columns[] = {
        {0x20077fac, 0,16}, {0x20008204,4,1}, {0x20067fac,5,8},
        {0x20027204, 7, 4}, {0x20051fac,8,4}, {0x20051fac,9,4}
    };
    static constexpr Column mesh_columns[] = {
        {0x20008204,0,1}, {0x20067fac,1,8}, {0x20027204,3,4}, {0x20051fac,4,4}, {0x20051fac,5,4}
    };
    DirectSurfaceColumns attributes(d);
    const auto fields = mesh ? std::span<const Column>(mesh_columns,column_count) : std::span<const Column>(columns);
    for (U j=0;j<fields.size();++j) {
        const auto [fmt,slot,width]=scalar_matrix && j==2 ? Column{0x20051fac,3,4} : fields[j];
        const U source = tail_tangent && j==3 ? 4 : j;
        const auto col = mesh && !j ? corners : buffer(table+16*source,corner_stride,fmt);
        if (!col || col->num_records != d[Input::AttributeCount]) return "surface-column";
        if (!attributes.Add(*col,d[Input::Attributes],mesh ? mesh->AttributeWords() : Input::attribute_words,
                    slot,width)) return "surface-attributes";
    }

    if (!attributes.Gather(check,read)) return "surface-attributes";

    for (const auto [i,n] : params.uniforms)
        if (n && !copy(common+4*i, data(Input::common+i,n))) return "surface-uniforms";
    if (!copy(constants, data(Input::draw,1)) || !copy(constants+20*4, data(Input::draw+20,32)))
        return "surface-constants";

    // The HS makes an explicit integer tap of an R32F mip. Let the normal
    // image path own the T# validation, mip residency and producer pinning.
    auto& bind = image.bindings.emplace_back();
    auto& resource = bind.resource;
    resource.kind = direct::ResourceKind::Image;
    resource.word_count = 8;
    const U image_word = params.pyramid;
    const Address image_end = common + 4*(image_word+8);
    for (U j = 0; j < 8; ++j)
        resource.words[j] = {direct::WordSource::RootWord,image_word+j,0};
    bind.image = direct::ImageView{direct::ImageKind::D2, direct::ImageScalar::Float};
    direct::ImageInstruction tap{};
    tap.opcode = 1; // IMAGE_LOAD_MIP
    tap.dmask = 1;
    image.images.push_back({0,direct::kNoResource,tap});
    direct::BindingReader reader;
    reader.extent = [&](U index, direct::ResourceKind kind, U low, Address base) -> std::optional<Address> {
        if (index || kind != direct::ResourceKind::RootMemory || low || base != common ||
            image_end > limit) return {};
        const auto end = mem.map.MappedAreaEnd(base, image_end);
        return end > base ? end-base : 0;
    };
    reader.read = [&](U index, U low, Address base, std::span<U> words) -> std::size_t {
        if (index || low || base < common + image_word*4 || base > image_end ||
            words.size_bytes() > image_end-base) return 0;
        return copy(base,std::as_writable_bytes(words)) ? words.size() : 0;
    };
    auto plan = direct::ResolveBindings(image.bindings,hs.UserData().first(13),reader);
    if (!plan || plan.resources.size() != 1 || plan.resources[0].word_count != 8) {
        TraceDirectQuad("surface-image-plan",std::to_string(U(plan.error)));
        return "surface-image";
    }
    const auto& t = plan.resources[0].words;
    if ((t[3] >> 28) != 9 || ((t[1] >> 20) & 63) != 4 || ((t[1] >> 26) & 15) != 7)
        return "surface-format";
    d[Input::common+image_word+2] = t[2];
    out.plan = std::move(plan);
    if (!out.Stable(mem.map)) return "surface-stale";
    return nullptr;
}

bool DirectQuadCommands::Encode(id<MTLCommandBuffer> commands, const MetalDirectQuadPrograms& kernels) const {
    if (!commands || !rows.buffer || !factors.buffer || !patches || patches > 4096 ||
        rows.length < patches * Groups::patch_bytes ||
        factors.length < patches * sizeof(MTLQuadTessellationFactorsHalf) ||
        local.buffers.size() != kernels.local.slots.size() ||
        hull.buffers.size() != kernels.hull.slots.size()) return false;
    if (kernels.indexed && (!surface.buffer || !surface.length || hierarchy.textureType != MTLTextureType2D ||
        hierarchy.pixelFormat != MTLPixelFormatR32Float || rows.length < patches * kernels.patch_bytes))
        return false;
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    if (!encoder) return false;
    if (kernels.indexed) {
        [encoder setComputePipelineState:kernels.indexed];
        [encoder setBuffer:surface.buffer offset:surface.offset atIndex:0];
        [encoder setBuffer:rows.buffer offset:rows.offset atIndex:kQuadRows];
        [encoder setBuffer:factors.buffer offset:factors.offset atIndex:kQuadFactors];
        [encoder setTexture:hierarchy atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(patches,1,1) threadsPerThreadgroup:MTLSizeMake(4,1,1)];
        [encoder endEncoding];
        return true;
    }
    const auto run = [&](const Kernel& kernel, const Inputs& inputs, NSUInteger count) {
        [encoder setComputePipelineState:kernel.pipeline];
        for (std::size_t i = 0; i < inputs.buffers.size(); ++i) {
            const auto& b = inputs.buffers[i];
            [encoder setBuffer:b.buffer offset:b.offset atIndex:kernel.slots[i].metal_index];
        }
        [encoder setBuffer:rows.buffer offset:rows.offset atIndex:kQuadRows];
        const NSUInteger width = std::min(count,kernel.pipeline.threadExecutionWidth);
        [encoder dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
    };
    run(kernels.local, local, patches * Groups::points);
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [encoder setBuffer:factors.buffer offset:factors.offset atIndex:kQuadFactors];
    run(kernels.hull, hull, patches);
    [encoder endEncoding];
    return true;
}
} // namespace armgt::metal

