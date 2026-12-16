#include "metal_direct_geometry.h"
#include "metal_direct_geometry_fixture.hpp"
#include "test_check.hpp"

#include <bit>
#include <filesystem>
#include <limits>
#include <unistd.h>

namespace {
using namespace armgt;
using namespace armgt::metal;
using namespace armgt::test::geometry;
using Address = std::uint64_t;
using Stage = MetalGuestGraphicsStage;
using Row = MetalTessellationResourceKind;
constexpr Address base = 0x200000000ull;
constexpr U Bits(float x) { return std::bit_cast<U>(x); }

MetalGuestDraw Line(bool wide = false) {
    MetalGuestDraw d{};
    d.count = d.initiator = 2;
    auto& s = d.state;
    s.stage_enable = 0xb0;
    s.primitive = 2;
    s.geometry = {0x180003,2,16,20,40,0,0};
    s.shaders.vs_output_control = 0x1240000;
    s.shaders.num_interp = 3;
    s.shaders.ps_inputs = {0,1,2};
    s.programs[U(Stage::Es)].words = {1,0,0x32c0043,12,0,2,512,2};
    s.programs[U(Stage::Gs)].words = {2,0,0x2c0114,12,2048,2|(16u<<16),16,float4};
    s.programs[U(Stage::Vs)].words = {3,0,0x32c0084,4,1024,2};
    s.programs[U(Stage::Ps)].words = {4,0,0x2c00c4,32,5,6};
    if (wide) {
        s.geometry = {0x180003,2,16,24,40,0,0};
        s.shaders.num_interp = 4;
        s.shaders.ps_inputs[3] = 3;
        s.programs[U(Stage::Gs)].words[2] = 0x2c015f;
        s.programs[U(Stage::Gs)].words[6] = 17;
        s.programs[U(Stage::Vs)].words[2] = 0x32c0085;
    }
    return d;
}

void RejectPrograms() {
    const Programs original;
    const auto bad = [&](const auto& mutate) {
        auto d = Line();
        auto p = original;
        mutate(d,p);
        std::string error;
        ARMGT_CHECK(!BuildDirectGeometry(d,p.es,p.gs,p.vs,error) && !error.empty());
    };
    bad([](auto& d, auto&) { d.state.geometry.max_output_vertices = 41; });
    bad([](auto& d, auto&) { d.state.geometry.streamout_config = 1; });
    bad([](auto& d, auto&) { d.state.index_offset = UINT32_MAX; });
    bad([](auto& d, auto&) { d.indices = MetalIndexBuffer{base,2}; });
    bad([](auto& d, auto&) { d.first_instance = 1; });
    bad([](auto& d, auto&) { d.state.shaders.ps_inputs[1] |= 1024; });
    bad([](auto&, auto& p) { p.es[2] |= 2; });
    bad([](auto&, auto& p) { p.es[6] = p.es[4]; });
    bad([](auto&, auto& p) { p.gs[p.jump] = 0xbf86ffff; });
    bad([](auto&, auto& p) { p.gs[p.jump] = 0xbf860002; });
    bad([](auto&, auto& p) { p.gs[6] = Smrd(8,21,0,49); });
    bad([](auto&, auto& p) { p.gs[p.stores+2] = p.gs[p.stores]; });
    bad([](auto&, auto& p) { p.gs[p.stores+1] ^= 1u<<16; });
    bad([](auto&, auto& p) { p.gs[p.stores+1] |= 1u<<23; });
    bad([](auto&, auto& p) { p.gs[p.stores+1] = (p.gs[p.stores+1] & ~0xff00u) | (66u<<8); });
    bad([](auto&, auto& p) { p.gs[p.stores+34] = 0xbf900012; });
    bad([](auto&, auto& p) { p.gs[p.gs.size()-2] = 0xbf900022; });
    bad([](auto&, auto& p) { p.vs[p.copy+1] |= 16u<<8; });
    bad([](auto&, auto& p) { p.vs[p.vs.size()-2] = 0; });
}

void Upload(const DirectGeometryMesh& mesh, const MetalGuestDraw& line, GuestMemoryMap& map) {
    auto d = DirectGeometryRaster(line, U(mesh.vertices.size()));
    const auto& s = d.state;
    ARMGT_CHECK(s.primitive == 4 && !s.stage_enable && s.geometry == MetalGeometryRegisters{});
    ARMGT_CHECK(!s.index_offset && !d.indices && !d.first_instance && s.instances == 1);
    ARMGT_CHECK(!s.Program(Stage::Es).Address() && !s.Program(Stage::Gs).Address());
    ARMGT_CHECK(s.Program(Stage::Ps).words == line.state.Program(Stage::Ps).words);
    ARMGT_CHECK(s.Program(Stage::Vs).Address() == line.state.Program(Stage::Vs).Address());
    for (const auto u : s.Program(Stage::Vs).UserData()) ARMGT_CHECK(!u);

    direct::air::VertexState input{.user_sgprs=4,.vgprs=24,.sgprs=24};
    input.output.vs_output_control = s.shaders.vs_output_control;
    input.buffer_control = [](const auto&) -> std::optional<U> { ARMGT_CHECK(false); return {}; };
    auto air = direct::air::BuildVertex(DirectGeometryVertexWords(),input);
    ARMGT_CHECK(air && air.entry.bindings.size() == 1 && !air.entry.fetch);
    std::array<MetalTessellationBinding,2> rows{{
        {Row::StorageBuffer,0,0,1,{},1},
        {Row::UniformBuffer,0,MetalDirectFragment::kParametersBinding,0,{},1}}};
    DirectBufferBudget budget{1024,1};
    auto upload = [&] { return UploadDirectGeometry(mesh,d,air.entry,rows,budget,map); };
    auto staged = upload();
    ARMGT_CHECK(staged && !staged->plan && staged->Stable(map) && !budget.bytes && !budget.copies);
    ARMGT_CHECK(staged->slices.size() == 2 && staged->slices[0].offset == 512);
    ARMGT_CHECK(staged->slices[0].length == 6*80 && staged->slices[1].length == sizeof(direct::Parameters));
    direct::Parameters params;
    std::memcpy(&params,staged->bytes.data(),sizeof(params));
    ARMGT_CHECK(params.bytes[1] == 480 && params.stride[1] == 80);
    ARMGT_CHECK(!std::memcmp(staged->bytes.data()+512,mesh.vertices.data(),480));
    ARMGT_CHECK(!upload());
    budget = {};
    rows[0].writable = true;
    ARMGT_CHECK(!upload());
    rows[0].writable = false;
    ++d.count;
    ARMGT_CHECK(!upload());
    --d.count;
    air.entry.bindings[0].resource.min_bytes -= 4;
    ARMGT_CHECK(!upload());
    air.entry.bindings[0].resource.min_bytes += 4;
    air.entry.output.varying_masks[2] = 3;
    ARMGT_CHECK(!upload());
    air.entry.output.varying_masks[2] = 15;
    map.MarkGpuWritten(base+512,4);
    ARMGT_CHECK(!staged->Stable(map) && !upload());
}

void WideGeometry(const MetalShaderInputMemory& memory, GuestMemoryMap& map) {
    auto line = Line(true);
    Programs p(true);
    std::string error;
    const auto plan = BuildDirectGeometry(line,p.es,p.gs,p.vs,error);
    ARMGT_CHECK(plan && !EmitDirectGeometry(*plan,Line(),memory,error));
    for (U reg : {0x2c0154u,0x2c019fu,0x2c015fu}) {
        line.state.programs[U(Stage::Gs)].words[2] = reg;
        ARMGT_CHECK(BuildDirectGeometry(line,p.es,p.gs,p.vs,error));
        if (reg != 0x2c015f) ARMGT_CHECK(!EmitDirectGeometry(*plan,line,memory,error));
    }
    const auto bad = [&](const auto& mutate) {
        auto d = line;
        auto code = p;
        mutate(d,code);
        ARMGT_CHECK(!BuildDirectGeometry(d,code.es,code.gs,code.vs,error));
    };
    bad([](auto& d,auto&) { d.state.shaders.ps_inputs[3] = 2; });
    bad([](auto& d,auto&) { d.state.shaders.num_interp = 3; });
    bad([](auto& d,auto&) { d.state.geometry = Line().state.geometry; });
    bad([](auto& d,auto&) { d.state.programs[U(Stage::Gs)].words[2] = 0x2c0114; });
    bad([](auto&,auto& q) { q.vs[2] = Shift(16,0); });
    bad([](auto&,auto& q) { q.vs[q.copy+1] |= 20u<<8; });
    bad([](auto&,auto& q) { q.vs[q.vs.size()-2] = 0x08070605; });
    bad([](auto&,auto& q) { q.gs[q.stores-3] = Smrd(12,12,0,52); }); // clobber output ring
    bad([](auto&,auto& q) { q.gs[q.stores-2] = Smrd(10,0,0,76); });  // beyond layout
    bad([](auto&,auto& q) { q.gs.insert(q.gs.begin()+q.stores,Smrd(8,4,0,48)); });
    bad([](auto&,auto& q) { q.gs[q.stores+40] = q.gs[q.stores]; });
    auto short_line = line;
    short_line.state.programs[U(Stage::Gs)].words[6] = 16;
    ARMGT_CHECK(!EmitDirectGeometry(*plan,short_line,memory,error));

    auto mesh = EmitDirectGeometry(*plan,line,memory,error);
    ARMGT_CHECK(mesh && mesh->vertices.empty() && mesh->wide.size() == 6);
    for (const auto& v : mesh->wide) {
        ARMGT_CHECK(v[20] == Bits(0.75f) && v[21] == Bits(0.5f));
        ARMGT_CHECK(v[22] == Bits(0.125f) && v[23] == Bits(1.0f));
    }
    auto d = DirectGeometryRaster(line,U(mesh->Count()));
    const auto vs = d.state.Program(Stage::Vs).Resources1();
    direct::air::VertexState input{.user_sgprs=4,.vgprs=4*((vs & 63)+1),.sgprs=24};
    input.output.vs_output_control = d.state.shaders.vs_output_control;
    ARMGT_CHECK(DirectGeometryVertexWords(5).empty());
    auto air = direct::air::BuildVertex(DirectGeometryVertexWords(4),input);
    ARMGT_CHECK(air && air.entry.output.varying_masks[3] == 15);
    std::array<MetalTessellationBinding,2> rows{{
        {Row::StorageBuffer,0,0,1,{},1},
        {Row::UniformBuffer,0,MetalDirectFragment::kParametersBinding,0,{},1}}};
    DirectBufferBudget budget{1280,1};
    const auto upload = [&] { return UploadDirectGeometry(*mesh,d,air.entry,rows,budget,map); };
    const auto staged = upload();
    ARMGT_CHECK(staged && staged->slices[0].length == 576 && !budget.bytes && !budget.copies);
    direct::Parameters params{};
    std::memcpy(&params,staged->bytes.data(),sizeof(params));
    ARMGT_CHECK(params.bytes[1] == 576 && params.stride[1] == 96);
    ARMGT_CHECK(!std::memcmp(staged->bytes.data()+staged->slices[0].offset,mesh->wide.data(),576));
    budget = {};
    d.state.shaders.num_interp = 3;
    ARMGT_CHECK(!upload());
    d.state.shaders.num_interp = 4;
    air.entry.output.varying_masks[3] = 0;
    ARMGT_CHECK(!upload());
    air.entry.output.varying_masks[3] = 15;
    mesh->vertices.resize(6);
    d.count = 12;
    ARMGT_CHECK(!upload());
}

void Execute() {
    GuestMemoryMap map;
    auto file = (std::filesystem::temp_directory_path() / "armgt_geometry_XXXXXX").string();
    const int fd = ::mkstemp(file.data());
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd,kPs4PageSize) == 0);
    ARMGT_CHECK(map.MapRegion(0,base,kPs4PageSize,0,3,file.c_str(),false) == Status::Ok);
    ::close(fd);
    ::unlink(file.c_str());
    constexpr std::array<U,14> fetch{
        Smrd(2,8,2,0), Smrd(2,12,2,4), 0xbf8c007f, 0xe0042000, 0x80020400,
        0xe00c2000, 0x80030800, waitcnt, Smrd(2,8,2,8), 0xbf8c007f,
        0xe00c2000, 0x80020c00, waitcnt, 0xbe802000};
    std::array<U,12> descriptors{
        1024,2|(8u<<16),2,0x2005f22c, 1280,2|(16u<<16),2,float4, 1536,2|(16u<<16),2,float4};
    const std::array<float,4> xy{0.25f,-0.5f,0.75f,0.5f};
    std::array<float,64> data{0.125f,0.5f,0.75f,1.0f};
    const auto write = [&](U offset, const auto& src) {
        ARMGT_CHECK(map.WriteDirect(base+offset,src.data(),sizeof(src)));
    };
    write(0,fetch);
    write(512,descriptors);
    write(1024,xy);
    write(2048,data);
    auto d = Line();
    Programs p;
    std::string error;
    auto plan = BuildDirectGeometry(d,p.es,p.gs,p.vs,error);
    ARMGT_CHECK(plan && DirectGeometryPlanSize(*plan) > 0);
    U reads = 0;
    bool mutate = false;
    MetalShaderInputMemory memory(map, [&](Address addr,std::span<std::byte> bytes) {
        bool gpu = false;
        ++reads;
        auto ok = map.ReadSubresource(addr,bytes.data(),bytes.size(),&gpu);
        if (mutate) write(1024,xy);
        return ok && !gpu;
    });
    WideGeometry(memory,map);
    const auto emit = [&] { return EmitDirectGeometry(*plan,d,memory,error); };
    ARMGT_CHECK(!EmitDirectGeometry(*plan,d,map,error));
    ARMGT_CHECK(!EmitDirectGeometry(*plan,d,{map,[](Address,std::span<std::byte>) { return false; }},error));
    for (float x : {0.0f,1.0f,2.5f,3.0f,4.75f,5.0f,std::numeric_limits<float>::quiet_NaN()}) {
        data[48] = x;
        write(2048,data);
        const auto mesh = emit();
        ARMGT_CHECK(mesh && error.empty() && mesh->vertices.size() == 6);
        const float left = x >= 1.0f ? 0.5f : 0.375f;
        for (U k = 0; k < 6; ++k) {
            const auto& v = mesh->vertices[k];
            ARMGT_CHECK(v[0] == Bits(k == 0 || k == 2 || k == 3 ? left : 0.75f));
            ARMGT_CHECK(v[1] == Bits(k == 0 || k == 1 || k == 4 ? -0.5f : 0.5f));
            ARMGT_CHECK(!v[2] && v[3] == Bits(1.0f) && !v[4]);
            for (U j = 8; j < 20; ++j) ARMGT_CHECK(v[j] == Bits(data[j%4]));
        }
    }
    // The third descriptor can reuse s8 once the first buffer load
    // has issued, even when its VGPR result is still pending.
    const auto reference = emit();
    ARMGT_CHECK(reference);
    std::array<U,13> grouped{
        fetch[0],fetch[1],fetch[2],fetch[3],fetch[4],fetch[5],fetch[6],
        fetch[8],fetch[9],fetch[10],fetch[11],fetch[12],fetch[13]};
    write(0,grouped);
    auto result = emit();
    ARMGT_CHECK(result && result->vertices == reference->vertices);
    std::rotate(grouped.begin()+5,grouped.begin()+7,grouped.begin()+8);
    write(0,grouped);
    result = emit();
    ARMGT_CHECK(result && result->vertices == reference->vertices);
    const auto reject = [&](U word,U value) {
        auto copy = grouped;
        copy[word] = value;
        write(0,copy);
        ARMGT_CHECK(!emit());
    };
    reject(5,Smrd(2,12,2,8)); // S12 has not been consumed.
    reject(5,Smrd(2,4,2,8));  // Live ES ring pointer.
    reject(5,Smrd(2,16,2,8)); // Beyond the ES allocation.
    reject(5,Smrd(2,8,4,8));  // Wrong descriptor table.
    reject(8,0xbf8c017f);     // LGKM still pending.
    reject(11,0xbf8c007f);    // VM still pending at S_SETPC.
    reject(9,0xe00c3000);     // Unexpected vector offset.
    reject(10,0x80020400);    // Overlapping VGPR output.
    reject(10,0x80030c00);    // Descriptor already consumed.
    write(0,fetch);
    mutate = true;
    ARMGT_CHECK(!emit());
    mutate = false;
    d.count = 4;
    ARMGT_CHECK(!emit());
    d.count = 2;
    d.state.index_offset = 1;
    ARMGT_CHECK(!emit());
    d.state.index_offset = 0;
    d.state.programs[U(Stage::Gs)].words[7] ^= 1;
    ARMGT_CHECK(!emit());
    d = Line();
    d.state.programs[U(Stage::Gs)].words[6] = 12;
    ARMGT_CHECK(!emit());
    d = Line();
    descriptors[2] = 1;
    write(512,descriptors);
    ARMGT_CHECK(!emit());
    descriptors[2] = 2;
    write(512,descriptors);
    auto bad = fetch;
    bad[7] = 0xbf8c0001;
    write(0,bad);
    ARMGT_CHECK(!emit());
    std::array<U,26> excessive{};
    excessive.fill(Smrd(2,8,2,0));
    write(0,excessive);
    ARMGT_CHECK(!emit());
    write(0,fetch);
    const auto valid = emit();
    ARMGT_CHECK(valid && reads);
    Upload(*valid,d,map);
    reads = 0;
    ARMGT_CHECK(!emit());
}

} // namespace

int main() {
    RejectPrograms();
    Execute();
}
