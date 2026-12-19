#include "metal_direct_vertex_bindings.h"
#include "test_check.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <unistd.h>

namespace {
using namespace armgt;
using namespace armgt::direct;
using U = std::uint32_t;
using Address = std::uint64_t;
using Kind = MetalTessellationResourceKind;
constexpr Address base = 0x120000000ull;
constexpr Address root = base + 512;
constexpr Address vertex = base + 2 * kPs4PageSize;
constexpr Address body = base + 16 * kPs4PageSize;
constexpr U vertex_bytes = 12 * kPs4PageSize;
constexpr U format = 0x20052fac;
constexpr U normal = 0x20049fac;

void ProgramTable(GuestMemoryMap& map) {
    air::VertexEntry entry;
    entry.program_relative = entry.uses_parameters = true;
    entry.fetch_begin = 1;
    Resource table{ResourceKind::Buffer, 4};
    table.dynamic = true;
    table.min_bytes = 16;
    constexpr U words[]{96, 0, 48, 0x2000c004u};
    for (U j = 0; j < 4; ++j) table.words[j] = {WordSource::Constant, words[j]};
    entry.bindings = {{table, 1, {}}};
    const std::array<MetalTessellationBinding, 2> rows{{
        {Kind::UniformBuffer, 0, MetalDirectFragment::kParametersBinding, 0, {}, 1},
        {Kind::StorageBuffer, 0, 0, 1, {}, 1}
    }};
    const MetalShaderInputMemory memory{map, {}};
    MetalGuestDraw draw{};
    draw.count = 3;
    draw.state.primitive = 4;
    const auto capture = [&](Address code, bool ready = true) {
        MetalGuestGraphicsProgram vs{};
        vs.words[0] = U(code >> 8);
        vs.words[1] = U(code >> 40);
        metal::DirectBufferBudget budget{1024, 3};
        return metal::CaptureDirectVertex(memory, vs, entry, rows, budget,
            [&](auto r) { return ready && r.address == code + 96 && r.size == 48; },
            nullptr, false, {}, nullptr, &draw);
    };
    const auto a = capture(base);
    const auto b = capture(vertex);
    ARMGT_CHECK(a && b && a->plan && b->plan);
    ARMGT_CHECK(a->plan->resources[0].address == base + 96);
    ARMGT_CHECK(b->plan->resources[0].address == vertex + 96);
    ARMGT_CHECK(a->plan->parameters.bytes[1] == 48 && !a->plan->parameters.stride[1]);
    ARMGT_CHECK(!capture(0) && !capture(base, false));
    map.MarkGpuWritten(base + 140, 4);
    ARMGT_CHECK(!a->Stable(map) && b->Stable(map) && !capture(base));
    map.ClearGpuWritten(base + 140, 4);
    draw.count = 4;
    ARMGT_CHECK(!capture(base));
    draw.count = 3;
    draw.state.index_offset = 1;
    ARMGT_CHECK(!capture(base));
    draw.state.index_offset = 0;
    entry.bindings[0].resource.words[0].value = 0xfffffffc;
    ARMGT_CHECK(!capture(kBindingAddressLimit - 256));

    Resource scales{ResourceKind::RootMemory, 2};
    scales.words[0] = {WordSource::UserSGPR, 0};
    scales.words[1] = {WordSource::UserSGPR, 1};
    scales.min_bytes = 12;
    entry.bindings = {{table, 1, {}}, {scales, 2, {}}};
    entry.fetch_begin = 2;
    const std::array<MetalTessellationBinding, 3> rooted{{
        rows[0], rows[1], {Kind::StorageBuffer, 0, 1, 2, {}, 1}
    }};
    const std::array<U, 3> data{23, 17, 1};
    ARMGT_CHECK(map.WriteDirect(root, data.data(), sizeof(data)));
    const MetalShaderInputMemory read{map, [&](Address addr, std::span<std::byte> out) {
        return addr == root && out.size() == sizeof(data) && map.ReadNonFaulting(addr, out.data(), out.size());
    }};
    const auto inspect = [&](U users = 2, bool ready = true) {
        MetalGuestGraphicsProgram vs{};
        vs.words[0] = U(vertex >> 8);
        vs.words[1] = U(vertex >> 40);
        vs.words[3] = users << 1;
        vs.words[4] = U(root);
        vs.words[5] = U(root >> 32);
        metal::DirectBufferBudget budget{2048, 4};
        return metal::CaptureDirectVertex(read, vs, entry, rooted, budget, [&](auto r) {
            return (r.address == vertex + 96 && r.size == 48) ||
                   (ready && r.address == root && r.size == sizeof(data));
        }, nullptr, false, {}, nullptr, &draw);
    };
    const auto both = inspect();
    ARMGT_CHECK(both && both->plan && both->plan->resources[0].address == vertex + 96);
    ARMGT_CHECK(both->plan->resources[1].address == root && both->slices[2].length == sizeof(data));
    ARMGT_CHECK(!std::memcmp(both->bytes.data() + both->slices[2].offset, data.data(), sizeof(data)));
    ARMGT_CHECK(!inspect(1) && !inspect(3) && !inspect(2, false));
    map.MarkGpuWritten(root + 8, 4);
    ARMGT_CHECK(!both->Stable(map) && !inspect());
    map.ClearGpuWritten(root + 8, 4);
    ARMGT_CHECK(inspect());
    entry.bindings[1].resource.words[1] = {WordSource::Constant, U(root >> 32)};
    ARMGT_CHECK(!inspect());
}

void LayerBuffer(GuestMemoryMap& map) {
    // A 4x4 transform and its packed view-relative layer share one V#.
    // The second SMRD overwrites s0 with the layer before it reaches POS1.Z.
    constexpr U code[]{0xc3040500u, 0xc2000510u, 0xbf8c007fu, 0x7e0c0200u,
        0x7e020208u, 0x7e040280u, 0x7e0602f2u,
        0xf80000cfu, 0x03020201u, 0xf80008d4u, 0x00060000u, 0xbf810000u};
    air::VertexState state{};
    state.user_sgprs = 8;
    state.output.vs_output_control = 0x1240000;
    const auto module = air::BuildVertex(code, state);
    ARMGT_CHECK(module && module.entry.layer_load && module.entry.bindings.size() == 1);
    auto entry = module.entry;
    ARMGT_CHECK(entry.layer_load->resource == 0 && entry.layer_load->offset_bytes == 64);
    ARMGT_CHECK(entry.bindings[0].resource.kind == ResourceKind::Buffer &&
                entry.bindings[0].resource.min_bytes == 68);
    const std::array<MetalTessellationBinding, 2> rows{{
        {Kind::StorageBuffer, 0, 0, 1, {}, 1},
        {Kind::UniformBuffer, 0, MetalDirectFragment::kParametersBinding, 0, {}, 1}
    }};
    MetalGuestGraphicsProgram vs{};
    vs.words[3] = 8u << 1;
    vs.words[8] = U(body);
    vs.words[9] = U(body >> 32);
    vs.words[10] = 256;
    std::array<U, 17> constants{};
    constants[0] = 0x3f800000;
    constants[16] = 0x8802;
    ARMGT_CHECK(map.WriteDirect(body, constants.data(), sizeof(constants)));
    U reads = 0;
    bool mutate = false;
    const MetalShaderInputMemory memory{map, [&](Address addr, std::span<std::byte> out) {
        ARMGT_CHECK(addr == body && out.size() == sizeof(constants));
        ++reads;
        const bool ok = map.ReadNonFaulting(addr, out.data(), out.size());
        if (mutate) ARMGT_CHECK(map.WriteDirect(body, constants.data(), sizeof(constants)));
        return ok;
    }};
    const auto capture = [&](bool ready = true) {
        metal::DirectBufferBudget budget{4096, 4};
        return metal::CaptureDirectVertex(memory, vs, entry, rows, budget,
            [&](auto r) { return ready && r.address == body && r.size == sizeof(constants); });
    };
    const auto saved = capture();
    ARMGT_CHECK(saved && reads == 1 && saved->Stable(map));
    ARMGT_CHECK(saved->slices[0].length == sizeof(constants));
    ARMGT_CHECK(!std::memcmp(saved->bytes.data()+saved->slices[0].offset, constants.data(), sizeof(constants)));
    ARMGT_CHECK(metal::DirectDepthLayer(entry, rows, *saved, {1, 3}));
    ARMGT_CHECK(!metal::DirectDepthLayer(entry, rows, *saved, {2, 2}));
    constants[16] = 0x8800;
    ARMGT_CHECK(map.WriteDirect(body, constants.data(), sizeof(constants)));
    ARMGT_CHECK(!saved->Stable(map) && !metal::DirectDepthLayer(entry, rows, *saved, {2, 2}));
    const auto fresh = capture();
    ARMGT_CHECK(fresh && metal::DirectDepthLayer(entry, rows, *fresh, {3, 1}));
    ARMGT_CHECK(!capture(false));
    map.MarkGpuWritten(body + 64, 4);
    ARMGT_CHECK(!capture());
    map.ClearGpuWritten(body + 64, 4);
    mutate = true;
    ARMGT_CHECK(!capture());
    mutate = false;
    vs.words[10] = 64;
    ARMGT_CHECK(!capture());
    vs.words[10] = 256;
    entry.bindings[0].resource.dynamic = true;
    ARMGT_CHECK(!capture() && !metal::DirectDepthLayer(entry, rows, *fresh, {0, 4}));
}

void GuardedUploads(GuestMemoryMap& map) {
    constexpr U control = 0x20000facu;
    Resource data{ResourceKind::Buffer, 4};
    data.dynamic = data.formatted = true;
    data.min_bytes = 64;
    for (U i = 0; i < 4; ++i) data.words[i] = {WordSource::UserSGPR, i};
    air::VertexEntry entry;
    entry.uses_parameters = true;
    entry.bindings = {{data, 1, {}}};
    entry.fetch_begin = 1;
    entry.buffer_controls.push_back({0, control, true, 3});
    const std::array<MetalTessellationBinding, 2> rows{{
        {Kind::UniformBuffer, 0, MetalDirectFragment::kParametersBinding, 0, {}, 1},
        {Kind::StorageBuffer, 0, 0, 1, {}, 1}
    }};
    MetalGuestGraphicsProgram vs{};
    vs.words[3] = 4u << 1;
    vs.words[4] = U(body);
    vs.words[5] = U(body >> 32);
    vs.words[6] = 64;
    vs.words[7] = control;
    bool mutate = false;
    U reads = 0;
    metal::DirectVertexPixelEvidence pixel{};
    metal::DirectBufferUpload ps;
    bool stale = false;
    const MetalShaderInputMemory memory{map, [&](Address addr, std::span<std::byte> out) {
        ARMGT_CHECK(addr == body && out.size() == 64);
        ++reads;
        bool gpu = false;
        const bool ok = map.ReadSubresource(addr, out.data(), out.size(), &gpu) && !gpu;
        if (mutate) {
            const U zero = 0;
            ARMGT_CHECK(map.WriteDirect(body, &zero, sizeof(zero)));
        }
        return ok;
    }};
    const auto capture = [&](U flags, std::size_t copies = 2) {
        ARMGT_CHECK(map.WriteDirect(body, &flags, sizeof(flags)));
        ps.mapping = map.MappingGeneration();
        ps.writes = map.RendererWriteSequence() + stale;
        metal::DirectBufferBudget budget{1024, copies};
        return metal::CaptureDirectVertex(memory, vs, entry, rows, budget, [](auto) { return true; },
                                         nullptr, false, pixel);
    };
    for (U flags = 0; flags < 3; ++flags) ARMGT_CHECK(!capture(flags));
    const auto all = capture(3);
    ARMGT_CHECK(all && reads == 4 && all->slices[1].length == 64 && all->Stable(map));
    ARMGT_CHECK(!capture(3, 1) && !all->Stable(map));
    mutate = true;
    ARMGT_CHECK(!capture(3));
    mutate = false;
    U old{};
    std::memcpy(&old, all->bytes.data() + all->slices[1].offset, sizeof(old));
    ARMGT_CHECK(old == 3);
    vs.words[7] ^= 1;
    ARMGT_CHECK(!capture(3));
    vs.words[7] = control;
    vs.words[6] = metal::DirectBufferUpload::kPerBinding + 4;
    ARMGT_CHECK(!capture(3));
    vs.words[6] = 64;
    entry.buffer_controls[0].pixel_flags = 0;
    ARMGT_CHECK(!capture(0)); // missing fragment evidence
    FragmentInfo fragment;
    fragment.outputs = 1;
    fragment.bindings = entry.bindings;
    fragment.bindings[0].resource.formatted = false;
    ps.slices = {{16, 64}};
    ps.bytes.resize(80);
    pixel = {&fragment, &ps, std::span(rows).subspan(1)};
    for (U pf = 0; pf < 4; ++pf) {
        std::memcpy(ps.bytes.data() + 16, &pf, sizeof(pf));
        for (U vf = 0; vf < 4; ++vf)
            ARMGT_CHECK(bool(capture(vf)) == ((pf & ~vf) == 0));
    }
    ps.bytes[16] = std::byte{0};
    ARMGT_CHECK(capture(0));
    stale = true;
    ARMGT_CHECK(!capture(0));
    stale = false;
    ps.views = {{body, 64}};
    ARMGT_CHECK(!capture(0));
    ps.views.clear();
    ps.slices[0].length = 3;
    ARMGT_CHECK(!capture(0));
    ps.slices[0] = {17, 64};
    ARMGT_CHECK(!capture(0));
    ps.slices[0].offset = 16;
    fragment.bindings[0].resource.words[1].value = 5;
    ARMGT_CHECK(!capture(0));
    fragment.bindings[0].resource.words[1].value = 1;
    // A table-based V# uses the same immutable bytes as the fragment.
    // Identical numerical SGPR indices on their own must not be enough.
    auto& guard = entry.buffer_controls[0];
    auto& buffer = fragment.bindings[0].resource;
    guard.pixel_flags = 12;
    guard.pixel_table_word = 12;
    for (U j = 0; j < 4; ++j) buffer.words[j] = {WordSource::UserSGPR, 12 + j};
    ARMGT_CHECK(!capture(0));
    for (U j = 0; j < 4; ++j) buffer.words[j] = {WordSource::RootWord, 12 + j, 12};
    for (U pf = 0; pf < 4; ++pf) {
        std::memcpy(ps.bytes.data() + 16, &pf, sizeof(pf));
        for (U vf = 0; vf < 4; ++vf)
            ARMGT_CHECK(bool(capture(vf)) == ((pf & ~vf) == 0));
    }
    ps.bytes[16] = std::byte{0};
    buffer.words[3].root_sgpr = 10;
    ARMGT_CHECK(!capture(0));
    buffer.words[3].root_sgpr = 12;
    guard.pixel_table_word = 16;
    ARMGT_CHECK(!capture(0));
    guard.pixel_table_word = 12;
    stale = true;
    ARMGT_CHECK(!capture(0));
    stale = false;
    ps.views = {{body, 64}};
    ARMGT_CHECK(!capture(0));
    ps.views.clear();
    ARMGT_CHECK(capture(0));
    guard.pixel_table_word = 0x3ffffffdu;
    ARMGT_CHECK(!capture(3));
    guard.pixel_table_word = 12;
    guard.pixel_flags = kNoSgpr;
    ARMGT_CHECK(!capture(3));
    guard.pixel_table_word = kNoSgpr;
    entry.buffer_controls[0].pixel_flags = 13;
    ARMGT_CHECK(!capture(3));
    entry.buffer_controls[0].pixel_flags = kNoSgpr;
    entry.buffer_controls[0].required_flags = 4;
    ARMGT_CHECK(!capture(7));
    entry.buffer_controls[0].required_flags = 1;
    entry.buffer_controls[0].explicit_float4 = false;
    ARMGT_CHECK(!capture(1));
}

void SelectorUploads(GuestMemoryMap& map) {
    constexpr std::array<U,15> words{0xc0840300,0xc0860304,0xc0880308,0xc08a030c,0xbf8c007f,
        0xe00c2000,0x80020400,0xe00c2000,0x80030800,0xe00c2000,0x80040c00,0xe00c2000,0x80051000,
        0xbf8c0000,0xbe802000};
    constexpr U control = 0x20077fac, count = 2326, stride = 64;
    air::VertexEntry entry;
    std::string error;
    entry.fetch = air::vertex::PlanFetch({words, [](U,U){return 0x20077facu;}},8,24,24,1,error);
    ARMGT_CHECK(entry.fetch);
    entry.uses_parameters = entry.requires_selector_guard = true;
    entry.bindings = entry.fetch->bindings;
    std::array<MetalTessellationBinding,5> rows{};
    rows[0] = {Kind::UniformBuffer,0,MetalDirectFragment::kParametersBinding,0,{},1};
    MetalGuestDraw draw{};
    draw.state.primitive = 6;
    draw.state.index_offset = 1;
    draw.count = count;
    MetalGuestGraphicsProgram vs{};
    vs.words[3] = 8u << 1;
    vs.words[6] = U(base);
    vs.words[7] = U(base >> 32);
    for (U j=0;j<4;++j) {
        rows[j+1] = {Kind::StorageBuffer,0,j,j+1,{},1};
        const U desc[]{U(vertex),U(vertex>>32)|(stride<<16),count+1,control};
        ARMGT_CHECK(map.WriteDirect(base+j*16,desc,sizeof(desc)));
    }
    bool mutate = false;
    MetalShaderInputMemory memory{map,[&](Address addr,std::span<std::byte> out) {
        ARMGT_CHECK(out.size() <= metal::DirectBufferUpload::kPerBinding);
        bool gpu = false;
        if (!map.ReadSubresource(addr,out.data(),out.size(),&gpu) || gpu) return false;
        if (mutate && addr >= vertex) ARMGT_CHECK(map.WriteDirect(addr,out.data(),4));
        return true;
    }};
    const auto capture = [&](float last, const MetalGuestDraw* d) {
        const float invalid = -1;
        ARMGT_CHECK(map.WriteDirect(vertex+4,&invalid,4)); // before vertexStart
        ARMGT_CHECK(map.WriteDirect(vertex+count*stride+4,&last,4));
        metal::DirectBufferBudget budget;
        return metal::CaptureDirectVertex(memory,vs,entry,rows,budget,[](auto){return true;},
                                          nullptr,false,{},nullptr,d);
    };
    ARMGT_CHECK(!capture(2,nullptr));
    auto ok = capture(2,&draw);
    ARMGT_CHECK(ok && ok->slices[3].length == (count+1)*16 && ok->plan->parameters.stride[3] == 16);
    ARMGT_CHECK(!ok->slices[1].length && !ok->slices[2].length && !ok->slices[4].length);
    ARMGT_CHECK(!capture(3,&draw) && !capture(-1,&draw) && !capture(std::numeric_limits<float>::quiet_NaN(),&draw));
    float old{};
    std::memcpy(&old,ok->bytes.data()+ok->slices[3].offset+count*16+4,4);
    ARMGT_CHECK(old == 2);
    ++draw.count;
    ARMGT_CHECK(!capture(1,&draw));
    --draw.count;
    draw.indirect_args_address = base;
    ARMGT_CHECK(!capture(1,&draw));
    draw.indirect_args_address = 0;
    mutate = true;
    ARMGT_CHECK(!capture(1,&draw));
}

air::VertexEntry Entry() {
    Resource constants{ResourceKind::RootMemory, 2};
    constants.words[0] = {WordSource::UserSGPR, 4};
    constants.words[1] = {WordSource::UserSGPR, 5};
    constants.min_bytes = 32;
    Resource data{ResourceKind::Buffer, 4};
    data.dynamic = data.formatted = true;
    for (U i = 0; i < 4; ++i) data.words[i] = {WordSource::RootWord, i, 4};
    Resource raw = data;
    raw.formatted = false;
    for (U i = 0; i < 4; ++i) raw.words[i].value += 4;
    air::VertexEntry e;
    e.uses_parameters = true;
    e.bindings = {{constants, 1, {}}, {data, 2, {}}, {raw, 3, {}}};
    e.buffer_controls.push_back({1, normal});
    e.fetch_begin = 3;
    constexpr std::array<U, 6> words{
        0xc084030cu, 0xbf8c007fu, 0xe0082000u, 0x80020400u, 0xbf8c0000u, 0xbe802000u};
    std::string error;
    e.fetch = air::vertex::PlanFetch({words, [](U low, U offset) {
        ARMGT_CHECK(low == 2 && offset == 12);
        return format;
    }}, 8, 8, 12, 4, error);
    ARMGT_CHECK(e.fetch && e.fetch->bindings.size() == 1);
    e.bindings.push_back(e.fetch->bindings.front());
    return e;
}
void BatchFetchSpecialization(GuestMemoryMap& map) {
    auto entry = Entry();
    auto& fetch = *entry.fetch;
    auto second = fetch.bindings.front();
    auto attr = fetch.attributes.front();
    ++second.slot;
    ++attr.slot;
    attr.table_dword += 16;
    for (auto& word : second.resource.words) word.value += 16;
    fetch.bindings.push_back(second);
    fetch.attributes.push_back(attr);
    const Address table = root + 512;
    const Address a = table + 12 * sizeof(U);
    const Address b = table + 28 * sizeof(U);
    MetalGuestGraphicsProgram vs{};
    vs.words[3] = 4u << 1;
    vs.words[6] = U(table);
    vs.words[7] = U(table >> 32);
    std::array<U, 4> desc{U(vertex), U(vertex >> 32) | (16u << 16), 16, format};
    ARMGT_CHECK(map.WriteDirect(a, desc.data(), sizeof(desc)));
    ARMGT_CHECK(map.WriteDirect(b, desc.data(), sizeof(desc)));
    const MetalShaderInputMemory memory{map};
    ARMGT_CHECK(MatchMetalDirectVertex(entry, memory, vs));
    // The pipeline cannot keep an old fetch type when a late slot changes.
    desc[3] = normal;
    ARMGT_CHECK(map.WriteDirect(b, desc.data(), sizeof(desc)));
    ARMGT_CHECK(!MatchMetalDirectVertex(entry, memory, vs));
    desc[3] = format;
    ARMGT_CHECK(map.WriteDirect(b, desc.data(), sizeof(desc)));
    map.MarkGpuWritten(b, sizeof(desc));
    ARMGT_CHECK(!MatchMetalDirectVertex(entry, memory, vs));
    map.ClearGpuWritten(b, sizeof(desc));
    ARMGT_CHECK(MatchMetalDirectVertex(entry, memory, vs));
}

} // namespace

int main() {
    GuestMemoryMap map;
    const Address size = 32 * kPs4PageSize;
    auto file = (std::filesystem::temp_directory_path() / "armgt_vertex_bindings_XXXXXX").string();
    const int fd = ::mkstemp(file.data());
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, size) == 0);
    const auto attach = [&](U slot, Address address) {
        ARMGT_CHECK(map.MapRegion(slot, address, size, 0, 3, file.c_str(), false) == Status::Ok);
    };
    attach(0, base);
    ::close(fd);
    BatchFetchSpecialization(map);
    ProgramTable(map);
    LayerBuffer(map);
    GuardedUploads(map);
    SelectorUploads(map);
    auto entry = Entry();
    std::array<MetalTessellationBinding, 5> rows{{
        {Kind::StorageBuffer, 0, 3, 4, {}, 1},
        {Kind::UniformBuffer, 0, MetalDirectFragment::kParametersBinding, 0, {}, 1},
        {Kind::StorageBuffer, 0, 0, 1, {}, 1},
        {Kind::StorageBuffer, 0, 1, 2, {}, 1},
        {Kind::StorageBuffer, 0, 2, 3, {}, 1}
    }};
    MetalGuestGraphicsProgram vs{};
    vs.words[3] = 8u << 1;
    vs.words[6] = U(base);
    vs.words[7] = U(base >> 32);
    vs.words[8] = U(root);
    vs.words[9] = U(root >> 32);
    vs.words[10] = 45;
    vs.words[19] = 0xdeadbeef;
    std::array<U, 4> desc{U(vertex), U(vertex >> 32) | (32u << 16), vertex_bytes / 32, format};
    std::array<U, 8> constants{U(body), U(body >> 32) | (32u << 16), 8, normal,
                               U(body + 512), U(body >> 32), 64, 0};
    const auto write = [&] {
        ARMGT_CHECK(map.WriteDirect(base + 48, desc.data(), sizeof(desc)));
        ARMGT_CHECK(map.WriteDirect(root, constants.data(), sizeof(constants)));
    };
    write();

    bool mutate = false, fail = false;
    U requests = 0;
    Address blocked = 0, checked = 0;
    const MetalShaderInputMemory memory{map, [&](Address addr, std::span<std::byte> out) {
        // A large vertex stream must never be copied. Each embedded descriptor
        // is decoded from the exact same root bytes being uploaded to the VS.
        ARMGT_CHECK((addr == root && out.size() == 32) || (addr == base + 48 && out.size() == 16));
        ++requests;
        if (mutate) write();
        bool gpu = false;
        return !fail && map.ReadSubresource(addr, out.data(), out.size(), &gpu) && !gpu;
    }};
    const auto ready = [&](GuestMemoryRange r) {
        if (r.address == vertex) checked = r.size;
        return r.address != blocked;
    };
    metal::DirectVertexTrace stats{};
    ARMGT_CHECK(!metal::DirectVertexStaticError(entry));
    const auto capture = [&](std::size_t bytes = 1024, std::size_t copies = 3) {
        metal::DirectBufferBudget budget{bytes, copies};
        return metal::CaptureDirectVertex(memory, vs, entry, rows, budget, ready, &stats);
    };
    const auto first = capture();
    ARMGT_CHECK(first && first->plan && first->Stable(map));
    map.MarkGpuWritten(base + 128, 4);
    ARMGT_CHECK(first->Stable(map));
    map.ClearGpuWritten(base + 128, 4);
    map.MarkGpuWritten(vertex + vertex_bytes - 4, 4);
    ARMGT_CHECK(!first->Stable(map));
    map.ClearGpuWritten(vertex + vertex_bytes - 4, 4);
    ARMGT_CHECK(requests == 2 && checked == vertex_bytes && first->bytes.size() == 544);
    ARMGT_CHECK(!first->slices[0].length && !first->slices[3].length && !first->slices[4].length);
    ARMGT_CHECK(first->slices[1].length == sizeof(Parameters) && first->slices[2].offset == 512 &&
                !std::memcmp(first->bytes.data() + 512, constants.data(), sizeof(constants)));
    Parameters p{};
    std::memcpy(&p, first->bytes.data(), sizeof(p));
    ARMGT_CHECK(p.bytes[1] == 32 && p.bytes[2] == 256 && p.bytes[3] == 64 &&
                p.bytes[4] == vertex_bytes && p.stride[4] == 32 && p.user[6] == 45 && !p.user[15]);
    ARMGT_CHECK(first->plan->resources[3].address == vertex && !capture(815) && !capture(1024, 2));
    ARMGT_CHECK(stats.budget == 2 && !stats.binding && !stats.shape);
    {
        const auto active = desc;
        auto nulls = entry;
        nulls.fetch->attributes[0].control = 0;
        nulls.fetch->bindings[0].resource.min_bytes = 0;
        nulls.bindings[3].resource.min_bytes = 0;
        auto probe = [&] {
            metal::DirectBufferBudget budget{2048, 3};
            return metal::CaptureDirectVertex(memory, vs, nulls, rows, budget, ready);
        };
        ARMGT_CHECK(!probe());
        desc = {};
        write();
        const auto empty = probe();
        ARMGT_CHECK(empty && empty->slices[0].length == 16 && !empty->plan->parameters.bytes[4]);
        const auto slice = std::span(empty->bytes).subspan(empty->slices[0].offset,16);
        ARMGT_CHECK(std::ranges::all_of(slice, [](std::byte b) { return b == std::byte{}; }));
        for (U i = 0; i < 4; ++i) {
            desc[i] = 4;
            write();
            ARMGT_CHECK(!probe());
            desc[i] = 0;
        }
        desc = active;
        write();
        ARMGT_CHECK(!probe() && !empty->Stable(map));
    }
    {
        metal::DirectVertexTrace trace{};
        const auto probe = [&](bool liverpool) {
            metal::DirectBufferBudget budget{};
            return metal::CaptureDirectVertex(memory, vs, entry, rows, budget, ready, &trace, liverpool);
        };
        constants[5] |= 0x5a00;
        write();
        ARMGT_CHECK(!probe(false));
        ARMGT_CHECK(trace.buffer_overflow == 1 && !trace.root_overflow && !trace.normalized_raw);
        auto data = probe(true);
        ARMGT_CHECK(trace.normalized_raw == 1);
        ARMGT_CHECK(data && data->plan && data->plan->resources[2].address == body + 512 &&
                    data->plan->resources[2].byte_length == 64 &&
                    data->plan->resources[2].words[1] == constants[5] &&
                    !std::memcmp(data->bytes.data() + 512, constants.data(), sizeof(constants)));
        blocked = body + 512;
        ARMGT_CHECK(!probe(true));
        blocked = 0;
        constants[5] &= ~0xff00u;
        desc[1] |= 0x5a00;
        write();
        ARMGT_CHECK(!probe(true));
        desc[1] &= ~0xff00u;
        write();
    }
    desc[0] += 4;
    desc[1] = U(vertex >> 32) | (48u << 16);
    desc[2] = 42;
    constants[0] += 16;
    vs.words[10] = 62;
    write();
    const auto second = capture();
    ARMGT_CHECK(second && second->Stable(map) && !first->Stable(map));
    ARMGT_CHECK(second->plan->parameters.stride[4] == 48 && second->plan->parameters.bytes[4] == 42 * 48 &&
                second->plan->resources[3].address == vertex + 4 && second->plan->resources[1].address == body + 16 &&
                second->plan->parameters.user[6] == 62 && first->plan->resources[3].address == vertex);

    for (Address a : {root, base + 48, body + 16, body + 512, vertex + 4}) {
        blocked = a;
        ARMGT_CHECK(!capture());
        blocked = 0;
        map.MarkGpuWritten(a, 4);
        ARMGT_CHECK(!capture());
        map.ClearGpuWritten(a, 4);
    }
    ARMGT_CHECK(stats.gpu == 5 && stats.pending == 5);
    const auto tail = vertex + 4 + 42 * 48 - 4;
    map.MarkGpuWritten(tail, 4);
    ARMGT_CHECK(!capture());
    map.ClearGpuWritten(tail, 4);
    fail = true;
    ARMGT_CHECK(!capture());
    fail = false;
    mutate = true;
    ARMGT_CHECK(!capture());
    mutate = false;
    ARMGT_CHECK(capture());
    ARMGT_CHECK(stats.read == 1 && stats.stale == 1 && stats.gpu == 6);
    constants[3] ^= 1;
    write();
    ARMGT_CHECK(!capture() && stats.typed == 1);
    constants[3] = normal;
    desc[3] ^= 1;
    write();
    ARMGT_CHECK(!capture() && stats.fetch == 1);
    desc[3] = format;
    desc[2] = size / 48;
    write();
    ARMGT_CHECK(!capture());
    desc[2] = 42;
    write();

    desc[0] += 1;
    write();
    ARMGT_CHECK(!capture() && stats.descriptor == 1);
    desc[0] -= 1;
    write();
    const auto fixed = constants;
    for (unsigned i = 4; i < 8; ++i) constants[i] = 0;
    write();
    ARMGT_CHECK(!capture() && stats.dummy == 1);
    constants = fixed;
    write();
    rows[0].metal_index = 2;
    ARMGT_CHECK(!capture());
    rows[0].metal_index = 4;
    rows[2].writable = true;
    ARMGT_CHECK(!capture());
    rows[2].writable = false;
    ARMGT_CHECK(stats.shape == 2);
    entry.bindings[0].resource.dynamic = true;
    ARMGT_CHECK(metal::DirectVertexStaticError(entry));
    ARMGT_CHECK(!capture());
    entry.bindings[0].resource.dynamic = false;
    entry.buffer_controls.clear();
    ARMGT_CHECK(!capture());
    entry = Entry();
    const auto valid = capture();
    ARMGT_CHECK(valid);
    attach(1, base + 2 * size);
    ARMGT_CHECK(!valid->Stable(map) && !capture());
    ARMGT_CHECK(stats.backing == 1 && !stats.exception && stats.role_fetch && stats.role_body);
    ::unlink(file.c_str());
    std::puts("[PASS] test_metal_direct_vertex_bindings");
}
