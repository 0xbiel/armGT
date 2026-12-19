#include <armgt/metal_direct_preflight.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <unistd.h>

using namespace armgt;
using namespace armgt::direct;
namespace {
using U = std::uint32_t;
using Q = std::uint64_t;
using T = std::array<U, 8>;
using Check = MetalDirectImagePreflight;
using Owner = MetalDirectOwner;
using Req = MetalDirectImageRequirement;
constexpr Q page = 65536, base = 0x100000, size = 32 * page;
constexpr std::array<U,4> sampler{0x3092u, 0xfff000u, 0, 0};
constexpr U tfe = 1u << 16, lwe = 1u << 17, da = 1u << 14;

[[noreturn]] void Fail(const char* expr, int line) {
    std::fprintf(stderr, "preflight line %d failed %s\n", line, expr);
    std::abort();
}
#define CHECK(x) do { if (!(x)) Fail(#x, __LINE__); } while (false)

T Color(U type = 9, U tile = 8, U levels = 3) {
    return T{base >> 8, 10u << 20, 127 | (127u << 14),
             (type << 28) | (tile << 20) | ((levels - 1) << 16) | 0xfacu};
}
T D16() {
    return T{base >> 8, 2u << 20, 511 | (255u << 14), (9u << 28) | (6u << 20) | 0xfacu};
}
T D32Array() {
    return T{base >> 8, (4u << 20) | (7u << 26), 255 | (127u << 14),
             (13u << 28) | 0xfacu, 3, 1u | (3u << 13)};
}
template<std::size_t N>
Resource Inline(const std::array<U,N>& words) {
    Resource r;
    r.kind = N == 8 ? ResourceKind::Image : ResourceKind::Sampler;
    r.word_count = N;
    for (U i = 0; i < N; ++i) r.words[i] = {WordSource::Constant, words[i]};
    return r;
}
struct Input {
    FragmentInfo f;
    BindingPlan b;
    Input(T words, U opcode, U flags, const Check& ctx, bool prt = true, bool sparse = false, std::array<U,4> sm = sampler) {
        auto i = DecodeImage({Format::Mimg, static_cast<std::uint16_t>(opcode), 0,
                              0xf0000100u | (opcode << 18) | flags, 0, 2}).value();
        const auto image = Inline(words);
        const auto isolated = ResolveBinding(image, {}, {});
        CHECK(isolated);
        auto v = ResolveMetalDirectImage(isolated.resources[0], i.comparison, i.da, std::cref(ctx),
                                         {prt, i.tfe, i.lwe, sparse});
        f.bindings.push_back({image, 1, v});
        if (i.needs_sampler) f.bindings.push_back({Inline(sm), 0, std::nullopt});
        f.images.push_back({0, i.needs_sampler ? 1u : kNoResource, i});
        b = ResolveBindings(f.bindings, {}, {});
        CHECK(b);
    }
    auto Make(const Check& ctx, bool prt = true) const {
        return MakeMetalDirectImagePlan(f, b, std::cref(ctx), prt);
    }
};

struct Context {
    std::string path;
    GuestMemoryMap map;
    std::vector<GuestMemoryRange> checked;
    std::vector<GuestMemoryRange> resident{{base, 4*page}};
    MetalDepthContents contents, rewritten;
    MetalGuestTexture copy{};
    int producer = 0, view = 0;
    Check c;
    Check::Epoch e{};
    Owner owner{Owner::Cpu};
    U complete{0xffff};
    bool stale{}, mismatch{}, deny{}, block{}, wrong_depth{}, wrong_slices{};
    Q stride{4*page}, bytes{4*page};
    U warnings{};
    explicit Context(Q extent = size) {
        char file[] = "authored-region-XXXXXX";
        const int fd = mkstemp(file);
        CHECK(fd >= 0 && !ftruncate(fd, extent));
        close(fd);
        path = std::filesystem::absolute(file);
        Map(1, 0, extent);
        contents.Initialize({0,4});
        c.memory = &map;
        c.epoch = [&] { return e; };
        c.texture = [&](const Req&, const MetalGuestTexture& t) {
            copy = t;
            if (stale) ++copy.address;
            return MetalDirectTextureSource{owner, &copy, &producer, &view, complete};
        };
        c.depth = [&](const Req&, const MetalGuestSampledDepth& d) {
            auto s = d.surface;
            if (wrong_depth) ++s.address;
            auto slices = d.slices;
            if (wrong_slices) ++slices.first;
            return MetalDirectDepthSource{s, stride, bytes, &contents, &rewritten, resident,
                                            &producer, &view, slices, d.type};
        };
        c.matches = [&](const Req&, const void* v) { return v == &view && !mismatch; };
        c.hazard_free = [&](Owner o, const void* p, GuestMemoryRange r) {
            checked.push_back(r);
            return (o == owner || o == Owner::Depth) && p == &producer && !deny;
        };
        c.no_lod_warning = [&](const Req&) { ++warnings; return !block; };
    }
    void Map(U slot, Q offset, Q length) {
        CHECK(map.MapRegion(slot, base + offset, length, offset, 3, path.c_str(), false) == Status::Ok);
    }
    ~Context() {
        map.UnmapAll();
        CHECK(!unlink(path.c_str()));
    }
};
void FirstCubeOnly() {
    const auto on = [](const char* key) {
        const char* v = std::getenv(key);
        return v && v[0] == '1' && !v[1];
    };
    if (!on("ARMGT_DIRECT_CUBE_ARRAYS") || !on("ARMGT_DIRECT_CUBE_PREFIX")) return;
    Context t;
    constexpr U first = 246, last = 677, layers = last + 1 - first;
    const T words{base >> 8, (7u << 20) | (7u << 26), 7u | (7u << 14),
                  (11u << 28) | (1u << 25) | (13u << 20) | (3u << 16) | 0xfacu,
                  112u, first | (last << 13)};
    Input i(words, 36, 6u << 8, t.c);
    auto p = i.Make(t.c);
    CHECK(p && p->requirements.size() == 1 && p->Matches(i.b));
    const auto& r = p->requirements[0];
    CHECK(r.first_cube_only && r.UploadLayers() == 6 && r.backing_layers == layers);
    CHECK(r.native.layers == 1 && r.first_layer == first);
    CHECK(t.c.Ready(*p, i.b) && t.copy.layers == 6 && t.checked.size() == 4);
    CHECK(t.copy.guest_first_layer == first && t.copy.GuestReadBytes() < r.guest_bytes);
    for (U l = 0; l < 4; ++l) {
        const auto& mip = t.copy.mips[l];
        CHECK(t.checked[l].address == base + mip.guest_offset);
        CHECK(t.checked[l].size == t.copy.GuestLayerBytes(mip) * layers);
    }
    auto changed = *p;
    changed.images[0].sampled_layer_prefix.reset();
    CHECK(!t.c.Ready(changed,i.b));
    changed = *p;
    changed.requirements[0].array = true;
    CHECK(!t.c.Ready(changed,i.b));
    t.complete = 7;
    CHECK(!t.c.Ready(*p, i.b));
    t.complete = 15;
    t.map.MarkGpuWritten(base + r.guest_bytes - 1, 1);
    CHECK(!t.c.Ready(*p, i.b));
}

void FullColorPrt() {
    using Stage = Check::ColorStage;
    constexpr MetalDirectImageOptions abi{.allow_resident_prt = true, .defer_prt_color = true};
    const auto words = [](U w, U h, bool srgb) {
        const U levels = static_cast<U>(std::bit_width(std::max(w, h)));
        return T{base >> 8, (41u << 20) | ((srgb ? 9u : 0u) << 26), (w - 1) | ((h - 1) << 14),
                 (9u << 28) | (16u << 20) | ((levels - 1) << 16) | 0xfacu};
    };
    const auto type = [&](const T& desc, bool array = false) {
        const auto data = ResolveBinding(Inline(desc), {}, {});
        CHECK(data);
        return ResolveMetalDirectImage(data.resources[0], false, array, {}, abi);
    };
    auto tested = words(512, 512, false);
    auto data = ResolveBinding(Inline(tested), {}, {});
    CHECK(!ResolveMetalDirectImage(data.resources[0], false, false, {}, {.allow_resident_prt = true}));
    CHECK(!ResolveMetalDirectImage(data.resources[0], false, false, {}, {.defer_prt_color = true}));
    CHECK(!ResolveMetalDirectImage(data.resources[0], true, false, {}, abi));
    for (const auto& [index, mask] : std::array<std::pair<U,U>,10>{{
             {0,1u}, {1,1u<<8}, {1,1u<<20}, {1,1u<<26}, {2,1u},
             {3,3u<<12}, {3,1u<<16}, {3,1u<<20}, {3,4u<<28}, {4,1u}}}) {
        auto bad = tested;
        bad[index] ^= mask;
        CHECK(!type(bad));
    }
    CHECK(!type(words(512, 192, false)));
    Context t;
    const auto ordinary = t.c.hazard_free;
    t.c.hazard_free = [&](Owner o, const void* p, GuestMemoryRange r) {
        if (p == &t.map) return o == Owner::Cpu && r.address == base && r.size && !t.deny;
        return ordinary(o, p, r);
    };
    const auto staging = [&](const Req& req) { return t.c.StageColorPrt(req) == Stage::Ready; };
    const auto make = [&](const T& desc, U flags) {
        FragmentInfo f;
        auto i = DecodeImage({Format::Mimg, 32, 0, 0xf0000f00u | (32u << 18) | flags, 0, 2}).value();
        f.bindings.push_back({Inline(desc), 1, type(desc, i.da)});
        f.bindings.push_back({Inline(sampler), 0, std::nullopt});
        f.images.push_back({0, 1, i});
        return f;
    };
    for (const auto& shape : std::array<std::pair<U,U>,8>{{
             {256,128}, {128,128}, {128,256}, {512,512}, {256,256}, {256,2048}, {1024,512}, {32,256}}}) {
        for (const bool srgb : {false,true}) {
            for (const U flags : {0u,da}) {
                auto f = make(words(shape.first, shape.second, srgb), flags);
                const auto v = f.bindings[0].image;
                CHECK(v && v->kind == ImageKind::D2 && v->scalar == ImageScalar::Float &&
                      !v->known_zero_status && !v->sparse_depth_status && !v->null_depth_comparison);
                const auto b = ResolveBindings(f.bindings, {}, {});
                CHECK(!MakeMetalDirectImagePlan(f, b, {}, true));
                CHECK(!MakeMetalDirectImagePlan(f, b, staging, false));
                const auto p = MakeMetalDirectImagePlan(f, b, staging, true);
                CHECK(p && !p->Matches(b));
                const auto& r = p->requirements[0];
                CHECK(r.FullColorPrtShape() && r.prt && !r.status &&
                      r.native.format == (srgb ? MetalGuestTextureFormat::Bc7Srgb : MetalGuestTextureFormat::Bc7Unorm));
                Check missing = t.c;
                missing.texture = {};
                CHECK(!missing.Ready(*p, b)); // CPU staging proof cannot confer draw readiness
                t.checked.clear();
                CHECK(t.c.Ready(*p, b) && t.checked.size() == r.native.levels);
                Q end = base;
                for (const auto& run : t.checked) {
                    CHECK(run.address == end && run.size);
                    end += run.size;
                }
                CHECK(end == base + r.guest_bytes);
                for (U j = 0; j < r.native.levels; ++j) {
                    t.complete = 0xffffu ^ (1u << j);
                    CHECK(!t.c.Ready(*p, b));
                }
                t.complete = 0xffffu;
            }
        }
    }
    for (const auto& [width, height, first] : std::array<std::array<U,3>,3>{{
             {512,512,2}, {512,256,1}, {256,512,1}}}) {
        auto tail = words(width, height, false);
        tail[3] |= first << 12;
        auto view = make(tail, 0);
        const auto bound = ResolveBindings(view.bindings, {}, {});
        const auto plan = MakeMetalDirectImagePlan(view, bound, staging, true);
        CHECK(plan && plan->requirements[0].native.width == (width >> first) &&
              plan->requirements[0].native.height == (height >> first));
        const auto& req = plan->requirements[0];
        t.checked.clear();
        CHECK(t.c.Ready(*plan, bound) && t.checked.size() == 10-first);
        CHECK(t.checked.front().address > base &&
              t.checked.back().address + t.checked.back().size == base + req.guest_bytes);
        t.map.MarkGpuWritten(base, 4);
        CHECK(t.c.StageColorPrt(req) == Stage::Gpu);
        t.map.ClearSubresourceGpuWritten(base, 4);
        const Q offset = t.checked.front().address - base;
        t.map.UnmapAll();
        t.Map(1, offset, size-offset);
        CHECK(t.c.StageColorPrt(req) == Stage::Ready && t.c.Ready(*plan, bound));
        t.deny = true;
        CHECK(t.c.StageColorPrt(req) == Stage::Hazard && !t.c.Ready(*plan, bound));
        t.deny = false;
        t.map.MarkGpuWritten(base + offset, 4);
        CHECK(t.c.StageColorPrt(req) != Stage::Ready && !t.c.Ready(*plan, bound));
        t.map.ClearSubresourceGpuWritten(base + offset, 4);
        t.map.UnmapAll();
        t.Map(1, offset + page, size-offset-page);
        CHECK(t.c.StageColorPrt(req) == Stage::Hole && !t.c.Ready(*plan, bound));
        t.map.UnmapAll();
        t.Map(1, 0, size);
        tail[3] ^= 1u << 16;
        CHECK(!type(tail));
    }
    for (U flags : {tfe, tfe | lwe}) {
        auto f = make(tested, flags);
        auto b = ResolveBindings(f.bindings, {}, {});
        CHECK(!MakeMetalDirectImagePlan(f, b, staging, true));
        f.bindings[0].image->known_zero_status = true;
        CHECK(!MakeMetalDirectImagePlan(f, b, staging, true));
    }
    auto f = make(tested, 0);
    auto b = ResolveBindings(f.bindings, {}, {});
    auto p = MakeMetalDirectImagePlan(f, b, staging, true);
    CHECK(p && t.c.Ready(*p, b));
    const auto& req = p->requirements[0];
    auto altered = req;
    --altered.guest_bytes;
    CHECK(t.c.StageColorPrt(altered) == Stage::Shape);
    altered = req;
    ++altered.native.layers;
    CHECK(t.c.StageColorPrt(altered) == Stage::Shape);
    auto modified = b;
    modified.flat_words[BindingDword(0)+3] ^= 1u << 16;
    CHECK(!t.c.Ready(*p, modified));
    t.stale = true; CHECK(!t.c.Ready(*p, b)); t.stale = false;
    t.mismatch = true; CHECK(!t.c.Ready(*p, b)); t.mismatch = false;
    t.deny = true;
    CHECK(t.c.StageColorPrt(req) == Stage::Hazard && !t.c.Ready(*p, b));
    t.deny = false;
    auto failed = t.c;
    failed.hazard_free = {};
    CHECK(failed.StageColorPrt(req) == Stage::Hazard);
    failed.hazard_free = [](auto, auto, auto) -> bool { throw 2; };
    CHECK(failed.StageColorPrt(req) == Stage::Hazard);
    failed.hazard_free = [&](auto, auto, auto) { ++t.e[0]; return true; };
    CHECK(failed.StageColorPrt(req) == Stage::Hazard);
    failed.hazard_free = [&](auto, auto, auto) { t.Map(1, 0, size); return true; };
    CHECK(failed.StageColorPrt(req) == Stage::Hazard);
    for (Q offset : {Q{0}, page, req.guest_bytes - 1}) {
        t.map.MarkGpuWritten(base + offset, 1);
        CHECK(t.c.StageColorPrt(req) == Stage::Gpu && !t.c.Ready(*p, b));
        t.map.ClearSubresourceGpuWritten(base + offset, 1);
    }
    CHECK(t.map.MapRegion(2,base+2*size,page,0,3,t.path.c_str(),false)==Status::Ok);
    CHECK(t.c.StageColorPrt(req) == Stage::Backing && !t.c.Ready(*p,b));
    CHECK(t.map.UnmapRegion(2)==Status::Ok);
    CHECK(t.c.StageColorPrt(req) == Stage::Ready);
    t.Map(1,0,page);
    t.Map(2,2*page,size-2*page);
    CHECK(t.c.StageColorPrt(req) == Stage::Hole && !t.c.Ready(*p, b));
    t.Map(3,page,page);
    const GuestMemoryRange range{base, req.guest_bytes};
    CHECK(!t.map.HasUniqueBacking(range)); // still no single mapping
    CHECK(t.map.HasUniqueMappedCoverage(range));
    CHECK(t.c.StageColorPrt(req) == Stage::Ready && t.c.Ready(*p, b));
    std::vector<std::byte> bytes(range.size);
    std::vector<GuestMemoryRange> pages;
    CHECK(t.map.ReadSparseCpuBuffer(base, bytes, pages));
    CHECK(pages.size() == 1 && pages[0].address == base && pages[0].size == range.size);
    // A second VA exposing one intermediate backing page invalidates the whole view.
    CHECK(t.map.MapRegion(4, base + 2*size, page, page, 3, t.path.c_str(), false) == Status::Ok);
    CHECK(!t.map.HasUniqueMappedCoverage(range));
    CHECK(t.c.StageColorPrt(req) == Stage::Backing && !t.c.Ready(*p, b));
    CHECK(t.map.UnmapRegion(4) == Status::Ok);
    CHECK(t.map.HasUniqueMappedCoverage(range));
    t.map.UnmapAll();
    t.Map(1, 0, 8*page);
    CHECK(t.c.StageColorPrt(req) == Stage::Ready);
    // Independent file offsets still overlap the same guest virtual address.
    CHECK(t.map.MapRegion(2, base + page, page, 16*page, 3, t.path.c_str(), false) == Status::Ok);
    CHECK(!t.map.HasFileAliases() && t.map.IsValidMapping(range.address, range.size));
    CHECK(!t.map.HasUniqueMappedCoverage(range));
    CHECK(!t.map.HasUniqueMappedCoverage({base + page + 16, 1}));
    CHECK(t.map.HasUniqueMappedCoverage({base, page}));
    // ReadLocked cannot resume an earlier mapping after a shorter overlay.
    CHECK(!t.map.HasUniqueMappedCoverage({base + 2*page, page}));
    CHECK(t.c.StageColorPrt(req) == Stage::Backing && !t.c.Ready(*p, b));
    CHECK(t.map.UnmapRegion(2) == Status::Ok);
    CHECK(t.map.MapRegion(2, base, page, 16*page, 3, t.path.c_str(), false) == Status::Ok);
    CHECK(t.c.StageColorPrt(req) == Stage::Backing && !t.c.Ready(*p, b));
    CHECK(t.map.UnmapRegion(2) == Status::Ok);
    CHECK(!t.map.HasUniqueMappedCoverage({base, 0}));
    CHECK(!t.map.HasUniqueMappedCoverage({UINT64_MAX - 1, 2}));
    CHECK(!t.map.HasUniqueMappedCoverage({base - 1, 2}));
    CHECK(!t.map.HasUniqueMappedCoverage({base + 8*page - 1, 2}));
    CHECK(t.c.StageColorPrt(req) == Stage::Ready && t.c.Ready(*p, b));
}

void ColorViews() {
    Context t;
    Input i(Color(), 32, 0, t.c);
    const auto p = i.Make(t.c);
    CHECK(p && t.c.Ready(*p, i.b));
    CHECK(t.checked.size() == 3 && t.checked[0].address == base && t.checked[0].size == page);
    const auto last = t.checked[2];
    t.complete = 3;
    CHECK(!t.c.Ready(*p, i.b));
    t.complete = 7;
    t.map.MarkGpuWritten(last.address + last.size - 1, 1);
    CHECK(!t.c.Ready(*p, i.b));
    t.owner = Owner::Gpu;
    CHECK(t.c.Ready(*p, i.b));
    t.owner = Owner::Missing;
    CHECK(!t.c.Ready(*p, i.b));
    t.owner = Owner::Cpu;
    t.map.ClearSubresourceGpuWritten(last.address + last.size - 1, 1);
    CHECK(t.c.Ready(*p, i.b));
    t.stale = true;
    CHECK(!t.c.Ready(*p, i.b));
    t.stale = false;
    t.mismatch = true;
    CHECK(!t.c.Ready(*p, i.b));
    t.mismatch = false;
    t.deny = true;
    CHECK(!t.c.Ready(*p, i.b));
    t.deny = false;
    CHECK(t.map.MapRegion(2, base + 2*size, page, 0, 3, t.path.c_str(), false) == Status::Ok);
    CHECK(!t.c.Ready(*p, i.b));
    CHECK(t.map.UnmapRegion(2) == Status::Ok);
    CHECK(t.c.Ready(*p, i.b));
    CHECK(t.map.UnmapRegion(1) == Status::Ok);
    t.Map(1, 0, page);
    CHECK(!t.c.Ready(*p, i.b));
    t.Map(2, page, size - page);
    CHECK(t.c.Ready(*p, i.b));
    auto bad = i.b;
    ++bad.flat_words[16];
    CHECK(!t.c.Ready(*p, bad));
    auto fail = t.c;
    fail.texture = [](const Req&, const MetalGuestTexture&) { return MetalDirectTextureSource{}; };
    CHECK(!fail.Ready(*p, i.b));
    fail = t.c;
    fail.matches = [&](const Req&, const void*) { ++t.e[2]; return true; };
    CHECK(!fail.Ready(*p, i.b));
    fail.matches = [&](const Req&, const void*) { t.map.MarkGpuWritten(base + 20*page, 1); return true; };
    CHECK(!fail.Ready(*p, i.b));
    fail.matches = [&](const Req&, const void*) { t.Map(2, page, size - page); return true; };
    CHECK(!fail.Ready(*p, i.b));
    fail.matches = [](const Req&, const void*) -> bool { throw 42; };
    CHECK(!fail.Ready(*p, i.b));
    fail = t.c;
    fail.epoch = {};
    CHECK(!fail.Ready(*p, i.b));
}
void DenseUploadRanges() {
    using Stage = Check::ColorStage;
    Context t;
    auto a = Color(13);
    a[4] = 4; a[5] = 1 | (3u << 13);
    Input i(a, 32, da, t.c);
    const auto p = i.Make(t.c);
    CHECK(p && p->requirements.size() == 1);
    const auto& req = p->requirements.front();
    const auto stage = [&] { return t.c.StageColor(req); };
    t.c.hazard_free = [&](Owner o, const void* source, GuestMemoryRange r) {
        t.checked.push_back(r);
        return o == Owner::Cpu && source == &t.map && !t.deny;
    };
    t.checked.clear();
    CHECK(stage() == Stage::Ready && t.checked.size() == 3);
    CHECK(t.checked[0].address == base + page && t.checked[0].size == page*3);
    CHECK(t.checked[1].address == base + 5*page + page/4 && t.checked[1].size == 3*page/4);
    t.map.MarkGpuWritten(base, page);
    t.map.MarkGpuWritten(base + 4*page, page);
    CHECK(stage() == Stage::Ready);
    t.map.MarkGpuWritten(base + 4*page - 1, 1);
    CHECK(stage() == Stage::Gpu);
    t.map.ClearSubresourceGpuWritten(base, size);
    t.deny = true;
    CHECK(stage() == Stage::Hazard);
    t.deny = false;
    CHECK(t.map.UnmapRegion(1) == Status::Ok);
    t.Map(1, page, page);
    CHECK(stage() == Stage::Hole);
    t.Map(2, 2*page, size - 2*page);
    CHECK(!t.map.HasUniqueBacking({base + page, 3*page}) && stage() == Stage::Ready);
    CHECK(t.map.MapRegion(3, base + 2*size, page, page, 3, t.path.c_str(), false) == Status::Ok);
    CHECK(stage() == Stage::Backing);
    CHECK(t.map.UnmapRegion(3) == Status::Ok);
    CHECK(stage() == Stage::Ready);
    for (unsigned n = 0; n < 6; ++n) {
        auto bad = req;
        if (n == 0) ++bad.native.samples;
        if (n == 1) ++bad.first_layer;
        if (n == 2) --bad.guest_bytes;
        if (n == 3) bad.status = true;
        if (n == 4) bad.prt = true;
        if (n == 5) ++bad.address;
        CHECK(t.c.StageColor(bad) == Stage::Shape);
    }
    t.c.hazard_free = [&](Owner, const void*, GuestMemoryRange) { ++t.e[0]; return true; };
    CHECK(stage() == Stage::Hazard);
}

void TextureRanges() {
    Context t;
    auto a = Color(13);
    a[4] = 4; a[5] = 1 | (3u << 13);
    Input i(a, 32, da, t.c);
    auto p = i.Make(t.c);
    CHECK(p && t.c.Ready(*p,i.b));
    CHECK(t.checked.size() == 3 && t.checked[0].address == base + page && t.checked[0].size == page*3);
    CHECK(t.checked[1].address == base + 5*page + page/4 && t.checked[1].size == 3*page/4);
    // Both unselected prefix and inter-mip padding must be ignored.
    t.map.MarkGpuWritten(base, page);
    t.map.MarkGpuWritten(base + 4*page, page);
    CHECK(t.c.Ready(*p,i.b));
    t.map.MarkGpuWritten(base + page, 1);
    CHECK(!t.c.Ready(*p,i.b));
    t.map.ClearSubresourceGpuWritten(base, size);
    for (U tile : {16u,17u}) {
        Input thin(Color(9,tile), 32, 0, t.c);
        CHECK(!thin.Make(t.c, false));
        p = thin.Make(t.c);
        CHECK(p && !p->Matches(thin.b) && t.c.Ready(*p,thin.b));
        t.complete = 5;
        CHECK(!t.c.Ready(*p,thin.b));
        t.complete = 7;
    }
    auto v = Color(10,19,2); v[4] = 4;
    Input volume(v,32,0,t.c);
    p = volume.Make(t.c);
    t.checked.clear();
    CHECK(p && t.c.Ready(*p,volume.b));
    CHECK(t.checked.size() == 2 && t.checked[0].size == 8*page);
    auto cube = Color(11); cube[5] = 5u << 13;
    Input ci(cube,32,0,t.c);
    p = ci.Make(t.c);
    t.checked.clear();
    CHECK(p && t.c.Ready(*p,ci.b));
    CHECK(t.checked[0].size == 6*page);
    Input ms(Color(14),0,0,t.c);
    p = ms.Make(t.c);
    CHECK(p && !t.c.Ready(*p,ms.b));
    t.owner = Owner::Gpu;
    CHECK(t.c.Ready(*p,ms.b));
}
void LargeSparseDepthAtlas() {
    Context t;
    using Transfer = MetalDirectSparseDepthUpload;
    MetalGuestDepthSurface s{base, 12288, 12288, MetalGuestTextureFormat::Depth16, 6};
    CHECK(t.map.UnmapRegion(1) == Status::Ok);
    auto empty = Transfer::Plan(t.map, s, 0);
    CHECK(empty && !empty->Bytes() && empty->Copy(t.map, {}));
    t.Map(1,0,page);
    const auto offset = 49*page; // page (1,1) of a 48-column backing
    CHECK(t.map.MapRegion(2, base+offset, page, page, 3, t.path.c_str(), false) == Status::Ok);
    CHECK(!empty->Copy(t.map, {}));
    CHECK(!Transfer::Plan(t.map,s,2*page-1));
    std::vector<std::byte> source(page), tiled(page), dest(2*page);
    for (Q i = 0; i < page; ++i) source[i] = std::byte((i*37 + i/743) & 255);
    auto a = s;
    a.width = 256; a.height = 128;
    const auto layout = DescribeMetalDepthBacking(a,page,1);
    CHECK(layout && layout->Retile(layout->mips.front(), source, tiled));
    CHECK(t.map.WriteDirect(base+offset,tiled.data(),tiled.size()));
    const auto upload = Transfer::Plan(t.map,s,2*page);
    CHECK(upload && upload->Bytes()==2*page && upload->Tiles().size()==2 &&
          upload->Tiles()[0].x==0 && upload->Tiles()[0].y==0 &&
          upload->Tiles()[1].x==256 && upload->Tiles()[1].y==128);
    CHECK(!upload->Copy(t.map,source));
    CHECK(upload->Copy(t.map,dest));
    CHECK(std::all_of(dest.begin(), dest.begin()+page, [](auto b) { return b == std::byte{0}; }));
    CHECK(std::equal(source.begin(),source.end(),dest.begin()+page));
    CHECK(!upload->CopyTiles(t.map,2,source));
    CHECK(!upload->CopyTiles(t.map,1,std::span(dest).first(page-1)));
    std::fill(dest.begin(),dest.end(),std::byte{1});
    CHECK(upload->CopyTiles(t.map,1,std::span(dest).first(page)));
    CHECK(std::equal(source.begin(),source.end(),dest.begin()) && dest[page]==std::byte{1});
    CHECK(t.map.UnmapRegion(2) == Status::Ok);
    CHECK(t.map.MapRegion(3, base+offset, page, 2*page, 3, t.path.c_str(), false) == Status::Ok);
    CHECK(!upload->Copy(t.map,dest));
    auto remap = Transfer::Plan(t.map,s,2*page);
    CHECK(remap);
    t.map.MarkGpuWritten(base+offset,page);
    CHECK(!remap->Copy(t.map,dest) && !Transfer::Plan(t.map,s,2*page));
    t.map.ClearGpuWritten(base+offset,page);
    CHECK(t.map.UnmapRegion(3)==Status::Ok);
    t.Map(4,page,page/2);
    CHECK(!Transfer::Plan(t.map,s,2*page));
}

void SparseDepth() {
    Context t;
    Input i(D16(), 40, tfe|lwe, t.c);
    CHECK(!i.Make(t.c, false));
    const auto p = i.Make(t.c);
    CHECK(p && !p->Matches(i.b) && t.c.Ready(*p, i.b));
    CHECK(t.warnings == 3 && t.checked.size() == 3 && t.checked[0].size == 4*page);
    auto bad = t.c;
    bad.no_lod_warning = {};
    CHECK(!bad.Ready(*p, i.b));
    t.block = true;
    CHECK(!t.c.Ready(*p,i.b));
    t.block = false;
    const auto req = p->requirements[0];
    for (auto r : std::vector<std::vector<GuestMemoryRange>>{
            {}, {{base, 3*page}}, {{base + page,3*page}}, {{base, page}, {base + 2*page,2*page}},
            {{base, page/2},{base + page/2,7*page/2}}, {{base,2*page},{base+page,2*page}},
            {{base,4*page+1}}, {{base,UINT64_MAX}}}) {
        t.resident = r;
        CHECK(!t.c(req) && !t.c.Ready(*p,i.b));
    }
    t.resident = {{base,page},{base+page,3*page}};
    CHECK(t.c(req));
    t.deny = true;
    CHECK(!t.c(req));
    t.deny = false;
    t.wrong_depth = true;
    CHECK(!t.c(req));
    t.wrong_depth = false;
    t.wrong_slices = true;
    CHECK(!t.c(req));
    t.wrong_slices = false;
    t.rewritten.Initialize({0,1});
    CHECK(!t.c(req));
    t.rewritten.Invalidate({0,1});
    t.contents.Invalidate({0,1});
    CHECK(!t.c(req));
    t.contents.Initialize({0,1});
    t.stride -= 1;
    CHECK(!t.c(req));
    t.stride += 1;
    CHECK(t.map.UnmapRegion(1) == Status::Ok);
    t.Map(1,0,page);
    t.Map(2,2*page,2*page);
    CHECK(!t.c(req));
    t.Map(3,page,page);
    CHECK(t.c(req));
    auto warn = D16(); warn[6] = 1;
    const auto warnings = t.warnings;
    Input w(warn, 40, tfe|lwe, t.c);
    CHECK(!w.Make(t.c));
    Input plain(warn, 40, tfe, t.c);
    const auto only = plain.Make(t.c);
    CHECK(only && bad.Ready(*only, plain.b) && t.warnings == warnings);
    // Force the LWE use back in after a TFE-only type lookup.
    plain.f.images[0].instruction.lwe = true;
    CHECK(!plain.Make(t.c));
    Input disabled(D16(),40,tfe|lwe,t.c,false);
    CHECK(!disabled.Make(t.c));
}
void PartialDepthSeed() {
    using Seed = MetalDirectDepthSeed;
    Context t;
    const MetalGuestDepthSurface surface{base, 256, 256, MetalGuestTextureFormat::Depth32, 0};
    auto layout = DescribeMetalDepthBacking(surface, Seed::kBytes, 2);
    CHECK(layout && layout->mips.size() == 1);
    CHECK(!Seed::Capture(t.map, surface, 2, 2));
    auto bad = surface;
    bad.tile_mode = 1;
    CHECK(!Seed::Capture(t.map, bad, 1, 2));
    bad = surface;
    bad.width = 128;
    CHECK(!Seed::Capture(t.map, bad, 0, 2));

    auto zero = Seed::Capture(t.map, surface, 1, 2);
    CHECK(zero && zero->AllZero() && zero->Matches(t.map));
    std::vector<float> linear(Seed::kBytes / sizeof(float));
    for (unsigned i = 0; i < linear.size(); ++i) linear[i] = float(i) / float(linear.size());
    std::vector<std::byte> tiled(Seed::kBytes);
    std::vector<float> restored(linear.size(), -1.0f);
    CHECK(zero->Decode(std::as_writable_bytes(std::span(restored))));
    CHECK(std::ranges::all_of(restored, [](float z) { return z == 0.f; }));
    for (unsigned slice : {1u, 0u}) {
        const Q a = base + slice * Seed::kBytes;
        CHECK(layout->Retile(layout->mips.front(), std::as_bytes(std::span(linear)), tiled, slice));
        CHECK(t.map.WriteDirect(a, tiled.data(), tiled.size()));
        CHECK(!zero->Matches(t.map));
        t.map.MarkGpuWritten(base + (1 - slice) * Seed::kBytes, Seed::kBytes);
        auto seed = Seed::Capture(t.map, surface, slice, 2);
        CHECK(seed && seed->Slice() == slice && seed->Matches(t.map) && !seed->AllZero());
        std::ranges::fill(restored, -1.0f);
        auto dest = std::as_writable_bytes(std::span(restored));
        CHECK(!seed->Decode(dest.subspan(4)));
        CHECK(seed->Decode(dest) && restored == linear);
        t.map.MarkGpuWritten(a + page, page);
        CHECK(!seed->Matches(t.map) && !Seed::Capture(t.map, surface, slice, 2));
        t.map.ClearGpuWritten(base, 2 * Seed::kBytes);
        CHECK(t.map.WriteDirect(a + 123, "\x5a", 1));
        CHECK(!seed->Matches(t.map));
        auto fresh = Seed::Capture(t.map, surface, slice, 2);
        CHECK(fresh && fresh->Matches(t.map));
        t.Map(1, 0, size);
        CHECK(!fresh->Matches(t.map));
    }
    CHECK(t.map.MapRegion(2, base + 2*size, page, 0, 3, t.path.c_str(), false) == Status::Ok);
    CHECK(!Seed::Capture(t.map, surface, 0, 2));
}

void DenseShadowLayers() {
    using Seed = MetalDirectDepthSeed;
    static_assert(Seed::kMaxLayers >= 10 && Seed::kMaxLayers < 32);
    Context t(Seed::kMaxLayers * Seed::kBytes);
    const MetalGuestDepthSurface surface{base, 256, 256, MetalGuestTextureFormat::Depth32, 0};
    CHECK(!Seed::Capture(t.map, surface, 0, 0));
    CHECK(!Seed::Capture(t.map, surface, 0, Seed::kMaxLayers + 1));
    CHECK(!Seed::MissingMask({1, 3}, {}, {}));
    CHECK(!Seed::MissingMask({0, 0}, {}, {}));
    CHECK(!Seed::MissingMask({0, Seed::kMaxLayers + 1}, {}, {}));
    for (unsigned n = 1; n <= Seed::kMaxLayers; ++n) {
        MetalDepthContents available, gpu;
        const MetalDepthSlices view{0, n};
        T words = D32Array();
        words[2] = 255u | (255u << 14);
        words[4] = (255u << 13) | (n - 1);
        words[5] = (n - 1) << 13;
        const auto cpu = Seed::FullArray(words);
        CHECK(cpu && cpu->surface == surface && cpu->slices == view);
        auto reject = [&](unsigned word, U value) {
            auto altered = words;
            altered[word] = value;
            CHECK(!Seed::FullArray(altered));
        };
        reject(0, 0);
        reject(1, 2u << 20); // D16
        reject(2, 255u | (127u << 14));
        reject(3, words[3] | (1u << 20)); // other tile layout
        reject(3, words[3] | (1u << 16)); // mip levels
        reject(3, (9u << 28) | 0xfacu);  // not an array
        reject(4, (511u << 13) | (n - 1)); // padded pitch
        reject(4, words[4] + 1); // slice subset
        reject(5, words[5] | 1u);
        reject(6, 1u << 22); // compression
        const unsigned all = (1u << n) - 1;
        CHECK(Seed::MissingMask(view, available, gpu) == all);
        auto layout = DescribeMetalDepthBacking(surface, Seed::kBytes, n);
        CHECK(layout && layout->mips.size() == 1);
        std::vector<std::byte> tiled(Seed::kBytes), output(Seed::kBytes);
        std::vector<Seed> seeds;
        for (unsigned i = 0; i < n; ++i) {
            const Q a = base + i * Seed::kBytes;
            std::vector<std::byte> expected(Seed::kBytes);
            if (i % 2) {
                // Nonuniform bits make a wrong array-layer swizzle fail.
                for (std::size_t p = 0; p < expected.size(); ++p)
                    expected[p] = std::byte((p ^ (p >> 10) ^ (p >> 15) ^ (i * 37)) & 255);
            }
            CHECK(layout->Retile(layout->mips.front(), expected, tiled, i));
            CHECK(t.map.WriteDirect(a, tiled.data(), tiled.size()));
            auto seed = Seed::Capture(t.map, surface, i, n);
            CHECK(seed && seed->Matches(t.map) && seed->Slice() == i);
            CHECK(seed->AllZero() == !(i % 2));
            CHECK(seed->Decode(output) && output == expected);
            seeds.push_back(std::move(*seed));

            gpu.Initialize({i, 1});
            CHECK(!Seed::MissingMask(view, available, gpu));
            available.Initialize({i, 1});
            CHECK(Seed::MissingMask(view, available, gpu) == (all & ~((1u << (i + 1)) - 1)));
        }
        CHECK(std::ranges::all_of(seeds, [&](const auto& s) { return s.Matches(t.map); }));
        const unsigned last = n - 1;
        const Q changed = base + last * Seed::kBytes;
        t.map.MarkGpuWritten(changed + page, page);
        CHECK(!seeds.back().Matches(t.map) && !Seed::Capture(t.map, surface, last, n));
        for (unsigned i = 0; i < last; ++i) CHECK(seeds[i].Matches(t.map));
        t.map.ClearGpuWritten(changed, Seed::kBytes);
    }
}

void DepthAvailability() {
    Context t;
    Input i(D32Array(),40,da,t.c);
    unsigned calls = 0;
    const auto lookup = [&](Q address) { ++calls; return address == base; };
    i.f.images.push_back(i.f.images.front());
    CHECK(MayBindDirectDepth(i.f, i.b, lookup) && calls == 1);
    auto changed = i.b;
    ++changed.resources.front().words[0];
    CHECK(!MayBindDirectDepth(i.f, changed, lookup) && calls == 2);
    CHECK(!MayBindDirectDepth(i.f, {}, lookup) && calls == 2);
    i.f.bindings.front().metadata_only = true;
    CHECK(MayBindDirectDepth(i.f, changed, lookup) && calls == 2);
    Input ordinary(Color(),32,0,t.c);
    CHECK(MayBindDirectDepth(ordinary.f, ordinary.b, lookup) && calls == 2);
    // Only an actual lookup miss may publish a resource index. Duplicate
    // taps, malformed bindings and inactive views must not leave a stale one.
    i.f.bindings.front().metadata_only = false;
    U missing = 7;
    CHECK(MayBindDirectDepth(i.f, i.b, lookup, &missing) && missing == kNoResource && calls == 3);
    CHECK(!MayBindDirectDepth(i.f, changed, lookup, &missing) && missing == 0 && calls == 4);
    CHECK(!MayBindDirectDepth(i.f, {}, lookup, &missing) && missing == kNoResource && calls == 4);
    auto malformed = changed;
    malformed.resources.front().word_count = 4;
    missing = 0;
    CHECK(!MayBindDirectDepth(i.f, malformed, lookup, &missing) && missing == kNoResource && calls == 4);
    auto multi = i.f;
    auto bound = i.b;
    multi.bindings.push_back(i.f.bindings.front());
    multi.images.push_back(i.f.images.front());
    multi.images.back().resource = 2;
    bound.resources.push_back(changed.resources.front());
    CHECK(!MayBindDirectDepth(multi, bound, lookup, &missing) && missing == 2 && calls == 6);
    multi.bindings[2].metadata_only = true;
    CHECK(MayBindDirectDepth(multi, bound, lookup, &missing) && missing == kNoResource && calls == 7);
}
void ArrayDepth() {
    Context t;
    t.stride = 2*page;
    t.bytes = 8*page;
    Input i(D32Array(),40,da,t.c);
    const auto p = i.Make(t.c);
    CHECK(p && p->requirements.front().guest_bytes == 0 && t.c.Ready(*p,i.b));
    CHECK(t.checked.size() == 1 && t.checked[0].size == 6*page && t.checked[0].address == base + 2*page);
    t.rewritten.Initialize({0,1});
    CHECK(t.c.Ready(*p,i.b));
    t.rewritten.Initialize({3,1});
    CHECK(!t.c.Ready(*p,i.b));
    t.rewritten.Invalidate({3,1});
    t.bytes -= 1;
    CHECK(!t.c.Ready(*p,i.b));
    t.bytes += 1;
    t.contents.Invalidate({2,1});
    CHECK(MayBindDirectDepth(i.f,i.b,[](Q address) { return address == base; }));
    CHECK(!t.c.Ready(*p,i.b));
}
void CachedDepthCrop() {
    Context t;
    t.stride = t.bytes = 2*page;
    // The visible D32 rectangle is smaller than its 256 x 128 backing.
    const T words{base >> 8, (4u << 20) | (7u << 26), 239 | (111u << 14),
                  (9u << 28) | 0xfacu, 255u << 13};
    Input i(words,40,0,t.c);
    const auto p = i.Make(t.c);
    CHECK(p && !t.c.Ready(*p,i.b)); // A padded attachment alone cannot be sampled.
    const auto lookup = t.c.depth;
    t.c.depth = [&](const Req& r, const MetalGuestSampledDepth& d) {
        auto src = lookup(r,d);
        src.cached_crop = true;
        return src;
    };
    CHECK(t.c.Ready(*p,i.b));
    CHECK(t.checked.size()==1 && t.checked[0].address==base && t.checked[0].size==2*page);
    const auto& req = p->requirements.front();
    CHECK(req.native.width==240 && req.native.height==112);
    auto bad = req;
    bad.native.width = 256;
    CHECK(!t.c(bad));
    bad = req;
    bad.native.height = 128;
    CHECK(!t.c(bad));
    bad = req;
    bad.guest_bytes -= 1;
    CHECK(!t.c(bad));
    bad = req;
    bad.array = true;
    CHECK(!t.c(bad));
    bad = req;
    bad.status = true;
    CHECK(!t.c(bad));
    t.mismatch = true;
    CHECK(!t.c.Ready(*p,i.b));
    t.mismatch = false;
    t.deny = true;
    CHECK(!t.c.Ready(*p,i.b));
    t.deny = false;
    t.contents.Invalidate({0,1});
    CHECK(!t.c.Ready(*p,i.b));
    t.contents.Initialize({0,1});
    t.rewritten.Initialize({0,1});
    CHECK(!t.c.Ready(*p,i.b));
    t.rewritten.Invalidate({0,1});
    ++t.stride;
    ++t.bytes;
    CHECK(!t.c.Ready(*p,i.b));
    --t.stride;
    --t.bytes;
    // A cropped view cannot substitute for the original padded descriptor.
    T padded = words;
    padded[2] = 255 | (127u << 14);
    Input full(padded,40,0,t.c);
    const auto plain = full.Make(t.c);
    CHECK(plain && !t.c.Ready(*plain,full.b));
    t.c.depth = lookup;
    CHECK(t.c.Ready(*plain,full.b));
}
void SparseStatusViews() {
    Context t;
    CHECK(t.map.UnmapRegion(1) == Status::Ok);
    t.Map(1,0,page);
    t.Map(2,2*page,2*page);
    t.resident = {{base,page},{base+2*page,2*page}};
    const auto capture = [&] {
        return MetalDirectDepthMapping::Capture(t.map, {base,4*page}, t.resident, t.map.MappingGeneration());
    };
    auto mapping = capture();
    CHECK(mapping);
    const auto finder = t.c.depth;
    t.c.depth = [&](const Req& req, const MetalGuestSampledDepth& sample) {
        auto d = finder(req,sample);
        d.mapping = mapping.get();
        return d;
    };
    auto w = D16();
    w[6] = 0x300; // MIN_LOD_WARN is not assumed disabled in this path
    constexpr U flags = tfe | lwe | 1;
    constexpr std::array<U,4> observed{
        6u | (6u << 3) | (3u << 12), 4095u << 12, (1u << 20) | (1u << 22) | (2u << 24), 2u << 30};
    Input i(w,40,flags,t.c,true,true,observed);
    CHECK(i.f.bindings[0].image && !i.f.bindings[0].image->known_zero_status &&
          i.f.bindings[0].image->sparse_depth_status);
    CHECK(!i.Make(t.c));
    t.c.no_lod_warning = {};
    t.c.sparse_compare = [](const Req& r) {
        return r.sparse_depth_status && r.native.format == MetalGuestTextureFormat::Depth16 && r.prt;
    };
    const auto p = i.Make(t.c);
    CHECK(p && t.c.Ready(*p,i.b) && p->requirements.front().lod_warning);
    CHECK(!i.Make(t.c,false));
    CHECK(!p->Matches(i.b));
    auto no = t.c;
    no.sparse_compare = [](const Req&) { return false; };
    CHECK(!no.Ready(*p,i.b));
    no.sparse_compare = [](const Req&) -> bool { throw 1; };
    CHECK(!no.Ready(*p,i.b));
    const auto exact = t.resident;
    for (auto r : std::vector<std::vector<GuestMemoryRange>>{
        {}, {{base,4*page}}, {{base,page}}, {{base+2*page,2*page}},
        {{base,page},{base+page,2*page}}, {{base+page,page},{base+2*page,2*page}},
        {{base,2*page},{base+2*page,2*page}}, {{base,page},{base+2*page,UINT64_MAX}},
        {{base+2*page,2*page},{base,page}}, {{base,page/2},{base+2*page,2*page}}}) {
        t.resident = r;
        CHECK(!t.c.Ready(*p,i.b));
    }
    t.resident = exact;
    CHECK(t.c.Ready(*p,i.b));
    t.deny = true;
    CHECK(!t.c.Ready(*p,i.b));
    t.deny = false;
    // An unrelated mapping may change several times without changing this depth producer.
    t.Map(4,10*page,page);
    CHECK(t.c.Ready(*p,i.b));
    CHECK(t.c.Ready(*p,i.b));
    CHECK(t.map.UnmapRegion(4) == Status::Ok);
    CHECK(t.c.Ready(*p,i.b));
    CHECK(t.map.MapRegion(5,base+2*size,page,0,3,t.path.c_str(),false)==Status::Ok);
    CHECK(!t.c.Ready(*p,i.b));
    CHECK(t.map.UnmapRegion(5)==Status::Ok);
    CHECK(t.c.Ready(*p,i.b));
    // A same-address mapping at another file offset is not a physical
    // alias. It still makes this tile ambiguous for a residency proof.
    CHECK(t.map.MapRegion(4, base, page, 16*page, 3, t.path.c_str(), false) == Status::Ok);
    CHECK(!t.map.HasFileAliases() && !capture() && !t.c.Ready(*p,i.b));
    CHECK(t.map.UnmapRegion(4) == Status::Ok);
    CHECK(t.c.Ready(*p,i.b));
    t.Map(1,0,page); // identical guest addresses, new mapping identity
    CHECK(!t.c.Ready(*p,i.b));
    mapping = capture();
    CHECK(mapping && t.c.Ready(*p,i.b));
    t.Map(3,page,page); // old producer lacks one currently mapped page
    CHECK(!t.c.Ready(*p,i.b));
    CHECK(!capture());
    t.resident = {{base,4*page}};
    mapping = capture();
    CHECK(mapping && t.c.Ready(*p,i.b));
    CHECK(t.map.UnmapRegion(3)==Status::Ok);
    t.Map(3,page,page/2); // guest split within a hardware tile
    t.resident = {{base,3*page/2},{base+2*page,2*page}};
    CHECK(!capture());
    CHECK(!t.c.Ready(*p,i.b));
    CHECK(t.map.UnmapRegion(3)==Status::Ok);
    t.resident = exact;
    CHECK(t.map.UnmapRegion(1)==Status::Ok);
    for (U j=0;j<4;++j) t.Map(10+j,j*page/4,page/4);
    mapping = capture();
    CHECK(mapping && t.c.Ready(*p,i.b));
    t.Map(11,page/4,page/4);
    CHECK(!t.c.Ready(*p,i.b));
    mapping = capture();
    CHECK(mapping && t.c.Ready(*p,i.b));
    CHECK(!MetalDirectDepthMapping::Capture(t.map,{base,4*page},t.resident,t.map.MappingGeneration()-1));
    CHECK(!mapping->Matches(t.map,{base,3*page},t.resident));
    GuestMemoryMap different;
    CHECK(!mapping->Matches(different,{base,4*page},t.resident));
    for (U word = 0; word < 4; ++word) {
        for (U bit = 0; bit < 32; ++bit) {
            auto changed = observed;
            changed[word] ^= U{1} << bit;
            Input other(w,40,flags,t.c,true,true,changed);
            CHECK(!other.Make(t.c));
        }
    }
    for (U altered : {flags ^ tfe ^ lwe, flags ^ lwe, flags | da, flags ^ 1u}) {
        Input other(w,40,altered,t.c,true,true,observed);
        CHECK(!other.Make(t.c));
    }
    Input other(w,40,flags,t.c,true,true,observed);
    other.f.images.push_back({0,1,DecodeImage({Format::Mimg,47,0,0xf0000100u | (47u<<18),0,2}).value()});
    CHECK(!other.Make(t.c));
    other.f.images.pop_back();
    other.f.bindings[0].image->known_zero_status = true;
    CHECK(!other.Make(t.c));
    auto changed = i.b;
    ++changed.flat_words[24];
    CHECK(!t.c.Ready(*p,changed));
    t.map.MarkGpuWritten(base+2*page,1);
    t.owner = Owner::Gpu;
    CHECK(t.c.Ready(*p,i.b));
    no = t.c;
    no.matches = [&](const Req&, const void*) { t.Map(1,0,page); return true; };
    CHECK(!no.Ready(*p,i.b));
}

} // namespace

int main() {
    LargeSparseDepthAtlas();
    SparseStatusViews();
    FirstCubeOnly();
    FullColorPrt();
    ColorViews();
    DenseUploadRanges();
    TextureRanges();
    SparseDepth();
    PartialDepthSeed();
    DenseShadowLayers();
    DepthAvailability();
    ArrayDepth();
    CachedDepthCrop();
    std::puts("Direct CPU image preflight passed");
}
