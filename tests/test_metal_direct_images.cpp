#include <armgt/metal_direct_images.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string_view>

using namespace armgt;
using namespace armgt::direct;

namespace {
using U = std::uint32_t;
using T = std::array<U, 8>;
using S = std::array<U, 4>;
using K = ImageKind;
using F = MetalGuestTextureFormat;
using G = MetalGuestTextureType;
using R = ResourceKind;
using W = WordSource;

[[noreturn]] void Fail(const char* expr, int line) {
    std::fprintf(stderr, "direct images line %d failed %s\n", line, expr);
    std::abort();
}
#define CHECK(x) do { if (!(x)) Fail(#x, __LINE__); } while (false)

T Texture(U type = 9, U data = 10, U number = 0, U tile = 8) {
    T words{0x1000, (data << 20) | (number << 26), 63 | (63u << 14),
            (type << 28) | (tile << 20) | 0xfacu};
    if (type == 11) words[5] = 5u << 13;
    if (type == 13) {
        words[4] = 4;
        words[5] = 1 | (3u << 13);
    }
    if (tile == 0 || tile == 6) words[2] = 255 | (127u << 14);
    return words;
}
constexpr S sampler{0x3092u, 0xfff000u, 0, 0};
template<std::size_t N>
Resource Inline(const std::array<U, N>& data) {
    Resource r;
    r.kind = N == 8 ? R::Image : R::Sampler;
    r.word_count = N;
    for (U i = 0; i < N; ++i) r.words[i] = {W::Constant, data[i]};
    return r;
}
std::optional<ImageView> Resolve(const T& texture, bool cmp = false, bool array = false,
                                 const MetalDirectStatusProof& proof = {}) {
    const auto b = ResolveBinding(Inline(texture), {}, {});
    CHECK(b && b.resources.size() == 1);
    return ResolveMetalDirectImage(b.resources.front(), cmp, array, proof);
}

ImageInstruction Instr(U op, U flags = 0) {
    return DecodeImage({Format::Mimg, static_cast<std::uint16_t>(op), 0,
                         0xf0000100u | (op << 18) | flags, 0, 2}).value();
}

struct Fixture {
    FragmentInfo f;
    BindingPlan p;
    Fixture(const T& texture, const S& descriptor, ImageInstruction i,
            const MetalDirectStatusProof& proof = {}) {
        auto view = Resolve(texture, i.comparison, i.da, proof);
        CHECK(view);
        f.bindings.push_back({Inline(texture), 7, view});
        if (i.needs_sampler) f.bindings.push_back({Inline(descriptor), 2, std::nullopt});
        f.images.push_back({0, i.needs_sampler ? 1u : kNoResource, i});
        p = ResolveBindings(f.bindings, {}, {});
        CHECK(p);
    }
    auto Make(const MetalDirectStatusProof& proof = {}) const {
        return MakeMetalDirectImagePlan(f, p, proof);
    }
};

void TestPackedVolumes() {
    using C = MetalGuestSwizzle;
    constexpr std::array rgb1{C::Red, C::Green, C::Blue, C::One};
    constexpr std::array bgr1{C::Blue, C::Green, C::Red, C::One};
    for (const bool reversed : {false, true}) {
        auto t = Texture(10, reversed ? 7 : 6, 7, 19);
        t[2] = 119u | (66u << 14);
        t[3] = (t[3] & ~0xfffu) | (reversed ? 0x32eu : 0x3acu);
        t[4] = 127u | (119u << 13);
        Fixture fixture(t, {}, Instr(0));
        const auto plan = fixture.Make();
        CHECK(plan && plan->Matches(fixture.p) && plan->requirements.size() == 1);
        const auto& req = plan->requirements.front();
        CHECK(req.native.kind == K::D3 && req.native.scalar == ImageScalar::Float &&
              req.native.format == F::Rg11b10Float && req.native.swizzle == rgb1 &&
              req.native.width == 120 && req.native.height == 67 && req.native.depth == 128 &&
              req.backing == G::Texture3D && req.guest_bytes == 120u * 72u * 128u * sizeof(U));
        // A real change of selectors must not be hidden by a hard-coded RGB override.
        auto other = t;
        other[3] ^= 0x32eu ^ 0x3acu;
        Fixture changed(other, {}, Instr(0));
        const auto next = changed.Make();
        CHECK(next && next->requirements.front().native.swizzle == bgr1 && !plan->Matches(changed.p));

        // One 8x8x4 guest tile. Use unequal red and blue payloads so a
        // repeated or omitted red/blue swap fails independently of round-trip.
        t[2] = 7u | (7u << 14);
        t[4] = 3u | (7u << 13);
        const auto tile = DecodeMetalGuestTexture(t, F::Rg11b10Float, G::Texture3D);
        CHECK(tile && tile->swizzle == rgb1 && tile->repack_11_11_10 == reversed);
        constexpr U r = 0x38fu, g = 0x3aau, b = 0x21fu;
        constexpr U native = r | (g << 11) | (b << 22);
        constexpr U packed = b | (g << 10) | (r << 21);
        std::array<U, 8 * 8 * 4> guest{}, metal{};
        CHECK(tile->GuestReadBytes() == sizeof(guest));
        guest.fill(reversed ? packed : native);
        CHECK(tile->Detile(tile->mips.front(), std::as_bytes(std::span{guest}),
                           std::as_writable_bytes(std::span{metal})));
        CHECK(std::ranges::all_of(metal, [](U texel) { return texel == native; }));
        guest.fill(0);
        CHECK(tile->Retile(tile->mips.front(), std::as_bytes(std::span{metal}),
                           std::as_writable_bytes(std::span{guest})));
        CHECK(std::ranges::all_of(guest, [=](U texel) { return texel == (reversed ? packed : native); }));
    }
}

void TestTypes() {
    auto t = Texture();
    auto v = Resolve(t);
    CHECK(v && v->kind == K::D2 && v->scalar == ImageScalar::Float && !v->known_zero_status);
    CHECK(Resolve(t, false, true)->kind == K::D2);
    CHECK(!Resolve(t, true));
    CHECK(Resolve(Texture(13, 11, 4))->scalar == ImageScalar::UInt);
    CHECK(Resolve(Texture(9, 4, 5))->scalar == ImageScalar::SInt);
    CHECK(Resolve(Texture(10))->kind == K::D3);
    CHECK(!Resolve(Texture(10), false, true));
    CHECK(!Resolve(Texture(9, 63, 15)));
    for (U type : {8u, 12u, 15u}) CHECK(!Resolve(Texture(type)));
    auto ms = Texture(14);
    CHECK(!Resolve(ms));
    ms[3] |= 2u << 16;
    CHECK(Resolve(ms)->kind == K::D2MS);
    CHECK(Fixture(ms, {}, Instr(0)).Make());
    CHECK(!Fixture(ms, sampler, Instr(32)).Make());
    t[0] = 0;
    CHECK(!Resolve(t));
    t = Texture(); t[3] = (t[3] & ~7u) | 2u;
    CHECK(!Resolve(t));
    t = Texture(); t[1] |= 1u << 8;
    CHECK(!Resolve(t));
    t = Texture(); t[3] |= 1u << 12;
    CHECK(!Resolve(t));
    t = Texture(); t[6] |= 1u << 21;
    CHECK(!Resolve(t));
    t = Texture(13); t[5] = 99u << 13;
    CHECK(!Resolve(t));
    t = Texture(); t[0] = 0xffffffff;
    CHECK(!Resolve(t));
    for (U tile : {16u, 17u}) CHECK(!Resolve(Texture(9, 10, 0, tile)));
}

void TestImageRejections() {
    const char* why = "stale";
    const auto image = [&](const T& t) {
        const auto b = ResolveBinding(Inline(t), {}, {});
        CHECK(b && b.resources.size() == 1);
        return ResolveMetalDirectImage(b.resources.front(), false, false, {},
            {.allow_resident_prt = true, .defer_prt_color = true, .rejection = &why});
    };
    CHECK(image(Texture()) && !why);
    auto t = Texture();
    t[1] |= 1u << 8;
    CHECK(!image(t) && why && std::string_view(why) == "min-lod");
    t = Texture();
    t[0] = 0;
    CHECK(!image(t) && why && std::string_view(why) == "address");
    CHECK(!image(Texture(9, 63, 15)) && why && std::string_view(why) == "format");
    CHECK(!image(Texture(10, 10, 0, 6)) && why && std::string_view(why) == "depth-tile");
    t = Texture(9, 41, 0, 16);
    t[2] = 511 | (511u << 14);
    t[3] |= 9u << 16;
    CHECK(image(t) && !why);
    t[3] ^= 1u << 16;
    CHECK(!image(t) && why && std::string_view(why) == "prt-mips");
    CHECK(image(Texture()) && !why);
}

void TestDescriptors() {
    Fixture fixture(Texture(), sampler, Instr(32));
    auto plan = fixture.Make();
    CHECK(plan && plan->Matches(fixture.p));
    CHECK(plan->resources.size() == 2 && plan->images.size() == 1 && plan->samplers.size() == 1);
    const auto& image = plan->images.front();
    CHECK(image.type == G::Texture2D && image.format == F::Rgba8Unorm);
    CHECK(image.descriptor_set == 0 && image.descriptor_binding == 0 && image.descriptor_dword == 16);
    CHECK(!image.allow_null && !image.writable && !image.dynamic_float_format &&
          !image.convert_cube_to_2d_array && !image.sampled_layer_prefix);
    CHECK(plan->resources[0].metal_index == 7 && plan->resources[1].metal_index == 2);
    CHECK(plan->resources[1].descriptor_binding == 1 && plan->paired_samplers[0] == (1u << 2));
    CHECK(std::get<S>(plan->samplers[0].source) == sampler);
    CHECK(!plan->samplers[0].depth_comparison && !plan->samplers[0].lowered_2d_addressing);
    T read{};
    CHECK(image.ReadWords(fixture.p.flat_words, read) && read == Texture());
    auto changed = fixture.p;
    changed.flat_words[16] += 1;
    CHECK(!plan->Matches(changed));
    CHECK(!MakeMetalDirectImagePlan(fixture.f, changed));
    const char* why = nullptr;
    CHECK(!MakeMetalDirectImagePlan(fixture.f, changed, {}, false, &why));
    CHECK(why && std::string_view(why) == "lane");
    CHECK(MakeMetalDirectImagePlan(fixture.f, fixture.p, {}, false, &why) && !why);
    changed = fixture.p;
    changed.resources[1].slot++;
    CHECK(!plan->Matches(changed));
    changed = fixture.p;
    changed.resources[0].provenance.words[2].value++;
    CHECK(!plan->Matches(changed));
    fixture.f.bindings[0].image->scalar = ImageScalar::SInt;
    CHECK(!fixture.Make());
    fixture.f.bindings[0].image->scalar = ImageScalar::Float;
    fixture.f.images.clear();
    CHECK(!fixture.Make());
    auto load = Fixture(Texture(13, 11, 4), {}, Instr(0, 1u << 14)).Make();
    CHECK(load && load->samplers.empty() && load->requirements[0].native.layers == 3);
    CHECK(load->requirements[0].first_layer == 1);
}

void TestPlainCubeArrays() {
    const auto* value = std::getenv("ARMGT_DIRECT_CUBE_ARRAYS");
    const bool enabled = value && std::string_view(value) == "1";
    for (const U fmt : {6u, 7u}) {
        auto t = Texture(11, fmt, 7, 13);
        t[3] |= (3u << 16) | (1u << 25); // 4 mips with inter-mip array padding
        const U first = fmt == 6 ? 0 : 246;
        const U logical = fmt == 6 ? 18 : 678;
        t[4] = logical / 6 - 1;
        t[5] = first | ((logical - 1) << 13);
        CHECK(bool(Resolve(t)) == enabled);
        CHECK(Resolve(t, false, true)->kind == K::CubeArray);
        if (!enabled) continue;
        const auto* mode = std::getenv("ARMGT_DIRECT_CUBE_PREFIX");
        const bool prefix = mode && std::string_view(mode) == "1";
        for (const U op : {32u, 36u, 39u}) {
            auto f = Fixture(t, sampler, Instr(op, 6u << 8));
            auto info = Instr(14);
            info.dmask = 8;
            f.f.images.push_back({0, kNoResource, info});
            auto plan = f.Make();
            CHECK(plan && plan->Matches(f.p) && plan->requirements.size() == 1);
            const auto& req = plan->requirements.front();
            CHECK(!req.array && !req.prt && !req.status && !req.comparison);
            CHECK(req.native.kind == K::CubeArray && req.native.format == F::Rg11b10Float);
            CHECK(req.first_cube_only == prefix);
            CHECK(req.native.levels == 4 && req.native.layers == (prefix ? 1 : (logical - first) / 6));
            CHECK(req.UploadLayers() == 6 * req.native.layers);
            CHECK(plan->images[0].sampled_layer_prefix.value_or(0) == (prefix ? 6 : 0));
            auto mixed = f;
            mixed.f.images[0].instruction.da = true;
            auto full = mixed.Make();
            CHECK(full && !full->requirements[0].first_cube_only);
            CHECK(full->requirements[0].UploadLayers() == logical - first);
            CHECK(req.backing == G::Texture2DArray && req.first_layer == first);
            CHECK(req.backing_layers == logical - first && req.words == t);
            CHECK(req.native.swizzle[0] == (fmt == 6 ? MetalGuestSwizzle::Red : MetalGuestSwizzle::Blue));
            bool oversized = false;
            const auto* image = DecodeMetalGuestTextureCached(t, req.native.format, req.backing, &oversized);
            CHECK(image && !oversized && req.guest_bytes == image->GuestReadBytes());
            CHECK(image->mips[0].guest_offset == first * image->GuestLayerBytes(image->mips[0]));
            CHECK(image->mips[1].guest_offset ==
                  MetalGuestArrayBackingLayers(t) * image->GuestLayerBytes(image->mips[0]) +
                  first * image->GuestLayerBytes(image->mips[1]));
            f.f.images.back().instruction.dmask = 4;
            CHECK(!f.Make());
            f.f.images.pop_back();
            f.p.resources[0].words[5] += 6;
            f.p.flat_words[f.p.resources[0].flat_dword + 5] += 6;
            CHECK(!plan->Matches(f.p));
        }
        if (fmt == 7) {
            // RGB and BGR commute with channel reversal. Repeating R in
            // either the first pair or an untouched slot is ambiguous.
            for (const U selector : {0xfacu, 0xfa4u, 0xf2eu, 0xf24u, 0xf64u, 0x9acu}) {
                auto remapped = t;
                remapped[3] = (t[3] & ~0xfffu) | selector;
                CHECK(bool(Resolve(remapped)) == (selector == 0xfacu || selector == 0xf2eu));
            }
        }
        CHECK(!Fixture(t, {}, Instr(0)).Make());
        CHECK(!Fixture(t, sampler, Instr(32, 1u << 16)).Make());
        auto bad = t; ++bad[5];
        CHECK(!Resolve(bad));
        bad = t; bad[5] -= 6u << 13;
        CHECK(!Resolve(bad));
        bad = t; bad[5] += 1u << 13;
        CHECK(!Resolve(bad));
        bad = t; bad[3] |= 1u << 12;
        CHECK(!Resolve(bad));
        bad = t; bad[3] ^= 1u << 20;
        CHECK(!Resolve(bad));
    }
}

void TestCubesAndSelectors() {
    auto cube = Texture(11);
    auto plan = Fixture(cube, sampler, Instr(32)).Make();
    CHECK(plan && plan->images[0].type == G::Texture2DArray);
    CHECK(plan->requirements[0].native.kind == K::Cube && plan->requirements[0].native.layers == 1);
    CHECK(plan->requirements[0].backing_layers == 6);
    auto no_wrap = sampler; no_wrap[0] |= 1u << 28;
    CHECK(!Fixture(cube, no_wrap, Instr(32)).Make());
    cube[4] = 1;
    cube[5] = 11u << 13;
    CHECK(!Resolve(cube));
    plan = Fixture(cube, sampler, Instr(36, 1u << 14)).Make();
    CHECK(plan && plan->requirements[0].native.kind == K::CubeArray);
    CHECK(plan->requirements[0].native.layers == 2 && plan->requirements[0].backing_layers == 12);
    cube[5] |= 1;
    CHECK(!Resolve(cube, false, true));
    cube = Texture(11); cube[2] += 1;
    CHECK(!Resolve(cube));
    auto rgba = Texture();
    rgba[3] = (rgba[3] & ~7u) | 6u;
    plan = Fixture(rgba, sampler, Instr(32)).Make();
    CHECK(plan && plan->requirements[0].native.swizzle.front() == MetalGuestSwizzle::Blue);
    auto wrong = plan->requirements[0].native;
    wrong.swizzle[0] = MetalGuestSwizzle::Red;
    CHECK(wrong != plan->requirements[0].native);
}

void TestStatusAndDepth() {
    U calls = 0;
    const MetalDirectStatusProof ready = [&](const MetalDirectImageRequirement& r) {
        ++calls;
        return r.status && r.comparison && r.address == 0x100000 && r.native.format == F::Depth32 &&
               r.guest_bytes == 256u * 128 * 4 && r.native.width == 256 && r.native.height == 128;
    };
    const auto depth = Texture(9, 4, 7, 0);
    auto tfe = Instr(40, (3u << 16) | 1u);
    CHECK(!Fixture(depth, sampler, tfe).Make());
    Fixture f(depth, sampler, tfe, ready);
    auto plan = f.Make(ready);
    CHECK(plan && calls == 2 && plan->samplers[0].depth_comparison);
    CHECK(!plan->Matches(f.p));
    CHECK(plan->Matches(f.p, ready) && calls == 3);
    CHECK(!plan->Matches(f.p, [](const auto&) { return false; }));
    CHECK(!plan->Matches(f.p, [](const auto&) -> bool { throw 1; }));
    f.f.images.push_back({0, 1, Instr(32)});
    CHECK(!f.Make(ready));
    auto warn = depth; warn[6] |= 1u;
    CHECK(!Resolve(warn, true, false, ready)->known_zero_status);
    CHECK(!Fixture(warn, sampler, tfe, ready).Make(ready));
    CHECK(!Resolve(Texture(9, 2, 0, 6), true, false, ready));
    auto not_red = depth; not_red[3] = (not_red[3] & ~7u) | 5u;
    CHECK(!Resolve(not_red, true));
    auto darray = Texture(13, 4, 7, 0);
    plan = Fixture(darray, sampler, Instr(47, 1u << 14)).Make();
    CHECK(plan && plan->requirements[0].native.kind == K::D2Array &&
          plan->requirements[0].native.scalar == ImageScalar::Depth &&
          plan->requirements[0].native.layers == 3);
}

void TestInactiveDepth() {
    constexpr U da = 1u<<14;
    const auto null = Texture(9,1,0);
    Resource descriptor = Inline(null);
    for (U n=0; n<8; ++n) descriptor.words[n] = {W::UserSGPR,n};
    const auto initial = ResolveBinding(descriptor,null,{});
    CHECK(initial);
    const auto& source = initial.resources[0];
    const MetalDirectImageOptions allow{.null_depth_comparison=true};
    CHECK(!ResolveMetalDirectImage(source,true,true));
    CHECK(!ResolveMetalDirectImage(source,true,false,{},allow));
    const auto view = ResolveMetalDirectImage(source,true,true,{},allow);
    CHECK(view && view->null_depth_comparison && !view->known_zero_status);
    FragmentInfo f{};
    f.bindings.push_back({descriptor,7,view,true});
    f.bindings.push_back({Inline(sampler),2,std::nullopt,true});
    f.images.push_back({0,1,Instr(40,da|1u)});
    f.images.push_back({0,1,Instr(47,da)});
    const auto bound = ResolveBindings(f.bindings,null,{});
    const auto plan = MakeMetalDirectImagePlan(f,bound);
    CHECK(plan && plan->Matches(bound) && plan->omitted.size()==2);
    CHECK(plan->images.empty() && plan->samplers.empty() && plan->resources.empty());
    for (auto replacement : {Texture(9,4,7,0),Texture(9,2,0,6),Texture(13,1,0),Texture(9,1,4)}) {
        auto changed = ResolveBindings(f.bindings,replacement,{});
        CHECK(changed && !plan->Matches(changed) && !MakeMetalDirectImagePlan(f,changed));
    }
    auto stale = bound;
    stale.flat_words[BindingDword(0)+1] ^= 1;
    CHECK(!plan->Matches(stale) && !MakeMetalDirectImagePlan(f,stale));
    for (auto i : {Instr(40,da|1u|(3u<<16)),Instr(40,1),Instr(32),Instr(14),Instr(0)}) {
        f.images.push_back({0,i.needs_sampler ? 1u : kNoResource,i});
        CHECK(!MakeMetalDirectImagePlan(f,bound));
        f.images.pop_back();
    }
    // The same sampler must remain bound when another image is active.
    const auto depth = Texture(9,4,7,0);
    f.bindings.push_back({Inline(depth),8,Resolve(depth,true)});
    f.images.push_back({2,1,Instr(40,1u)});
    const auto shared = ResolveBindings(f.bindings,null,{});
    CHECK(!MakeMetalDirectImagePlan(f,shared));
    f.bindings[1].metadata_only = false;
    auto live = MakeMetalDirectImagePlan(f,shared);
    CHECK(live && live->Matches(shared) && live->omitted.size()==1);
    CHECK(live->samplers.size()==1 && live->images.size()==1 &&
          live->images[0].descriptor_binding==2);
}

void TestInactiveImages() {
    constexpr U da = 1u<<14;
    const MetalDirectImageOptions on{.null_images=true};
    const T zero{};
    const auto r8 = Texture(9,1,0);
    const auto d16 = Texture(9,2,0,0);
    const auto d32 = Texture(9,4,7,0);
    Resource image = Inline(zero);
    for (U n=0; n<8; ++n) image.words[n] = {W::UserSGPR,n};
    const auto lookup = [&](const T& t, bool comparison, bool array, MetalDirectImageOptions opt) {
        const auto bound = ResolveBinding(image,t,{});
        CHECK(bound && bound.resources.size()==1);
        return ResolveMetalDirectImage(bound.resources.front(),comparison,array,{},opt);
    };
    CHECK(!lookup(zero,false,false,{}));
    CHECK(!lookup(r8,true,false,{}));
    CHECK(!lookup(r8,true,true,on)); // separate existing opt-in
    CHECK(!lookup(r8,true,false,{.tfe=false,.lwe=false,.null_images=true}));
    CHECK(!lookup(r8,true,false,{.tfe=true,.lwe=false,.null_images=true}));
    for (const auto& live : {d16,d32}) {
        const auto v = lookup(live,true,false,on);
        CHECK(v && v->scalar==ImageScalar::Depth && !v->IsInactive());
    }
    const auto sparse = lookup(Texture(9,2,0,6),true,false,
                               {.allow_resident_prt=true,.sparse_depth_status=true,.null_images=true});
    CHECK(sparse && sparse->sparse_depth_status && !sparse->IsInactive());
    const auto color = lookup(r8,false,false,on);
    CHECK(color && !color->IsInactive()); // ordinary R8 still needs a texture
    for (const auto& t : {r8,zero}) {
        const auto view = lookup(t,true,false,on);
        CHECK(view && view->inactive == (t==zero ? InactiveImage::EmptyDescriptor :
                                                  InactiveImage::R8Feedback));
        FragmentInfo f;
        f.bindings = {{image,7,view,true},{Inline(sampler),2,std::nullopt,true}};
        f.images = {{0,1,Instr(40,1u|(3u<<16))}};
        const auto bound = ResolveBindings(f.bindings,t,{});
        const auto plan = MakeMetalDirectImagePlan(f,bound);
        CHECK(plan && plan->Matches(bound) && plan->omitted.size()==2 && plan->resources.empty());
        for (const auto& replacement : {zero,r8,d16,d32,Texture(9,2,0,6),Texture(9,1,0,6),Texture(9,1,4),Texture(13,1,0)}) {
            if (t==replacement) continue;
            auto changed = ResolveBindings(f.bindings,replacement,{});
            CHECK(changed && !plan->Matches(changed) && !MakeMetalDirectImagePlan(f,changed));
        }
        for (U n=0; n<8; ++n) {
            auto changed = t;
            changed[n] ^= 1;
            const auto next = ResolveBindings(f.bindings,changed,{});
            CHECK(next && !plan->Matches(next));
            // Any T# whose TYPE lacks bit 3 is still a null image; a new
            // plan pins the new words.
            if (t==zero) {
                const auto replanned = MakeMetalDirectImagePlan(f,next);
                CHECK(replanned && replanned->Matches(next) && !replanned->Matches(bound));
            }
        }
        if (t==zero) {
            auto typed = t;
            typed[3] |= 0x80000000u; // TYPE 8 but no address or format: still null
            CHECK(MakeMetalDirectImagePlan(f,ResolveBindings(f.bindings,typed,{})));
            typed[0] = 0x100u;
            CHECK(MakeMetalDirectImagePlan(f,ResolveBindings(f.bindings,typed,{}))); // no format
            typed[1] = 1u<<20; // R8 at a real address: a live image
            const auto next = ResolveBindings(f.bindings,typed,{});
            CHECK(next && !plan->Matches(next) && !MakeMetalDirectImagePlan(f,next));
            typed = {0x12345600u,0x00a00000u,0x0010000fu,0x70000000u,0,0,0,0}; // TYPE 7
            const auto invalid = ResolveBindings(f.bindings,typed,{});
            const auto view7 = lookup(typed,true,false,on);
            CHECK(view7 && view7->inactive==InactiveImage::EmptyDescriptor);
            CHECK(invalid && MakeMetalDirectImagePlan(f,invalid));
        }
        const auto disabled = *view;
        f.bindings[0].image->sparse_depth_status = true;
        CHECK(!MakeMetalDirectImagePlan(f,bound));
        f.bindings[0].image = disabled;
        f.images[0].instruction = Instr(40,da|1u|(3u<<16));
        CHECK(!MakeMetalDirectImagePlan(f,bound));
        f.images[0].instruction = Instr(32,1u);
        CHECK(!MakeMetalDirectImagePlan(f,bound));
    }
    const auto empty = lookup(zero,false,false,on);
    CHECK(empty && empty->inactive==InactiveImage::EmptyDescriptor);
    FragmentInfo f;
    f.bindings = {{image,7,empty,true},{Inline(sampler),2,std::nullopt,true},
                  {Inline(r8),8,color,false}};
    f.images = {{0,1,Instr(32,1u)},{2,1,Instr(32,1u)}};
    const auto shared = ResolveBindings(f.bindings,zero,{});
    CHECK(!MakeMetalDirectImagePlan(f,shared));
    f.bindings[1].metadata_only = false;
    const auto live = MakeMetalDirectImagePlan(f,shared);
    CHECK(live && live->Matches(shared) && live->omitted.size()==1);
    CHECK(live->samplers.size()==1 && live->images.size()==1 &&
          live->images[0].descriptor_binding==2);
    const auto restored = ResolveBindings(f.bindings,r8,{});
    CHECK(!live->Matches(restored) && !MakeMetalDirectImagePlan(f,restored));

    // A non-auxiliary red-only tap still requires an exact empty T#.
    f.images = {{0,1,Instr(32)},{2,1,Instr(32)}};
    const auto red = MakeMetalDirectImagePlan(f,shared);
    CHECK(red && red->Matches(shared) && red->omitted.size()==1 && red->samplers.size()==1);
    CHECK(!red->Matches(restored) && !MakeMetalDirectImagePlan(f,restored));

    // Empty center and offset taps may share a live sampler with a different
    // texture. Replacing even one zero word must force re-evaluation.
    auto center = Instr(32);
    center.dmask = 7;
    auto offset = center;
    offset.opcode = 48;
    offset.offset = TexelOffset{0,-1};
    f.images = {{0,1,center},{0,1,offset},{2,1,center}};
    const auto plan = MakeMetalDirectImagePlan(f,shared);
    CHECK(plan && plan->Matches(shared) && plan->omitted.size()==1 && plan->samplers.size()==1);
    CHECK(!plan->Matches(restored) && !MakeMetalDirectImagePlan(f,restored));
    for (U i=0; i<8; ++i) {
        auto partial = zero;
        partial[i] = 1;
        const auto changed = ResolveBindings(f.bindings,partial,{});
        CHECK(!red->Matches(changed));
        CHECK(changed && !plan->Matches(changed));
        // TYPE stays below 8: still a null image under a new plan.
        const auto again = MakeMetalDirectImagePlan(f,changed);
        CHECK(again && again->Matches(changed) && !again->Matches(shared));
    }
    {
        auto typed = zero;
        typed[0] = 0x100u;
        typed[1] = 1u<<20;
        typed[3] = 0x80000000u;
        const auto changed = ResolveBindings(f.bindings,typed,{});
        CHECK(changed && !plan->Matches(changed) && !MakeMetalDirectImagePlan(f,changed));
    }
    f.images[1].instruction.offset.reset();
    CHECK(!MakeMetalDirectImagePlan(f,shared));
}

void TestOffsetSamples() {
    auto ins = Instr(32);
    ins.opcode = 48;
    CHECK(!Fixture(Texture(),sampler,ins).Make());
    ins.offset = TexelOffset{-1, 1};
    Fixture sample(Texture(),sampler,ins);
    const auto plan = sample.Make();
    CHECK(plan && plan->Matches(sample.p) && plan->samplers.size() == 1);
    CHECK(!Fixture(Texture(13),sampler,ins).Make());
    CHECK(!Fixture(Texture(9,4,4),sampler,ins).Make());
    ins.offset->x = -9;
    CHECK(!Fixture(Texture(),sampler,ins).Make());
    ins.offset->x = 0;
    ins.opcode = 32;
    CHECK(!Fixture(Texture(),sampler,ins).Make());
}

void TestPixelRepeat() {
    const auto* opt = std::getenv("ARMGT_DIRECT_PIXEL_REPEAT");
    const bool enabled = opt && std::string_view(opt)=="1";
    const auto t = Texture(9,7,7,13);
    const S repeat{1u<<15,0xfff000u,1u<<24,0};
    std::array<U,12> users{};
    std::copy(t.begin(),t.end(),users.begin());
    std::copy(repeat.begin(),repeat.end(),users.begin()+8);
    auto tap = Instr(32,1);
    tap.dmask = 15;
    Fixture fixture(t,repeat,tap);
    auto& f = fixture.f;
    CHECK(!MetalDirectPixelRepeatEligible(f)); // Constants are outside the profile.
    for (U j=0; j<12; ++j) f.bindings[j/8].resource.words[j%8] = {W::UserSGPR,j};
    CHECK(MetalDirectPixelRepeatEligible(f)==enabled);
    CHECK(MetalDirectPixelRepeat(f,users)==enabled);
    CHECK(!MetalDirectPixelRepeat(f,std::span(users).first(11)));
    auto edge = users;
    edge[8] |= 2u | (2u<<3);
    const auto active = ResolveBindings(f.bindings,users,{});
    const auto clamped = ResolveBindings(f.bindings,edge,{});
    CHECK(active && clamped);
    const auto ordinary = MakeMetalDirectImagePlan(f,clamped);
    CHECK(ordinary && !ordinary->Matches(active) && !MakeMetalDirectImagePlan(f,active));
    f.repeat_pixels = true;
    const auto plan = MakeMetalDirectImagePlan(f,active);
    CHECK(bool(plan)==enabled && !MakeMetalDirectImagePlan(f,clamped));
    if (!plan) return;
    CHECK(plan->Matches(active) && !plan->Matches(clamped) && !MetalDirectPixelRepeat(f,edge));
    for (U n=0; n<12; ++n) {
        auto stale = f;
        auto& word = stale.bindings[n/8].resource.words[n%8];
        word = {W::Constant,users[n]};
        CHECK(!MetalDirectPixelRepeat(stale,users));
        word = {W::RootWord,n};
        CHECK(!MetalDirectPixelRepeat(stale,users));
    }
    for (U n=8; n<12; ++n) for (U bit=0; bit<32; ++bit) {
        if (n==9 && bit>=12) continue; // MAX_LOD is unused for this sole level.
        auto changed = users;
        changed[n] ^= 1u<<bit;
        const auto bound = ResolveBindings(f.bindings,changed,{});
        CHECK(!MetalDirectPixelRepeat(f,changed) && !plan->Matches(bound) &&
              !MakeMetalDirectImagePlan(f,bound));
    }
    auto scalar = users;
    const auto r32 = Texture(9,4,7);
    std::copy(r32.begin(),r32.end(),scalar.begin());
    const auto scalar_bound = ResolveBindings(f.bindings,scalar,{});
    const auto scalar_plan = MakeMetalDirectImagePlan(f,scalar_bound);
    CHECK(MetalDirectPixelRepeat(f,scalar) && scalar_plan && scalar_plan->Matches(scalar_bound));
    CHECK(scalar_plan->requirements[0].native.format == MetalGuestTextureFormat::R32Float);
    CHECK(!scalar_plan->Matches(active) && !plan->Matches(scalar_bound));
    for (auto rejected : {Texture(), Texture(13,7,7,13), Texture(9,4,4), Texture(13,4,7), t, r32}) {
        if (rejected==t || rejected==r32) rejected[3] |= 1u<<16;
        auto changed = users;
        std::copy(rejected.begin(),rejected.end(),changed.begin());
        const auto bound = ResolveBindings(f.bindings,changed,{});
        CHECK(!MetalDirectPixelRepeat(f,changed) && !plan->Matches(bound) && !MakeMetalDirectImagePlan(f,bound));
    }
    auto changed = f;
    changed.images[0].instruction.auxiliary_bit = false;
    CHECK(!MetalDirectPixelRepeatEligible(changed) && !MakeMetalDirectImagePlan(changed,active));
    f.images.push_back({0,1,tap});
    CHECK(!MetalDirectPixelRepeatEligible(f) && !MakeMetalDirectImagePlan(f,active));
}

void TestPixelSamplers() {
    constexpr U pixel = 1u << 15, edge = 2u | (2u << 3);
    constexpr U linear = (1u << 20) | (1u << 22) | (2u << 24);
    const auto* opt = std::getenv("ARMGT_DIRECT_PIXEL_BORDER");
    const bool border_enabled = opt && std::string_view(opt)=="1";
    const auto* array_opt = std::getenv("ARMGT_DIRECT_PIXEL_ARRAY");
    const bool array_enabled = array_opt && std::string_view(array_opt)=="1";
    const S nearest_edge{pixel|edge,0xfff000u,1u<<24,0};
    // An encoded layer on a single-surface R32 float view is unused.
    const auto scalar = Texture(9,4,7);
    const auto da = Instr(32,1u<<14);
    Fixture one(scalar,nearest_edge,da);
    const auto pixel_plan = one.Make();
    CHECK(pixel_plan && pixel_plan->Matches(one.p));
    CHECK(pixel_plan->requirements[0].native.kind == K::D2);
    CHECK(pixel_plan->requirements[0].native.format == MetalGuestTextureFormat::R32Float);
    auto mip = scalar;
    mip[3] |= 1u<<16;
    CHECK(!Fixture(mip,nearest_edge,da).Make());
    CHECK(!Fixture(scalar,S{pixel|edge,0xfff000u,linear,0},da).Make());
    CHECK(!Fixture(scalar,nearest_edge,Instr(39,1u<<14)).Make());
    CHECK(!Fixture(Texture(13,4,7),nearest_edge,da).Make());
    auto wider = da;
    wider.dmask=3;
    CHECK(!Fixture(scalar,nearest_edge,wider).Make());
    one.f.images.push_back({0,1,wider});
    CHECK(!one.Make());
    auto lz = Instr(39);
    lz.dmask = 15;
    const auto packed_array = Texture(13,7,7,13);
    Fixture array(packed_array,nearest_edge,lz);
    const auto array_plan = array.Make();
    CHECK(bool(array_plan)==array_enabled);
    if (array_plan) {
        CHECK(array_plan->Matches(array.p) && array_plan->requirements.front().native.layers==3);
        auto changed = array.p;
        changed.resources[1].words[0] ^= 1u;
        CHECK(!array_plan->Matches(changed));
    }
    CHECK(!Fixture(Texture(13),nearest_edge,lz).Make());
    auto large = packed_array;
    large[4] = 6;
    large[5] = 6u << 13;
    CHECK(!Fixture(large,nearest_edge,lz).Make());
    auto chain = packed_array;
    chain[3] |= 1u << 16;
    CHECK(!Fixture(chain,nearest_edge,lz).Make());
    CHECK(!Fixture(packed_array,nearest_edge,Instr(39)).Make());
    CHECK(!Fixture(Texture(13,11,4),nearest_edge,lz).Make());
    CHECK(!Fixture(packed_array,S{pixel|edge,0xfff000u,linear,0},lz).Make());
    CHECK(!Fixture(packed_array,S{pixel|(6u<<3)|6u,0xfff000u,1u<<24,0},lz).Make());
    CHECK(!Fixture(packed_array,S{pixel,0xfff000u,1u<<24,0},lz).Make());
    lz.da = true;
    CHECK(!Fixture(packed_array,nearest_edge,lz).Make());
    array.f.images.push_back({0,1,lz});
    CHECK(!array.Make());  // an invalid second tap vetoes the sampler
    for (U filter : {0u,1u << 24,linear}) {
        const S words{pixel|edge,0xfff000u,filter,0};
        Fixture f(Texture(),words,Instr(32));
        CHECK(Fixture(Texture(),words,Instr(39)).Make());
        auto plan = f.Make();
        CHECK(plan && plan->Matches(f.p) && plan->sampler_words[0] == words);
        const S border{pixel|6u|(6u<<3),0xfff000u,filter,0};
        Fixture padded(Texture(),border,Instr(32));
        const auto b = padded.Make();
        CHECK(bool(b)==border_enabled && !plan->Matches(padded.p));
        if (b) CHECK(b->Matches(padded.p) && !b->Matches(f.p) && b->sampler_words[0]==border);
        CHECK(bool(Fixture(Texture(9,2,7),border,Instr(32)).Make())==border_enabled);
        CHECK(!Fixture(Texture(9,7,7),border,Instr(32)).Make()); // implicit alpha one
        auto one = Texture();
        one[3] = (one[3] & ~(7u<<9)) | (1u<<9);
        // Explicit one is a guest selector, distinct from implicit alpha.
        Fixture constant(one,border,Instr(32));
        const auto constant_plan = constant.Make();
        CHECK(bool(constant_plan)==border_enabled);
        if (constant_plan) {
            CHECK(constant_plan->Matches(constant.p) && !constant_plan->Matches(padded.p));
            CHECK(constant_plan->requirements[0].native.swizzle[3]==MetalGuestSwizzle::One);
        }
        for (auto mask : {Texture(9,1),Texture(9,2,7),Texture(9,5,7),Texture(9,10)}) {
            mask[3]=(mask[3]&~4095u) | 1u | (1u<<3) | (1u<<6) | (4u<<9);
            Fixture sprite(mask,border,Instr(32));
            const char* rejection = nullptr;
            auto sprite_plan = MakeMetalDirectImagePlan(sprite.f,sprite.p,{},false,&rejection);
            CHECK(bool(sprite_plan)==border_enabled);
            if (sprite_plan) {
                using C = MetalGuestSwizzle;
                const std::array channels{C::One,C::One,C::One,C::Red};
                CHECK(sprite_plan->requirements[0].native.swizzle==channels);
            }
        }
        auto missing = Texture(9,5,7);
        missing[3] = (missing[3] & ~7u) | 1u; // one channel explicit, alpha still absent
        CHECK(!Fixture(missing,border,Instr(32)).Make());
        auto packed = Texture(9,7,7);
        packed[3] = (packed[3]&~4095u) | 1u | (5u<<3) | (6u<<6) | (1u<<9);
        CHECK(bool(Fixture(packed,border,Instr(32)).Make())==border_enabled);
        for (U color : {1u,2u,3u}) {
            auto unsupported = border;
            unsupported[3] = color<<30;
            CHECK(!Fixture(Texture(),unsupported,Instr(32)).Make());
        }
        for (U mode : {4u,5u,7u}) {
            auto unsupported = border;
            unsupported[0] = pixel | mode | (mode<<3);
            CHECK(!Fixture(Texture(),unsupported,Instr(32)).Make());
        }
        auto normalized = words;
        normalized[0] &= ~pixel;
        Fixture ordinary(Texture(),normalized,Instr(32));
        CHECK(ordinary.Make() && !plan->Matches(ordinary.p));
        CHECK(!Fixture(Texture(13),words,Instr(32)).Make());
        CHECK(!Fixture(Texture(9,4,4),words,Instr(32)).Make());
        CHECK(!Fixture(Texture(9,4,7,0),words,Instr(40)).Make());
        CHECK(!Fixture(Texture(),words,Instr(32,1u << 14)).Make());
        CHECK(!Fixture(Texture(),words,Instr(36)).Make());
        CHECK(!Fixture(Texture(),words,Instr(96)).Make());
        auto offset = Instr(32);
        offset.opcode = 48;
        offset.offset = TexelOffset{-1,0};
        f.f.images.push_back({0,1,offset});
        CHECK(f.Make());
        f.f.images.push_back({0,1,Instr(36)});
        CHECK(!f.Make()); // all live uses of a shared sampler must pass
        for (U bit : {0u,3u,6u,9u,16u,27u,29u}) {
            auto bad = words;
            bad[0] ^= 1u << bit;
            CHECK(!Fixture(Texture(),bad,Instr(32)).Make());
        }
        for (U bit : {0u,14u,20u,21u,22u,23u,26u,27u,28u}) {
            auto bad = words;
            bad[2] ^= 1u << bit;
            CHECK(!Fixture(Texture(),bad,Instr(32)).Make());
        }
        auto bad = words;
        bad[1] |= 1;
        CHECK(!Fixture(Texture(),bad,Instr(32)).Make());
    }
}

void TestSamplerLimits() {
    for (U bit : {15u, 19u, 20u, 27u, 29u}) {
        auto s = sampler; s[0] |= 1u << bit;
        CHECK(!Fixture(Texture(), s, Instr(32)).Make());
    }
    auto s = sampler; s[2] = (1u << 20) | (1u << 22);
    CHECK(!Fixture(Texture(9, 4, 4), s, Instr(32)).Make());
    CHECK(Fixture(Texture(9, 4, 4), sampler, Instr(32)).Make());
    s = sampler; s[1] = 0x1;
    CHECK(!Fixture(Texture(), s, Instr(32)).Make());
    s = sampler; s[0] = 5;
    CHECK(!Fixture(Texture(), s, Instr(32)).Make());
    s = sampler; s[2] = 3u << 26;
    CHECK(!Fixture(Texture(), s, Instr(32)).Make());
}

void TestRootMaterialization() {
    std::array<U, 12> guest{};
    const T t = Texture();
    std::copy(t.begin(), t.end(), guest.begin());
    std::copy(sampler.begin(), sampler.end(), guest.begin() + 8);
    const std::array<U, 2> user{0x4000, 0};
    BindingReader reader;
    reader.extent = [&](U, R r, U root, std::uint64_t addr) -> std::optional<std::uint64_t> {
        if (addr != user[0] || r != R::RootMemory || root != 0) return std::nullopt;
        return sizeof(guest);
    };
    reader.read = [&](U, U root, std::uint64_t addr, std::span<U> values) -> std::size_t {
        CHECK(root == 0 && addr >= user[0] && !(addr & 3));
        const auto offset = (addr - user[0]) / 4;
        CHECK(offset + values.size() <= guest.size());
        std::copy_n(guest.data() + offset, values.size(), values.begin());
        return values.size();
    };
    Resource image{R::Image, 8}, state{R::Sampler, 4};
    for (U j = 0; j < 8; ++j) image.words[j] = {W::RootWord, j, 0};
    for (U j = 0; j < 4; ++j) state.words[j] = {W::RootWord, j + 8, 0};
    auto resolved = ResolveBinding(image, user, reader);
    CHECK(resolved);
    auto view = ResolveMetalDirectImage(resolved.resources[0], false, false);
    CHECK(view);
    FragmentInfo f;
    f.bindings = {{state, 0, std::nullopt}, {image, 0, view}};
    f.images = {{1, 0, Instr(32)}};
    auto p = ResolveBindings(f.bindings, user, reader);
    auto plan = MakeMetalDirectImagePlan(f, p);
    CHECK(plan && plan->Matches(p));
    CHECK(std::get<U>(plan->samplers[0].source) == 16 && plan->images[0].descriptor_dword == 24);
    guest[0]++;
    p = ResolveBindings(f.bindings, user, reader);
    CHECK(!plan->Matches(p));
    plan = MakeMetalDirectImagePlan(f, p);
    CHECK(plan && plan->Matches(p));
    guest[9]--;
    p = ResolveBindings(f.bindings, user, reader);
    CHECK(!plan->Matches(p));
    guest[1] = (4u << 20) | (4u << 26);
    p = ResolveBindings(f.bindings, user, reader);
    CHECK(!MakeMetalDirectImagePlan(f, p));

    // The optional red-only sample is zero only for a complete, readable
    // eight-word zero T#. A null table pointer is not a null descriptor.
    std::fill_n(guest.begin(),8,0u);
    resolved = ResolveBinding(image,user,reader);
    CHECK(resolved);
    const auto empty = ResolveMetalDirectImage(resolved.resources[0],false,false,{},{.null_images=true});
    CHECK(empty && empty->inactive==InactiveImage::EmptyDescriptor);
    f.bindings = {{image,0,empty,true},{Inline(sampler),0,std::nullopt,true}};
    f.images = {{0,1,Instr(32)}};
    p = ResolveBindings(f.bindings,user,reader);
    const auto inactive = MakeMetalDirectImagePlan(f,p);
    CHECK(inactive && inactive->Matches(p) && inactive->omitted.size()==2 && inactive->resources.empty());
    auto dummy = p;
    dummy.resources[0].dummy = true;
    CHECK(!inactive->Matches(dummy) && !MakeMetalDirectImagePlan(f,dummy));
    const auto unresolved = [&](const BindingReader& input) {
        CHECK(!ResolveBinding(image,user,input));
        const auto missing = ResolveBindings(f.bindings,user,input);
        CHECK(!missing && !inactive->Matches(missing) && !MakeMetalDirectImagePlan(f,missing));
    };
    CHECK(!ResolveBindings(f.bindings,std::array<U,2>{},reader));
    unresolved({});
    auto denied = reader;
    denied.extent = [](auto,auto,auto,auto) { return std::optional<std::uint64_t>{}; };
    unresolved(denied);
    for (std::size_t count=0; count<8; ++count) {
        auto partial = reader;
        partial.read = [count](auto,auto,auto,std::span<U> dst) {
            CHECK(dst.size()==8);
            std::fill_n(dst.begin(),count,0u);
            return count;
        };
        unresolved(partial);
    }
    std::copy(t.begin(),t.end(),guest.begin());
    const auto replaced = ResolveBindings(f.bindings,user,reader);
    CHECK(replaced && !inactive->Matches(replaced) && !MakeMetalDirectImagePlan(f,replaced));

    reader.read = {};
    CHECK(!ResolveBinding(image, user, reader));
}

} // namespace

int main() {
    TestTypes();
    TestPackedVolumes();
    TestImageRejections();
    TestDescriptors();
    TestCubesAndSelectors();
    TestPlainCubeArrays();
    TestStatusAndDepth();
    TestInactiveDepth();
    TestInactiveImages();
    TestSamplerLimits();
    TestPixelSamplers();
    TestPixelRepeat();
    TestOffsetSamples();
    TestRootMaterialization();
    std::puts("Direct image binding tests passed");
}
