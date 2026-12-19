#include "metal_direct_columns.h"
#include "metal_direct_buffers.h"
#include "metal_direct_vertex_bindings.h"
#include "metal_direct_triangle.h"
#include "metal_direct_image_snapshot.h"
#include "test_check.hpp"
#include <armgt/metal_direct_images.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <unistd.h>

namespace {
using namespace armgt;
using namespace armgt::direct;
using Word = std::uint32_t;
using Kind = MetalTessellationResourceKind;
constexpr std::uint64_t base = 0x120000000ull;
constexpr auto data = base + 128;
constexpr Word parameters = MetalDirectFragment::kParametersBinding;

template<class T>
T Read(const metal::DirectBufferUpload& upload, unsigned index) {
    T result{};
    const auto& part = upload.slices[index];
    ARMGT_CHECK(part.offset % 256 == 0 && part.length >= sizeof(result));
    std::memcpy(&result, upload.bytes.data() + part.offset, sizeof(result));
    return result;
}

void TestDrawCapture(GuestMemoryMap& map) {
    constexpr auto address = base + 4096;
    std::array<Word, 256> words{};
    for (Word i = 0; i < words.size(); ++i) words[i] = i + 7;
    ARMGT_CHECK(map.PublishDmaWrite({address, std::as_bytes(std::span{words})}));
    const auto buffer = [](Word offset, Word length) {
        Resource r{ResourceKind::Buffer, 4};
        r.words[0] = {WordSource::Constant, Word(address + offset)};
        r.words[1] = {WordSource::Constant, Word(address >> 32)};
        r.words[2] = {WordSource::Constant, length};
        r.words[3] = {WordSource::Constant, 0};
        r.dynamic = true;
        r.min_bytes = sizeof(Word);
        return r;
    };
    FragmentInfo info{};
    info.outputs = 1;
    info.uses_parameters = true;
    // Adjacent pair, duplicate, contained prefix, and a disjoint range.
    info.bindings = {{buffer(0,256),1}, {buffer(256,256),2}, {buffer(0,256),3},
                     {buffer(256,64),4}, {buffer(768,64),5}};
    std::array<MetalTessellationBinding, 6> rows{};
    for (Word i = 0; i < 5; ++i) rows[i] = {Kind::StorageBuffer, 0, i, i+1, {}, 1};
    rows.back() = {Kind::UniformBuffer, 0, parameters, 0, {}, 1};
    std::vector<GuestMemoryRange> calls;
    MetalShaderInputMemory memory{map, [&](std::uint64_t a, std::span<std::byte> out) {
        calls.push_back({a, out.size()});
        return map.ReadSubresource(a, out.data(), out.size(), nullptr);
    }, 7, map.RendererWriteSequence()};
    metal::DirectReadCache shared;
    metal::DirectPixelTrace stats;
    metal::DirectBufferBudget budget{4096, 6};
    const auto ready = [](GuestMemoryRange) { return true; };
    for (const Word length : {4096u, 16384u}) {
        // Many terrain draws can use the same large read-only table. A
        // full-size scene view must pin its exact extent, not snapshot it
        // twice per draw or relax the hazard checks on its storage.
        ARMGT_CHECK(kPs4PageSize >= length);
        auto block = buffer(0, length);
        block.words[0].value = Word(base);
        FragmentInfo test{};
        test.outputs = 1;
        test.uses_parameters = true;
        test.bindings = {{block, 1}};
        const std::array<MetalTessellationBinding, 2> args{rows[0], rows.back()};
        const auto run = [&](metal::DirectBufferBudget& local, Word limit, bool allow) {
            calls.clear();
            return metal::CaptureDirectBuffers(memory, {}, test, args, local,
                [allow, length](GuestMemoryRange r) { return allow && r.address == base && r.size == length; },
                limit, nullptr, {}, &shared);
        };
        auto scene = metal::DirectBufferBudget::SceneReads();
        scene.SelectTarget(true, true);
        const auto copied = run(scene, 0, true);
        ARMGT_CHECK(copied && copied->views.empty() && calls.size() == 1);
        const auto before = scene.bytes;
        const auto view = run(scene, length, true);
        ARMGT_CHECK(view && view->views.size() == args.size() && calls.empty());
        ARMGT_CHECK(view->views[0].address == base && view->views[0].size == length &&
                    !view->slices[0].length && !view->views[1].size && view->slices[1].length);
        ARMGT_CHECK(before - scene.bytes < length);
        ARMGT_CHECK(!run(scene, length, false) && calls.empty());
        scene.SelectTarget(false, true);
        const auto main = run(scene, length, true);
        ARMGT_CHECK(main && main->views.empty() && calls.size() == 1);
    }
    calls.clear();
    const auto original = metal::CaptureDirectBuffers(memory, {}, info, rows, budget, ready);
    ARMGT_CHECK(original && calls.size() == 5 && !budget.copies);
    calls.clear();
    budget = {4096, 3};
    const auto capture = [&](bool available) {
        return metal::CaptureDirectBuffers(memory, {}, info, rows, budget, ready, 0, &stats,
            {.batch_adjacent_words = true}, &shared, [&](const BindingPlan& plan) {
                ARMGT_CHECK(plan.resources.size() == 5 && plan.resources[1].address == address + 256);
                return available;
            });
    };
    // A negative depth preflight performs no raw buffer reads or upload.
    ARMGT_CHECK(!capture(false) && stats.depth == 1 && calls.empty());
    ARMGT_CHECK(budget.copies == 3 && budget.bytes == 4096);
    const auto upload = capture(true);
    ARMGT_CHECK(upload && calls.size() == 2 && !budget.copies);
    ARMGT_CHECK(calls[0].address == address && calls[0].size == 512);
    ARMGT_CHECK(calls[1].address == address + 768 && calls[1].size == 64);
    ARMGT_CHECK(budget.bytes == 4096 - 1280 - 512 - 64);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto a = original->slices[i], b = upload->slices[i];
        ARMGT_CHECK(a.length == b.length && b.offset % 256 == 0);
        ARMGT_CHECK(!std::memcmp(original->bytes.data()+a.offset, upload->bytes.data()+b.offset, b.length));
    }

    // An overlapping VS root can use the immutable PS copy. It must
    // still pass independent readiness and stale-data checks.
    Resource root{ResourceKind::RootMemory, 2};
    root.words[0] = {WordSource::UserSGPR, 0};
    root.words[1] = {WordSource::UserSGPR, 1};
    root.min_bytes = 16;
    air::VertexEntry vs{};
    vs.uses_parameters = true;
    vs.bindings = {{root, 1}};
    vs.fetch_begin = 1;
    MetalGuestGraphicsProgram program{};
    program.words[3] = 2u << 1;
    program.words[4] = Word(address + 252);
    program.words[5] = Word(address >> 32);
    const std::array vertex_rows{rows.front(), rows.back()};
    const auto vertex = [&](bool available) {
        metal::DirectBufferBudget vb{2048, 1};
        return metal::CaptureDirectVertex(memory, program, vs, vertex_rows, vb,
            [&](auto) { return available; }, nullptr, false, {&info, &*upload, rows}, &shared);
    };
    ARMGT_CHECK(!vertex(false));
    const auto reused = vertex(true);
    ARMGT_CHECK(reused && calls.size() == 2);
    ARMGT_CHECK(!std::memcmp(reused->bytes.data() + reused->slices[0].offset, words.data() + 63, 16));
    ++memory.reuse_epoch;
    ARMGT_CHECK(!vertex(true) && calls.size() == 3);
    --memory.reuse_epoch;
    program.words[4] = Word(address + 508); // crossing the hole must not hit
    ARMGT_CHECK(!vertex(true) && calls.size() == 4);
    program.words[4] = Word(address + 252);
    ARMGT_CHECK(map.PublishDmaWrite({address, std::as_bytes(std::span{words})}));
    memory.reuse_write_sequence = map.RendererWriteSequence();
    ARMGT_CHECK(!vertex(true) && calls.size() == 5);
    budget = {4096, 2};
    ARMGT_CHECK(!capture(true) && stats.budget == 1 && budget.copies == 1 && calls.size() == 6);

    // Adjacent in the guest address space, but backed by distinct files.
    // Both reads must succeed and each must consume its own copy credit.
    auto path = (std::filesystem::temp_directory_path() / "armgt_adjacent_XXXXXX").string();
    const auto fd = ::mkstemp(path.data());
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, kPs4PageSize) == 0);
    const auto boundary = base + kPs4PageSize;
    ARMGT_CHECK(map.MapRegion(2, boundary, kPs4PageSize, 0, 3, path.c_str(), false) == Status::Ok);
    ARMGT_CHECK(!::close(fd) && !::unlink(path.c_str()));
    info.bindings = {{buffer(boundary - address - 256, 256), 1}, {buffer(boundary - address, 256), 2}};
    const std::array split{rows[0], rows[1], rows.back()};
    memory.reuse_write_sequence = map.RendererWriteSequence();
    calls.clear();
    budget = {4096, 3};
    ARMGT_CHECK(metal::CaptureDirectBuffers(memory, {}, info, split, budget, ready, 0, &stats, {}, &shared));
    ARMGT_CHECK(!budget.copies && calls.size() == 2);
    ARMGT_CHECK(calls[0].address == boundary - 256 && calls[0].size == 256);
    ARMGT_CHECK(calls[1].address == boundary && calls[1].size == 256);
    ARMGT_CHECK(map.UnmapRegion(2) == Status::Ok);
}

void TestInlineImageSnapshot(const char* file) {
    // Match the eight inline T# words and trailing S# in Input::Sample.
    constexpr auto table = base + 1024;
    constexpr std::array<Word,14> users{Word((base+4096)>>8),10u<<20,63u|(63u<<14),0x90800facu,
        0,0,0,0,0x3092u,0xfff000u,0,0,Word(table),Word(table>>32)};
    GuestMemoryMap map;
    ARMGT_CHECK(map.MapRegion(0,base,kPs4PageSize,0,3,file,false)==Status::Ok);
    ARMGT_CHECK(map.PublishDmaWrite({table,std::as_bytes(std::span{users}.first(8))}));
    unsigned reads{}, authorizations{}, calls{};
    BindingReader reader;
    reader.extent = [&](auto,auto,auto,auto) {
        ++authorizations;
        return std::optional<std::uint64_t>{32};
    };
    reader.read = [&](auto,auto,std::uint64_t addr,std::span<Word> words) {
        ++reads;
        bool gpu = false;
        ARMGT_CHECK(map.ReadSubresource(addr,words.data(),words.size_bytes(),&gpu) && !gpu);
        return words.size();
    };
    std::string issue;
    bool raced{};
    const auto trial = [&](Resource r, bool retry, bool remap=false) {
        calls = reads = authorizations = 0;
        issue.clear();
        return metal::ReadStableImageDescriptor(map,retry,&issue,[&]() -> std::optional<ResolvedResource> {
            ++calls;
            const auto one = ResolveBinding(r,users,reader);
            if (!one) return {};
            // Change the write sequence without touching any descriptor.
            ARMGT_CHECK(map.PublishDmaWrite({base,std::as_bytes(std::span{users})}));
            if (remap) ARMGT_CHECK(map.UnmapRegion(0)==Status::Ok);
            return one.resources.at(0);
        },&raced);
    };
    Resource image{ResourceKind::Image,8};
    for (Word i=0; i<8; ++i) image.words[i] = {WordSource::UserSGPR,i};
    for (bool retry : {false,true}) {
        auto local = image;
        for (Word i=0; i<=8; ++i) {
            const auto result = trial(local,retry);
            ARMGT_CHECK(result && !reads && !authorizations && calls==1 && !raced && issue.empty());
            ARMGT_CHECK(std::ranges::equal(result->words,std::span{users}.first(8)));
            if (i==8) break;
            auto mixed = local;
            mixed.words[i] = {WordSource::RootWord,i,12};
            ARMGT_CHECK(!trial(mixed,retry) && issue=="writes" && raced==retry);
            ARMGT_CHECK(calls==1u+retry && reads==calls && authorizations==calls);
            local.words[i] = {WordSource::Constant,users[i]};
        }
    }
    auto malformed = image;
    malformed.words[3].value = users.size();
    ARMGT_CHECK(!trial(malformed,true) && !raced);
    auto sampler = image;
    sampler.kind = ResourceKind::Sampler;
    sampler.word_count = 4;
    ARMGT_CHECK(!trial(sampler,false) && issue=="writes");
    ARMGT_CHECK(!trial(image,true,true) && issue=="mapping" && !raced);
}

void TestFetchSnapshot(const char* file) {
    GuestMemoryMap map;
    ARMGT_CHECK(map.MapRegion(0,base,kPs4PageSize,0,3,file,false)==Status::Ok);
    constexpr auto table = base + 1024, address = table + 16;
    constexpr std::array<Word,4> users{0,0,Word(table),Word(table>>32)};
    constexpr std::array<Word,4> words{Word(data),Word(data>>32) | (16u<<16),4,0x20077fac};
    Resource fetch{ResourceKind::Buffer,4};
    for (Word i=0; i<4; ++i) fetch.words[i] = {WordSource::RootWord,4+i,2};
    BindingReader reader;
    reader.extent = [](auto,auto,auto,auto) { return std::optional<std::uint64_t>{256}; };
    reader.read = [&](auto,auto,std::uint64_t addr,std::span<Word> dst) {
        bool gpu = false;
        ARMGT_CHECK(addr==address && dst.size()==4);
        ARMGT_CHECK(map.ReadSubresource(addr,dst.data(),dst.size_bytes(),&gpu) && !gpu);
        return dst.size();
    };
    unsigned attempts{};
    std::string issue;
    const auto trial = [&](std::uint64_t write, bool once=false, bool retry=true, bool remap=false) {
        ARMGT_CHECK(map.PublishDmaWrite({address,std::as_bytes(std::span{words})}));
        attempts = 0;
        issue.clear();
        return metal::ReadStableImageDescriptor(map,retry,&issue,[&]() -> std::optional<ResolvedResource> {
            ++attempts;
            const auto one = ResolveBinding(fetch,users,reader);
            ARMGT_CHECK(one);
            if (!once || attempts==1) {
                const Word update = 0x2006f3ac;
                ARMGT_CHECK(map.PublishDmaWrite({write,std::as_bytes(std::span{&update,1})}));
            }
            if (remap) ARMGT_CHECK(map.UnmapRegion(0)==Status::Ok);
            return one.resources.at(0);
        },nullptr,users);
    };
    for (auto outside : {address-4,address+16}) {
        const auto result = trial(outside);
        ARMGT_CHECK(result && result->words[3]==words[3] && attempts==1 && issue.empty());
    }
    ARMGT_CHECK(!trial(address+16,false,false) && attempts==1 && issue=="writes");
    ARMGT_CHECK(!trial(address+12) && attempts==2 && issue=="writes");
    const auto fresh = trial(address+12,true);
    ARMGT_CHECK(fresh && attempts==2 && fresh->words[3]==0x2006f3ac);
    const auto start = map.RendererWriteSequence();
    ARMGT_CHECK(metal::StableRootDescriptor(map,start,*fresh,users));
    auto mixed = *fresh;
    mixed.provenance.words[2].value += 1;
    ARMGT_CHECK(!metal::StableRootDescriptor(map,start,mixed,users));
    ARMGT_CHECK(!metal::StableRootDescriptor(map,start,*fresh,std::span{users}.first(3)));
    map.MarkGpuWritten(address,16);
    ARMGT_CHECK(!metal::StableRootDescriptor(map,start,*fresh,users));
    map.ClearGpuWritten(address,16);
    ARMGT_CHECK(!metal::StableRootDescriptor(map,start,*fresh,users));
    const auto cursor = map.RendererWriteSequence();
    for (unsigned i=0; i<33; ++i)
        ARMGT_CHECK(map.PublishDmaWrite({base,std::as_bytes(std::span{words})}));
    ARMGT_CHECK(!metal::StableRootDescriptor(map,cursor,*fresh,users));
    ARMGT_CHECK(!trial(address+16,false,true,true) && issue=="mapping");
}

void TestTextureSnapshot(const char* file) {
    GuestMemoryMap map;
    ARMGT_CHECK(map.MapRegion(0,base,kPs4PageSize,0,3,file,false)==Status::Ok);
    constexpr auto table = base + 1024, address = table + 160;
    constexpr std::array<Word,8> users{0,0,0,0,0,0,Word(table),Word(table>>32)};
    constexpr std::array<Word,8> words{Word((base+4096)>>8),10u<<20,63u|(63u<<14),0x90800facu,0,0,0,0};
    Resource image{ResourceKind::Image,8};
    for (Word i=0; i<8; ++i) image.words[i] = {WordSource::RootWord,40+i,6};
    BindingReader reader;
    reader.extent = [](auto,auto,auto,auto) { return std::optional<std::uint64_t>{256}; };
    reader.read = [&](auto,auto,std::uint64_t addr,std::span<Word> dst) {
        bool gpu = false;
        ARMGT_CHECK(addr==address && dst.size()==8);
        ARMGT_CHECK(map.ReadSubresource(addr,dst.data(),dst.size_bytes(),&gpu) && !gpu);
        return dst.size();
    };
    unsigned calls{};
    bool raced{};
    const auto trial = [&](std::uint64_t write, bool once=false) {
        calls = 0;
        ARMGT_CHECK(map.PublishDmaWrite({address,std::as_bytes(std::span{words})}));
        return metal::ReadStableImageDescriptor(map,true,nullptr,[&]() -> std::optional<ResolvedResource> {
            const auto one = ResolveBinding(image,users,reader);
            ARMGT_CHECK(one);
            if (++calls==1 || !once) {
                const Word update=7;
                ARMGT_CHECK(map.PublishDmaWrite({write,std::as_bytes(std::span{&update,1})}));
            }
            return one.resources.at(0);
        },&raced,users);
    };
    ARMGT_CHECK(trial(address-4) && !raced && calls==1);
    ARMGT_CHECK(trial(address+32) && !raced && calls==1);
    ARMGT_CHECK(!trial(address) && raced && calls==2);
    ARMGT_CHECK(!trial(address+28) && raced && calls==2);
    const auto fresh = trial(address+28,true);
    ARMGT_CHECK(fresh && !raced && calls==2 && fresh->words[7]==7);
    const auto start = map.RendererWriteSequence();
    auto mixed = *fresh;
    mixed.provenance.words[2].value += 1;
    ARMGT_CHECK(!metal::StableRootDescriptor(map,start,mixed,users));
    ARMGT_CHECK(!metal::StableRootDescriptor(map,start,*fresh,std::span{users}.first(7)));
    map.MarkGpuWritten(address,32);
    ARMGT_CHECK(!metal::StableRootDescriptor(map,start,*fresh,users));
}

void TestImageSnapshot(const char* file) {
    GuestMemoryMap map;
    ARMGT_CHECK(map.MapRegion(0, base, kPs4PageSize, 0, 3, file, false) == Status::Ok);
    constexpr auto address = base + 3072;
    const std::array<Word,2> users{Word(address),Word(address>>32)};
    Resource image{ResourceKind::Image,8};
    // Two disjoint source ranges force distinct reads of one descriptor.
    for (Word i=0; i<8; ++i) image.words[i] = {WordSource::RootWord, i<4 ? i : i+12, 0};
    auto publish = [&](Word value) {
        std::array<Word,20> words;
        words.fill(value);
        ARMGT_CHECK(map.PublishDmaWrite({address, std::as_bytes(std::span{words})}));
    };
    enum class Race { None, Once, Always, Error, ErrorOnRetry, Remap };
    unsigned attempts{}, reads{};
    std::string issue;
    bool raced{};
    auto trial = [&](Race race, bool retry) {
        publish(1);
        attempts = reads = 0;
        issue.clear();
        BindingReader reader;
        reader.extent = [](auto,auto,auto,auto) { return std::optional<std::uint64_t>{80}; };
        reader.read = [&](auto, auto, std::uint64_t addr, std::span<Word> out) -> std::size_t {
            ++reads;
            ARMGT_CHECK(out.size()==4 && (addr==address || addr==address+64));
            bool gpu = false;
            ARMGT_CHECK(map.ReadSubresource(addr, out.data(), out.size_bytes(), &gpu) && !gpu);
            if (addr==address && race!=Race::None && (attempts==1 || race==Race::Always))
                publish(1+attempts); // old first half, new second half
            if (race==Race::Error || (race==Race::ErrorOnRetry && attempts==2)) return 0;
            return out.size();
        };
        return metal::ReadStableImageDescriptor(map,retry,&issue,
            [&]() -> std::optional<ResolvedResource> {
                ++attempts;
                const auto fresh = ResolveBinding(image,users,reader);
                if (!fresh) { issue = "read"; return std::nullopt; }
                if (race==Race::Remap) ARMGT_CHECK(map.UnmapRegion(0)==Status::Ok);
                return fresh.resources.at(0);
            },&raced);
    };
    ARMGT_CHECK(trial(Race::None,true) && attempts==1 && reads==2);
    ARMGT_CHECK(!trial(Race::Once,false) && issue=="writes" && attempts==1);
    const auto fixed = trial(Race::Once,true);
    ARMGT_CHECK(fixed && issue.empty() && attempts==2 && reads==4);
    for (Word word : fixed->words) ARMGT_CHECK(word==2); // no torn descriptor
    ARMGT_CHECK(!raced);
    ARMGT_CHECK(!trial(Race::Always,true) && issue=="writes" && attempts==2 && reads==4);
    ARMGT_CHECK(raced);
    ARMGT_CHECK(!trial(Race::Error,true) && issue=="read" && attempts==1);
    ARMGT_CHECK(!trial(Race::ErrorOnRetry,true) && issue=="read" && attempts==2);
    ARMGT_CHECK(!raced);
    ARMGT_CHECK(!trial(Race::Remap,true) && issue=="mapping" && attempts==1);
    ARMGT_CHECK(!raced);
}

void TestEmptyReflection() {
    FragmentInfo info{};
    ARMGT_CHECK(metal::CanDropDirectFragmentInfo(info));
    Resource texture{};
    texture.kind = ResourceKind::Image;
    info.bindings.push_back({texture, 0, ImageView{ImageKind::D2, ImageScalar::Depth, false, false, true}, true});
    info.images.push_back({0, 1, {}});
    ARMGT_CHECK(!metal::CanDropDirectFragmentInfo(info));
    info.images.clear();
    ARMGT_CHECK(!metal::CanDropDirectFragmentInfo(info));
    info.bindings[0].resource.kind = ResourceKind::Sampler;
    info.bindings[0].image.reset();
    ARMGT_CHECK(!metal::CanDropDirectFragmentInfo(info));
    info.bindings.clear();
    ARMGT_CHECK(metal::CanDropDirectFragmentInfo(info));
}

void TestLargeNativeTriangle() {
    constexpr unsigned count = 159222;
    constexpr auto bytes = count * sizeof(Word);
    constexpr auto vertices = base + (1u << 20);
    GuestMemoryMap map;
    auto path = (std::filesystem::temp_directory_path() / "armgt_triangle_XXXXXX").string();
    const auto fd = ::mkstemp(path.data());
    ARMGT_CHECK(fd >= 0 && !::ftruncate(fd, 2u << 20));
    ARMGT_CHECK(map.MapRegion(1, base, 2u << 20, 0, 3, path.c_str(), false) == Status::Ok);
    ARMGT_CHECK(!::close(fd) && !::unlink(path.c_str()));

    constexpr triangle::Link link{2, 4, {22, 23, 32}};
    constexpr std::array<Word, 4> words{
        Word(vertices), Word(vertices >> 32) | (32u << 16), 4, triangle::IdentityUS8x4};
    BindingPlan native;
    auto& v = native.resources.emplace_back();
    v.provenance = Resource{ResourceKind::Buffer, 4};
    v.provenance.formatted = true;
    for (unsigned j = 0; j < 4; ++j) {
        v.provenance.words[j] = {WordSource::RootWord, 4+j, 2};
        v.words[j] = words[j];
    }
    v.slot = 7;
    v.word_count = 4;
    v.buffer = DecodeBuffer(words);
    ARMGT_CHECK(v.buffer);
    v.byte_length = v.buffer->byte_length;
    v.address = v.buffer->address;
    std::array<MetalTessellationBinding,1> rows{{{Kind::StorageBuffer, 0, 0, 7, {}, 1}}};
    MetalGuestDraw guest{};
    guest.state.primitive = 4;
    guest.state.index_type = 1;
    guest.count = count;
    guest.indices = MetalIndexBuffer{base, count};
    guest.state.programs[static_cast<unsigned>(MetalGuestGraphicsStage::Vs)].words[3] = 4u << 1;
    unsigned reads = 0;
    MetalShaderInputMemory memory{map, [&](std::uint64_t a, std::span<std::byte> out) {
        ++reads;
        return map.ReadSubresource(a, out.data(), out.size(), nullptr);
    }, 7, map.RendererWriteSequence()};
    std::vector<std::byte> slab(bytes+16);
    auto grab = [&](std::size_t available, bool allow = true) {
        metal::DirectBufferBudget budget{available, 1};
        auto result = metal::CaptureDirectTriangle(memory, guest, link, {}, rows, 24, budget,
            [&](GuestMemoryRange r) { return allow && r.address == base && r.size == bytes; },
            [&](std::size_t n) { ARMGT_CHECK(n == bytes); return std::span<std::byte>(slab); }, &native);
        if (result) ARMGT_CHECK(!budget.copies && budget.bytes == available-bytes);
        return result;
    };
    ARMGT_CHECK(!grab(bytes-1) && !grab(bytes, false) && !reads);
    map.MarkGpuWritten(base+bytes-4, 4);
    ARMGT_CHECK(!grab(bytes) && !reads);
    map.ClearGpuWritten(base+bytes-4, 4);
    Word last = 3;
    ARMGT_CHECK(map.WriteDirect(base + bytes - 4, &last, 4));
    auto result = grab(bytes);
    ARMGT_CHECK(result && reads == 1 && result->draw.index_offset == 16);
    last = 4;
    ARMGT_CHECK(map.WriteDirect(base + bytes - 4, &last, 4));
    const auto p = result->Prepare(0, 128, 128);
    ARMGT_CHECK(p && p->first == 4 && p->index_size == 4);
    ARMGT_CHECK(triangle::VertexIndex(*p, result->draw.index_snapshot, count-1) == 3);
    result = grab(bytes);
    ARMGT_CHECK(result && reads == 2 && !result->Prepare(0, 128, 128));
}

void TestTriangle(GuestMemoryMap& map, const MetalShaderInputMemory& memory) {
    constexpr auto table = base + 512, vertices = table + 128, indices = table + 512;
    constexpr triangle::Link link{2, 4, {22, 23, 32}};
    std::array<Word, 4> words{Word(vertices), Word(vertices >> 32) | (32u << 16), 4, triangle::IdentityUS8x4};
    const auto descriptor = table + link.table_dword * 4;
    ARMGT_CHECK(map.WriteDirect(descriptor, words.data(), sizeof(words)));
    std::array<std::uint16_t, 4> ib{99, 3, 2, 1};
    ARMGT_CHECK(map.WriteDirect(indices, ib.data(), sizeof(ib)));

    MetalGuestDraw guest{};
    guest.state.primitive = 4;
    guest.state.index_offset = Word(-1);
    guest.count = 3;
    guest.indices = MetalIndexBuffer{indices, 4, 1};
    auto& vs = guest.state.programs[static_cast<unsigned>(MetalGuestGraphicsStage::Vs)];
    vs.words[3] = 4u << 1;
    vs.words[6] = Word(table);
    vs.words[7] = Word(table >> 32);
    MetalVerifiedShaderStage stage{};
    stage.bind_shadgt_aux_data = true;
    stage.buffers.push_back({0, 1, 0, 32, triangle::IdentityUS8x4, 1});
    std::array<MetalTessellationBinding, 1> rows{{{Kind::StorageBuffer, 0, 1, 7, {}, 1}}};
    std::array<std::byte, 64> slab{};
    bool allow = true;
    const auto capture = [&](unsigned limit = 4096) {
        metal::DirectBufferBudget budget{limit, 2};
        return metal::CaptureDirectTriangle(memory, guest, link, stage, rows, 24, budget,
            [&](GuestMemoryRange range) { return allow || range.address != indices + 2; },
            [&](std::size_t n) { return std::span<std::byte>{slab}.first(12 + n); });
    };

    FragmentInfo info{};
    info.triplet = link;
    info.outputs = 3;
    info.may_discard = true;
    info.uses_parameters = true;
    using Fragment = MetalDirectFragment;
    std::array<MetalTessellationBinding, 4> ps{{
        {Kind::UniformBuffer, 0, parameters, 0, {}, 1},
        {Kind::StorageBuffer, 0, Fragment::kIndicesBinding, triangle::IndexSlot, {}, 1},
        {Kind::StorageBuffer, 0, Fragment::kVerticesBinding, triangle::VertexSlot, {}, 1},
        {Kind::UniformBuffer, 0, Fragment::kTriangleBinding, triangle::ParamsSlot, {}, 1},
    }};
    metal::DirectBufferBudget budget{};
    const auto upload = metal::CaptureDirectBuffers(memory, {}, info, ps, budget, [](auto) { return true; });
    ARMGT_CHECK(upload && upload->slices[3].length == 24 && !upload->slices[1].length &&
                !upload->slices[2].length && upload->slices[0].length == sizeof(Parameters));
    ps[2].metal_index = triangle::IndexSlot;
    ARMGT_CHECK(!metal::DirectBufferShape(info, ps));
    ps[2].metal_index = triangle::VertexSlot;
    info.triplet.reset();
    ARMGT_CHECK(!metal::DirectBufferShape(info, ps));

    const auto proof = capture();
    ARMGT_CHECK(proof && proof->vertex_row == 0 && proof->draw.index_offset == 12);
    MetalShaderStageInputs actual{};
    actual.aux.valid_buffers[0] = 2;
    actual.bindings.emplace_back(MetalShaderStageInputs::CachedBuffer{vertices, 128});
    ARMGT_CHECK(proof->Matches(actual));
    actual.bindings[0] = MetalShaderStageInputs::CachedBuffer{vertices + 4, 128};
    ARMGT_CHECK(!proof->Matches(actual));
    actual.bindings[0] = std::size_t{0};
    actual.guest_buffers.push_back({vertices, 128, 32, triangle::IdentityUS8x4});
    actual.guest_buffer_writable.push_back(false);
    ARMGT_CHECK(proof->Matches(actual));
    actual.aux.valid_buffers[0] = 0;
    ARMGT_CHECK(!proof->Matches(actual));
    actual.aux.valid_buffers[0] = 2;
    actual.guest_buffer_writable[0] = true;
    ARMGT_CHECK(!proof->Matches(actual));
    actual.guest_buffer_writable[0] = false;
    actual.guest_buffers[0].byte_size = 124;
    ARMGT_CHECK(!proof->Matches(actual));

    // The index snapshot includes a nonzero Metal allocation offset,
    // beside the PM4 first_index already folded into the guest read.
    ib[2] = 8;
    ARMGT_CHECK(map.WriteDirect(indices, ib.data(), sizeof(ib)));
    const auto params = proof->Prepare(16, 128, 144);
    ARMGT_CHECK(params && params->first == 6 && params->index_size == 2 && params->base_vertex == -1);
    ARMGT_CHECK(triangle::VertexIndex(*params, proof->draw.index_snapshot, 1) == 1);
    ARMGT_CHECK(!proof->Prepare(16, 128, 143) && !proof->Prepare(14, 128, 144) &&
                !proof->Prepare(16, 124, 144));
    const auto invalid = capture();
    ARMGT_CHECK(invalid && !invalid->Prepare(16, 128, 144));
    allow = false;
    ARMGT_CHECK(!capture());
    allow = true;
    ARMGT_CHECK(!capture(21));
    map.MarkGpuWritten(indices, sizeof(ib));
    ARMGT_CHECK(!capture());
    map.ClearGpuWritten(indices, sizeof(ib));
    guest.indirect_args_address = indices;
    ARMGT_CHECK(!capture());
    guest.indirect_args_address = 0;
    guest.first_instance = 1;
    ARMGT_CHECK(!capture());
    guest.first_instance = 0;
    guest.state.instances = 2;
    ARMGT_CHECK(!capture());
    guest.state.instances = 1;
    const std::array<Word, 4> ib32{123, 2, 3, 4};
    ARMGT_CHECK(map.WriteDirect(indices, ib32.data(), sizeof(ib32)));
    guest.state.index_type = 1;
    const auto wide = capture();
    ARMGT_CHECK(wide && wide->Prepare(16, 128, 144) && wide->draw.index_size == 4);
    guest.indices.reset();
    guest.initiator = 2;
    guest.state.index_offset = 1;
    const auto linear = capture();
    ARMGT_CHECK(linear && linear->Prepare(0, 128, 128) && !linear->draw.index_size);
    stage.buffers[0].swizzled = true;
    ARMGT_CHECK(!capture());
    stage.buffers[0].swizzled = false;
    const Word marker = 8;
    ARMGT_CHECK(map.PublishDmaWrite({descriptor + 28, std::as_bytes(std::span(&marker, 1))}));
    ARMGT_CHECK(!linear->Stable(map));
    words[2] = kPs4PageSize / 32;
    ARMGT_CHECK(map.WriteDirect(descriptor, words.data(), sizeof(words)));
    ARMGT_CHECK(!capture()); // Mapping ends inside the declared vertex range.
    words[2] = 4;
    words[3] ^= 1;
    ARMGT_CHECK(map.WriteDirect(descriptor, words.data(), sizeof(words)));
    ARMGT_CHECK(!capture());
}
} // namespace

int main() {
    for (unsigned mode : {0,1,2}) {
        // Two unaligned overlapping views in reverse order, one disjoint.
        std::array<Word,9> dst{};
        metal::DirectSurfaceColumns cols(dst);
        ARMGT_CHECK(cols.Add({base+5,36,12,3},0,3,1,4));
        ARMGT_CHECK(cols.Add({base,36,12,3},0,3,0,1,1));
        ARMGT_CHECK(cols.Add({base+80,36,12,3},0,3,2,4));
        ARMGT_CHECK(!cols.Add({base,24,12,3},0,3,0,1));
        ARMGT_CHECK(!cols.Add({base,36,12,3},0,3,2,5));
        ARMGT_CHECK(!cols.Add({base,36,12,3},0,3,0,4,9));
        ARMGT_CHECK(!cols.Add({(1ull<<40)-24,36,12,3},0,3,0,1));
        auto budget = metal::DirectBufferBudget::SceneReads();
        const auto initial = budget;
        const bool ok = cols.Gather([&](auto a,auto size) {
            if (mode == 2 && a == base+5) return false; // original view hazard
            return mode != 1 || size <= 28; // union crosses mapping boundary
        }, [&](auto a,std::span<std::byte> bytes) {
            if (!budget.Take(bytes.size())) return false;
            for (auto& b : bytes) b = std::byte(a++-base);
            return true;
        });
        if (mode == 2) {
            ARMGT_CHECK(!ok && budget.bytes == initial.bytes);
            continue;
        }
        ARMGT_CHECK(ok && initial.bytes-budget.bytes == (mode ? 81 : 60));
        ARMGT_CHECK(initial.copies-budget.copies == (mode ? 3 : 2));
        for (unsigned i=0;i<3;++i) {
            ARMGT_CHECK(dst[3*i] == 1+12*i);
            ARMGT_CHECK(dst[3*i+1] == 0x08070605u + 0x0c0c0c0cu*i);
            ARMGT_CHECK(dst[3*i+2] == 0x53525150u + 0x0c0c0c0cu*i);
        }
    }
    // A nested draw cannot alias the outer snapshot. When the outer draw
    // releases it, reuse the allocation but never the old descriptor bytes.
    {
        const std::byte* storage{};
        {
            metal::DirectBufferUpload outer;
            outer.bytes.resize(4096, std::byte{0xfb});
            storage = outer.bytes.data();
            {
                metal::DirectBufferUpload nested;
                nested.bytes.resize(128, std::byte{0xb7});
                ARMGT_CHECK(nested.bytes.data() != storage);
                ARMGT_CHECK(outer.bytes[127] == std::byte{0xfb});
            }
        }
        metal::DirectBufferUpload next;
        next.bytes.resize(4096);
        ARMGT_CHECK(next.bytes.data() == storage);
        ARMGT_CHECK(std::ranges::all_of(next.bytes, [](std::byte value) { return value == std::byte{0}; }));
    }
    {
        auto b = metal::DirectBufferBudget::SceneReads();
        b.SelectTarget(true,true);
        metal::DirectSurfaceBudget first{b};
        const auto copies = b.copies;
        ARMGT_CHECK(first.Read(16) && first.Allocate(4096));
        ARMGT_CHECK(first.Read(3072) && first.Read(2048));
        ARMGT_CHECK(!first.prepaid && b.bytes == (48u<<20)-5136 && b.copies == copies-4);
        metal::DirectSurfaceBudget second{b};
        ARMGT_CHECK(!second.Allocate(b.patch_bytes+1) && second.Allocate(b.patch_bytes));
        ARMGT_CHECK(second.Read(second.prepaid) && !second.Read(1));
        ARMGT_CHECK(b.offscreen_bytes == (32u<<20) && b.Take(31u<<20));
        b.SelectTarget(false,true);
        ARMGT_CHECK(b.Take(3u<<20) && !b.Take(1));
    }
    using Work = metal::DirectQuadWorkspace;
    for (std::size_t stride : {656u,704u,768u,832u,896u}) {
        for (std::size_t count : {1u,2827u,4096u}) {
            ARMGT_CHECK(Work::Fits(count, stride));
            ARMGT_CHECK(count * stride <= Work::kFactorOffset);
            ARMGT_CHECK(Work::kFactorOffset + count * 12 <= Work::kCapacity);
        }
    }
    ARMGT_CHECK(!Work::Fits(0, 704) && !Work::Fits(4097, 704));
    ARMGT_CHECK(!Work::Fits(1, 0) && !Work::Fits(1, 897) && !Work::Fits(1, 701));
    ARMGT_CHECK(!Work::Fits(SIZE_MAX, SIZE_MAX) && !Work::Fits(4096, SIZE_MAX));
    TestEmptyReflection();
    {
        // A burst of probe draws must not crowd out the scene or final UI.
        for (const bool bytes : {false, true}) {
            auto budget = metal::DirectBufferBudget::SceneReads();
            budget.SelectTarget(true, false);
            const auto n = bytes ? 4096u : 32u;
            const auto fill = [&](std::size_t count) {
                for (std::size_t i = 0; i < count; ++i) ARMGT_CHECK(budget.Take(n));
                const auto before = budget;
                ARMGT_CHECK(!budget.Take(n));
                ARMGT_CHECK(budget.bytes == before.bytes && budget.copies == before.copies &&
                            budget.offscreen_bytes == before.offscreen_bytes &&
                            budget.offscreen_copies == before.offscreen_copies);
            };
            fill(bytes ? 6144 : 22528);
            budget.SelectTarget(true, true);
            fill(bytes ? 5600 : 6016);
            budget.SelectTarget(true, false, true);
            ARMGT_CHECK(!budget.Take(n));
            budget.SelectTarget(true, true, true);
            fill(bytes ? 32 : 128);
            budget.SelectTarget(false, true);
            fill(bytes ? 512 : 4096);
        }
        // A full-size scene can consume all regular offscreen uploads.
        // Small HDR passes can then still feed the final full-size resolve,
        // but cannot consume its last 64 KiB / 64 copies or the UI reserve.
        for (bool bytes : {false,true}) {
            auto b=metal::DirectBufferBudget::SceneReads();
            if (bytes) b.offscreen_bytes=128u<<10;
            else b.offscreen_copies=128;
            b.SelectTarget(true,false);
            ARMGT_CHECK(!b.Take(1));
            b.SelectTarget(true,false,false,true);
            for (unsigned i=0;i<64;++i) ARMGT_CHECK(b.Take(1024));
            ARMGT_CHECK(!b.Take(1));
            b.SelectTarget(true,true,true);
            for (unsigned i=0;i<64;++i) ARMGT_CHECK(b.Take(1024));
            ARMGT_CHECK(!b.Take(1));
            b.SelectTarget(false,true);
            ARMGT_CHECK(b.Take(1024));
        }
        // The pause mask still fits after scene and resolve exhaustion.
        // Re-selecting it cannot renew its allowance, and no display work
        // can exceed the existing per-frame cap.
        for (const auto n : {256u, 1024u}) {
            auto b = metal::DirectBufferBudget::SceneReads();
            b.SelectTarget(true, false, false, false, true);
            ARMGT_CHECK(b.Take(128) && b.mask_copies == 128 && b.mask_bytes == 65536);
            b.SelectTarget(true, true, true);
            ARMGT_CHECK(b.Take(b.offscreen_bytes));
            const auto before = b;
            const auto count = std::min(128u,65536u/n);
            for (unsigned i = 0; i < count; ++i) {
                b.SelectTarget(true, false, false, false, true);
                ARMGT_CHECK(b.Take(n));
            }
            ARMGT_CHECK(!b.Take(1) && b.bytes == before.bytes - count*n && b.copies == before.copies - count);
            b.SelectTarget(true, false);
            ARMGT_CHECK(!b.Take(1));
            b.SelectTarget(false, true);
            ARMGT_CHECK(b.Take(b.bytes) && !b.Take(1));
        }
        auto legacy = metal::DirectBufferBudget::SmallReads();
        legacy.SelectTarget(true, false);
        ARMGT_CHECK(legacy.Take(6u << 20) && !legacy.Take(1));
    }
    {
        const auto normal = metal::DirectBufferBudget::ForFrame(false);
        auto budget = metal::DirectBufferBudget::SmallReads();
        ARMGT_CHECK(budget.bytes == normal.bytes && normal.copies == 4096);
        budget.offscreen = true;
        const auto other = budget.offscreen_copies;
        for (std::size_t i=0; i<other; ++i) ARMGT_CHECK(budget.Take(32));
        ARMGT_CHECK(!budget.Take(32));
        budget.offscreen = false;
        // 223 line draws plus the icon and image draws in one observed frame.
        for (int i=0; i<223; ++i) {
            ARMGT_CHECK(budget.Take(48) && budget.Take(256) && budget.Take(368) && budget.Take(2048));
        }
        for (int i=0; i<210; ++i)
            for (int j=0; j<6; ++j) ARMGT_CHECK(budget.Take(256));
        const auto left = budget.bytes;
        ARMGT_CHECK(!budget.Take(left + 1) && budget.Take(left) && !budget.Take(1));
    }
    {
        metal::DirectBufferBudget budget{1024, 4, 512, 2, true};
        ARMGT_CHECK(budget.Take(384) && !budget.Take(129) && budget.Take(128));
        ARMGT_CHECK(!budget.Take(1) && budget.bytes == 512 && budget.copies == 2);
        budget.offscreen = false;
        ARMGT_CHECK(budget.Take(256) && budget.Take(256) && !budget.Take(1));
        ARMGT_CHECK(!budget.copies && !budget.bytes);
    }
    GuestMemoryMap map;
    auto file = (std::filesystem::temp_directory_path() / "armgt_direct_buffers_XXXXXX").string();
    const auto fd = ::mkstemp(file.data());
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, kPs4PageSize) == 0);
    const auto attach = [&](std::uint32_t slot, std::uint64_t address) {
        ARMGT_CHECK(map.MapRegion(slot, address, kPs4PageSize, 0, 3, file.c_str(), false) == Status::Ok);
    };
    TestInlineImageSnapshot(file.c_str());
    TestFetchSnapshot(file.c_str());
    TestTextureSnapshot(file.c_str());
    TestImageSnapshot(file.c_str());
    attach(0, base);
    TestDrawCapture(map);
    ::close(fd);
    std::array<Word, 4> desc{Word(data), Word(data >> 32) | (4u << 16), 4, 0};
    ARMGT_CHECK(map.WriteDirect(base, desc.data(), sizeof(desc)));
    std::array<Word, 5> words{10, 20, 30, 40, 50};
    ARMGT_CHECK(map.WriteDirect(data, words.data(), sizeof(words)));
    MetalGuestGraphicsProgram ps{};
    ps.words[3] = 3u << 1;
    ps.words[4] = Word(base);
    ps.words[5] = Word(base >> 32);
    ps.words[6] = 43;
    ps.words[19] = 0xdeadbeef; // Inactive user data must never be exposed.
    Resource root{ResourceKind::RootMemory, 2};
    root.words[0] = {WordSource::UserSGPR, 0};
    root.words[1] = {WordSource::UserSGPR, 1};
    root.min_bytes = 16;
    Resource buffer{ResourceKind::Buffer, 4};
    for (Word i=0; i<4; ++i) buffer.words[i] = {WordSource::RootWord, i, 0};
    buffer.min_bytes = 4;
    buffer.dynamic = true;
    FragmentInfo info{};
    info.outputs = 1;
    info.uses_parameters = true;
    info.bindings = {{root, 3, {}}, {buffer, 7, {}}};
    std::array<MetalTessellationBinding, 3> rows{{
        {Kind::StorageBuffer, 0, 1, 7, {}, 1},
        {Kind::UniformBuffer, 0, parameters, 0, {}, 1},
        {Kind::StorageBuffer, 0, 0, 3, {}, 1},
    }};
    bool allow = true, fail_copy = false, mutate = false;
    const MetalShaderInputMemory memory{map, [&](std::uint64_t addr, std::span<std::byte> dst) {
        if (fail_copy) return false;
        bool gpu = false;
        if (mutate) {
            const Word marker = 1;
            ARMGT_CHECK(map.PublishDmaWrite({data + 64, std::as_bytes(std::span{&marker, 1})}));
        }
        return map.ReadSubresource(addr, dst.data(), dst.size(), &gpu) && !gpu;
    }};
    // A dynamic table cannot grow into the rest of a valid page. Check
    // the count in the bytes copied for this draw, including at equality.
    {
        auto table = root;
        table.dynamic = true;
        table.min_bytes = 256;
        FragmentInfo entry{};
        entry.outputs = 1;
        entry.uses_parameters = true;
        entry.bindings = {{table, 3, {}}};
        entry.root_bound = RootBound{0, 0, 252, 64, 64};
        const auto draw = [&](Word count) {
            ARMGT_CHECK(map.WriteDirect(base + 252, &count, sizeof(count)));
            metal::DirectBufferBudget budget{};
            return metal::CaptureDirectBuffers(memory, ps, entry, std::span(rows).subspan(1),
                                               budget, [](auto) { return true; });
        };
        ARMGT_CHECK(draw(0));
        const auto exact = draw(4);
        ARMGT_CHECK(exact && exact->slices[1].length == 256);
        ARMGT_CHECK(Read<Parameters>(*exact, 0).bytes[3] == 256);
        ARMGT_CHECK(!draw(5) && !draw(0xffffffffu));
        ARMGT_CHECK((Read<std::array<Word, 64>>(*exact, 1).back() == 4));
        metal::DirectBufferBudget limited{2048, 3, 1536, 3, true};
        metal::DirectPixelTrace trace{};
        const auto attempt = [&](Word count) {
            ARMGT_CHECK(map.WriteDirect(base + 252, &count, sizeof(count)));
            return metal::CaptureDirectBuffers(memory, ps, entry, std::span(rows).subspan(1),
                                               limited, [](auto) { return true; }, 0, &trace);
        };
        ARMGT_CHECK(!attempt(5) && trace.root_count_overflow == 1);
        ARMGT_CHECK(limited.bytes == 1792 && limited.offscreen_bytes == 1280 &&
                    limited.copies == 2 && limited.offscreen_copies == 2);
        ARMGT_CHECK(attempt(4) && !limited.copies && !limited.offscreen_copies);
        entry.root_bound->count_offset = 256;
        ARMGT_CHECK(!draw(0));
        entry.root_bound.reset();
        ARMGT_CHECK(!draw(0));
    }
    // Inactive depth comparisons have no Metal arguments. Their guest
    // descriptors must still be fetched on each draw using only parameters.
    {
        std::array<Word,8> t{0x2000,1u<<20,0,9u<<28};
        constexpr auto addr = base+3072;
        Resource image{ResourceKind::Image,8}, sampler{ResourceKind::Sampler,4};
        for (Word i=0;i<8;++i) image.words[i]={WordSource::RootWord,768+i,0};
        for (Word i=0;i<4;++i) sampler.words[i]={WordSource::Constant,0};
        FragmentInfo entry{}; entry.outputs=1; entry.uses_parameters=true;
        entry.bindings={{image,2,ImageView{ImageKind::D2,ImageScalar::Depth,false,false,true},true},
                        {sampler,1,{},true}};
        const auto tap=DecodeImage({Format::Mimg,40,0,0xf0004101u|(40u<<18),0,2});
        ARMGT_CHECK(tap);
        entry.images.push_back({0,1,*tap});
        metal::DirectBufferBudget budget{};
        const auto draw=[&] {
            ARMGT_CHECK(map.WriteDirect(addr,t.data(),sizeof(t)));
            return metal::CaptureDirectBuffers(memory,ps,entry,std::span(rows).subspan(1,1),
                                               budget,[](auto){return true;});
        };
        auto prior=draw();
        ARMGT_CHECK(prior && prior->images && prior->bytes.size()==sizeof(Parameters));
        const auto plan=MakeMetalDirectImagePlan(entry,*prior->images);
        ARMGT_CHECK(plan && plan->Matches(*prior->images));
        t[1]=(4u<<20)|(7u<<26);
        auto current=draw();
        ARMGT_CHECK(current && current->images && !plan->Matches(*current->images));
        ARMGT_CHECK(!MakeMetalDirectImagePlan(entry,*current->images) && plan->Matches(*prior->images));
        fail_copy=true;
        ARMGT_CHECK(!draw());
        fail_copy=false;
    }
    const auto capture = [&](std::size_t bytes = 1u << 20, std::size_t copies = 4096) {
        metal::DirectBufferBudget budget{bytes, copies};
        return metal::CaptureDirectBuffers(memory, ps, info, rows, budget, [&](GuestMemoryRange range) {
            return allow || range.address != data + 4;
        });
    };
    const auto a = capture();
    ARMGT_CHECK(a && Read<Word>(*a, 0) == 10 && Read<Word>(*a, 2) == Word(data));
    {
        // The explicit root and embedded buffer descriptor must share a
        // single immutable read even when the root comes last in reflection.
        const auto shape = metal::DirectPixelShapeProof::Build(info, rows);
        ARMGT_CHECK(shape.Matches(info, rows) && shape.RootExtent(0) == 16 && !shape.RootExtent(2));
        const auto unrelated = info;
        auto unrelated_rows = rows;
        unrelated_rows[1].writable = true;
        ARMGT_CHECK(!shape.Matches(unrelated, rows) && !shape.Matches(info, unrelated_rows));
        ARMGT_CHECK(!metal::DirectPixelShapeProof::Build(info, unrelated_rows).Matches(info, unrelated_rows));
        unsigned reads = 0;
        const auto merged = [&](std::size_t copies = 3, bool trusted = true) {
            metal::DirectBufferBudget budget{4096, copies};
            return metal::CaptureDirectBuffers(memory, ps, info, rows, budget,
                [&](GuestMemoryRange range) {
                    if (range.address == base) { ++reads; ARMGT_CHECK(range.size == 16); }
                    return allow;
                }, 0, nullptr, {.batch_adjacent_words = true}, nullptr, nullptr, trusted ? &shape : nullptr);
        };
        const auto legacy = merged(3, false);
        ARMGT_CHECK(legacy && reads == 1);
        reads = 0;
        const auto together = merged();
        ARMGT_CHECK(together && together->bytes == legacy->bytes);
        ARMGT_CHECK(together && reads == 1 && Read<Word>(*together, 2) == Word(data) &&
                    Read<Word>(*together, 0) == 10 && Read<Parameters>(*together, 1).bytes[7] == 16);
        ARMGT_CHECK(!merged(2));
        allow = false;
        ARMGT_CHECK(!merged());
        allow = true;
        mutate = true;
        ARMGT_CHECK(!merged());
        mutate = false;
    }
    const auto args = Read<Parameters>(*a, 1);
    ARMGT_CHECK(args.user[2] == 43 && !args.user[15] && args.bytes[3] == 16 &&
                args.bytes[7] == 16 && args.stride[7] == 4 && !args.bytes[1]);

    // Same root SGPRs, changed descriptor and raw bytes. The earlier upload is immutable.
    desc[0] += 4;
    ps.words[6] = 88;
    ARMGT_CHECK(map.WriteDirect(base, desc.data(), sizeof(desc)));
    const auto b = capture();
    ARMGT_CHECK(b && Read<Word>(*b, 0) == 20 && Read<Parameters>(*b, 1).user[2] == 88);
    words[1] = 55;
    ARMGT_CHECK(map.WriteDirect(data, words.data(), sizeof(words)));
    const auto c = capture();
    ARMGT_CHECK(c && Read<Word>(*c, 0) == 55 && Read<Word>(*b, 0) == 20 && Read<Word>(*a, 0) == 10);
    ARMGT_CHECK(!capture(c->bytes.size() - 1) && !capture(1u << 20, 1));

    allow = false;
    ARMGT_CHECK(!capture());
    allow = true;
    fail_copy = true;
    ARMGT_CHECK(!capture());
    fail_copy = false;
    mutate = true;
    ARMGT_CHECK(!capture());
    mutate = false;
    rows[0].metal_index = 3;
    ARMGT_CHECK(!capture());
    rows[0].metal_index = 7;
    rows[1].writable = true;
    ARMGT_CHECK(!capture());
    rows[1].writable = false;
    ps.words[3] = 17u << 1;
    ARMGT_CHECK(!capture());
    ps.words[3] = 3u << 1;
    map.MarkGpuWritten(data, sizeof(words));
    ARMGT_CHECK(!capture());
    map.ClearGpuWritten(data, sizeof(words));
    ARMGT_CHECK(capture());

    desc[2] = 1u << 17;
    ARMGT_CHECK(map.WriteDirect(base, desc.data(), sizeof(desc)));
    ARMGT_CHECK(!capture());
    desc.fill(0);
    ARMGT_CHECK(map.WriteDirect(base, desc.data(), sizeof(desc)));
    ARMGT_CHECK(!capture());
    info.bindings[1].resource.min_bytes = 0;
    const auto zero = capture();
    ARMGT_CHECK(zero && Read<Word>(*zero, 0) == 0 && !Read<Parameters>(*zero, 1).bytes[7]);
    TestTriangle(map, memory);
    TestLargeNativeTriangle();
    attach(1, base + 4 * kPs4PageSize);
    ARMGT_CHECK(!capture());
    ::unlink(file.c_str());
    std::puts("[PASS] test_metal_direct_buffers");
}
