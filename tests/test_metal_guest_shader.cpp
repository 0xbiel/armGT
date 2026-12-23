#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_color_attachment.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_shader_selection.hpp"
#include "armgt/metal_tessellation_shader.hpp"
#include "metal_compute_image_lod.h"
#include "metal_compile_demand.h"
#include "metal_direct_image_snapshot.h"
#include "metal_direct_state.h"
#include "metal_raster_binding_reuse.h"
#include "metal_pixel_sampling.h"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unistd.h>

namespace {

constexpr std::uint64_t kBase = 0x00000002'00000000ull;
constexpr std::uint64_t kPage = armgt::kPs4PageSize;
constexpr std::uint32_t kEndProgram = 0xBF810000;
constexpr std::uint64_t kHash = 0xF100AEC03DE32870ull;

class ShaderMemory {
public:
    ShaderMemory() : fd_(::mkstemp(path_)) {
        ARMGT_CHECK(fd_ >= 0);
        ARMGT_CHECK(::ftruncate(fd_, 8 * kPage) == 0);
    }

    ~ShaderMemory() {
        ::close(fd_);
        ::unlink(path_);
    }

    void Map(std::uint32_t slot, std::uint64_t address, std::uint64_t size,
             std::uint64_t file_offset = 0) {
        ARMGT_CHECK(memory.MapRegion(slot, address, size, file_offset, 3, path_, false) ==
                    armgt::Status::Ok);
    }

    void WriteCode(std::uint64_t address, std::span<const std::uint32_t> code) {
        ARMGT_CHECK(memory.WriteDirect(address, code.data(), code.size_bytes()));
    }

    void WriteMetadata(std::uint64_t address, std::uint32_t code_bytes) {
        std::array<std::uint8_t, 28> record{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
        const std::uint32_t flags_and_length = (code_bytes << 8) | 0xA5;
        std::memcpy(record.data() + 8, &flags_and_length, sizeof(flags_and_length));
        std::memcpy(record.data() + 16, &kHash, sizeof(kHash));
        ARMGT_CHECK(memory.WriteDirect(address, record.data(), record.size()));
    }

    armgt::GuestMemoryMap memory;

private:
    char path_[32] = "/tmp/armgt_shader_test_XXXXXX";
    int fd_;
};

void CheckShader(const std::optional<armgt::MetalGuestShader>& shader,
                 std::span<const std::uint32_t> code) {
    ARMGT_CHECK(shader.has_value());
    ARMGT_CHECK(shader->hash == kHash);
    ARMGT_CHECK(std::ranges::equal(shader->code, code));
}

void TestLiteralBeyondFallbackWindow() {
    ShaderMemory fixture;
    fixture.Map(0, kBase, 5 * kPage);
    constexpr std::uint32_t offset = 0x10020;
    constexpr std::array code{0xBEEB03FFu, offset / 8 - 1, kEndProgram};
    fixture.WriteCode(kBase, code);
    fixture.WriteMetadata(kBase + offset, sizeof(code));
    CheckShader(armgt::ReadMetalGuestShader(fixture.memory, kBase), code);

    fixture.WriteCode(kBase, std::array{kEndProgram});
    ARMGT_CHECK(!armgt::ReadMetalGuestShader(fixture.memory, kBase));
}

void TestFallbackBoundary() {
    ShaderMemory fixture;
    fixture.Map(0, kBase, 5 * kPage);
    constexpr std::uint64_t offset = (0x4000 - 1) * sizeof(std::uint32_t);
    constexpr std::array code{0xBEEB03FFu, std::numeric_limits<std::uint32_t>::max(), kEndProgram};
    fixture.WriteCode(kBase, code);
    fixture.WriteMetadata(kBase + 0x40, 0);
    fixture.WriteMetadata(kBase + offset, sizeof(code));
    CheckShader(armgt::ReadMetalGuestShader(fixture.memory, kBase), code);

    fixture.WriteMetadata(kBase + offset + sizeof(std::uint32_t), sizeof(code));
    ARMGT_CHECK(!armgt::ReadMetalGuestShader(fixture.memory, kBase));
}

void TestTruncatedAndInvalidRecords() {
    ShaderMemory fixture;
    fixture.Map(0, kBase, 32);
    constexpr std::array code{kEndProgram};
    fixture.WriteCode(kBase, code);
    for (const auto invalid_length : {0u, 3u, 5u, 8u}) {
        fixture.WriteMetadata(kBase + sizeof(code), invalid_length);
        ARMGT_CHECK(!armgt::ReadMetalGuestShader(fixture.memory, kBase));
    }
    fixture.WriteMetadata(kBase + sizeof(code), sizeof(code));
    CheckShader(armgt::ReadMetalGuestShader(fixture.memory, kBase), code);

    fixture.Map(0, kBase, 31);
    ARMGT_CHECK(!armgt::ReadMetalGuestShader(fixture.memory, kBase));
    ARMGT_CHECK(!armgt::ReadMetalGuestShader(fixture.memory, kBase + 2));
    ARMGT_CHECK(!armgt::ReadMetalGuestShader(fixture.memory, 0));
    ARMGT_CHECK(!armgt::ReadMetalGuestShader(fixture.memory,
                                           std::numeric_limits<std::uint64_t>::max() - 3));
}

void TestSplitMetadataAndOwnership() {
    ShaderMemory fixture;
    fixture.Map(0, kBase, kPage);
    fixture.Map(1, kBase + kPage, kPage, 2 * kPage);
    constexpr auto address = kBase + kPage - 20;
    constexpr std::array code{0xBEEB03FFu, 1u, kEndProgram};
    fixture.WriteCode(address, code);
    fixture.WriteMetadata(address + 16, sizeof(code));

    fixture.memory.MarkGpuWritten(address - 4, 4);
    fixture.memory.MarkGpuWritten(address + 44, 4);
    CheckShader(armgt::ReadMetalGuestShader(fixture.memory, address), code);
    fixture.memory.MarkGpuWritten(address + 11, 1);
    ARMGT_CHECK(!armgt::ReadMetalGuestShader(fixture.memory, address));
    fixture.memory.ClearSubresourceGpuWritten(address + 11, 1);
    fixture.memory.MarkGpuWritten(address + 43, 1);
    ARMGT_CHECK(!armgt::ReadMetalGuestShader(fixture.memory, address));
    fixture.memory.ClearSubresourceGpuWritten(address + 43, 1);
    const auto snapshot = armgt::ReadMetalGuestShader(fixture.memory, address);
    fixture.memory.ClearSubresourceGpuWritten(address - 4, 4);
    fixture.memory.ClearSubresourceGpuWritten(address + 44, 4);
    fixture.WriteCode(address, std::array{kEndProgram});
    fixture.memory.UnmapAll();
    CheckShader(snapshot, code);
    ARMGT_CHECK(!armgt::ReadMetalGuestShader(fixture.memory, address));
}

void TestCodeMustBeFullyMapped() {
    ShaderMemory fixture;
    fixture.Map(0, kBase, kPage);
    fixture.Map(1, kBase + 2 * kPage, kPage, 2 * kPage);
    constexpr auto code_bytes = 2 * kPage + 4;
    constexpr auto offset = code_bytes + 4;
    constexpr std::array first_words{0xBEEB03FFu, static_cast<std::uint32_t>(offset / 8 - 1)};
    fixture.WriteCode(kBase, first_words);
    fixture.WriteCode(kBase + 2 * kPage, std::array{kEndProgram});
    fixture.WriteMetadata(kBase + offset, code_bytes);
    ARMGT_CHECK(!armgt::ReadMetalGuestShader(fixture.memory, kBase));

    fixture.Map(2, kBase + kPage, kPage, kPage);
    const auto snapshot = armgt::ReadMetalGuestShader(fixture.memory, kBase);
    ARMGT_CHECK(snapshot && snapshot->hash == kHash);
    ARMGT_CHECK(snapshot->code.size() == code_bytes / sizeof(std::uint32_t));
    ARMGT_CHECK(std::ranges::equal(std::span{snapshot->code}.first(2), first_words));
    ARMGT_CHECK(snapshot->code.back() == kEndProgram);
}

// No device or synthetic Metal shader. Verify that failures never expose a
// draft, suppress a fresh ordinary request, or ask the render thread to compile.
void TestDirectOnlyPassRetries() {
    using namespace armgt;
    GuestMemoryMap memory;
    MetalShaderInputMemory reader{memory};
    std::atomic_uint attempts{};
    MetalGraphicsProgramCompilers::Parallel callbacks{};
    callbacks.memory = &reader;
    callbacks.capture_direct = [&](const auto&, const auto&, std::size_t&) -> MetalDirectRasterBuild {
        ++attempts;
        return {};
    };
    MetalAsyncProgramCompiler compiler{1, std::move(callbacks), {}};
    std::vector<MetalVerifiedRasterPrograms> raster;
    std::vector<MetalVerifiedTessellationPrograms> patches;
    MetalGuestDraw draw{};
    draw.state.primitive = 4;
    draw.state.color_export = 4;
    draw.state.color = {.base = 1, .info = 0x8824};
    draw.state.programs[static_cast<std::size_t>(MetalGuestGraphicsStage::Ps)].words[0] = 1;
    auto decline = [&] {
        ARMGT_CHECK(compiler.Defer(draw, false));
        for (int i = 0; i < 2000 && compiler.Busy(); ++i) {
            compiler.Merge(raster, patches, nullptr);
            if (compiler.Busy()) usleep(1000);
        }
        ARMGT_CHECK(!compiler.Busy() && raster.empty() && patches.empty());
        ARMGT_CHECK(!compiler.Defer(draw, false));
    };
    decline();
    ++draw.state.color.base;
    ARMGT_CHECK(!compiler.Defer(draw, false));
    draw.state.primitive = 5;
    draw.count = 4;
    decline();
    draw.state.color.info = 0x9028;
    decline();
    draw.state.shaders.blend_control[0] = 0x61000504;
    decline();
    draw.state.shaders.ps_input_addr = 0x22;
    decline();
    ARMGT_CHECK(attempts == 5 && !compiler.DeferOrdinaryRaster(draw));
}

void TestDirectContextDemand() {
    using namespace armgt;
    GuestMemoryMap memory;
    MetalShaderInputMemory reader{memory};
    MetalGraphicsProgramCompilers::Parallel callbacks{};
    callbacks.memory = &reader;
    callbacks.capture_direct = [](const auto&, const MetalGuestDraw& draw, std::size_t&) -> MetalDirectRasterBuild {
        return [color = metal::DirectColorState(draw.state.color),
                depth = metal::DirectDepthState(draw.state.depth),
                shader = metal::DirectShaderState(draw.state.shaders, false),
                flags = draw.state.depth_render_override]() -> std::optional<MetalVerifiedRasterPrograms> {
            MetalVerifiedRasterPrograms ready{};
            const auto marker = std::make_shared<int>(1);
            ready.direct = {marker, reinterpret_cast<const MetalDirectRasterPipeline*>(marker.get())};
            ready.matches_context = [=](const MetalGraphicsState& live) {
                return color == metal::DirectColorState(live.color) && depth == metal::DirectDepthState(live.depth) &&
                       shader == metal::DirectShaderState(live.shaders, false) && flags == live.depth_render_override;
            };
            return ready;
        };
    };
    MetalAsyncProgramCompiler compiler{1, std::move(callbacks), {}};
    std::vector<MetalVerifiedRasterPrograms> raster;
    std::vector<MetalVerifiedTessellationPrograms> patches;
    MetalGuestDraw draw{};
    auto& s = draw.state;
    draw.count = 4;
    draw.initiator = 2;
    s.primitive = 5;
    s.color_export = 4;
    s.color_target_mask = s.shaders.color_shader_mask = 15;
    s.shaders.num_interp = 1;
    s.color.base = s.depth.z_read_base = 1;
    s.programs[static_cast<std::size_t>(MetalGuestGraphicsStage::Ps)].words[0] = 1;
    const auto submit = [&] {
        const auto previous = raster.size();
        ARMGT_CHECK(compiler.Defer(draw, false));
        for (int i = 0; i < 2000 && compiler.Busy(); ++i) {
            compiler.Merge(raster, patches, nullptr);
            if (compiler.Busy()) usleep(1000);
        }
        ARMGT_CHECK(!compiler.Busy() && raster.size() == previous + 1 && patches.empty());
        ARMGT_CHECK(raster.back().direct && raster.back().matches_context(s));
    };
    // A repeated failure to match one layout still stops after four builds.
    for (unsigned i = 0; i < 4; ++i) submit();
    ARMGT_CHECK(!compiler.Defer(draw, false));
    ++s.color.base;
    ++s.depth.z_read_base;
    ++s.color.clear_words[0];
    ++s.depth.clear_value_bits;
    ++s.shaders.color_base[0];
    ++s.shaders.ps_inputs[1];
    ++s.shaders.blend_control[1];
    ++s.ColorTarget(1).pitch;
    ARMGT_CHECK(raster.back().matches_context(s) && !compiler.Defer(draw, false));
    // These changes really do reject the previous exact matcher. They must
    // still reach the worker after the earlier layout exhausted its budget.
    const auto different = [&](auto& field) {
        const auto saved = field;
        field = 1;
        ARMGT_CHECK(!raster.front().matches_context(s));
        submit();
        field = saved;
        ARMGT_CHECK(!compiler.Defer(draw, false));
    };
    different(s.depth.view);
    different(s.depth.control_written);
    different(s.depth.stencil_ref_front);
    different(s.depth_render_override);
    different(s.color.pitch);
    different(s.color.extent);
    different(s.shaders.vertex_sgpr_offset);
    different(s.shaders.aa_config);
    ARMGT_CHECK(compiler.TakeStats().failed == 0);
}

void TestDirectRefresh() {
    using namespace armgt;
    GuestMemoryMap memory;
    MetalShaderInputMemory reader{memory};
    static std::atomic_uint ms{};
    const auto clock = [] { return std::chrono::steady_clock::time_point{std::chrono::milliseconds(ms.load())}; };
    const auto owner = std::this_thread::get_id();
    constexpr auto slot = static_cast<std::size_t>(MetalGuestGraphicsStage::Ps);
    constexpr auto flag = "ARMGT_DIRECT_QUEUE_REFRESH";
    const auto* old = std::getenv(flag);
    const auto previous = old ? std::optional{std::string(old)} : std::nullopt;
    enum Case { Disabled, BeforeWindow, Fresh, Unchanged, Claimed, Fallback, Ordinary };
    for(auto mode : {Disabled, BeforeWindow, Fresh, Unchanged, Claimed, Fallback, Ordinary}) {
        ms = 100;
        ARMGT_CHECK(!setenv(flag,mode==Disabled?"0":"1",1));
        MetalGuestDraw draw{};
        draw.state.primitive=4;
        auto& ps=draw.state.programs[slot];
        ps.words[0]=1;
        ps.words[3]=2u<<1;
        std::atomic<bool> reading{},release{};
        std::atomic_uint seen{},accepted{};
        MetalGraphicsProgramCompilers::Parallel callbacks{};
        callbacks.memory=&reader;
        callbacks.capture_direct=[&](const auto&,const MetalGuestDraw& current,std::size_t&)->MetalDirectRasterBuild {
            ARMGT_CHECK(std::this_thread::get_id()!=owner);
            const auto& program=current.state.programs[slot];
            if(program.words[0]==1 || mode==Claimed) {
                reading=true;
                while(!release) usleep(1000);
                if(program.words[0]==1) return {};
            }
            ++seen;
            direct::ResolvedResource image{};
            image.provenance.kind=direct::ResourceKind::Image;
            image.provenance.word_count=image.word_count=8;
            image.words={0x1000,10u<<20,63|(63u<<14),(11u<<28)|(8u<<20)|0xfacu,0,5u<<13};
            if(!program.UserData()[0]) image.words[2]^=1; // stale non-square cube
            const auto view=ResolveMetalDirectImage(image,false,true);
            if (!view || view->kind!=direct::ImageKind::CubeArray) return {};
            ++accepted;
            return []() -> std::optional<MetalVerifiedRasterPrograms> {
                MetalVerifiedRasterPrograms ready{};
                const auto marker = std::make_shared<int>(1);
                ready.direct = {marker,reinterpret_cast<const MetalDirectRasterPipeline*>(marker.get())};
                return ready;
            };
        };
        if(mode==Fallback) callbacks.raster=[](const auto&,const auto&,auto&) {
            return std::optional<MetalVerifiedRasterPrograms>{};
        };
        MetalAsyncProgramCompiler compiler{1,std::move(callbacks),{},{},clock};
        if(mode==Claimed) ps.words[0]=2;
        ARMGT_CHECK(compiler.Defer(draw,false));
        for(unsigned i=0;i<2000 && !reading;++i)usleep(1000);
        ARMGT_CHECK(reading);
        if(mode!=Claimed) {
            ps.words[0]=2;
            ARMGT_CHECK(compiler.Defer(draw,false));
        }
        ms+=mode==BeforeWindow?4:mode==Ordinary?30:5;
        if(mode!=Unchanged) ps.words[4]=1;
        ARMGT_CHECK(compiler.Defer(draw,false));
        ms+=5;
        if(mode==Fresh) {
            // At most one extra refresh before the ordinary window opens.
            ps.words[4]=0;
            ARMGT_CHECK(compiler.Defer(draw,false));
        }
        release=true;
        std::vector<MetalVerifiedRasterPrograms> raster;
        std::vector<MetalVerifiedTessellationPrograms> patches;
        for(unsigned i=0;i<2000 && compiler.Busy();++i) {
            compiler.Merge(raster,patches,nullptr);
            if(compiler.Busy())usleep(1000);
        }
        ARMGT_CHECK(!compiler.Busy() && seen==1 && patches.empty());
        ARMGT_CHECK(accepted==unsigned(mode==Fresh || mode==Ordinary));
        ARMGT_CHECK(raster.size()==accepted && (raster.empty() || raster.front().direct));
    }
    ARMGT_CHECK(!(previous ? setenv(flag,previous->c_str(),1) : unsetenv(flag)));
}

void TestDirectDescriptorRetry() {
    using namespace armgt;
    using Words = std::array<std::uint32_t,8>;
    constexpr std::uint32_t first = 8;
    constexpr auto table = kBase + first*4;
    const Words invalid{}, valid{std::uint32_t((kBase+kPage)>>8),10u<<20,63u|(63u<<14),
                                (9u<<28)|(8u<<20)|0xfacu};
    ShaderMemory storage;
    storage.Map(1,kBase,2*kPage);
    MetalShaderInputMemory reader{storage.memory};
    MetalGuestDraw draw{};
    draw.state.primitive = 4;
    auto& ps = draw.state.programs[static_cast<std::size_t>(MetalGuestGraphicsStage::Ps)];
    ps.words[0] = 1;
    ps.words[3] = 2u << 1;
    ps.words[4] = std::uint32_t(kBase);
    ps.words[5] = std::uint32_t(kBase >> 32);
    direct::ResolvedResource header{};
    header.provenance.kind = direct::ResourceKind::Image;
    header.provenance.word_count = header.word_count = 8;
    for (unsigned i=0; i<8; ++i)
        header.provenance.words[i] = {direct::WordSource::RootWord,first+i,0};

    // A hint can refer only to eight consecutive words from one root.
    const auto observe = [](auto& descriptor) {
        metal::DirectImageFailure failure{};
        metal::DirectImageFailureScope scope(&failure);
        const char* label = nullptr;
        metal::DirectImageFailureScope::Observe(descriptor,false,false,{.rejection=&label});
        ARMGT_CHECK(!failure.options.rejection);
        return failure;
    };
    storage.WriteCode(table,valid);
    const auto good = observe(header);
    ARMGT_CHECK(good.Changed(storage.memory,ps.UserData()));
    ARMGT_CHECK(!good.Changed(storage.memory,ps.UserData().first(1)));
    for (unsigned i=0; i<8; ++i) {
        auto bad = header;
        ++bad.provenance.words[i].value;
        ARMGT_CHECK(!observe(bad).Changed(storage.memory,ps.UserData()));
        bad = header;
        bad.provenance.words[i].source = direct::WordSource::Constant;
        ARMGT_CHECK(!observe(bad).Changed(storage.memory,ps.UserData()));
    }

    // A pair of unstable captures cannot provide the comparison hash,
    // but a fresh stable T# can qualify for a bounded retry.
    const auto observe_race = [](const auto& source) {
        metal::DirectImageFailure failure{};
        metal::DirectImageFailureScope scope(&failure);
        const char* label = nullptr;
        metal::DirectImageFailureScope::ObserveRace(source,false,false,{.rejection=&label});
        ARMGT_CHECK(!failure.options.rejection);
        return failure;
    };
    auto live = header;
    live.words = valid;
    ARMGT_CHECK(!observe(live).Changed(storage.memory,ps.UserData()));
    ARMGT_CHECK(observe_race(live.provenance).Changed(storage.memory,ps.UserData()));
    for (auto i=0u; i<8; ++i) {
        auto bad = live.provenance;
        ++bad.words[i].value;
        ARMGT_CHECK(!observe_race(bad).Changed(storage.memory,ps.UserData()));
        bad.words[i].source = direct::WordSource::Constant;
        ARMGT_CHECK(!observe_race(bad).Changed(storage.memory,ps.UserData()));
    }

    // A non-array sample between P1 and P2 reads v5:v6 with a 2D
    // descriptor, but a volume would consume the open partial sum in v7.
    const auto interp = [](unsigned op, unsigned channel, unsigned dst) {
        return (50u<<26)|(dst<<18)|(op<<16)|(channel<<8)|op;
    };
    constexpr auto table_load = (24u<<27)|(3u<<22)|(8u<<15)|(1u<<8)|first;
    constexpr auto sample = 0xf0800701u;
    constexpr auto address = (1u<<21)|(2u<<16)|(2u<<8)|5u;
    const std::vector<std::uint32_t> code{
        table_load,0xbf8c007fu,interp(0,0,5),interp(1,0,5),interp(0,1,6),interp(1,1,6),
        interp(0,2,7),interp(0,3,8),sample,address,interp(1,2,7),interp(1,3,8),
        0xbf8c0000u,(62u<<26)|(6u<<10)|15u,0x08070302,kEndProgram};
    direct::FragmentState state{};
    state.io.barycentrics = state.io.allow_deferred_sample_width = true;
    state.io.input_ena = state.io.input_addr = 2;
    state.io.num_interp = 1;
    state.io.varyings[0] = {0,15};
    state.io.targets[0] = direct::IoTarget::Float;
    state.io.target_mask = state.io.shader_mask = 15;
    state.io.spi_color_format = 9;
    state.user_sgprs = 8;
    state.vgprs = 12;
    state.sgprs = 16;
    auto volume = valid;
    volume[3] = (10u<<28)|(8u<<20)|0xfacu;
    const auto check_shape = [&](const auto& words, const auto& program) {
        auto image = header;
        image.words = words;
        auto input = state;
        input.resolve_image = [&](const auto& source, bool cmp, bool array) {
            ARMGT_CHECK(source.words == header.provenance.words && !cmp && !array);
            return ResolveMetalDirectImage(image,cmp,array,{},{.null_images=true});
        };
        auto fragment = direct::CompileFragment(program,input);
        if (!fragment) {
            ARMGT_CHECK(fragment.failure == direct::Failure::Interface && fragment.error_pc == 8);
            metal::DirectImageFailureScope::ObserveFailed2D(program,input,fragment);
        }
        return bool(fragment);
    };
    {
        metal::DirectImageFailure hint{};
        metal::DirectImageFailureScope scope(&hint);
        auto shared = code;
        shared.insert(shared.begin()+10,{sample,address});
        ARMGT_CHECK(!check_shape(volume,shared) && hint.root == 0xff);
        ARMGT_CHECK(check_shape(valid,code) && hint.root == 0xff);
        ARMGT_CHECK(!check_shape(invalid,code) && hint.Changed(storage.memory,ps.UserData()));
        storage.WriteCode(table,invalid);
        hint.options.null_images = true;
        ARMGT_CHECK(!hint.Changed(storage.memory,ps.UserData()));
    }

    static std::atomic_uint ms{};
    const auto clock = [] { return std::chrono::steady_clock::time_point{std::chrono::milliseconds(ms.load())}; };
    const auto owner = std::this_thread::get_id();
    {
        metal::DirectImageFailure recipe;
        const auto slot = header.provenance;
        {
            metal::DirectImageFailureScope scope(&recipe);
            metal::DirectImageFailureScope::Observe(header,false,false,{});
            constexpr std::array<std::uint32_t,6> fetch{
                0xc0840300u,0xbf8c007fu,0xe00c2000u,0x80020400u,0xbf8c0000u,0xbe802000u};
            metal::DirectImageFailureScope::ObserveTable(code,state.user_sgprs,fetch);
        }
        ARMGT_CHECK(recipe.table.size()==1 && recipe.fetch_slots==1);
        storage.WriteCode(table,valid);
        ARMGT_CHECK(recipe.Capture(storage.memory,ps.UserData().first(1)).empty());
        storage.memory.MarkGpuWritten(table,sizeof(Words));
        ARMGT_CHECK(recipe.Capture(storage.memory,ps.UserData()).empty());
        storage.memory.ClearGpuWritten(table,sizeof(Words));
        auto snapshot = recipe.Capture(storage.memory,ps.UserData());
        ARMGT_CHECK(snapshot.images.size()==1);
        constexpr auto vertex_table = kBase + 0x200;
        constexpr auto vertices = kBase + kPage;
        const std::array<std::uint32_t,4> vs{0,0,std::uint32_t(vertex_table),std::uint32_t(vertex_table>>32)};
        const Words control{std::uint32_t(vertices),std::uint32_t(vertices>>32) | (16u<<16),3,0x20077facu};
        storage.WriteCode(vertex_table,control);
        ARMGT_CHECK(metal::CaptureFetchFormats(reader,std::span(vs).first(3),1).empty());
        storage.memory.MarkGpuWritten(vertex_table,sizeof(Words));
        ARMGT_CHECK(metal::CaptureFetchFormats(reader,vs,1).empty());
        storage.memory.ClearGpuWritten(vertex_table,sizeof(Words));
        snapshot.formats = metal::CaptureFetchFormats(reader,vs,recipe.fetch_slots);
        ARMGT_CHECK(snapshot.formats.size()==1 && snapshot.formats.front().control==control[3]);
        auto changed = control;
        changed[3] = 0x2006f3acu;
        storage.WriteCode(vertex_table,changed);
        const auto fresh = metal::CaptureFetchFormats(reader,vs,recipe.fetch_slots);
        ARMGT_CHECK(fresh.size()==1 && fresh.front().control==changed[3]);
        ARMGT_CHECK(!metal::DirectImageFailureScope::CapturedFetch(2,0));
        storage.WriteCode(table,invalid);
        ARMGT_CHECK(recipe.Capture(storage.memory,ps.UserData()).empty());
        {
            metal::DirectImageFailureScope scope(&recipe,&snapshot);
            ARMGT_CHECK(metal::DirectImageFailureScope::CapturedFetch(2,0)==control[3]);
            ARMGT_CHECK(!metal::DirectImageFailureScope::CapturedFetch(0,0));
            ARMGT_CHECK(!metal::DirectImageFailureScope::CapturedFetch(2,4));
            const auto view = metal::DirectImageFailureScope::Captured(slot,false,false);
            ARMGT_CHECK(view && view->kind==direct::ImageKind::D2 && !view->IsInactive());
            ARMGT_CHECK(!metal::DirectImageFailureScope::Captured(slot,false,true));
            ARMGT_CHECK(!metal::DirectImageFailureScope::Captured(slot,true,false));
            auto moved=slot;
            for (auto& word : moved.words) word.value+=8;
            ARMGT_CHECK(!metal::DirectImageFailureScope::Captured(moved,false,false));
        }
        ARMGT_CHECK(!metal::DirectImageFailureScope::Captured(slot,false,false));
    }
    enum Mode { Header, Race, Width, Retired, RetiredVertex };
    for (auto mode : {Header,Race,Width,Retired,RetiredVertex}) for (bool stale_again : {false,true}) {
        // The fetch ring can be reused even before a PS is reached. Reuse
        // the same draw key and qualify the corrected format only on retry.
        auto& vs = draw.state.programs[static_cast<std::size_t>(MetalGuestGraphicsStage::Vs)];
        constexpr auto vertex_table = kBase+0x200;
        constexpr auto vertices = kBase+kPage;
        const Words control{std::uint32_t(vertices),std::uint32_t(vertices>>32) | (16u<<16),3,0x20077facu};
        if (mode==RetiredVertex) {
            vs.words[3]=4u<<1;
            vs.words[6]=std::uint32_t(vertex_table);
            vs.words[7]=std::uint32_t(vertex_table>>32);
            storage.WriteCode(vertex_table,invalid);
        }
        ms = 1000;
        const bool raced = mode == Race;
        const bool same_header = raced && !stale_again;
        storage.WriteCode(table,same_header ? valid : mode == Width ? volume : invalid);
        std::atomic_uint attempts{};
        MetalGraphicsProgramCompilers::Parallel callbacks{};
        callbacks.memory = &reader;
        callbacks.capture_direct = [&](const auto& input, const auto&, std::size_t&) -> MetalDirectRasterBuild {
            ++attempts;
            ARMGT_CHECK(std::this_thread::get_id()!=owner);
            if (mode==RetiredVertex) {
                constexpr std::array<std::uint32_t,6> fetch{
                    0xc0840300u,0xbf8c007fu,0xe00c2000u,0x80020400u,0xbf8c0000u,0xbe802000u};
                if(attempts==1) {
                    metal::DirectImageFailureScope::ObserveFetch(fetch);
                    return {};
                }
                if(stale_again) storage.WriteCode(vertex_table,invalid);
                ARMGT_CHECK(metal::DirectImageFailureScope::CapturedFetch(2,0)==control[3]);
            }
            auto image = header;
            bool gpu = false;
            ARMGT_CHECK(input.map.ReadSubresource(table,image.words.data(),sizeof(Words),&gpu) && !gpu);
            if (raced && (stale_again || attempts==1)) {
                unsigned reads = 0;
                bool exhausted = false;
                const auto result = metal::ReadStableImageDescriptor(input.map,true,nullptr,[&] {
                    ++reads;
                    ARMGT_CHECK(storage.memory.PublishDmaWrite(
                        {table+sizeof(Words),std::as_bytes(std::span{valid})}));
                    return std::optional{image};
                },&exhausted);
                ARMGT_CHECK(!result && exhausted && reads==2);
                metal::DirectImageFailureScope::ObserveRace(image.provenance,false,false,{});
                return {};
            }
            // Simulate ring reuse before every worker read.
            if (stale_again && mode!=RetiredVertex) image.words = mode == Width ? volume : invalid;
            const auto shape = metal::DirectImageFailureScope::Captured(image.provenance,false,false);
            if (mode == Retired && attempts>1) {
                // A wrapped table would supply an invalid header to the delayed reader.
                ARMGT_CHECK(shape && shape->kind==direct::ImageKind::D2);
                if (stale_again) ARMGT_CHECK(!ResolveMetalDirectImage(image,false,false));
            }
            if (mode == Width && !check_shape(image.words,code)) return {};
            if (!shape && !ResolveMetalDirectImage(image,false,false)) {
                metal::DirectImageFailureScope::Observe(image,false,false,{});
                if (mode == Retired) metal::DirectImageFailureScope::ObserveTable(code,state.user_sgprs);
                return {};
            }
            return []() -> std::optional<MetalVerifiedRasterPrograms> {
                MetalVerifiedRasterPrograms ready{};
                const auto marker = std::make_shared<int>(1);
                ready.direct = {marker,reinterpret_cast<const MetalDirectRasterPipeline*>(marker.get())};
                return ready;
            };
        };
        MetalAsyncProgramCompiler compiler{1,std::move(callbacks),{},{},clock};
        std::vector<MetalVerifiedRasterPrograms> raster;
        std::vector<MetalVerifiedTessellationPrograms> patches;
        const auto submit = [&] {
            ARMGT_CHECK(compiler.Defer(draw,false));
            for (int i=0; i<2000 && compiler.Busy(); ++i) {
                compiler.Merge(raster,patches,nullptr);
                if (compiler.Busy()) usleep(1000);
            }
            ARMGT_CHECK(!compiler.Busy() && patches.empty());
        };
        submit();
        if (same_header) {
            // Only an unrelated DMA write raced each of the two reads. No
            // pointer or descriptor byte changes before the retry.
            ARMGT_CHECK(raster.empty());
            ms += 100;
            submit();
            ARMGT_CHECK(attempts==2 && raster.size()==1 && raster.front().direct);
            continue;
        }
        ARMGT_CHECK(raster.empty() && !compiler.Defer(draw,false));
        if (mode == Width) {
            auto different = volume;
            different[2] ^= 16;
            storage.WriteCode(table,different);
            ms += 100;
            ARMGT_CHECK(good.Changed(storage.memory,ps.UserData()));
            ARMGT_CHECK(!compiler.Defer(draw,false)); // legal shape, still not 2D
        }
        storage.WriteCode(table+sizeof(Words),valid);
        ms += 100;
        ARMGT_CHECK(!compiler.Defer(draw,false)); // unrelated guest write
        auto garbage = valid;
        garbage[3] = 0;
        storage.WriteCode(table,garbage);
        ms += 100;
        ARMGT_CHECK(!compiler.Defer(draw,false)); // changed, still unsupported
        storage.WriteCode(table,valid);
        if(mode==RetiredVertex) storage.WriteCode(vertex_table,control);
        ARMGT_CHECK(!compiler.Defer(draw,false)); // cooldown
        const auto protected_table=mode==RetiredVertex ? vertex_table : table;
        storage.memory.MarkGpuWritten(protected_table,sizeof(Words));
        ms += 100;
        ARMGT_CHECK(!compiler.Defer(draw,false)); // not CPU-readable
        storage.memory.ClearGpuWritten(protected_table,sizeof(Words));
        ms += 100;
        submit();
        ARMGT_CHECK(attempts==2);
        if (!stale_again || mode==Retired || mode==RetiredVertex) {
            ARMGT_CHECK(raster.size()==1 && raster.front().direct);
        } else {
            for (int i=0; i<2; ++i) { ms += 100; submit(); }
            for (int i=0; i<16; ++i) { ms += 100; ARMGT_CHECK(!compiler.Defer(draw,false)); }
            ARMGT_CHECK(attempts==4 && raster.empty());
            // With the queue drained, the exhausted key gets one fresh read
            // after the revival interval, never earlier.
            ms += 2000;
            submit();
            ARMGT_CHECK(attempts==5);
            // The revival is a new bounded round, then waits twice as long.
            for (int i=0; i<3; ++i) { ms += 100; submit(); }
            ARMGT_CHECK(attempts==8);
            for (int i=0; i<30; ++i) { ms += 100; ARMGT_CHECK(!compiler.Defer(draw,false)); }
            ARMGT_CHECK(attempts==8 && raster.empty());
        }
    }
}

void TestDirectAsyncFallback() {
    using namespace armgt;
    GuestMemoryMap memory;
    MetalShaderInputMemory reader{memory};
    const auto owner = std::this_thread::get_id();
    enum Scenario { Disabled, GuardMiss, Declined, TranslateError, LinkMiss, LinkError, Incomplete };
    for (auto scenario : {Disabled, GuardMiss, Declined, TranslateError, LinkMiss, LinkError, Incomplete}) {
        const bool retry = scenario >= LinkMiss;
        MetalGuestDraw request{};
        request.state.primitive = 4;
        request.state.programs[static_cast<std::size_t>(MetalGuestGraphicsStage::Ps)].words[0] = 1;
        std::atomic_uint captures{}, links{}, ordinary{}, warm{};
        MetalGraphicsProgramCompilers::Parallel callbacks{};
        callbacks.memory = &reader;
        if (scenario != Disabled) {
            callbacks.capture_direct = [&](const auto&, const auto&, std::size_t& bytes) -> MetalDirectRasterBuild {
                bytes = 128;
                ARMGT_CHECK(std::this_thread::get_id() != owner);
                ++captures;
                if (scenario == Declined) return {};
                if (scenario == TranslateError) throw std::runtime_error("declined");
                return [&, worker = std::this_thread::get_id()]() -> std::optional<MetalVerifiedRasterPrograms> {
                    ARMGT_CHECK(std::this_thread::get_id() != owner && std::this_thread::get_id() != worker);
                    ++links;
                    if (scenario == LinkError) throw std::runtime_error("link failed");
                    if (scenario == Incomplete) return MetalVerifiedRasterPrograms{};
                    return std::nullopt;
                };
            };
        }
        callbacks.raster = [&](const auto&, const auto& draw, auto&) {
            ARMGT_CHECK(std::this_thread::get_id() != owner);
            ARMGT_CHECK(draw.state.Program(MetalGuestGraphicsStage::Ps).Address() == 256);
            ARMGT_CHECK(draw.state.blend_alpha_bits == (retry ? 123u : 0u));
            ++ordinary;
            return std::optional{MetalVerifiedRasterPrograms{}};
        };
        callbacks.warm_raster = [&](const auto&, const auto&) { ++warm; };
        MetalAsyncProgramCompiler compiler{1, std::move(callbacks), {}};
        std::vector<MetalVerifiedRasterPrograms> raster;
        std::vector<MetalVerifiedTessellationPrograms> patches;
        const auto submit = [&] {
            ARMGT_CHECK(scenario == GuardMiss ? compiler.DeferOrdinaryRaster(request)
                                               : compiler.Defer(request, false));
            for (int i = 0; i < 2000 && compiler.Busy(); ++i) {
                compiler.Merge(raster, patches, nullptr);
                if (compiler.Busy()) usleep(1000);
            }
            ARMGT_CHECK(!compiler.Busy());
        };
        submit();
        if (retry) {
            ARMGT_CHECK(raster.empty() && ordinary == 0 && warm == 0);
            request.state.blend_alpha_bits = 123;
            submit();
        }
        const auto stats = compiler.TakeStats();
        ARMGT_CHECK(captures == (scenario <= GuardMiss ? 0 : 1) && links == unsigned(retry));
        ARMGT_CHECK(ordinary == 1 && warm == 1 && raster.size() == 1 && !raster[0].direct);
        ARMGT_CHECK(stats.built == 1 && !stats.failed && !stats.SerialFallbacks() && !stats.pending);
    }
}

// A late guard miss must never join a Direct link in progress. Once that
// link is rejected, both entry points can share one ordinary reader/build.
void TestDirectOrdinaryJoin(const armgt::MetalShaderInputMemory& reader, const armgt::MetalGuestDraw& draw,
                            const armgt::MetalVerifiedRasterPrograms& ordinary) {
    using namespace armgt;
    for (bool guard_first : {false, true}) {
        auto request = draw;
        std::atomic_uint captures{}, reads{}, links{}, warmed{};
        std::atomic_bool linking{}, warming{}, release_link{}, release_warm{};
        const auto wait = [](const auto& released) {
            for (unsigned n = 0; n < 5000 && !released; ++n) usleep(1000);
            ARMGT_CHECK(released);
        };
        MetalGraphicsProgramCompilers::Parallel jobs{};
        jobs.memory = &reader;
        jobs.capture_direct = [&](const auto&, const auto&, std::size_t& bytes) -> MetalDirectRasterBuild {
            ++captures;
            bytes = 256;
            return [&]() -> std::optional<MetalVerifiedRasterPrograms> {
                ++links;
                linking = true;
                wait(release_link);
                return {};
            };
        };
        jobs.raster = [&](const auto&, const auto& live, auto&) {
            ARMGT_CHECK(live.state.blend_alpha_bits == 123);
            ++reads;
            return std::optional{ordinary};
        };
        jobs.warm_raster = [&](const auto&, const auto&) {
            ++warmed;
            warming = true;
            wait(release_warm);
        };
        std::vector<MetalVerifiedRasterPrograms> ready;
        std::vector<MetalVerifiedTessellationPrograms> patches;
        const auto clock = [] {
            return std::chrono::steady_clock::time_point{std::chrono::milliseconds{1000}};
        };
        MetalAsyncProgramCompiler pipeline{1, std::move(jobs), {}, {}, clock};
        const auto drain = [&] {
            for (unsigned n = 0; n < 2000 && pipeline.Busy(); ++n) {
                pipeline.Merge(ready, patches, nullptr);
                if (pipeline.Busy()) usleep(500);
            }
            ARMGT_CHECK(!pipeline.Busy());
        };
        ARMGT_CHECK(pipeline.Defer(request, false));
        wait(linking);
        request.state.blend_alpha_bits = 123;
        if (guard_first) ARMGT_CHECK(pipeline.DeferOrdinaryRaster(request));
        release_link = true;
        if (!guard_first) {
            drain();
            ARMGT_CHECK(ready.empty());
            ARMGT_CHECK(pipeline.Defer(request, false));
        }
        wait(warming);
        pipeline.Merge(ready, patches, nullptr);
        const auto initial = pipeline.TakeStats();
        ARMGT_CHECK(initial.enqueued == 2 && initial.pending == 1 && !initial.failed && ready.empty());
        ARMGT_CHECK(guard_first ? pipeline.Defer(request, false) : pipeline.DeferOrdinaryRaster(request));
        const auto joined = pipeline.TakeStats();
        ARMGT_CHECK(joined.pending == 1 && joined.pending_misses == 1 && !joined.enqueued);
        release_warm = true;
        drain();
        const auto finished = pipeline.TakeStats();
        ARMGT_CHECK(finished.built == 1 && !finished.failed && !finished.SerialFallbacks());
        ARMGT_CHECK(captures == 1 && links == 1 && reads == 1 && warmed == 1);
        ARMGT_CHECK(ready.size() == 1 && !ready.front().direct && ready.front().deferred_draws == 2);
        // The first draw after merge can use the real ordinary profile.
        // A changed specialization must still fail the live-memory check.
        MetalGraphicsProgramIndex index;
        ARMGT_CHECK(FindOrdinaryMetalRaster(reader, request, ready, index, 1) == 0);
        request.state.programs[static_cast<std::size_t>(MetalGuestGraphicsStage::Ps)].words[4] ^= 1;
        ARMGT_CHECK(!FindOrdinaryMetalRaster(reader, request, ready, index, 1));
    }
}

// A resolve strip often occurs once at the end of a scene-size submission.
// Even under reader saturation that one miss must reach Metal; unrelated,
// repeated geometry and a second pass must remain independent requests.
void TestDirectResolveAdmission() {
    using namespace armgt;
    using Stage = MetalGuestGraphicsStage;
    GuestMemoryMap memory;
    MetalShaderInputMemory reader{memory};
    std::atomic_uint reads{}, second{}, third{};
    std::atomic_bool release{};
    MetalGraphicsProgramCompilers::Parallel jobs{};
    jobs.memory = &reader;
    jobs.capture_direct = [&](const auto&, const MetalGuestDraw& draw, std::size_t&) -> MetalDirectRasterBuild {
        const auto id = draw.state.Program(Stage::Vs).Resources1();
        const auto rank = ++reads;
        if (rank == 1) {
            for (unsigned i = 0; i < 5000 && !release; ++i) usleep(1000);
            ARMGT_CHECK(release);
        }
        if (rank == 2) second = id;
        if (rank == 3) third = id;
        return {};
    };
    const auto clock = [] { return std::chrono::steady_clock::time_point{std::chrono::seconds{1}}; };
    MetalAsyncProgramCompiler pipeline{1, std::move(jobs), {}, {}, clock};
    MetalGuestDraw request{};
    request.state.primitive = 5;
    request.state.shaders.ps_input_addr = 2;
    request.state.color_target_mask = 0xf;
    request.state.color.extent = 1920 | (1080u << 16);
    request.count = 6;
    auto submit = [&](unsigned id, unsigned times = 1) {
        request.state.programs[static_cast<std::size_t>(Stage::Vs)].words[2] = id;
        while (times--) ARMGT_CHECK(pipeline.Defer(request, false));
    };
    submit(1);
    for (unsigned i = 0; i < 2000 && reads == 0; ++i) usleep(500);
    ARMGT_CHECK(reads == 1);
    for (unsigned i = 2; i < 96; ++i) submit(i, 4);
    submit(96, 3); // below the refusal count that may displace a job
    auto full = pipeline.TakeStats();
    ARMGT_CHECK(full.enqueued == 95 && full.queue_limit_misses >= 3 && !full.refused_displaced);
    request.count = 4;
    request.state.depth.control = 0x6;
    submit(97);
    request.state.depth.control = 0;
    submit(98);
    submit(99);
    submit(100);
    auto resolves = pipeline.TakeStats();
    ARMGT_CHECK(resolves.enqueued == 2 && resolves.queue_limit_misses == 2);
    release = true;
    std::vector<MetalVerifiedRasterPrograms> ready;
    std::vector<MetalVerifiedTessellationPrograms> patches;
    for (unsigned n = 0; n < 4000 && pipeline.Busy(); ++n) {
        pipeline.Merge(ready, patches, nullptr);
        if (pipeline.Busy()) usleep(250);
    }
    ARMGT_CHECK(!pipeline.Busy() && reads == 97 && second == 99 && third == 98);
    ARMGT_CHECK(ready.empty() && patches.empty());
}

// Free read slots go to whichever draw asks first in a frame. A draw refused
// kRefusedDisplace times in a row takes the place of the newest unread job,
// which then ages in turn and cannot be displaced again (R495 Home foam).
void TestDirectRefusedRotation() {
    using namespace armgt;
    using Stage = MetalGuestGraphicsStage;
    GuestMemoryMap memory;
    MetalShaderInputMemory reader{memory};
    std::atomic_uint reads{};
    std::atomic_bool release{};
    std::mutex order_mutex;
    std::vector<unsigned> order;
    MetalGraphicsProgramCompilers::Parallel jobs{};
    jobs.memory = &reader;
    jobs.capture_direct = [&](const auto&, const MetalGuestDraw& draw, std::size_t&) -> MetalDirectRasterBuild {
        const auto id = draw.state.Program(Stage::Vs).Resources1();
        if (++reads == 1) {
            for (unsigned i = 0; i < 5000 && !release; ++i) usleep(1000);
            ARMGT_CHECK(release);
        }
        std::lock_guard lock(order_mutex);
        order.push_back(id);
        return {};
    };
    const auto clock = [] { return std::chrono::steady_clock::time_point{std::chrono::seconds{1}}; };
    MetalAsyncProgramCompiler pipeline{1, std::move(jobs), {}, {}, clock};
    MetalGuestDraw request{};
    request.state.primitive = 4;
    request.state.color_target_mask = 0xf;
    request.state.color.extent = 1920 | (1080u << 16);
    request.count = 6;
    auto submit = [&](unsigned id, unsigned times = 1) {
        request.state.programs[static_cast<std::size_t>(Stage::Vs)].words[2] = id;
        while (times--) ARMGT_CHECK(pipeline.Defer(request, false));
    };
    submit(1);
    for (unsigned i = 0; i < 2000 && reads == 0; ++i) usleep(500);
    ARMGT_CHECK(reads == 1);
    for (unsigned i = 2; i < 96; ++i) submit(i, 4);
    auto stats = pipeline.TakeStats();
    const auto filled = stats.enqueued;
    ARMGT_CHECK(filled > 80 && stats.queue_limit_misses);
    submit(500, 5); // four refusals, then admitted in place of the newest job
    stats = pipeline.TakeStats();
    ARMGT_CHECK(stats.enqueued == 1 && stats.queue_limit_misses == 4 && stats.refused_displaced == 1);
    submit(501, 5); // 500 is protected now; the next newest job yields
    stats = pipeline.TakeStats();
    ARMGT_CHECK(stats.enqueued == 1 && stats.queue_limit_misses == 4 && stats.refused_displaced == 1);
    submit(502, 3); // still below the threshold
    stats = pipeline.TakeStats();
    ARMGT_CHECK(!stats.enqueued && stats.queue_limit_misses == 3 && !stats.refused_displaced);
    release = true;
    std::vector<MetalVerifiedRasterPrograms> ready;
    std::vector<MetalVerifiedTessellationPrograms> patches;
    for (unsigned n = 0; n < 4000 && pipeline.Busy(); ++n) {
        pipeline.Merge(ready, patches, nullptr);
        if (pipeline.Busy()) usleep(250);
    }
    ARMGT_CHECK(!pipeline.Busy() && reads == filled);
    std::lock_guard lock(order_mutex);
    ARMGT_CHECK(std::ranges::count(order, 500) == 1 && std::ranges::count(order, 501) == 1);
    ARMGT_CHECK(std::ranges::count(order, 502) == 0);
    // The two newest fill jobs were displaced and never read.
    const unsigned last = 1 + static_cast<unsigned>(filled) - 1;
    ARMGT_CHECK(std::ranges::count(order, last) == 0 && std::ranges::count(order, last - 1) == 0);
    ARMGT_CHECK(std::ranges::count(order, last - 2) == 1);
}

// A draw issued once per frame must not lose every read to busier keys on a
// saturated warm queue (R488-R491 Home water). One dropped read lets the next
// one take the place of a waiting build with at most half its score, and it
// links before the others. Busier keys that were never dropped do not.
void TestDirectStarvedAdmission() {
    using namespace armgt;
    using Stage = MetalGuestGraphicsStage;
    GuestMemoryMap memory;
    MetalShaderInputMemory reader{memory};
    static std::atomic_uint ms{};
    ms = 1000;
    const auto clock = [] {
        return std::chrono::steady_clock::time_point{std::chrono::milliseconds{ms.load()}};
    };
    std::atomic_bool blocked{}, release{};
    std::mutex order_mutex;
    std::vector<unsigned> order;
    MetalGraphicsProgramCompilers::Parallel jobs{};
    jobs.memory = &reader;
    jobs.capture_direct = [&](const auto&, const auto& draw, std::size_t& bytes) -> MetalDirectRasterBuild {
        const auto id = draw.state.Program(Stage::Vs).Resources2();
        bytes = 256;
        return [&, id]() -> std::optional<MetalVerifiedRasterPrograms> {
            {
                std::lock_guard lock(order_mutex);
                order.push_back(id);
            }
            if (id == 1) {
                blocked = true;
                for (unsigned n = 0; n < 5000 && !release; ++n) usleep(1000);
                ARMGT_CHECK(release);
            }
            return {};
        };
    };
    std::vector<MetalVerifiedRasterPrograms> ready;
    std::vector<MetalVerifiedTessellationPrograms> patches;
    bool reading = false;
    MetalAsyncProgramCompiler pipeline{1, std::move(jobs), {}, [&](bool active) { reading = active; }, clock};
    MetalGuestDraw request{};
    request.state.primitive = 4;
    const auto collect = [&](auto waiting) {
        for (unsigned i = 0; i < 4000 && waiting(); ++i) {
            pipeline.Merge(ready, patches, nullptr);
            if (waiting()) usleep(250);
        }
        ARMGT_CHECK(!waiting());
    };
    const auto submit = [&](unsigned id, unsigned times) {
        request.state.programs[static_cast<std::size_t>(Stage::Vs)].words[3] = id;
        for (unsigned i = 0; i < times; ++i) ARMGT_CHECK(pipeline.Defer(request, false));
        collect([&] { return reading; });
    };
    submit(1, 1);
    collect([&] { return !blocked; });
    for (unsigned id = 2; id <= 81; ++id) submit(id, 2); // Fills the warm limit.
    // Three misses wait for a reader slot. The fourth repeats enough to be
    // read, but no waiting build is stale, so the finished read is dropped.
    submit(200, 4);
    auto stats = pipeline.TakeStats();
    ARMGT_CHECK(stats.enqueued == 82 && stats.queue_limit_misses == 3);
    ARMGT_CHECK(stats.pressure_retries == 1 && !stats.displaced && !stats.failed);
    // 130 ms later every waiting key is still live. An unstarved key with
    // the same demand would be refused again; the starved one is admitted.
    ms = 1130;
    for (unsigned id = 2; id <= 81; ++id) submit(id, 1);
    submit(300, 4);
    stats = pipeline.TakeStats();
    ARMGT_CHECK(stats.pressure_retries == 1 && !stats.displaced);
    submit(200, 1);
    stats = pipeline.TakeStats();
    ARMGT_CHECK(stats.enqueued == 1 && stats.displaced == 1 && stats.pressure_retries == 1);
    release = true;
    collect([&] { return pipeline.Busy(); });
    stats = pipeline.TakeStats();
    // The stub links return no program, so each linked key records one failure.
    ARMGT_CHECK(stats.failed == 81 && !stats.serial_attempts && !pipeline.Busy());
    std::lock_guard lock(order_mutex);
    ARMGT_CHECK(order.size() == 81 && order[0] == 1 && order[1] == 200);
    ARMGT_CHECK(std::ranges::count(order, 300) == 0);
    ARMGT_CHECK(ready.empty() && patches.empty());
}

// A saturated warm worker must not strand captured Direct work, retain a
// rejected callback, or keep a live ordinary fallback cooling after drain.
void TestDirectQueuePressure() {
    using namespace armgt;
    using Stage = MetalGuestGraphicsStage;
    GuestMemoryMap memory;
    MetalShaderInputMemory reader{memory};
    static std::atomic_uint ms{};
    ms = 1000;
    const auto clock = [] {
        return std::chrono::steady_clock::time_point{std::chrono::milliseconds{ms.load()}};
    };
    struct Lease {
        std::atomic_uint& live;
        explicit Lease(std::atomic_uint& count) : live(count) { ++live; }
        ~Lease() { --live; }
    };
    constexpr std::size_t payload = 768u << 10;
    std::atomic_uint live{}, captures{}, links{}, ordinary{}, warmed{};
    std::atomic_bool blocked{}, release{}, in_flight{}, finish{};
    MetalGraphicsProgramCompilers::Parallel jobs{};
    jobs.memory = &reader;
    jobs.capture_direct = [&](const auto&, const auto& draw, std::size_t& bytes) -> MetalDirectRasterBuild {
        const auto id = draw.state.Program(Stage::Vs).Resources2();
        bytes = id <= 81 ? 256u : id == 82 ? 0u : id == 83 ? (1u << 20) :
                id == 84 ? std::numeric_limits<std::size_t>::max() : payload;
        ++captures;
        return [&, id, lease = std::make_shared<Lease>(live)]() -> std::optional<MetalVerifiedRasterPrograms> {
            ++links;
            if (id == 1 || id == 85) {
                auto& permit = id == 1 ? release : finish;
                (id == 1 ? blocked : in_flight) = true;
                for (unsigned n = 0; n < 5000 && !permit; ++n) usleep(1000);
                ARMGT_CHECK(permit);
            }
            if (id == 85) throw std::runtime_error("synthetic rejected link");
            return {};
        };
    };
    jobs.raster = [&](const auto&, const auto& draw, auto&) {
        MetalVerifiedRasterPrograms profile;
        if (++ordinary == 1) profile.vertex.program.spirv = MetalShaderWords::Words(256u << 10);
        if (draw.state.Program(Stage::Vs).Resources2() == 110)
            return std::optional<MetalVerifiedRasterPrograms>{};
        return std::optional{std::move(profile)};
    };
    jobs.raster_prepared = [](const auto&, const auto&) { return false; };
    jobs.warm_raster = [&](const auto&, const auto&) { ++warmed; };
    std::vector<MetalVerifiedRasterPrograms> ready;
    std::vector<MetalVerifiedTessellationPrograms> patches;
    bool reading = false;
    MetalAsyncProgramCompiler pipeline{1, std::move(jobs), {}, [&](bool active) { reading = active; },
                                       clock, true};
    MetalGuestDraw request{};
    request.state.primitive = 4;
    const auto collect = [&](auto waiting) {
        for (unsigned i = 0; i < 4000 && waiting(); ++i) {
            pipeline.Merge(ready, patches, nullptr);
            if (waiting()) usleep(250);
        }
        ARMGT_CHECK(!waiting());
    };
    const auto submit = [&](unsigned id, bool guard = false) {
        request.state.programs[static_cast<std::size_t>(Stage::Vs)].words[3] = id;
        for (unsigned i = 0; i < 4; ++i)
            ARMGT_CHECK(guard ? pipeline.DeferOrdinaryRaster(request) : pipeline.Defer(request, false));
        collect([&] { return reading; });
    };
    submit(1);
    collect([&] { return !blocked; });
    for (unsigned i = 2; i <= 84; ++i) submit(i);
    collect([&] { return live != 81; });
    const auto refused = pipeline.TakeStats();
    ARMGT_CHECK(refused.pressure_retries == 3 && !refused.retained_pending && !refused.retained_bytes);
    submit(85);
    const auto charge = pipeline.TakeStats().retained_bytes;
    ARMGT_CHECK(charge > payload && charge <= (1u << 20));
    for (unsigned i = 86; i <= 108; ++i) submit(i);
    const auto full = pipeline.TakeStats();
    const auto kept = (16u << 20) / charge;
    ARMGT_CHECK(kept && kept < 24 && full.retained_pending == kept);
    ARMGT_CHECK(full.retained_bytes == kept * charge && full.pressure_retries == 24 - kept);
    collect([&] { return live != 81 + kept; });
    submit(85); // The pending key owns its original closure, even with fresh demand.
    ARMGT_CHECK(captures == 108 && links == 1 && live == 81 + kept);
    submit(109, true); // Oversized ordinary fallback. Retry once the backlog drains.
    ARMGT_CHECK(ordinary == 1 && !warmed && pipeline.TakeStats().pressure_retries == 1);
    release = true;
    collect([&] { return !in_flight; });
    const auto active = pipeline.TakeStats();
    ARMGT_CHECK(active.retained_pending == kept && active.retained_bytes == kept * charge);
    finish = true;
    collect([&] { return pipeline.Busy(); });
    const auto drained = pipeline.TakeStats();
    ARMGT_CHECK(drained.retained_merged == kept && !drained.retained_pending && !drained.retained_bytes);
    ARMGT_CHECK(!drained.failed && !drained.SerialFallbacks() && !live && links == 81 + kept);
    ARMGT_CHECK(ready.empty() && patches.empty());
    submit(109, true);
    collect([&] { return pipeline.Busy(); });
    ARMGT_CHECK(ordinary == 2 && warmed == 1 && ready.size() == 1 && !ready.front().direct);
    submit(85); // A thrown link must fall back to a fresh ordinary read too.
    collect([&] { return pipeline.Busy(); });
    ARMGT_CHECK(ordinary == 3 && warmed == 2 && captures == 108 && ready.size() == 2);
    // A real failed read still backs off, even though the queue is empty.
    submit(110, true);
    collect([&] { return pipeline.Busy(); });
    ARMGT_CHECK(ordinary == 4 && pipeline.TakeStats().failed == 1);
    submit(110, true);
    ARMGT_CHECK(!pipeline.Busy() && ordinary == 4 && !pipeline.TakeStats().enqueued);
    ms += 251;
    submit(110, true);
    collect([&] { return pipeline.Busy(); });
    ARMGT_CHECK(ordinary == 5 && pipeline.TakeStats().failed == 1 && ready.size() == 2);
}

void TestShaderSelection() {
    using namespace armgt;
    using Kind = MetalGraphicsProgramKind;
    using Stage = MetalGuestGraphicsStage;
    ShaderMemory fixture;
    fixture.Map(0, kBase, 2 * kPage);
    constexpr auto vs = kBase;
    constexpr auto ps_a = kBase + 0x100;
    constexpr auto ps_b = kBase + kPage;
    constexpr std::array vs_code{0x7e000281u, kEndProgram};
    constexpr std::array ps_a_code{0x7e000282u, kEndProgram};
    constexpr std::array ps_b_code{0x7e000283u, kEndProgram};
    const auto write_program = [&](std::uint64_t address, std::span<const std::uint32_t> code) {
        fixture.WriteCode(address, code);
        fixture.WriteMetadata(address + code.size_bytes(), code.size_bytes());
    };
    write_program(vs, vs_code);
    write_program(ps_a, ps_a_code);
    write_program(ps_b, ps_b_code);
    const auto profile_program = [](std::span<const std::uint32_t> code, std::uint32_t ident) {
        return MetalVerifiedShaderProgram{
            .gcn = {code.begin(), code.end()}, .spirv = {0x07230203u, ident}, .orb_hash = kHash,
        };
    };
    std::vector<MetalVerifiedRasterPrograms> raster{
        {{profile_program(vs_code, 0)}, MetalVerifiedShaderStage{profile_program(ps_a_code, 1)}},
        {{profile_program(vs_code, 0)}, MetalVerifiedShaderStage{profile_program(ps_a_code, 2)}},
        {{profile_program(vs_code, 0)}, MetalVerifiedShaderStage{profile_program(ps_b_code, 3)}},
    };
    raster[0].fragment->program.user_registers.push_back({0, 1, 0});
    raster[1].fragment->program.user_registers.push_back({0, 1, 1});
    raster[2].fragment->program.resources2 = 8;

    constexpr std::array commands{
        0xc0047600u, 0x48u, static_cast<std::uint32_t>(vs >> 8), 0u, 0u, 0u,
        0xc0047600u, 0x08u, static_cast<std::uint32_t>(ps_a >> 8), 0u, 0u, 0u,
        0xc0016900u, 0x08eu, 0xfu,
        0xc0016900u, 0x1c5u, 9u,
        0xc0017900u, 0x242u, 4u,
        0xc0017600u, 0x0cu, 24u,
        0xc0012d00u, 3u, 2u,
        0xc0017600u, 0x0cu, 116u,
        0xc0012d00u, 3u, 2u,
        0xc0017600u, 0x0cu, 1u,
        0xc0012d00u, 3u, 2u,
        0xc0047600u, 0x08u, static_cast<std::uint32_t>(ps_b >> 8), 0u, 0u, 8u,
        0xc0012d00u, 3u, 2u,
        0xc0047600u, 0x08u, static_cast<std::uint32_t>(ps_a >> 8), 0u, 0u, 0u,
        0xc0017600u, 0x0cu, 22u,
        0xc0012d00u, 3u, 2u,
    };
    MetalGraphicsPm4Decoder decoder;
    const auto decoded = decoder.Decode(commands);
    const auto* draws = std::get_if<std::vector<MetalGuestDraw>>(&decoded);
    ARMGT_CHECK(draws && draws->size() == 5);
    std::string error;
    const auto batches = SelectMetalGraphicsBatches(fixture.memory, *draws, raster, {}, error);
    ARMGT_CHECK(batches && batches->size() == 4);
    constexpr std::array expected_profile{0u, 1u, 2u, 0u};
    constexpr std::array expected_first{0u, 2u, 3u, 4u};
    for (std::size_t i = 0; i < batches->size(); ++i) {
        const auto& batch = (*batches)[i];
        ARMGT_CHECK(batch.kind == Kind::Raster && batch.shader_set == expected_profile[i] &&
                    batch.first_draw == expected_first[i] && batch.draw_count == (i == 0 ? 2u : 1u));
    }
    TestDirectOrdinaryJoin(fixture.memory, draws->front(), raster.front());
    if (auto* quads = std::getenv("ARMGT_DIRECT_QUAD"); quads && std::strcmp(quads, "1") == 0) {
        // Different cache keys can describe the same usable four-stage pipeline.
        // Match every stage before accepting one; do not touch Metal in this test.
        auto marker = std::make_shared<std::uint64_t>();
        auto draw = draws->front();
        draw.count = 192;
        auto& state = draw.state;
        state.stage_enable = 0x45;
        state.primitive = 9;
        state.ls_hs_config = 0x4440;
        state.tess_config = 0x4a;
        state.color_target_mask = 0xff;
        state.shaders.color_shader_mask = 0x3f;
        state.color_export = 0x44;
        state.programs[static_cast<unsigned>(Stage::Ls)] = state.Program(Stage::Vs);
        state.programs[static_cast<unsigned>(Stage::Hs)] = state.Program(Stage::Ps);
        auto program = raster.front();
        program.direct = {marker, reinterpret_cast<const MetalDirectRasterPipeline*>(marker.get())};
        program.vertex.program.spirv = MetalShaderWords{};
        program.fragment->program.spirv = MetalShaderWords{};
        program.fragment->program.user_registers.clear();
        auto quad = std::make_shared<MetalDirectQuadStages>();
        quad->ls = program.vertex.program;
        quad->hs = program.fragment->program;
        quad->programs = {marker, reinterpret_cast<const MetalDirectQuadPrograms*>(marker.get())};
        const auto configure = [&](Stage stage, MetalVerifiedShaderProgram& p, unsigned r1, unsigned r2) {
            auto& guest = state.programs[static_cast<unsigned>(stage)];
            guest.words[2] = p.resources1 = r1;
            guest.words[3] = p.resources2 = r2;
        };
        configure(Stage::Ls, quad->ls, 0x12c0003, 0xf08);
        configure(Stage::Hs, quad->hs, 0x2c0145, 0x14);
        configure(Stage::Vs, program.vertex.program, 0x32c0208, 0x10);
        program.direct_quad = quad;
        program.matches_context = [](const auto& live) { return live.stage_enable == 0x45; };
        // A first-use Direct worker can recover this very submission, not
        // just its successor. Timeout, inactive and stale results still skip.
        enum class FirstUse { Ready, Timeout, Disabled, Unsupported, Stale };
        for (auto mode : {FirstUse::Ready, FirstUse::Timeout, FirstUse::Disabled,
                          FirstUse::Unsupported, FirstUse::Stale}) {
            using namespace std::chrono_literals;
            std::atomic<bool> release{mode != FirstUse::Timeout && mode != FirstUse::Disabled};
            std::atomic<unsigned> captures{}, builds{};
            auto owner = std::this_thread::get_id();
            MetalGraphicsProgramCompilers::Parallel jobs{};
            const MetalShaderInputMemory inputs(fixture.memory);
            jobs.memory = &inputs;
            jobs.capture_direct = [&](const auto&, const auto&, std::size_t&) -> MetalDirectRasterBuild {
                ARMGT_CHECK(std::this_thread::get_id() != owner);
                ++captures;
                return [&]() -> std::optional<MetalVerifiedRasterPrograms> {
                    ARMGT_CHECK(std::this_thread::get_id() != owner);
                    ++builds;
                    const auto limit = std::chrono::steady_clock::now() + 2s;
                    while (!release && std::chrono::steady_clock::now() < limit) std::this_thread::yield();
                    auto p = program;
                    if (mode == FirstUse::Stale)
                        p.fragment->program.matches_specialization = [](const auto&, const auto&) { return false; };
                    return p;
                };
            };
            MetalAsyncProgramCompiler worker{1, std::move(jobs), {}};
            std::vector<MetalVerifiedRasterPrograms> ready;
            std::vector<MetalVerifiedTessellationPrograms> empty;
            MetalGraphicsProgramIndex fresh;
            MetalDirectFirstUse window{mode == FirstUse::Timeout ? 2ms : 1s};
            unsigned omitted{};
            MetalGraphicsProgramCompilers strict{};
            strict.direct_only = true;
            strict.direct_fragment = &CompileMetalDirectFragment;
            strict.direct_first_use = mode == FirstUse::Disabled ? nullptr : &window;
            strict.async = &worker;
            strict.async_can_defer = [&](auto) { return mode != FirstUse::Unsupported; };
            strict.direct_missing = [&](auto i) { ARMGT_CHECK(i == 0); ++omitted; };
            const auto selected = ResolveMetalGraphicsBatches(fixture.memory, {&draw,1}, ready,
                empty, strict, error, nullptr, &fresh, 1);
            release = true;
            ARMGT_CHECK(selected && selected->size() == unsigned(mode == FirstUse::Ready));
            ARMGT_CHECK(omitted == unsigned(mode != FirstUse::Ready));
            ARMGT_CHECK(window.recovered == unsigned(mode == FirstUse::Ready));
            ARMGT_CHECK(window.timed_out == unsigned(mode == FirstUse::Timeout));
            ARMGT_CHECK(mode != FirstUse::Timeout || window.remaining.count() == 0);
            if (mode == FirstUse::Unsupported || mode == FirstUse::Disabled) ARMGT_CHECK(!window.waits);
            if (mode == FirstUse::Unsupported) ARMGT_CHECK(!captures && !builds && !worker.Busy());
            if (mode == FirstUse::Ready || mode == FirstUse::Timeout || mode == FirstUse::Disabled) {
                ARMGT_CHECK(worker.WaitDirectUntil(std::chrono::steady_clock::now() + 1s));
                worker.Merge(ready, empty, nullptr);
                ARMGT_CHECK(builds == 1 && captures == 1 && ready.size() == 1);
                const auto next = ResolveMetalGraphicsBatches(fixture.memory, {&draw,1}, ready,
                    empty, strict, error, nullptr, &fresh, 2);
                ARMGT_CHECK(next && next->size() == 1 && !worker.Busy());
            }
        }
        std::vector<MetalVerifiedRasterPrograms> programs{program, program, program};
        programs[0].fragment->program.matches_specialization = [](const auto&, const auto&) { return false; };
        std::vector<MetalVerifiedTessellationPrograms> patches;
        MetalGraphicsProgramIndex index;
        MetalGraphicsProgramCompilers strict{};
        strict.direct_only = true;
        strict.direct_fragment = &CompileMetalDirectFragment;
        std::uint64_t epoch{};
        const auto check = [&](const MetalGuestDraw& candidate, bool hit) {
            const auto result = ResolveMetalGraphicsBatches(fixture.memory, {&candidate, 1}, programs,
                patches, strict, error, nullptr, &index, ++epoch);
            ARMGT_CHECK(result && result->size() == unsigned(hit));
            if (hit) ARMGT_CHECK(result->front().kind == Kind::Raster && result->front().shader_set == 1);
        };
        check(draw, true);
        for (const auto stage : {Stage::Ls, Stage::Hs, Stage::Vs, Stage::Ps}) {
            auto changed = draw;
            changed.state.programs[static_cast<unsigned>(stage)].words[0] = static_cast<std::uint32_t>(ps_b >> 8);
            check(changed, false);
        }
        check(draw, true);
        if (const auto* enabled = std::getenv("ARMGT_DIRECT_INDEXED_QUAD");
            enabled && std::strcmp(enabled, "1") == 0) {
            // The packed mesh variants use different LS and DS resource
            // layouts. Accept whole patches only, including a partial group.
            struct Shape { unsigned cfg, points, ls2, hs1, vs1; };
            constexpr Shape shapes[] = {
                {0x1080f,8,0xf88,0x2c030d,0x32c0318},
                {0x1100b,16,0xf88,0x2c0312,0x32c0317}, {0x1100a,16,0xf08,0x2c0310,0x32c031a},
                {0x11609,22,0xf08,0x2c0310,0x32c031a}, {0x11609,22,0xf08,0x2c0311,0x32c031a},
                {0x1160a,22,0x1008,0x2c0312,0x32c0317}, {0x11809,24,0x0f08,0x2c0312,0x32c0317},
                {0x1120d,18,0x1008,0x2c030e,0x32c0313}, {0x11809,24,0x0f08,0x2c0311,0x32c0317},
                {0x1130d,19,0x1008,0x2c030e,0x32c0313}, {0x1140c,20,0xf08,0x2c030e,0x32c0313},
                {0x1140a,20,0xf88,0x2c0312,0x32c0317},
                {0x1120a,18,0xf88,0x2c0311,0x32c031a}, {0x1120a,18,0xf88,0x2c0311,0x32c031b},
                {0x1140a,20,0x1008,0x2c0311,0x32c031c}, {0x1140a,20,0x1008,0x2c0311,0x32c031a},
                {0x11809,24,0xf88,0x2c0311,0x32c031a},
                {0x1160b,22,0xe88,0x2c030e,0x32c0313}, {0x1140c,20,0xf08,0x2c030f,0x32c0313},
                {0x1160b,22,0xe88,0x2c030f,0x32c0313},
                {0x8021120d,18,0x1008,0x2c030e,0x32c0313}, {0xbe81130d,19,0x1008,0x2c030e,0x32c0313},
                {0x8021140c,20,0xf08,0x2c030e,0x32c0313}, {0x11a09,26,0xd08,0x2c030e,0x32c0313},
                {0x11c09,28,0xd08,0x2c030f,0x32c0313}, {0x11e08,30,0xc08,0x2c030e,0x32c0313},
                {0xbf31140c,20,0xf08,0x2c030e,0x32c0313}, {0xc001140c,20,0xf08,0x2c030e,0x32c0313},
                {0x4001140c,20,0xf08,0x2c030e,0x32c0313}, {0x1100d,16,0xf88,0x2c030f,0x32c0313}};
            for (auto shape : shapes) {
                auto mesh = draw;
                mesh.state.ls_hs_config = shape.cfg;
                mesh.count = ((shape.cfg & 255) + 1) * shape.points;
                mesh.initiator = 0;
                mesh.indices = MetalIndexBuffer{kBase, mesh.count, 0};
                auto& ls = mesh.state.programs[static_cast<unsigned>(Stage::Ls)].words;
                auto& hs = mesh.state.programs[static_cast<unsigned>(Stage::Hs)].words;
                auto& vs = mesh.state.programs[static_cast<unsigned>(Stage::Vs)].words;
                ls[2] = 0x12c0002; ls[3] = shape.ls2;
                hs[2] = shape.hs1; hs[3] = 0x1a; hs[10] = 0;
                vs[2] = shape.vs1; vs[3] = 0x10;
                const auto allowed = [&] { return metal::DirectQuadCandidate(mesh); };
                ARMGT_CHECK(allowed());
                for (auto* word : {&ls[2],&ls[3],&hs[2],&hs[3],&hs[10],&vs[2],&vs[3],
                                   &mesh.state.ls_hs_config,&mesh.state.index_type,
                                   &mesh.indices->first_index,&mesh.first_instance}) {
                    // Both adjacent register counts occur for these layouts.
                    // Shader-pair validation below the prefilter distinguishes them.
                    const bool adjacent = (word == &hs[2] && (shape.cfg == 0x1140c ||
                                          shape.cfg == 0x1160b || shape.cfg == 0x11609)) ||
                                          (word == &vs[2] && shape.cfg == 0x1120a);
                    const unsigned flip = adjacent ? 2 : 1;
                    *word ^= flip;
                    ARMGT_CHECK(!allowed());
                    *word ^= flip;
                }
                --mesh.indices->capacity;
                ARMGT_CHECK(!allowed());
                --mesh.count;
                ARMGT_CHECK(!allowed());
                mesh.count -= shape.points - 1;
                ARMGT_CHECK(allowed());
                mesh.resolved_indirect = true;
                ARMGT_CHECK(!allowed());
                mesh.resolved_indirect = false;
                mesh.indices.reset();
                ARMGT_CHECK(!allowed());
            }
        }
    }
    if (auto* lines = std::getenv("ARMGT_DIRECT_LINES"); lines && std::strcmp(lines, "1") == 0) {
        // Opaque marker pointers exercise only the selector. It must never
        // access a plan or pipeline before the encoder owns the matched draw.
        auto marker = std::make_shared<std::uint64_t>();
        auto line = draws->front();
        line.count = 2;
        line.state.stage_enable = 0xb0;
        line.state.primitive = 2;
        line.state.programs[static_cast<unsigned>(Stage::Es)] = line.state.Program(Stage::Vs);
        line.state.programs[static_cast<unsigned>(Stage::Gs)] = line.state.Program(Stage::Ps);
        auto program = raster.front();
        program.direct = {marker, reinterpret_cast<const MetalDirectRasterPipeline*>(marker.get())};
        program.vertex.program.spirv = MetalShaderWords{};
        program.fragment->program.spirv = MetalShaderWords{};
        program.fragment->program.user_registers.clear();
        auto stages = std::make_shared<MetalDirectGeometryStages>();
        stages->es = program.vertex.program;
        stages->gs = program.fragment->program;
        stages->plan = {marker, reinterpret_cast<const metal::DirectGeometryPlan*>(marker.get())};
        program.direct_geometry = stages;
        program.matches_context = [](const auto& state) { return state.stage_enable == 0xb0 && state.primitive == 2; };
        std::vector<MetalVerifiedRasterPrograms> programs{raster.front(), program};
        std::vector<MetalVerifiedTessellationPrograms> patches;
        MetalGraphicsProgramIndex index;
        MetalGraphicsProgramCompilers strict{};
        strict.direct_only = true;
        strict.direct_fragment = &CompileMetalDirectFragment;
        std::uint64_t epoch{};
        const auto hit = [&](const MetalGuestDraw& draw, bool expected) {
            const auto batches = ResolveMetalGraphicsBatches(fixture.memory, {&draw, 1}, programs,
                patches, strict, error, nullptr, &index, ++epoch);
            ARMGT_CHECK(batches && batches->size() == unsigned(expected));
            if (expected) ARMGT_CHECK(batches->front().kind == Kind::Raster &&
                                      batches->front().shader_set == 1);
        };
        hit(line, true);
        // Separate captures can produce the same live ES/GS/VS/PS context.
        // The first verified profile must remain usable in that case.
        programs.push_back(program);
        hit(line, true);
        for (const auto stage : {Stage::Es, Stage::Gs, Stage::Vs, Stage::Ps}) {
            auto changed = line;
            auto& p = changed.state.programs[static_cast<unsigned>(stage)];
            p.words[0] = static_cast<std::uint32_t>(ps_b >> 8);
            hit(changed, false);
            changed = line;
            changed.state.programs[static_cast<unsigned>(stage)].words[2] ^= 1;
            hit(changed, false);
        }
        auto bad = line;
        bad.state.geometry.streamout_config = 1;
        hit(bad, false);
        bad = line;
        bad.count = 3;
        hit(bad, false);
        hit(line, true);
    }
    for (const bool fallback_first : {false, true}) {
        // The CPU selector only tests whether a pipeline exists. Its Metal
        // objects belong to the encoder and are never accessed here.
        auto marker = std::make_shared<std::uint64_t>();
        auto native = raster.front();
        native.direct = {marker, reinterpret_cast<const MetalDirectRasterPipeline*>(marker.get())};
        native.vertex.program.spirv = MetalShaderWords{};
        native.fragment->program.spirv = MetalShaderWords{};
        native.matches_context = [](const MetalGraphicsState& state) { return !state.blend_alpha_bits; };
        native.fragment->program.spec_reg_mask = 0;
        native.fragment->program.matches_specialization = [](const auto&, const auto& guest) {
            return guest.UserData()[0] == 24;
        };
        auto stale = native;
        stale.fragment->program.orb_hash = kHash + 1;
        MetalGraphicsProgramIndex index;
        MetalShaderInputMemory reader{fixture.memory, {}, 8, 1};
        std::vector<MetalVerifiedRasterPrograms> programs{stale, native};
        programs.reserve(4);
        std::vector<MetalVerifiedTessellationPrograms> patches;
        const MetalGraphicsProgramCompilers compiler{
            [](const auto&, const auto&, std::string&) -> std::optional<MetalVerifiedRasterPrograms> {
                return std::nullopt;
            }};
        const auto select = [&](const MetalGuestDraw& draw, std::uint64_t epoch) {
            return ResolveMetalGraphicsBatches(reader, {&draw, 1}, programs, patches, compiler, error, nullptr,
                                               &index, epoch);
        };
        const auto first = draws->front();
        if (fallback_first) ARMGT_CHECK(!FindOrdinaryMetalRaster(reader, first, programs, index, 1));
        auto selected = select(first, 1);
        ARMGT_CHECK(selected && selected->size() == 1 && selected->front().shader_set == 1);
        ARMGT_CHECK(!FindOrdinaryMetalRaster(reader, first, programs, index, 1));
        programs.push_back(raster.front());
        if (fallback_first) ARMGT_CHECK(FindOrdinaryMetalRaster(reader, first, programs, index, 2) == 2);
        for (int n = 0; n < 3; ++n) {
            selected = select(first, 2);
            ARMGT_CHECK(selected && selected->size() == 1 && selected->front().shader_set == 1);
            ARMGT_CHECK(FindOrdinaryMetalRaster(reader, first, programs, index, 2) == 2);
        }
        auto change = first;
        change.state.blend_alpha_bits = 1;
        // A broad ordinary match must not suppress a later exact Direct
        // match when the descriptor or context changes back.
        const std::array sequence{first, first, (*draws)[1], change, first, first};
        selected = ResolveMetalGraphicsBatches(reader, sequence, programs, patches, compiler, error, nullptr, &index, 2);
        ARMGT_CHECK(selected && selected->size() == 3 && selected->front().shader_set == 1 &&
                    selected->front().draw_count == 2 && (*selected)[1].shader_set == 2 &&
                    (*selected)[1].draw_count == 2 && selected->back().shader_set == 1 &&
                    selected->back().draw_count == 2);
        ARMGT_CHECK(!FindOrdinaryMetalRaster(reader, (*draws)[2], programs, index, 2));

        // Recycling the same address can replace either the code or the
        // OrbShdr record alone. Exercise both routes after each replacement.
        const auto new_hash = kHash + 1;
        const auto hash_address = ps_a + sizeof(ps_a_code) + 16;
        ARMGT_CHECK(fixture.memory.WriteDirect(hash_address, &new_hash, sizeof(new_hash)));
        selected = select(first, 3);
        ARMGT_CHECK(selected && selected->size() == 1 && selected->front().shader_set == 0);
        ARMGT_CHECK(!FindOrdinaryMetalRaster(reader, first, programs, index, 3));
        write_program(ps_a, ps_a_code);
        index.InvalidateCode(hash_address, sizeof(new_hash));
        ARMGT_CHECK(FindOrdinaryMetalRaster(reader, first, programs, index, 3) == 2);
        selected = select(first, 3);
        ARMGT_CHECK(selected && selected->size() == 1 && selected->front().shader_set == 1);
        write_program(ps_a, ps_b_code);
        ARMGT_CHECK(!select(first, 4));
        ARMGT_CHECK(!FindOrdinaryMetalRaster(reader, first, programs, index, 4));
        write_program(ps_a, ps_a_code);
        index.InvalidateCode(ps_a, sizeof(ps_a_code));
        ARMGT_CHECK(FindOrdinaryMetalRaster(reader, first, programs, index, 4) == 2);
    }
    {
        MetalGraphicsProgramIndex index;
        ARMGT_CHECK(FindOrdinaryMetalRaster(fixture.memory, draws->front(), raster, index, 1) == 0);
        ARMGT_CHECK(FindOrdinaryMetalRaster(fixture.memory, (*draws)[2], raster, index, 1) == 1);
        auto mismatch = draws->front();
        mismatch.state.programs[static_cast<std::size_t>(Stage::Ps)].words[3] = 9;
        ARMGT_CHECK(!FindOrdinaryMetalRaster(fixture.memory, mismatch, raster, index, 1));
    }
    raster.push_back(raster.front());
    ARMGT_CHECK(!SelectMetalGraphicsBatches(fixture.memory, *draws, raster, {}, error) &&
                error.find("Ambiguous") != std::string::npos);
    raster.pop_back();
    raster[2].fragment->program.orb_hash = kHash + 1;
    ARMGT_CHECK(!SelectMetalGraphicsBatches(fixture.memory, *draws, raster, {}, error) &&
                error.find("draw 3") != std::string::npos);
    raster[2].fragment->program.orb_hash = kHash;

    {
        // Same PS code, changing indirect descriptor and unrelated pointer bits.
        // A missing shared walk must still take the ordinary specialization path.
        MetalGraphicsProgramIndex index;
        std::vector<MetalVerifiedRasterPrograms> variants(12, raster.front());
        std::vector<MetalVerifiedTessellationPrograms> patches;
        std::array<std::uint32_t, 17> words{};
        bool available = true;
        for (std::uint32_t i = 0; i < variants.size(); ++i) {
            auto& stage = *variants[i].fragment;
            stage.program.user_registers.clear();
            stage.program.srt_prog_hash = 42;
            stage.program.quick_desc_words = {{16, 15, i}};
            stage.program.matches_specialization = [&, i](const auto&, const auto&) {
                return (words[16] & 15u) == i;
            };
            stage.srt = MetalVerifiedShaderSrt{
                .dword_count = words.size(),
                .peek_shared_flat = [&](const MetalShaderInputMemory&, std::span<const std::uint32_t, 16> ud) {
                    std::ranges::copy(ud, words.begin());
                    return available ? std::span<const std::uint32_t>{words} : std::span<const std::uint32_t>{};
                },
            };
        }
        for (auto material : {2u, 11u, 4u, 0u, 8u}) {
            words[16] = material | 0x100u;
            available = material != 4;
            const MetalShaderInputMemory memory{fixture.memory, MetalShaderInputReader{}, material + 1};
            const auto result = ResolveMetalGraphicsBatches(memory, {draws->data(), 1}, variants, patches,
                                                             {}, error, nullptr, &index);
            ARMGT_CHECK(result && result->size() == 1 && result->front().shader_set == material);
        }
    }

    {
        // A shared PS can have different sets of guarded descriptor bits.
        // Alternate masks across 64-bit block boundaries, keeping the same
        // registers and bucket while the live table changes.
        MetalGraphicsProgramIndex index;
        std::vector<MetalVerifiedRasterPrograms> variants(131, raster.front());
        std::vector<MetalVerifiedTessellationPrograms> patches;
        std::array<std::uint32_t, 19> words{};
        bool available = true;
        const auto matches = [&](std::size_t i) {
            return std::ranges::all_of(variants[i].fragment->program.quick_desc_words,
                                       [&](const auto& w) { return (words[w.offset] & w.mask) == w.value; });
        };
        for (std::uint32_t i = 0; i < variants.size(); ++i) {
            auto& stage = *variants[i].fragment;
            auto& p = stage.program;
            p.user_registers.clear();
            p.srt_prog_hash = 42;
            p.quick_desc_words = {{16, i % 2 ? 0x1ffu : 0xffu, i}};
            if (i % 3) p.quick_desc_words.push_back({18, 0x80000000u, i % 2 ? 0u : 0x80000000u});
            p.matches_specialization = [&, i](const auto&, const auto&) { return matches(i); };
            p.matches_screened_flat = [&, i](const auto&, const auto&, const auto&) {
                ARMGT_CHECK(matches(i));
                return true;
            };
            stage.srt = MetalVerifiedShaderSrt{
                .dword_count = words.size(),
                .peek_shared_flat = [&](const MetalShaderInputMemory&, std::span<const std::uint32_t, 16> ud) {
                    std::ranges::copy(ud, words.begin());
                    return available ? std::span<const std::uint32_t>{words} : std::span<const std::uint32_t>{};
                },
            };
        }
        const MetalGraphicsProgramCompilers compiler{
            [](const auto&, const auto&, std::string&) -> std::optional<MetalVerifiedRasterPrograms> {
                return std::nullopt;
            }};
        std::uint64_t epoch = 0;
        for (unsigned i = 0; i < variants.size() * 2; ++i) {
            const auto material = (i * 13) % variants.size();
            words[16] = material | 0x200u;
            words[18] = material % 2 ? 0u : 0x80000000u;
            available = i % 7 != 6;
            const MetalShaderInputMemory memory{fixture.memory, MetalShaderInputReader{}, ++epoch};
            const auto result = ResolveMetalGraphicsBatches(memory, {draws->data(), 1}, variants, patches,
                                                              compiler, error, nullptr, &index);
            ARMGT_CHECK(result && result->size() == 1 && result->front().shader_set == material);
        }
    }

    {
        // The same PS registers can point at a different material on the next
        // draw when the caller provides no stable guest-memory epoch.
        MetalGraphicsProgramIndex index;
        std::vector<MetalVerifiedRasterPrograms> variants(2, raster.front());
        std::vector<MetalVerifiedTessellationPrograms> patches;
        unsigned material = 0;
        bool update_after_read = false;
        for (unsigned i = 0; i < variants.size(); ++i) {
            variants[i].fragment->program.matches_specialization = [&, i](const auto&, const auto&) {
                const auto current = material;
                if (update_after_read) material = 1;
                return current == i;
            };
        }
        const MetalGraphicsProgramCompilers compiler{
            [](const auto&, const auto&, std::string&) -> std::optional<MetalVerifiedRasterPrograms> {
                return std::nullopt;
            }};
        const auto draw = draws->front();
        const auto warm = ResolveMetalGraphicsBatches(fixture.memory, {&draw, 1}, variants, patches,
                                                       compiler, error, nullptr, &index);
        ARMGT_CHECK(warm && warm->size() == 1 && warm->front().shader_set == 0);
        update_after_read = true;
        const std::array pair{draw, draw};
        const auto result = ResolveMetalGraphicsBatches(fixture.memory, pair, variants, patches,
                                                         compiler, error, nullptr, &index);
        ARMGT_CHECK(result && result->size() == 2 && result->front().shader_set == 0 &&
                    result->back().shader_set == 1);
    }

    // A materialization can replace shader code while the selector still
    // holds its snapshot. The old pair must not survive into the cache.
    for (const bool warm : {true, false}) {
        for (const bool during_read : {false, true}) {
            MetalGraphicsProgramIndex index;
            std::vector<MetalVerifiedRasterPrograms> variants(2, raster[during_read ? 2 : 0]);
            std::vector<MetalVerifiedTessellationPrograms> patches;
            const auto draw = (*draws)[during_read ? 3 : 0];
            bool publish = false;
            bool changed = false;
            unsigned compilations = 0;
            const auto replace = [&] {
                const auto address = during_read ? vs : ps_a;
                write_program(address, ps_b_code);
                index.InvalidateCode(address, sizeof(ps_b_code));
                changed = true;
            };
            if (during_read) {
                variants[1].vertex.program = profile_program(ps_b_code, 6);
            } else {
                variants[1].fragment->program = profile_program(ps_b_code, 7);
                variants[0].vertex.program.matches_specialization = [&](const auto&, const auto&) {
                    if (publish && !changed) replace();
                    return true;
                };
            }
            const MetalGraphicsProgramCompilers compiler{
                [&](const auto&, const auto&, std::string&) -> std::optional<MetalVerifiedRasterPrograms> {
                    ++compilations;
                    return std::nullopt;
                }};
            if (warm) {
                const auto first = ResolveMetalGraphicsBatches(fixture.memory, {&draw, 1}, variants,
                                                                 patches, compiler, error, nullptr, &index);
                ARMGT_CHECK(first && first->size() == 1 && first->front().shader_set == 0);
            }
            publish = true;
            if (during_read) fixture.memory.MarkGpuWritten(ps_b, sizeof(ps_b_code));
            const MetalShaderInputMemory inputs{
                fixture.memory, [&](std::uint64_t address, std::span<std::byte> bytes) {
                    if (during_read && address == ps_b && !changed) {
                        fixture.memory.ClearSubresourceGpuWritten(ps_b, sizeof(ps_b_code));
                        replace();
                    }
                    bool gpu = false;
                    return fixture.memory.ReadSubresource(address, bytes.data(), bytes.size(), &gpu) && !gpu;
                }, 75};
            const std::array pair{draw, draw};
            const auto result = ResolveMetalGraphicsBatches(inputs, pair, variants, patches,
                                                             compiler, error, nullptr, &index);
            ARMGT_CHECK(changed && result && !result->empty() && compilations == 0);
            ARMGT_CHECK(std::ranges::all_of(*result, [](const auto& batch) { return batch.shader_set == 1; }));
            const auto again = ResolveMetalGraphicsBatches(inputs, {&draw, 1}, variants, patches,
                                                            compiler, error, nullptr, &index);
            ARMGT_CHECK(again && again->size() == 1 && again->front().shader_set == 1 && compilations == 0);
            write_program(vs, vs_code);
            write_program(ps_a, ps_a_code);
        }
    }

    // Quad-stage matching must discard a bucket if an earlier stage
    // materializes new code for one of the later stages.
    for (const bool geometry : {false, true}) {
        MetalGraphicsProgramIndex index;
        auto draw = draws->front();
        draw.state.primitive = geometry ? 2 : 9;
        draw.state.stage_enable = geometry ? 0xb0 : 0x45;
        draw.state.tess_config = 0x49;
        draw.state.ls_hs_config = (4u << 8) | (3u << 14);
        for (auto stage : {Stage::Es, Stage::Gs, Stage::Hs, Stage::Ls})
            draw.state.programs[static_cast<std::size_t>(stage)] = draw.state.Program(Stage::Vs);
        bool changed = false;
        const auto publish = [&](const auto&, const auto&) {
            if (!changed) {
                const auto address = geometry ? ps_a : vs;
                write_program(address, ps_b_code);
                index.InvalidateCode(address, sizeof(ps_b_code));
                changed = true;
            }
            return true;
        };
        std::vector<MetalVerifiedGeometryPrograms> lines(2);
        std::vector<MetalVerifiedTessellationPrograms> patches(2);
        for (unsigned i = 0; i != 2; ++i) {
            auto& line = lines[i];
            line.export_stage.program = line.geometry_stage.program = line.copy_shader = profile_program(vs_code, 0);
            line.fragment.program = profile_program(i ? ps_b_code : ps_a_code, 1 + i);
            line.vertex_pull_spirv = {0x07230203u};
            auto& patch = patches[i];
            patch.local.program = patch.hull.program = patch.domain.program = profile_program(i ? ps_b_code : vs_code, i);
            patch.fragment.program = profile_program(ps_a_code, 3);
            patch.ls_hs_config = draw.state.ls_hs_config;
            patch.tess_config = draw.state.tess_config;
        }
        lines[0].export_stage.program.matches_specialization = publish;
        patches[0].fragment.program.matches_specialization = publish;
        const auto result = ResolveMetalGraphicsBatches(fixture.memory, {&draw, 1}, raster, patches,
                                                         {}, error, &lines, &index);
        ARMGT_CHECK(changed && result && result->size() == 1 && result->front().shader_set == 1);
        write_program(vs, vs_code);
        write_program(ps_a, ps_a_code);
    }


    // A vertex read can publish a different fragment material after the
    // fragment check. The next draw must not borrow the old selection.
    for (const bool remap : {false, true}) {
        MetalGraphicsProgramIndex index;
        std::vector<MetalVerifiedRasterPrograms> variants(2, raster.front());
        std::vector<MetalVerifiedTessellationPrograms> patches;
        bool publish = false;
        bool updated = false;
        for (unsigned i = 0; i < variants.size(); ++i) {
            variants[i].fragment->program.matches_specialization = [&, i](const auto&, const auto&) {
                return i == unsigned(updated);
            };
            variants[i].vertex.program.matches_specialization = [&](const auto&, const auto&) {
                if (publish && !updated) {
                    if (remap) {
                        fixture.Map(4, kBase + 6 * kPage, kPage, 6 * kPage);
                    } else {
                        fixture.WriteCode(kBase + 0x300u, std::array{3u});
                    }
                    updated = true;
                }
                return true;
            };
        }
        const MetalGraphicsProgramCompilers compiler{
            [](const auto&, const auto&, std::string&) -> std::optional<MetalVerifiedRasterPrograms> {
                return std::nullopt;
            }};
        const std::array pair{draws->front(), draws->front()};
        ARMGT_CHECK(ResolveMetalGraphicsBatches(fixture.memory, std::span{pair}.first(1), variants,
                                               patches, compiler, error, nullptr, &index));
        publish = true;
        const MetalShaderInputMemory inputs{fixture.memory, MetalShaderInputReader{}, 73};
        const auto result = ResolveMetalGraphicsBatches(inputs, pair, variants, patches,
                                                         compiler, error, nullptr, &index);
        ARMGT_CHECK(updated && result && result->size() == 2);
        ARMGT_CHECK(result->front().shader_set == 0 && result->back().shader_set == 1);
        if (remap) ARMGT_CHECK(fixture.memory.UnmapRegion(4) == Status::Ok);
    }

    // Shader code, registers and epoch numbers can match across queues.
    // Remapping a descriptor must also force a new specialization check.
    {
        MetalGraphicsProgramIndex index;
        std::vector<MetalVerifiedRasterPrograms> variants(2, raster.front());
        std::vector<MetalVerifiedTessellationPrograms> patches;
        const auto address = kBase + 6 * kPage;
        for (std::size_t i = 0; i < variants.size(); ++i) {
            variants[i].fragment->program.matches_specialization =
                [address, i](const MetalShaderInputMemory& inputs, const auto&) {
                    return (inputs.map.IsValidMapping(address, 4) ||
                            inputs.queue == MetalShaderInputMemory::Queue::Compute) == (i == 1);
                };
        }
        const MetalGraphicsProgramCompilers compiler{
            [](const auto&, const auto&, std::string&) -> std::optional<MetalVerifiedRasterPrograms> {
                return std::nullopt;
            }};
        MetalShaderInputMemory inputs{fixture.memory, MetalShaderInputReader{}, 93};
        const auto choose = [&] {
            const auto one = std::span{*draws}.first(1);
            const auto chosen = ResolveMetalGraphicsBatches(inputs, one, variants, patches,
                                                           compiler, error, nullptr, &index);
            ARMGT_CHECK(chosen && chosen->size() == 1);
            return chosen->front().shader_set;
        };
        ARMGT_CHECK(choose() == 0 && choose() == 0 && choose() == 0);
        inputs.queue = MetalShaderInputMemory::Queue::Compute;
        ARMGT_CHECK(choose() == 1 && choose() == 1);
        inputs.queue = MetalShaderInputMemory::Queue::Graphics;
        ARMGT_CHECK(choose() == 0);
        fixture.Map(4, address, kPage, 6 * kPage);
        ARMGT_CHECK(choose() == 1 && choose() == 1);
        ARMGT_CHECK(fixture.memory.UnmapRegion(4) == Status::Ok);
        ARMGT_CHECK(choose() == 0);
    }

    // Vary just one stage at a time. Resolving a fragment descriptor can
    // synchronize a renderer write, invalidating even unchanged VS registers.
    for (const bool reusable : {false, true}) {
        MetalGraphicsProgramIndex index;
        std::vector<MetalVerifiedRasterPrograms> variants{raster.front()};
        std::vector<MetalVerifiedTessellationPrograms> patches;
        unsigned vertex_checks = 0, fragment_checks = 0;
        bool updated = false;
        variants[0].vertex.program.matches_specialization = [&](const auto&, const auto& guest) {
            ++vertex_checks;
            return guest.UserData()[0] <= 1u && !updated;
        };
        variants[0].fragment->program.matches_specialization = [&](const auto&, const auto& guest) {
            ++fragment_checks;
            if (guest.UserData()[0] == 28u) {
                fixture.WriteCode(kBase + 0x300u, std::array{1u});
                updated = true;
            }
            return true;
        };
        const MetalGraphicsProgramCompilers compiler{
            [](const auto&, const auto&, std::string&) -> std::optional<MetalVerifiedRasterPrograms> {
                return std::nullopt;
            }};
        const MetalShaderInputMemory memory{fixture.memory, MetalShaderInputReader{}, reusable ? 1u : 0u};
        std::array series{draws->front(), draws->front(), draws->front(), draws->front()};
        for (auto& draw : std::span{series}.subspan(1)) {
            draw.state.programs[static_cast<std::size_t>(Stage::Vs)].words[4] = 1u;
        }
        series[2].state.programs[static_cast<std::size_t>(Stage::Ps)].words[4] = 26u;
        series[3].state.programs[static_cast<std::size_t>(Stage::Ps)].words[4] = 28u;
        // Populate the code index without publishing any specialization hits.
        ARMGT_CHECK(ResolveMetalGraphicsBatches(fixture.memory, std::span{series}.first(1), variants,
                                               patches, compiler, error, nullptr, &index));
        vertex_checks = fragment_checks = 0;
        const auto group = ResolveMetalGraphicsBatches(memory, std::span{series}.first(3), variants,
                                                        patches, compiler, error, nullptr, &index);
        ARMGT_CHECK(group && group->size() == 1 && group->front().draw_count == 3);
        const auto* hints = std::getenv("ARMGT_SELECT_HINTS");
        const unsigned expected = reusable && (!hints || std::strcmp(hints, "0") != 0) ? 2 : 3;
        ARMGT_CHECK(vertex_checks == expected && fragment_checks == expected);
        ARMGT_CHECK(!ResolveMetalGraphicsBatches(memory, std::span{series}.last(2), variants,
                                                patches, compiler, error, nullptr, &index));
        ARMGT_CHECK(updated);
    }

    auto feedback = draws->front();
    feedback.state.color = {0x1000u, 3u, 15u, 0u, 0x828u, 8u};
    auto& fragment_registers = feedback.state.programs[static_cast<std::size_t>(Stage::Ps)].words;
    const std::array texture{feedback.state.color.base, 10u << 20, 31u | (31u << 14),
                             (9u << 28) | (8u << 20) | 0xfacu, 31u << 13, 0u, 0u, 0u};
    std::ranges::copy(texture, fragment_registers.begin() + 6); // T# in PS user register 2.
    auto& images = raster[0].fragment->images;
    images.push_back({0, 0, 2, MetalGuestTextureFormat::Rgba8Unorm, MetalGuestTextureType::Texture2D});
    const auto color_address = std::uint64_t{feedback.state.color.base} << 8;
    {
        // A color target can fall inside a large sampled texture far above its base.
        auto wide = feedback;
        auto& words = wide.state.programs[static_cast<std::size_t>(Stage::Ps)].words;
        words[8] = 8191u | (8191u << 14);
        words[10] = 8191u << 13;
        wide.state.color.base += (160u << 20) >> 8;
        const std::array pair{wide, wide};
        const auto split = SelectMetalGraphicsBatches(fixture.memory, pair, raster, {}, error);
        ARMGT_CHECK(split && split->size() == 2);
    }
    fixture.Map(1, color_address, kPage, 2 * kPage);
    fixture.Map(2, color_address + 0x200000, kPage, 3 * kPage);
    fixture.Map(3, color_address + 0x400000, kPage, 2 * kPage);
    const std::array feedback_draws{feedback, feedback};
    const auto divided = SelectMetalGraphicsBatches(fixture.memory, feedback_draws, raster, {}, error);
    ARMGT_CHECK(divided && divided->size() == 2);
    fragment_registers[6] += 0x2000;
    const std::array independent_draws{feedback, feedback};
    const auto grouped = SelectMetalGraphicsBatches(fixture.memory, independent_draws, raster, {}, error);
    ARMGT_CHECK(grouped && grouped->size() == 1 && grouped->front().draw_count == 2);
    {
        // A single-sample HDR target stores its fast-clear metadata separately.
        // Non-overlapping texture reads may batch. Reading either the attachment
        // or the CMASK, including via a different guest mapping, must split.
        auto hdr = feedback;
        auto& st = hdr.state;
        st.color = {0x1000u, 15u, 255u, 0u, 0x718u | kMetalColorFastClear, 14u, 128u | (128u << 16)};
        st.color_cmask_base = 0x9000u;
        st.color_cmask_slice = 0;
        ARMGT_CHECK(!ResolveMetalColorTarget(st.color));
        ARMGT_CHECK(ResolveMetalColorFastClear(st, error));
        const auto batch_count = [&](std::uint32_t image_base) {
            st.programs[static_cast<std::size_t>(Stage::Ps)].words[6] = image_base;
            const std::array pair{hdr, hdr};
            const auto result = SelectMetalGraphicsBatches(fixture.memory, pair, raster, {}, error);
            ARMGT_CHECK(result);
            return result->size();
        };
        ARMGT_CHECK(batch_count(0x3000u) == 1);
        ARMGT_CHECK(batch_count(0x1000u) == 2);
        ARMGT_CHECK(batch_count(0x5000u) == 2);
        ARMGT_CHECK(batch_count(0x9000u) == 2);
        {
            // An uncropped T# can leave the depth slice stride unspecified.
            // The first complete tiled Z32 layer still has a known footprint.
            auto depth_profiles = raster;
            auto& depth_image = depth_profiles[0].fragment->images.front();
            depth_image.format = MetalGuestTextureFormat::Depth32;
            auto z = hdr;
            auto& words = z.state.programs[static_cast<std::size_t>(Stage::Ps)].words;
            const std::array depth_words{0x3000u, (4u << 20) | (7u << 26), 255u | (127u << 14),
                                         (9u << 28) | 0xfacu, 255u << 13, 0u, 0u, 0u};
            std::ranges::copy(depth_words, words.begin() + 6);
            MetalDepthStrideTable strides;
            const auto depth_batches = [&](std::uint32_t image_base) {
                words[6] = image_base;
                const std::array pair{z, z};
                const auto result = SelectMetalGraphicsBatches(fixture.memory, pair, depth_profiles, {}, error, {}, strides);
                ARMGT_CHECK(result);
                return result->size();
            };
            ARMGT_CHECK(depth_batches(0x3000u) == 1);
            ARMGT_CHECK(depth_batches(0x0800u) == 1);
            ARMGT_CHECK(depth_batches(0x0f00u) == 2);
            ARMGT_CHECK(depth_batches(0x1000u) == 2);
            ARMGT_CHECK(depth_batches(0x5000u) == 2);
            ARMGT_CHECK(depth_batches(0x9000u) == 2);
            words[9] = (13u << 28) | 0xfacu;
            words[10] |= 1u;
            words[11] = 1u | (1u << 13);
            ARMGT_CHECK(depth_batches(0x0800u) == 2); // unknown stride to layer 1
            const MetalGuestDepthSurface backing{0x80000u, 256, 128, MetalGuestTextureFormat::Depth32, 0};
            strides.Record(backing, 0x20000u);
            ARMGT_CHECK(depth_batches(0x0800u) == 1);
            depth_image.type = MetalGuestTextureType::Texture2DArray;
            words[11] = 1u << 13;
            ARMGT_CHECK(depth_batches(0x0800u) == 1);
            ARMGT_CHECK(depth_batches(0x0900u) == 2); // no exact producer
            strides.Record(backing, 0x80000u); // ambiguous backing
            strides.Record(backing, 0x20000u);
            ARMGT_CHECK(depth_batches(0x0800u) == 2);
            strides = {};
            strides.Record(backing, 0x80000u); // layer 1 overlaps HDR color
            ARMGT_CHECK(depth_batches(0x0800u) == 2);
            strides = {};
            strides.Record(backing, UINT64_MAX);
            ARMGT_CHECK(depth_batches(0x0800u) == 2);
        }
        st.color_cmask_base = 0;
        ARMGT_CHECK(batch_count(0x3000u) == 2);
    }
    {
        // A shared walk may have the same indirect inputs and stale inline registers.
        // Only a complete match can bypass the refresh that detects color feedback.
        auto indirect = raster;
        auto& stage = *indirect[0].fragment;
        stage.images.front().descriptor_dword = 16;
        std::array<std::uint32_t, 24> cached{};
        const auto registers = feedback.state.Program(Stage::Ps).UserData();
        std::ranges::copy(registers, cached.begin());
        std::ranges::copy(registers.subspan(2, 8), cached.begin() + 16);
        unsigned refreshes = 0;
        stage.srt = MetalVerifiedShaderSrt{
            .dword_count = cached.size(),
            .refresh = [&](const MetalShaderInputMemory&, std::span<const std::uint32_t, 16> current,
                           std::span<std::uint32_t> flat, std::string&) {
                ++refreshes;
                std::ranges::copy(current, flat.begin());
                std::ranges::copy(texture, flat.begin() + 16);
                return true;
            },
            .peek_shared_flat = [&](const MetalShaderInputMemory&, std::span<const std::uint32_t, 16>) {
                return std::span<const std::uint32_t>{cached};
            },
        };
        const auto reused = SelectMetalGraphicsBatches(fixture.memory, independent_draws, indirect, {}, error);
        ARMGT_CHECK(reused && reused->size() == 1 && refreshes == 0);
        cached[0] ^= 1;
        const auto refreshed = SelectMetalGraphicsBatches(fixture.memory, independent_draws, indirect, {}, error);
        ARMGT_CHECK(refreshed && refreshed->size() == 2 && refreshes == 1);
    }
    // A stage can retain identical registers while its indirect image starts
    // sampling the active color target. Reuse a previous feedback check only
    // when the guest mapping and renderer writes are still unchanged.
    enum class DescriptorChange { None, NoEpoch, Write, Remap };
    for (const bool vertex : {false, true}) {
        for (auto change : {DescriptorChange::None, DescriptorChange::NoEpoch,
                            DescriptorChange::Write, DescriptorChange::Remap}) {
            auto profile = raster.front();
            auto& stage = vertex ? profile.vertex : *profile.fragment;
            stage.images = images;
            stage.images.front().descriptor_dword = 16;
            unsigned validations = 0;
            unsigned refreshes = 0;
            bool overlaps = false;
            stage.program.matches_specialization = [&](const auto&, const auto&) {
                if (++validations == 3 && change != DescriptorChange::None) {
                    if (change == DescriptorChange::Write) {
                        fixture.WriteCode(kBase + 0x300u, std::array{2u});
                    } else if (change == DescriptorChange::Remap) {
                        fixture.Map(4, kBase + 6 * kPage, kPage, 6 * kPage);
                    }
                    overlaps = true;
                }
                return true;
            };
            stage.srt = MetalVerifiedShaderSrt{
                .dword_count = 24,
                .refresh = [&](const MetalShaderInputMemory&, std::span<const std::uint32_t, 16> current,
                               std::span<std::uint32_t> flat, std::string&) {
                    ++refreshes;
                    std::ranges::copy(current, flat.begin());
                    std::ranges::copy(texture, flat.begin() + 16);
                    if (!overlaps) flat[16] += 0x2000;
                    return true;
                },
            };
            const MetalShaderInputMemory memory{
                fixture.memory, MetalShaderInputReader{}, change == DescriptorChange::NoEpoch ? 0u : 7u};
            const std::array series{feedback, feedback, feedback};
            const auto result = SelectMetalGraphicsBatches(memory, series, {&profile, 1}, {}, error);
            const bool stable = change == DescriptorChange::None;
            ARMGT_CHECK(result && result->size() == (stable ? 1u : 2u));
            ARMGT_CHECK(result->front().draw_count == (stable ? 3u : 2u));
            ARMGT_CHECK(validations == 3 && refreshes == (stable ? 1u : 2u));
            if (change == DescriptorChange::Remap) ARMGT_CHECK(fixture.memory.UnmapRegion(4) == Status::Ok);
        }
    }
    images.clear();

    auto line = feedback;
    line.state.primitive = 2;
    line.state.stage_enable = 0xb0;
    for (const auto stage : {Stage::Es, Stage::Gs})
        line.state.programs[static_cast<std::size_t>(stage)] = line.state.Program(Stage::Vs);
    std::array<MetalVerifiedGeometryPrograms, 1> geometry{};
    auto& g = geometry.front();
    g.export_stage.program = g.geometry_stage.program = g.copy_shader = profile_program(vs_code, 0);
    g.fragment.program = profile_program(ps_a_code, 1);
    g.vertex_pull_spirv = {0x07230203u};
    for (const auto& [stage, shader] : {std::pair{Stage::Es, &g.export_stage},
                                        std::pair{Stage::Gs, &g.geometry_stage},
                                        std::pair{Stage::Ps, &g.fragment}}) {
        shader->images.push_back({0, 0, 2, MetalGuestTextureFormat::Rgba8Unorm, MetalGuestTextureType::Texture2D});
        std::array pair{line, line};
        for (auto& draw : pair) {
            auto& words = draw.state.programs[static_cast<std::size_t>(stage)].words;
            std::ranges::copy(texture, words.begin() + 6);
            words[6] += 0x2000;
        }
        const auto independent = SelectMetalGraphicsBatches(fixture.memory, pair, {}, {}, error, geometry);
        ARMGT_CHECK(independent && independent->size() == 1 &&
                    independent->front().kind == Kind::Geometry && independent->front().draw_count == 2);
        pair[1].state.programs[static_cast<std::size_t>(stage)].words[6] = line.state.color.base;
        const auto dependent = SelectMetalGraphicsBatches(fixture.memory, pair, {}, {}, error, geometry);
        ARMGT_CHECK(dependent && dependent->size() == 2);
        pair[1].state.programs[static_cast<std::size_t>(stage)].words[6] += 0x4000;
        const auto mirrored = SelectMetalGraphicsBatches(fixture.memory, pair, {}, {}, error, geometry);
        ARMGT_CHECK(mirrored && mirrored->size() == 2);
        shader->images.clear();
    }

    // An eliminate-fast-clear packet is a CB operation even when all graphics shaders are unset.
    auto eliminate = draws->front();
    eliminate.state.shaders.color_control = 2u << 4;
    eliminate.state.programs = {};
    const std::array clear_between_draws{draws->front(), eliminate, draws->front()};
    const auto ordered = SelectMetalGraphicsBatches(fixture.memory, clear_between_draws, raster, {}, error);
    ARMGT_CHECK(ordered && ordered->size() == 3 && (*ordered)[1].kind == Kind::EliminateFastClear);

    auto depth = draws->front();
    depth.state.color_target_mask = depth.state.color_export = 0;
    depth.state.programs[static_cast<std::size_t>(Stage::Ps)] = {};
    raster.push_back({{profile_program(vs_code, 0)}, {}});
    const auto depth_batch = SelectMetalGraphicsBatches(fixture.memory, {&depth, 1}, raster, {}, error);
    ARMGT_CHECK(depth_batch && depth_batch->front().kind == Kind::DepthOnly &&
                depth_batch->front().shader_set == 3);

    auto patch = draws->front();
    patch.state.primitive = 9;
    patch.state.stage_enable = 0x45;
    patch.state.tess_config = 0x49;
    patch.state.ls_hs_config = (4u << 8) | (3u << 14);
    patch.state.programs[static_cast<std::size_t>(Stage::Hs)] = patch.state.Program(Stage::Vs);
    patch.state.programs[static_cast<std::size_t>(Stage::Ls)] = patch.state.Program(Stage::Vs);
    std::array<MetalVerifiedTessellationPrograms, 2> tessellation{};
    for (auto& set : tessellation) {
        set.local.program = set.hull.program = set.domain.program = profile_program(vs_code, 0);
        set.fragment.program = profile_program(ps_a_code, 1);
        set.ls_hs_config = patch.state.ls_hs_config;
        set.tess_config = patch.state.tess_config;
    }
    tessellation[1].tess_config = 0x09;
    auto second_patch = patch;
    second_patch.state.tess_config = tessellation[1].tess_config;
    const std::array patches{patch, second_patch, patch};
    const auto patch_batches = SelectMetalGraphicsBatches(fixture.memory, patches, raster, tessellation, error);
    ARMGT_CHECK(patch_batches && patch_batches->size() == 3);
    ARMGT_CHECK((*patch_batches)[0].kind == Kind::Tessellation && (*patch_batches)[0].shader_set == 0 &&
                (*patch_batches)[1].shader_set == 1 && (*patch_batches)[2].shader_set == 0);

    tessellation[1].tess_config = tessellation[0].tess_config;
    second_patch.state.tess_config = patch.state.tess_config;
    second_patch.state.programs[static_cast<std::size_t>(Stage::Hs)].words[4] = 1;
    for (std::size_t i = 0; i < tessellation.size(); ++i) {
        tessellation[i].hull.program.matches_specialization = [i](
            const GuestMemoryMap&, const MetalGuestGraphicsProgram& hs) {
            return hs.UserData().front() == i;
        };
    }
    const std::array same_code{patch, second_patch, patch};
    const auto specialized = SelectMetalGraphicsBatches(fixture.memory, same_code, {}, tessellation, error);
    ARMGT_CHECK(specialized && specialized->size() == 3);
    ARMGT_CHECK((*specialized)[0].shader_set == 0 && (*specialized)[1].shader_set == 1 &&
                (*specialized)[2].shader_set == 0);

    std::vector<MetalVerifiedTessellationPrograms> cached;
    std::size_t compile_count = 0;
    const MetalPatchProgramCompiler compile = [&](const GuestMemoryMap&, const MetalGuestDraw& draw,
                                                  std::string& error)
        -> std::optional<MetalVerifiedTessellationPrograms> {
        ++compile_count;
        const auto variant = draw.state.Program(Stage::Hs).UserData().front();
        if (variant >= tessellation.size()) {
            error = "missing runtime data";
            return std::nullopt;
        }
        return tessellation[variant];
    };
    const MetalGraphicsProgramCompilers compilers{{}, compile};
    const auto learned = ResolveMetalGraphicsBatches(fixture.memory, same_code, raster, cached, compilers, error);
    ARMGT_CHECK(learned && learned->size() == 3 && cached.size() == 2 && compile_count == 2);
    ARMGT_CHECK((*learned)[0].shader_set == 0 && (*learned)[1].shader_set == 1 &&
                (*learned)[2].shader_set == 0);
    const std::array repeated{patch, patch};
    const auto reused = ResolveMetalGraphicsBatches(fixture.memory, repeated, raster, cached, compilers, error);
    ARMGT_CHECK(reused && reused->size() == 1 && reused->front().draw_count == 2 && compile_count == 2);

    {
        // Concurrent prepass: distinct misses build on workers and then go through normal
        // matching; the serial compiler is not called for them.
        auto variants = tessellation;
        variants[1].hull.program.resources2 = 7;
        auto other = second_patch;
        other.state.programs[static_cast<std::size_t>(Stage::Hs)].words[3] = 7;
        const std::array mixed{patch, other, patch};
        std::vector<MetalVerifiedTessellationPrograms> parallel_cache;
        std::atomic<std::size_t> worker_calls{0};
        const std::size_t serial_before = compile_count;
        const MetalPatchProgramCompiler from_variants = [&](const GuestMemoryMap&, const MetalGuestDraw& draw,
                                                            std::string&) {
            return std::optional{variants[draw.state.Program(Stage::Hs).UserData().front()]};
        };
        MetalGraphicsProgramCompilers parallel{{}, [&](const GuestMemoryMap& map, const MetalGuestDraw& draw,
                                                        std::string& err) {
            ++compile_count;
            return from_variants(map, draw, err);
        }};
        const MetalShaderInputMemory worker_memory{fixture.memory};
        parallel.parallel.patch = [&](const GuestMemoryMap& map, const MetalGuestDraw& draw, std::string& err) {
            ++worker_calls;
            return from_variants(map, draw, err);
        };
        parallel.parallel.memory = &worker_memory;
        parallel.parallel.max_threads = 4;
        const auto resolved = ResolveMetalGraphicsBatches(fixture.memory, mixed, raster, parallel_cache, parallel, error);
        ARMGT_CHECK(resolved && resolved->size() == 3 && parallel_cache.size() == 2);
        ARMGT_CHECK(worker_calls.load() == 2 && compile_count == serial_before);
        const auto other_set = (*resolved)[1].shader_set;
        ARMGT_CHECK((*resolved)[0].shader_set == (*resolved)[2].shader_set && (*resolved)[0].shader_set != other_set &&
                    parallel_cache[other_set].hull.program.resources2 == 7);

        // Two hull variants share one expensive fragment library. Start an
        // independent library on the second worker and preserve shader indices.
        {
            auto independent = patch;
            independent.state.programs[static_cast<std::size_t>(Stage::Ps)].words[0] = ps_b >> 8;
            const std::array scene{other, independent, patch, other};
            auto spread = parallel;
            spread.parallel.max_threads = 2;
            std::atomic<unsigned> arrivals{0};
            std::array<std::uint64_t, 2> first{};
            spread.parallel.patch = [&](const GuestMemoryMap& map, const MetalGuestDraw& draw, std::string& err) {
                auto program = from_variants(map, draw, err);
                if (draw.state.Program(Stage::Ps).Address() == ps_b) {
                    program->fragment.program = profile_program(ps_b_code, 3);
                }
                return program;
            };
            spread.parallel.warm_patch = [&](const MetalGuestDraw& draw, const MetalVerifiedTessellationPrograms&) {
                const auto index = arrivals.fetch_add(1);
                if (index >= first.size()) return;
                first[index] = draw.state.Program(Stage::Ps).Address();
                for (int i = 0; i < 1000 && arrivals.load() < first.size(); ++i) usleep(1000);
            };
            std::vector<MetalVerifiedTessellationPrograms> warmed;
            const auto chosen = ResolveMetalGraphicsBatches(fixture.memory, scene, raster, warmed, spread, error);
            ARMGT_CHECK(chosen && chosen->size() == scene.size() && warmed.size() == 3);
            ARMGT_CHECK(compile_count == serial_before && arrivals.load() == 3);
            ARMGT_CHECK((*chosen)[0].shader_set == 1 && (*chosen)[1].shader_set == 2 &&
                        (*chosen)[2].shader_set == 0 && (*chosen)[3].shader_set == 1);
            ARMGT_CHECK(first[0] != first[1]);
        }

        // Async: first-seen programs never block. Their draws are skipped until the background
        // build is merged, and guest-memory locking is requested exactly while jobs are outstanding.
        std::vector<MetalVerifiedTessellationPrograms> async_cache;
        std::vector<bool> busy_events;
        worker_calls = 0;
        auto background = parallel.parallel;
        MetalAsyncProgramCompiler async{2, background, [&](bool busy) { busy_events.push_back(busy); }};
        MetalGraphicsProgramCompilers with_async = parallel;
        with_async.async = &async;
        const auto skipped = ResolveMetalGraphicsBatches(fixture.memory, mixed, raster, async_cache, with_async, error);
        ARMGT_CHECK(skipped && skipped->empty() && async.Busy() && busy_events == std::vector<bool>{true});
        std::optional<std::vector<MetalGraphicsBatch>> ready;
        for (int spin = 0; spin < 2000 && (!ready || ready->size() != 3); ++spin) {
            ready = ResolveMetalGraphicsBatches(fixture.memory, mixed, raster, async_cache, with_async, error);
            ARMGT_CHECK(ready);
            if (ready->size() != 3) usleep(1000);
        }
        ARMGT_CHECK(ready && ready->size() == 3 && async_cache.size() == 2 && !async.Busy());
        ARMGT_CHECK((busy_events == std::vector<bool>{true, false}) && worker_calls.load() == 2 &&
                    compile_count == serial_before);
        ARMGT_CHECK((*ready)[0].shader_set == (*ready)[2].shader_set && (*ready)[0].shader_set != (*ready)[1].shader_set);
        const auto stats = async.TakeStats();
        ARMGT_CHECK(stats.enqueued == 2 && stats.built == 2 && stats.failed == 0 && stats.skipped_draws >= 3 &&
                    stats.SerialFallbacks() == 0);

        // A slow Metal build must leave a reader available for the next live descriptor.
        {
            std::atomic<bool> warming = false;
            std::atomic<bool> release = false;
            auto split = background;
            split.warm_patch = [&](const MetalGuestDraw&, const MetalVerifiedTessellationPrograms&) {
                warming = true;
                while (!release) usleep(1000);
            };
            worker_calls = 0;
            std::vector<bool> reads_active;
            std::vector<MetalVerifiedTessellationPrograms> warmed;
            MetalAsyncProgramCompiler pipeline{1, split, {}, [&](bool active) { reads_active.push_back(active); }};
            ARMGT_CHECK(pipeline.Defer(patch, false));
            for (int i = 0; i < 2000 && !warming; ++i) usleep(1000);
            ARMGT_CHECK(warming && reads_active == std::vector<bool>{true});
            pipeline.Merge(raster, warmed, nullptr);
            ARMGT_CHECK((reads_active == std::vector<bool>{true, false}) && pipeline.Busy() && warmed.empty());
            ARMGT_CHECK(pipeline.Defer(other, false) && reads_active.back());
            for (int i = 0; i < 2000 && worker_calls < 2; ++i) usleep(1000);
            const auto reads = worker_calls.load();
            release = true;
            for (int i = 0; i < 2000 && pipeline.Busy(); ++i) {
                pipeline.Merge(raster, warmed, nullptr);
                if (pipeline.Busy()) usleep(1000);
            }
            ARMGT_CHECK(reads == 2 && warmed.size() == 2 && !pipeline.Busy());
            ARMGT_CHECK((reads_active == std::vector<bool>{true, false, true, false}));
        }

        // The sole warm worker is busy on a different shader. A new guest
        // specialization with a ready pipeline can still reach the live cache.
        {
            auto split = background;
            std::atomic<bool> warming{false}, release{false};
            std::atomic<unsigned> queries{0}, builds{0};
            split.warm_patch = [&](const auto&, const auto&) {
                warming = true;
                for (int i = 0; i < 4000 && !release; ++i) usleep(1000);
            };
            split.raster = [&](const auto&, const auto&, auto&) { return std::optional{raster.front()}; };
            split.raster_prepared = [&](const auto& draw, const auto&) {
                ++queries;
                return draw.state.Program(Stage::Vs).Resources2() == 23;
            };
            split.warm_raster = [&](const auto&, const auto&) { ++builds; };
            std::vector<MetalVerifiedRasterPrograms> results;
            std::vector<MetalVerifiedTessellationPrograms> patches;
            MetalAsyncProgramCompiler pipeline{1, split, {}};
            ARMGT_CHECK(pipeline.Defer(patch, false));
            for (int i = 0; i < 2000 && !warming; ++i) usleep(1000);
            ARMGT_CHECK(warming);
            auto request = draws->front();
            auto& vs = request.state.programs[static_cast<std::size_t>(Stage::Vs)];
            vs.words[3] = 23;
            ARMGT_CHECK(pipeline.Defer(request, false));
            for (int i = 0; i < 2000 && results.empty(); ++i) {
                pipeline.Merge(results, patches, nullptr);
                if (results.empty()) usleep(1000);
            }
            const bool ready_first = results.size() == 1 && patches.empty() && pipeline.Busy();
            vs.words[3] = 24;
            ARMGT_CHECK(pipeline.Defer(request, false));
            release = true;
            for (int i = 0; i < 2000 && pipeline.Busy(); ++i) {
                pipeline.Merge(results, patches, nullptr);
                if (pipeline.Busy()) usleep(1000);
            }
            ARMGT_CHECK(ready_first && queries == 2 && builds == 1);
            ARMGT_CHECK(!pipeline.Busy() && patches.size() == 1 && results.size() == 2);
        }

        // Staying on screen should beat an old burst, without starving a
        // rare material. Also check the boundary at which all demand expires.
        {
            using namespace std::chrono_literals;
            using Traffic = metal::RecentDraws;
            const auto start = Traffic::Clock::time_point{2s};
            Traffic distant, car, road;
            struct Work { const Traffic* demand; };
            std::array jobs{Work{&distant}, Work{&car}, Work{&road}};
            unsigned pops = 0;
            distant.Record(start, 1000);
            road.Record(start + 300ms, 90);
            car.Record(start + 300ms, 2);
            for (unsigned i = 0; i < 3; ++i)
                ARMGT_CHECK(metal::PickLivePipeline(jobs, pops, start + 310ms)->demand == &road);
            ARMGT_CHECK(metal::PickLivePipeline(jobs, pops, start + 310ms)->demand == &distant);
            car.Record(start + 450ms, 50);
            ARMGT_CHECK(metal::PickLivePipeline(jobs, pops, start + 480ms)->demand == &car);
            ARMGT_CHECK(metal::PickLivePipeline(jobs, pops, start + 701ms)->demand == &distant);
        }

        // One blocked native compiler and a stream of distinct new materials.
        // Under pressure the frontend can hand complete verified programs to
        // the selector without queuing a speculative PSO on every request.
        // The selector must still check live state, including null images.
        {
            bool reading = false, live_image = false;
            std::atomic<bool> release{false}, blocked{false};
            std::atomic<unsigned> translated{0}, warmed{0};
            auto split = background;
            split.raster = [&](const auto&, const auto& draw, auto&) {
                ++translated;
                auto result = raster.front();
                const auto n = draw.state.Program(Stage::Vs).Resources2();
                result.vertex.srt = MetalVerifiedShaderSrt{};
                result.vertex.program.resources2 = n;
                result.vertex.has_only_raster_effects = true;
                result.fragment->has_only_raster_effects = n != 166;
                if (n == 2) {
                    result.fragment->program.quick_desc_words.push_back({19, 0x80000000u, 0});
                    result.fragment->program.matches_specialization =
                        [&](const auto&, const auto&) { return live_image; };
                }
                return std::optional{std::move(result)};
            };
            split.raster_prepared = [](const auto& draw, const auto&) {
                return draw.state.Program(Stage::Vs).Resources2() == 165;
            };
            split.warm_raster = [&](const auto&, const auto&) {
                ++warmed;
                blocked = true;
                for (int i = 0; i < 10000 && !release; ++i) usleep(1000);
            };
            std::vector<MetalVerifiedRasterPrograms> ready;
            std::vector<MetalVerifiedTessellationPrograms> patches;
            const auto time = [] { return std::chrono::steady_clock::time_point{std::chrono::seconds{1}}; };
            MetalAsyncProgramCompiler pipeline{1, split, {}, [&](bool busy) { reading = busy; },
                                               time, true, true, true};
            auto request = draws->front();
            auto& vs = request.state.programs[static_cast<std::size_t>(Stage::Vs)];
            const auto until = [&](auto done) {
                for (int i = 0; i < 4000 && !done(); ++i) {
                    pipeline.Merge(ready, patches, nullptr);
                    if (!done()) usleep(100);
                }
                ARMGT_CHECK(done());
            };
            const auto submit = [&](unsigned id) {
                vs.words[3] = id;
                ARMGT_CHECK(pipeline.Defer(request, false));
                until([&] { return !reading; });
            };
            submit(1);
            until([&] { return blocked.load(); });
            submit(2);
            until([&] { return ready.size() == 1; });
            ARMGT_CHECK(!SelectMetalGraphicsBatches(fixture.memory, {&request, 1}, ready, {}, error));
            live_image = true;
            ARMGT_CHECK(SelectMetalGraphicsBatches(fixture.memory, {&request, 1}, ready, {}, error));
            for (unsigned id = 3; id <= 166; ++id) submit(id);
            request.state.primitive = 17;
            submit(167);
            until([&] { return ready.size() == 160; });
            const auto pressured = pipeline.TakeStats();
            ARMGT_CHECK(pressured.pending == 7 && pressured.live_candidates == 159 &&
                        pressured.unconfirmed_images == 1 && !pressured.pressure_retries &&
                        !pressured.queue_limit_misses && !pressured.retained_pending &&
                        !pressured.SerialFallbacks() && translated == 167 && warmed == 1);
            release = true;
            until([&] { return !pipeline.Busy(); });
            ARMGT_CHECK(warmed == 7 && ready.size() == 167 && !reading && patches.empty());
            ARMGT_CHECK(!pipeline.TakeStats().SerialFallbacks());
        }

        // Saturate Metal with distinct cold requests. The reader can still
        // publish a hot, already compiled pipeline without a Metal worker.
        // A negative lookup must retry when the cold queue drains.
        {
            std::atomic<bool> blocked{false}, release{false};
            std::atomic<unsigned> probes{0}, warm_calls{0};
            auto split = background;
            split.raster = [&](const auto&, const auto&, auto&) { return std::optional{raster.front()}; };
            split.raster_prepared = [&](const auto& draw, const auto&) {
                ++probes;
                return draw.state.Program(Stage::Vs).Resources2() == 501;
            };
            split.warm_raster = [&](const auto&, const auto&) {
                ++warm_calls;
                blocked = true;
                for (int i = 0; i < 5000 && !release; ++i) usleep(1000);
            };
            std::vector<MetalVerifiedRasterPrograms> ready;
            std::vector<MetalVerifiedTessellationPrograms> patches;
            bool reading = false;
            static std::atomic<int> elapsed_ms{0};
            const auto time = [] {
                return std::chrono::steady_clock::time_point{std::chrono::milliseconds{elapsed_ms.load()}};
            };
            MetalAsyncProgramCompiler pipeline{1, split, {}, [&](bool busy) { reading = busy; }, time};
            auto request = draws->front();
            auto& vs = request.state.programs[static_cast<std::size_t>(Stage::Vs)];
            const auto submit = [&](unsigned id, unsigned times) {
                vs.words[3] = id;
                for (unsigned i = 0; i < times; ++i) ARMGT_CHECK(pipeline.Defer(request, false));
                for (int i = 0; i < 2000 && reading; ++i) {
                    pipeline.Merge(ready, patches, nullptr);
                    if (reading) usleep(100);
                }
                ARMGT_CHECK(!reading);
            };
            submit(1, 1);
            for (int i = 0; i < 2000 && !blocked; ++i) usleep(100);
            ARMGT_CHECK(blocked);
            for (unsigned id = 2; id <= 97; ++id) submit(id, 4);
            submit(500, 8);
            submit(501, 8);
            ARMGT_CHECK(ready.size() == 1 && probes >= 82 && warm_calls == 1);
            auto stats = pipeline.TakeStats();
            ARMGT_CHECK(stats.pending <= 97 && !stats.failed && !stats.SerialFallbacks());
            ARMGT_CHECK(stats.pressure_hits == 1 && stats.pressure_retries > 0 && !stats.displaced);
            const auto before = probes.load();
            submit(500, 8);
            ARMGT_CHECK(probes == before);
            elapsed_ms = 300;
            submit(502, 8);
            stats = pipeline.TakeStats();
            ARMGT_CHECK(stats.displaced == 1 && stats.pressure_retries == 1 && !stats.failed);
            release = true;
            const auto drain = [&] {
                for (int i = 0; i < 2000 && pipeline.Busy(); ++i) {
                    pipeline.Merge(ready, patches, nullptr);
                    if (pipeline.Busy()) usleep(1000);
                }
                ARMGT_CHECK(!pipeline.Busy());
            };
            drain();
            const auto count = ready.size();
            submit(500, 1);
            drain();
            stats = pipeline.TakeStats();
            ARMGT_CHECK(ready.size() == count + 1 && !stats.pending && !stats.failed &&
                        !stats.SerialFallbacks() && patches.empty());
        }

        // Distinct SRT pointers can hit the reader reserve without one
        // specialization ever repeating. Only the current draw may go
        // through a family admission, with a cooldown even after a hit.
        for (bool enabled : {false, true}) {
            std::atomic<bool> release{false}, blocked{false};
            std::vector<std::uint32_t> seen;
            auto split = background;
            split.raster = [&](const auto&, const auto& draw, auto&) {
                auto result = raster.front();
                const auto& vs = draw.state.Program(Stage::Vs);
                if (vs.Resources2() == 501) {
                    seen.push_back(vs.UserData()[0]);
                    result.vertex.program.user_registers = {{0, 0xffffffffu, vs.UserData()[0]}};
                }
                return std::optional{std::move(result)};
            };
            split.raster_prepared = [](const auto& draw, const auto&) {
                return draw.state.Program(Stage::Vs).Resources2() == 501;
            };
            split.warm_raster = [&](const auto&, const auto&) {
                blocked = true;
                for (int i = 0; i < 5000 && !release; ++i) usleep(1000);
            };
            std::vector<MetalVerifiedRasterPrograms> ready;
            std::vector<MetalVerifiedTessellationPrograms> patches;
            bool reading = false;
            static std::atomic<int> ms{0};
            ms = 0;
            const auto time = [] {
                return std::chrono::steady_clock::time_point{std::chrono::milliseconds{ms.load()}};
            };
            MetalAsyncProgramCompiler pipeline{1, split, {}, [&](bool busy) { reading = busy; }, time, false, enabled};
            auto request = draws->front();
            auto& vs = request.state.programs[static_cast<std::size_t>(Stage::Vs)];
            const auto submit = [&](unsigned id, unsigned word) {
                vs.words[3] = id;
                vs.words[4] = word;
                ARMGT_CHECK(pipeline.Defer(request, false));
                for (int i = 0; i < 2000 && reading; ++i) {
                    pipeline.Merge(ready, patches, nullptr);
                    if (reading) usleep(100);
                }
                ARMGT_CHECK(!reading);
            };
            submit(501, 0);
            submit(1, 0);
            for (int i = 0; i < 2000 && !blocked; ++i) usleep(100);
            ARMGT_CHECK(blocked);
            for (unsigned id = 2; id <= 81; ++id) submit(id, 0);
            for (unsigned word = 1; word <= 16; ++word) submit(501, word);
            ms = 31;
            submit(501, 17);
            auto stats = pipeline.TakeStats();
            ARMGT_CHECK(stats.family_admitted == (enabled ? 2 : 0));
            ARMGT_CHECK(stats.pressure_hits == stats.family_admitted && !stats.SerialFallbacks());
            const std::vector<unsigned> expected = enabled ? std::vector<unsigned>{0, 8, 17} : std::vector<unsigned>{0};
            ARMGT_CHECK(seen == expected && ready.size() == seen.size());
            release = true;
            for (int i = 0; i < 2000 && pipeline.Busy(); ++i) {
                pipeline.Merge(ready, patches, nullptr);
                if (pipeline.Busy()) usleep(500);
            }
            ARMGT_CHECK(!pipeline.Busy() && ready.size() == 81 + seen.size());
        }

        // Keep only fully captured raster overflow. A stalled worker must not
        // tie up readers, cause uncapped retention or require a repeat draw.
        {
            std::atomic<bool> release{false}, blocked{false};
            std::atomic<unsigned> reads{0};
            std::vector<std::uint32_t> order;
            const auto code = [](const auto& draw) { return draw.state.Program(Stage::Vs).Resources2(); };
            const MetalShaderWords large{MetalShaderWords::Words(192u << 10)};
            auto split = background;
            split.raster = [&](const auto&, const auto& draw, auto&) {
                ++reads;
                auto result = raster.front();
                result.vertex.program.resources2 = code(draw);
                if (code(draw) == 511) result.vertex.program.spirv = MetalShaderWords::Words(256u << 10);
                if (code(draw) >= 681) result.vertex.program.spirv = large;
                return std::optional{std::move(result)};
            };
            split.raster_prepared = [&](const auto& draw, const auto& programs) {
                ARMGT_CHECK(code(draw) == programs.vertex.program.resources2);
                return code(draw) == 501 || (code(draw) == 120 && release);
            };
            split.warm_raster = [&](const auto& draw, const auto& programs) {
                ARMGT_CHECK(code(draw) == programs.vertex.program.resources2);
                order.push_back(code(draw));
                if (code(draw) == 1 || code(draw) == 600) {
                    blocked = true;
                    for (int i = 0; i < 5000 && !release; ++i) usleep(1000);
                    ARMGT_CHECK(release);
                }
                if (code(draw) == 121) throw std::runtime_error("simulated failure");
            };
            std::vector<MetalVerifiedRasterPrograms> ready;
            std::vector<MetalVerifiedTessellationPrograms> patches;
            bool reading = false;
            const auto time = [] {
                return std::chrono::steady_clock::time_point{std::chrono::milliseconds{1000}};
            };
            MetalAsyncProgramCompiler pipeline{1, split, {}, [&](bool busy) { reading = busy; }, time, true};
            auto request = draws->front();
            auto& vs = request.state.programs[static_cast<std::size_t>(Stage::Vs)];
            const auto collect = [&](auto waiting) {
                for (int i = 0; i < 2000 && waiting(); ++i) {
                    pipeline.Merge(ready, patches, nullptr);
                    if (waiting()) usleep(100);
                }
                ARMGT_CHECK(!waiting());
            };
            const auto submit = [&](unsigned id, unsigned times = 4) {
                vs.words[3] = id;
                for (unsigned i = 0; i < times; ++i) ARMGT_CHECK(pipeline.Defer(request, false));
                collect([&] { return reading; });
            };
            submit(1);
            collect([&] { return !blocked; });
            for (unsigned i = 2; i <= 81; ++i) submit(i);
            submit(511); // Single-job size limit.
            for (unsigned i = 82; i <= 145; ++i) submit(i);
            submit(146); // Job count limit.
            submit(501); // Already prepared. The reader can still publish immediately.
            auto stats = pipeline.TakeStats();
            ARMGT_CHECK(!reading && stats.pending == 145 && stats.retained_pending == 64);
            ARMGT_CHECK(stats.retained_bytes && stats.retained_bytes <= (16u << 20));
            ARMGT_CHECK(stats.pressure_retries == 2 && stats.pressure_hits == 1 && ready.size() == 1);
            const auto before = reads.load();
            submit(145, 32); // Prioritize an already captured, still visible job.
            ARMGT_CHECK(reads == before);
            release = true;
            collect([&] { return pipeline.Busy(); });
            stats = pipeline.TakeStats();
            ARMGT_CHECK(stats.retained_merged == 64 && !stats.retained_pending && !stats.retained_bytes);
            ARMGT_CHECK(stats.ready_siblings == 1 && stats.failed == 1 && !stats.SerialFallbacks());
            ARMGT_CHECK(reads == before && ready.size() == 145 && order.size() == 144 && order[1] == 145);
            for (unsigned i = 1; i <= 145; ++i) ARMGT_CHECK(std::ranges::count(order, i) == (i != 120));
            vs.words[3] = 121;
            ARMGT_CHECK(!pipeline.Defer(request, false) && pipeline.TakeStats().serial_failed == 1);

            // Charging shared code in full should hit the byte limit before the
            // queued-job cap. A second burst can use the released budget again.
            blocked = false;
            release = false;
            submit(600);
            collect([&] { return !blocked; });
            for (unsigned i = 601; i <= 704; ++i) submit(i);
            stats = pipeline.TakeStats();
            const auto kept = stats.retained_pending;
            ARMGT_CHECK(kept >= 16 && kept < 24 && kept + stats.pressure_retries == 24);
            ARMGT_CHECK(stats.retained_bytes <= (16u << 20) && stats.retained_bytes >= (15u << 20));
            release = true;
            collect([&] { return pipeline.Busy(); });
            stats = pipeline.TakeStats();
            ARMGT_CHECK(stats.retained_merged == kept && !stats.retained_pending && !stats.retained_bytes);
            ARMGT_CHECK(!stats.SerialFallbacks() && !stats.failed && !reading && patches.empty());
        }

        // A pipeline finishes after other specializations have queued. The
        // matching one should merge before an unrelated build unblocks. A
        // different target and a failed lookup must still use the warm path.
        {
            std::atomic<bool> first_started{false}, release_first{false}, release_other{false}, prepared{false};
            std::atomic<unsigned> queries{0}, extra_builds{0}, redundant{0};
            auto split = background;
            split.raster = [&](const auto&, const auto&, auto&) { return std::optional{raster.front()}; };
            const auto code = [](const auto& draw) { return draw.state.Program(Stage::Vs).Resources2(); };
            split.raster_prepared = [&](const auto& draw, const auto&) {
                const bool ready = prepared.load();
                ++queries;
                if (ready && code(draw) == 74) throw std::runtime_error("cache lookup failed");
                return ready && code(draw) == 72;
            };
            split.warm_raster = [&](const auto& draw, const auto&) {
                if (code(draw) == 71) {
                    first_started = true;
                    for (int i = 0; i < 4000 && !release_first; ++i) usleep(1000);
                    prepared = true;
                } else {
                    if (code(draw) == 72) ++redundant;
                    ++extra_builds;
                    for (int i = 0; i < 4000 && !release_other; ++i) usleep(1000);
                }
            };
            std::vector<MetalVerifiedRasterPrograms> results;
            std::vector<MetalVerifiedTessellationPrograms> patches;
            bool reading = false;
            MetalAsyncProgramCompiler pipeline{1, split, {}, [&](bool busy) { reading = busy; }};
            const auto enqueue = [&](unsigned id, unsigned draws_needed) {
                auto input = draws->front();
                input.state.programs[static_cast<std::size_t>(Stage::Vs)].words[3] = id;
                for (unsigned i = 0; i < draws_needed; ++i) ARMGT_CHECK(pipeline.Defer(input, false));
            };
            enqueue(71, 1);
            for (int i = 0; i < 2000 && !first_started; ++i) usleep(1000);
            ARMGT_CHECK(first_started);
            enqueue(72, 1);
            enqueue(73, 24);
            enqueue(74, 1);
            for (int i = 0; i < 2000 && reading; ++i) {
                pipeline.Merge(results, patches, nullptr);
                if (reading) usleep(1000);
            }
            ARMGT_CHECK(!reading && queries == 4);
            release_first = true;
            for (int i = 0; i < 2000 && !extra_builds; ++i) usleep(1000);
            pipeline.Merge(results, patches, nullptr);
            const bool early = extra_builds == 1 && results.size() == 2 && pipeline.Busy();
            release_other = true;
            for (int i = 0; i < 2000 && pipeline.Busy(); ++i) {
                pipeline.Merge(results, patches, nullptr);
                if (pipeline.Busy()) usleep(1000);
            }
            const auto stats = pipeline.TakeStats();
            ARMGT_CHECK(early && extra_builds == 2 && redundant == 0 && results.size() == 4 && patches.empty());
            ARMGT_CHECK(!pipeline.Busy() && stats.ready_siblings == 1 && stats.pending_misses == 23 &&
                        stats.built == 4 && !stats.failed && !stats.SerialFallbacks());
        }

        // Loading helpers can consume immutable jobs while all four normal
        // Metal workers are busy. At countdown they must stop taking new work.
        {
            std::atomic<bool> loading{true};
            std::atomic<unsigned> entered{0}, finished{0}, release{0};
            auto split = background;
            split.race_loading = [&] { return loading.load(); };
            split.raster = [&](const auto&, const auto&, auto&) { return std::optional{raster.front()}; };
            split.warm_raster = [&](const auto&, const auto&) {
                const auto ticket = ++entered;
                for (int i = 0; i < 5000 && release < ticket; ++i) usleep(1000);
                ++finished;
            };
            MetalAsyncProgramCompiler pipeline{4, split, {}};
            std::vector<MetalVerifiedRasterPrograms> results;
            std::vector<MetalVerifiedTessellationPrograms> patches;
            auto request = draws->front();
            auto enqueue = [&](unsigned first) {
                for (unsigned i = first; i < first + 6; ++i) {
                    request.state.programs[static_cast<std::size_t>(Stage::Vs)].words[3] = i;
                    ARMGT_CHECK(pipeline.Defer(request, false));
                }
            };
            auto drain = [&] {
                for (int i = 0; i < 2000 && pipeline.Busy(); ++i) {
                    pipeline.Merge(results, patches, nullptr);
                    if (pipeline.Busy()) usleep(1000);
                }
                ARMGT_CHECK(!pipeline.Busy());
            };
            enqueue(30);
            for (int i = 0; i < 2000 && entered < 6; ++i) usleep(1000);
            ARMGT_CHECK(entered == 6 && finished == 0);
            loading = false;
            release = 6;
            drain();
            enqueue(40);
            for (int i = 0; i < 2000 && entered < 10; ++i) usleep(1000);
            ARMGT_CHECK(entered == 10 && finished == 6);
            release = 12;
            drain();
            ARMGT_CHECK(results.size() == 12 && finished == 12 && patches.empty());
        }

        // Keep the single reader occupied so requests cannot race a free slot.
        const auto reader_order = [&](auto submit) {
            std::atomic<bool> release{false}, reading{false};
            std::vector<std::uint32_t> order;
            auto delayed = background;
            delayed.patch = [&](const GuestMemoryMap& map, const MetalGuestDraw& draw, std::string& err) {
                order.push_back(draw.state.Program(Stage::Hs).Resources2());
                reading = true;
                while (!release) usleep(1000);
                return from_variants(map, draw, err);
            };
            // This measures reader priority at equal age. A descheduled test
            // worker must not simulate an ageing or expired guest descriptor.
            MetalAsyncProgramCompiler pipeline{1, delayed, {}, {}, [] {
                return std::chrono::steady_clock::time_point{};
            }};
            ARMGT_CHECK(pipeline.Defer(patch, false));
            for (int i = 0; i < 2000 && !reading; ++i) usleep(1000);
            ARMGT_CHECK(reading);
            const auto enqueue = [&](std::uint32_t id, unsigned draws) {
                auto input = other;
                input.state.programs[static_cast<std::size_t>(Stage::Hs)].words[3] = id;
                for (unsigned i = 0; i < draws; ++i) ARMGT_CHECK(pipeline.Defer(input, false));
            };
            submit(enqueue);
            release = true;
            std::vector<MetalVerifiedTessellationPrograms> warmed;
            for (int i = 0; i < 2000 && pipeline.Busy(); ++i) {
                pipeline.Merge(raster, warmed, nullptr);
                if (pipeline.Busy()) usleep(1000);
            }
            ARMGT_CHECK(!pipeline.Busy() && warmed.size() == order.size());
            const auto stats = pipeline.TakeStats();
            ARMGT_CHECK(!stats.SerialFallbacks() && stats.enqueued == order.size());
            return order;
        };

        // Prefer newer draws on a tie and take the newest every fourth turn.
        {
            const auto order = reader_order([](auto enqueue) {
                enqueue(7, 32);
                enqueue(8, 8);
                enqueue(9, 8);
                enqueue(10, 1);
            });
            ARMGT_CHECK(order.size() == 5 && order[1] == 7 && order[2] == 9 && order[3] == 10 && order[4] == 8);
        }

        // A burst of one-off materials must not crowd out a surface that
        // starts missing after the queue fills. The reader is still blocked.
        {
            const auto order = reader_order([](auto enqueue) {
                for (unsigned i = 100; i < 260; ++i) enqueue(i, 1);
                enqueue(42, 16);
                enqueue(99, 1);
            });
            ARMGT_CHECK(order.size() >= 2 && order[1] == 42);
            ARMGT_CHECK(order.size() <= 97 && std::ranges::count(order, 42u) == 1);
        }

        // While a library build is blocked, repeatedly requested materials
        // should warm before one-off jobs. The reader still runs independently.
        {
            std::atomic<bool> release{false}, warming{false};
            std::vector<std::uint32_t> order;
            auto split = background;
            split.warm_patch = [&](const MetalGuestDraw& draw, const MetalVerifiedTessellationPrograms&) {
                order.push_back(draw.state.Program(Stage::Hs).Resources2());
                warming = true;
                while (!release) usleep(1000);
            };
            worker_calls = 0;
            MetalAsyncProgramCompiler pipeline{1, split, {}};
            ARMGT_CHECK(pipeline.Defer(patch, false));
            for (int i = 0; i < 2000 && !warming; ++i) usleep(1000);
            ARMGT_CHECK(warming);
            const auto enqueue = [&](std::uint32_t id, unsigned expected_reads, unsigned draws) {
                auto input = other;
                input.state.programs[static_cast<std::size_t>(Stage::Hs)].words[3] = id;
                for (unsigned i = 0; i < draws; ++i) ARMGT_CHECK(pipeline.Defer(input, false));
                for (int i = 0; i < 2000 && worker_calls < expected_reads; ++i) usleep(1000);
                ARMGT_CHECK(worker_calls == expected_reads);
            };
            enqueue(7, 2, 1);
            enqueue(8, 3, 32);
            enqueue(9, 4, 1); // The single reader has handed both previous jobs to Metal.
            release = true;
            std::vector<MetalVerifiedTessellationPrograms> warmed;
            for (int i = 0; i < 2000 && pipeline.Busy(); ++i) {
                pipeline.Merge(raster, warmed, nullptr);
                if (pipeline.Busy()) usleep(1000);
            }
            ARMGT_CHECK(warmed.size() == 4 && !pipeline.Busy());
            ARMGT_CHECK(order.size() == 4 && order[1] == 8 && order[2] == 7 && order[3] == 9);
            ARMGT_CHECK(pipeline.TakeStats().enqueued == 4);
        }

        // A new draw can refresh a queued descriptor after the old draw's
        // lifetime. Never let a stale request suppress its live replacement.
        {
            std::atomic<bool> release{false}, blocked{false};
            std::atomic<unsigned> observed{0};
            auto delayed = background;
            delayed.patch = [&](const GuestMemoryMap& map, const MetalGuestDraw& draw, std::string& err) {
                if (!blocked.exchange(true)) {
                    while (!release) usleep(1000);
                } else {
                    observed = draw.first_instance;
                }
                return from_variants(map, draw, err);
            };
            bool reading = false;
            MetalAsyncProgramCompiler pipeline{1, delayed, {}, [&](bool active) { reading = active; }};
            ARMGT_CHECK(pipeline.Defer(patch, false));
            for (int i = 0; i < 2000 && !blocked; ++i) usleep(1000);
            ARMGT_CHECK(blocked);
            std::vector<MetalVerifiedTessellationPrograms> warmed;
            pipeline.Merge(raster, warmed, nullptr);
            ARMGT_CHECK(reading && warmed.empty());
            auto descriptor = other;
            descriptor.first_instance = 3;
            ARMGT_CHECK(pipeline.Defer(descriptor, false));
            usleep(90000);
            descriptor.first_instance = 4;
            ARMGT_CHECK(pipeline.Defer(descriptor, false));
            release = true;
            for (int i = 0; i < 2000 && pipeline.Busy(); ++i) {
                pipeline.Merge(raster, warmed, nullptr);
                if (pipeline.Busy()) usleep(1000);
            }
            ARMGT_CHECK(warmed.size() == 2 && observed == 4 && !pipeline.Busy() && !reading);
            const auto stats = pipeline.TakeStats();
            ARMGT_CHECK(stats.enqueued == 2 && stats.built == 2 && !stats.SerialFallbacks());
        }

        // The first descriptor can expire while queued. Different user data may
        // retry once on the worker, even before specialization registers are known.
        for (const bool recover : {true, false}) {
            auto delayed = background;
            delayed.patch = [&](const GuestMemoryMap&, const MetalGuestDraw& draw, std::string&)
                -> std::optional<MetalVerifiedTessellationPrograms> {
                if (recover && draw.state.Program(Stage::Hs).UserData().front() == 1) return tessellation[1];
                return std::nullopt;
            };
            std::vector<MetalVerifiedTessellationPrograms> restored;
            MetalAsyncProgramCompiler pipeline{1, delayed, {}};
            const auto submit = [&](const MetalGuestDraw& draw) {
                ARMGT_CHECK(pipeline.Defer(draw, false));
                for (int i = 0; i < 2000 && pipeline.Busy(); ++i) {
                    pipeline.Merge(raster, restored, nullptr);
                    if (pipeline.Busy()) usleep(1000);
                }
                ARMGT_CHECK(!pipeline.Busy());
            };
            submit(patch);
            ARMGT_CHECK(restored.empty());
            submit(second_patch);
            if (recover) {
                ARMGT_CHECK(restored.size() == 1);
                const auto valid = SelectMetalGraphicsBatches(fixture.memory, {&second_patch, 1}, {}, restored, error);
                ARMGT_CHECK(valid && valid->size() == 1);
            } else {
                auto third = patch;
                third.state.programs[static_cast<std::size_t>(Stage::Hs)].words[4] = 2;
                ARMGT_CHECK(restored.empty() && !pipeline.Defer(third, false));
            }
            const auto result = pipeline.TakeStats();
            ARMGT_CHECK(result.enqueued == 2 && result.failed == (recover ? 1 : 2) &&
                        result.built == (recover ? 1 : 0) && result.serial_failed == (recover ? 0 : 1));
        }

        // Retrying the same failed inputs falls back immediately.
        std::vector<MetalVerifiedTessellationPrograms> failing_cache;
        auto failing_background = background;
        failing_background.patch = [](const GuestMemoryMap&, const MetalGuestDraw&, std::string&) {
            return std::optional<MetalVerifiedTessellationPrograms>{};
        };
        MetalAsyncProgramCompiler failing{1, failing_background, [](bool) {}};
        MetalGraphicsProgramCompilers with_failing = parallel;
        with_failing.async = &failing;
        const std::array single{patch};
        ARMGT_CHECK(ResolveMetalGraphicsBatches(fixture.memory, single, raster, failing_cache, with_failing, error)->empty());
        std::optional<std::vector<MetalGraphicsBatch>> fallback;
        for (int spin = 0; spin < 2000 && (!fallback || fallback->empty()); ++spin) {
            fallback = ResolveMetalGraphicsBatches(fixture.memory, single, raster, failing_cache, with_failing, error);
            ARMGT_CHECK(fallback);
            if (fallback->empty()) usleep(1000);
        }
        ARMGT_CHECK(fallback && fallback->size() == 1 && compile_count == serial_before + 1 &&
                    failing.TakeStats().failed == 1);
        // One shader specialized on a user-data register: once the first build reveals the
        // register, each specialization gets its own background build (no serial fallback).
        auto specialized = tessellation;
        for (std::uint32_t i = 0; i < specialized.size(); ++i) {
            specialized[i].hull.program.user_registers = {{0, 0xffffffffu, i}};
        }
        auto spec_background = background;
        spec_background.patch = [&](const GuestMemoryMap&, const MetalGuestDraw& draw, std::string&) {
            return std::optional{specialized[draw.state.Program(Stage::Hs).UserData().front()]};
        };
        MetalAsyncProgramCompiler spec_async{2, spec_background, [](bool) {}};
        MetalGraphicsProgramCompilers with_spec = parallel;
        with_spec.async = &spec_async;
        std::vector<MetalVerifiedTessellationPrograms> spec_cache;
        std::optional<std::vector<MetalGraphicsBatch>> spec_ready;
        for (int spin = 0; spin < 4000 && (!spec_ready || spec_ready->size() != 3); ++spin) {
            spec_ready = ResolveMetalGraphicsBatches(fixture.memory, same_code, raster, spec_cache, with_spec, error);
            ARMGT_CHECK(spec_ready);
            if (spec_ready->size() != 3) usleep(1000);
        }
        const auto spec_stats = spec_async.TakeStats();
        ARMGT_CHECK(spec_ready && spec_ready->size() == 3 && spec_cache.size() == 2 &&
                    spec_stats.enqueued == 2 && spec_stats.SerialFallbacks() == 0);
        ARMGT_CHECK((*spec_ready)[0].shader_set == (*spec_ready)[2].shader_set &&
                    (*spec_ready)[0].shader_set != (*spec_ready)[1].shader_set);

        // A new material should not have to wait for the first Metal build
        // with the same code. Repeating the original must share that job.
        {
            std::atomic<bool> release{false};
            std::atomic<unsigned> entered{0}, reads{0};
            auto split = spec_background;
            split.patch = [&](const GuestMemoryMap&, const MetalGuestDraw& draw, std::string&) {
                ++reads;
                return std::optional{specialized[draw.state.Program(Stage::Hs).UserData().front()]};
            };
            split.warm_patch = [&](const MetalGuestDraw& draw, const auto&) {
                ++entered;
                if (draw.state.Program(Stage::Hs).UserData().front() == 0) {
                    for (int i = 0; i < 5000 && !release; ++i) usleep(1000);
                }
            };
            MetalAsyncProgramCompiler pipeline{2, split, {}};
            std::vector<MetalVerifiedTessellationPrograms> ready;
            ARMGT_CHECK(pipeline.Defer(patch, false));
            for (int i = 0; i < 2000 && !entered; ++i) usleep(1000);
            pipeline.Merge(raster, ready, nullptr);
            ARMGT_CHECK(entered == 1 && ready.empty());
            for (int i = 0; i < 10; ++i) {
                ARMGT_CHECK(pipeline.Defer(patch, false));
                ARMGT_CHECK(pipeline.Defer(second_patch, false));
            }
            for (int i = 0; i < 2000 && ready.empty(); ++i) {
                pipeline.Merge(raster, ready, nullptr);
                if (ready.empty()) usleep(1000);
            }
            ARMGT_CHECK(entered == 2 && reads == 2 && ready.size() == 1 && pipeline.Busy());
            ARMGT_CHECK(ready.front().hull.program.user_registers.front().value == 1);
            ARMGT_CHECK(pipeline.Defer(patch, false));
            release = true;
            for (int i = 0; i < 2000 && pipeline.Busy(); ++i) {
                pipeline.Merge(raster, ready, nullptr);
                if (pipeline.Busy()) usleep(1000);
            }
            const auto stats = pipeline.TakeStats();
            ARMGT_CHECK(!pipeline.Busy() && stats.pending == 0 && reads == 2 && ready.size() == 2);
            ARMGT_CHECK(stats.early_variants == 1 && stats.repeat_requests == 0 &&
                        stats.built == 2 && stats.longest_us > 0 && stats.queue_us >= stats.longest_us);
        }

        // A rotating descriptor can miss a family already at the two-variant
        // discovery limit. Give that family a slot before less-used shaders,
        // but never send the third descriptor to either existing build.
        {
            std::atomic<bool> release{false}, blocked{false};
            std::vector<std::uint32_t> order;
            auto split = spec_background;
            split.patch = [&](const GuestMemoryMap&, const MetalGuestDraw& draw, std::string&) {
                auto result = specialized.front();
                result.hull.program.user_registers[0].value = draw.state.Program(Stage::Hs).UserData().front();
                return std::optional{std::move(result)};
            };
            split.warm_patch = [&](const auto& draw, const auto& programs) {
                order.push_back(programs.hull.program.user_registers.front().value);
                if (order.size() == 1) {
                    blocked = true;
                    for (int i = 0; i < 4000 && !release; ++i) usleep(1000);
                }
            };
            bool reading = false;
            MetalAsyncProgramCompiler pipeline{1, split, {}, [&](bool busy) { reading = busy; }};
            std::vector<MetalVerifiedTessellationPrograms> result;
            const auto collect = [&](auto waiting) {
                for (int i = 0; i < 2000 && waiting(); ++i) {
                    pipeline.Merge(raster, result, nullptr);
                    if (waiting()) usleep(1000);
                }
                ARMGT_CHECK(!waiting());
            };
            ARMGT_CHECK(pipeline.Defer(patch, false));
            collect([&] { return !blocked || reading; });
            auto alternate = patch;
            auto& hs = alternate.state.programs[static_cast<std::size_t>(Stage::Hs)];
            hs.words[3] ^= 16;
            hs.words[4] = 9;
            for (int i = 0; i < 8; ++i) ARMGT_CHECK(pipeline.Defer(alternate, false));
            ARMGT_CHECK(pipeline.Defer(second_patch, false));
            collect([&] { return reading; });
            auto third = patch;
            third.state.programs[static_cast<std::size_t>(Stage::Hs)].words[4] = 2;
            for (int i = 0; i < 64; ++i) ARMGT_CHECK(pipeline.Defer(third, false));
            release = true;
            collect([&] { return pipeline.Busy(); });
            ARMGT_CHECK((order == std::vector<std::uint32_t>{0, 1, 9}));
            ARMGT_CHECK(pipeline.Defer(third, false));
            collect([&] { return pipeline.Busy(); });
            const auto stats = pipeline.TakeStats();
            ARMGT_CHECK(order.size() == 4 && order.back() == 2 && result.size() == 4 &&
                        stats.base_limit_misses == 64 && stats.pending_misses == 7 &&
                        !stats.queue_limit_misses && !stats.SerialFallbacks());
        }

        // A rotating material can keep missing an already captured family
        // without reaching its per-family cap. Fill the warm queue and verify
        // that current demand changes priority only, never descriptor identity.
        {
            std::atomic<bool> release{false}, blocked{false};
            std::vector<std::uint32_t> order;
            auto split = spec_background;
            split.patch = [&](const GuestMemoryMap&, const MetalGuestDraw& draw, std::string&) {
                auto result = specialized.front();
                result.hull.program.user_registers[0].value = draw.state.Program(Stage::Hs).UserData().front();
                return std::optional{std::move(result)};
            };
            split.warm_patch = [&](const auto&, const auto& programs) {
                order.push_back(programs.hull.program.user_registers.front().value);
                if (order.size() == 1) {
                    blocked = true;
                    for (int i = 0; i < 4000 && !release; ++i) usleep(1000);
                }
            };
            bool reading = false;
            const auto time = [] {
                return std::chrono::steady_clock::time_point{std::chrono::milliseconds{1000}};
            };
            MetalAsyncProgramCompiler pipeline{1, split, {}, [&](bool busy) { reading = busy; }, time};
            std::vector<MetalVerifiedTessellationPrograms> results;
            const auto collect = [&](auto waiting) {
                for (int i = 0; i < 2000 && waiting(); ++i) {
                    pipeline.Merge(raster, results, nullptr);
                    if (waiting()) usleep(1000);
                }
                ARMGT_CHECK(!waiting());
            };
            const auto submit = [&](unsigned base, unsigned value) {
                auto input = patch;
                auto& hs = input.state.programs[static_cast<std::size_t>(Stage::Hs)];
                hs.words[3] ^= base;
                hs.words[4] = value;
                ARMGT_CHECK(pipeline.Defer(input, false));
            };
            submit(1, 77);
            collect([&] { return !blocked || reading; });
            submit(0, 0);
            for (unsigned i = 0; i < 8; ++i) submit(2, 9);
            for (unsigned i = 3; i <= 108; ++i) submit(i, 23);
            collect([&] { return reading; });
            const auto fills = pipeline.TakeStats();
            ARMGT_CHECK(fills.pending >= 81 && fills.pending <= 97 && fills.queue_limit_misses);
            for (unsigned i = 100; i < 164; ++i) submit(0, i);
            const auto waits = pipeline.TakeStats();
            ARMGT_CHECK(waits.skipped_draws == 64 && waits.queue_limit_misses == 64);
            ARMGT_CHECK(!waits.pending_misses && !waits.base_limit_misses && !waits.enqueued);
            release = true;
            collect([&] { return pipeline.Busy(); });
            ARMGT_CHECK(order.size() == results.size() && order.size() >= 3 && order[0] == 77);
            ARMGT_CHECK(order[1] == 0u);
            ARMGT_CHECK(std::ranges::count(order, 0u) == 1 && std::ranges::count(order, 9u) == 1);
            ARMGT_CHECK(std::ranges::none_of(order, [](unsigned id) { return id >= 100; }));
            submit(0, 100);
            collect([&] { return pipeline.Busy(); });
            ARMGT_CHECK(order.back() == 100 && order.size() == results.size());
            ARMGT_CHECK(!pipeline.TakeStats().SerialFallbacks());
        }


        // Selective async deferral: non-deferrable draws (e.g. target-initializing / fullscreen)
        // compile synchronously in parallel, while deferrable draws build off-thread and skip
        // cleanly without double-counting.
        std::vector<MetalVerifiedTessellationPrograms> gated_cache;
        MetalAsyncProgramCompiler gated_async{2, background, [](bool) {}};
        MetalGraphicsProgramCompilers with_gated = parallel;
        with_gated.async = &gated_async;
        with_gated.async_can_defer = [](std::size_t draw_index) { return draw_index == 1; };
        const auto gated_first = ResolveMetalGraphicsBatches(fixture.memory, mixed, raster, gated_cache, with_gated, error);
        ARMGT_CHECK(gated_first && gated_first->size() == 2 && gated_cache.size() == 1 &&
                    (*gated_first)[0].first_draw == 0 && (*gated_first)[1].first_draw == 2);
        std::optional<std::vector<MetalGraphicsBatch>> gated_ready;
        for (int spin = 0; spin < 2000 && (!gated_ready || gated_ready->size() != 3); ++spin) {
            gated_ready = ResolveMetalGraphicsBatches(fixture.memory, mixed, raster, gated_cache, with_gated, error);
            ARMGT_CHECK(gated_ready);
            if (gated_ready->size() != 3) usleep(1000);
        }
        const auto gated_stats = gated_async.TakeStats();
        ARMGT_CHECK(gated_ready && gated_ready->size() == 3 && gated_cache.size() == 2 && !gated_async.Busy() &&
                    gated_stats.enqueued == 1 && gated_stats.built == 1 && gated_stats.SerialFallbacks() == 0);

        compile_count = serial_before; // Later checks count from the earlier serial compiles.
    }

    auto missing = patch;
    missing.state.programs[static_cast<std::size_t>(Stage::Hs)].words[4] = 2;
    ARMGT_CHECK(!ResolveMetalGraphicsBatches(fixture.memory, {&missing, 1}, raster, cached, compilers, error) &&
                compile_count == 3 && cached.size() == 2 && error.find("missing runtime data") != std::string::npos);
    const MetalPatchProgramCompiler change_shader = [&](const GuestMemoryMap&, const MetalGuestDraw&,
                                                         std::string&) {
        auto profile = tessellation.front();
        profile.hull.program.matches_specialization = {};
        profile.hull.program.user_registers.push_back({0, 0xffffffffu, 2});
        write_program(vs, ps_b_code);
        return profile;
    };
    ARMGT_CHECK(!ResolveMetalGraphicsBatches(fixture.memory, {&missing, 1}, raster, cached,
                                           {{}, change_shader}, error) &&
                cached.size() == 2 && error.find("do not match") != std::string::npos);
    write_program(vs, vs_code);
    cached.push_back(tessellation.front());
    ARMGT_CHECK(!ResolveMetalGraphicsBatches(fixture.memory, repeated, raster, cached, compilers, error) &&
                compile_count == 3 && error.find("Ambiguous") != std::string::npos);

    auto different_target = patch;
    different_target.state.color.base = 1;
    const std::array color_passes{patch, different_target};
    const auto color_batches = SelectMetalGraphicsBatches(fixture.memory, color_passes, {}, tessellation, error);
    ARMGT_CHECK(color_batches && color_batches->size() == 2);
    ARMGT_CHECK((*color_batches)[0].shader_set == 0 && (*color_batches)[1].shader_set == 0);

    write_program(ps_b, ps_a_code); // The earlier submission's snapshot must have expired.
    ARMGT_CHECK(!SelectMetalGraphicsBatches(fixture.memory, *draws, raster, {}, error) &&
                error.find("draw 3") != std::string::npos);
    write_program(ps_b, ps_b_code);
    fixture.memory.MarkGpuWritten(ps_b, sizeof(ps_b_code));
    ARMGT_CHECK(!SelectMetalGraphicsBatches(fixture.memory, *draws, raster, {}, error) &&
                error.find("draw 3") != std::string::npos);
}

void TestLinearBufferDescriptors() {
    constexpr std::array words{0x01004000u, (32u << 16) | 0x72u, 12u, 0x00123456u};
    const auto buffer = armgt::DecodeMetalGuestShaderBuffer(words);
    ARMGT_CHECK(buffer && buffer->address == 0x7201004000ull && buffer->stride == 32 &&
                buffer->byte_size == 384 && buffer->control_word == words[3]);
    auto raw = words;
    raw[1] = 0x72u;
    ARMGT_CHECK(armgt::DecodeMetalGuestShaderBuffer(raw)->byte_size == 12);
    auto invalid = words;
    invalid[1] |= 1u << 31;
    ARMGT_CHECK(!armgt::DecodeMetalGuestShaderBuffer(invalid));
    invalid = words;
    invalid[3] |= 1u << 23;
    ARMGT_CHECK(!armgt::DecodeMetalGuestShaderBuffer(invalid));
    invalid = words;
    invalid[2] = std::numeric_limits<std::uint32_t>::max();
    ARMGT_CHECK(!armgt::DecodeMetalGuestShaderBuffer(invalid));
    invalid = words;
    invalid[0] = 0xfffffff0u;
    invalid[1] = (32u << 16) | 0xffu;
    ARMGT_CHECK(!armgt::DecodeMetalGuestShaderBuffer(invalid));
}

void TestBufferRecipeBounds() {
    using namespace armgt;
    constexpr auto address_limit = std::uint64_t{1} << 40;
    constexpr auto record_limit = std::numeric_limits<std::uint32_t>::max();
    MetalGuestShaderBuffer buffer{address_limit - 16, 16, 16, 0};
    MetalVerifiedShaderBuffer source{
        .descriptor_dword = 1,
        .stride = 16,
    };
    const MetalGuestGraphicsProgram program{};
    constexpr std::array words{0u, static_cast<std::uint32_t>(kBase),
                               (16u << 16) | std::uint32_t{kBase >> 32}, 1u, 0u};
    const auto direct = ResolveMetalGuestShaderBuffer(source, program, words);
    ARMGT_CHECK(direct && direct->address == kBase);
    ARMGT_CHECK(!ResolveMetalGuestShaderBuffer(source, program, std::span{words}.first<4>()));
    ARMGT_CHECK(!ResolveMetalGuestShaderBuffer(source, program, std::span{words}.first<3>()));

    source.resolve = [&](const MetalGuestGraphicsProgram&, std::span<const std::uint32_t>, const GuestMemoryMap*) {
        return buffer;
    };
    const auto bounded = ResolveMetalGuestShaderBuffer(source, program, {});
    ARMGT_CHECK(bounded && bounded->address == address_limit - 16 && bounded->byte_size == 16);
    const std::array invalid{
        MetalGuestShaderBuffer{0, 16, 16, 0},
        MetalGuestShaderBuffer{address_limit, 16, 16, 0},
        MetalGuestShaderBuffer{address_limit - 16, 32, 16, 0},
        MetalGuestShaderBuffer{kBase, 0, 16, 0},
        MetalGuestShaderBuffer{kBase, 15, 16, 0},
        MetalGuestShaderBuffer{kBase, std::uint64_t{record_limit} * 16, 16, 0},
        MetalGuestShaderBuffer{kBase, 16, 8, 0},
        MetalGuestShaderBuffer{kBase, 16, 16, 1},
    };
    for (const auto& unsupported : invalid) {
        buffer = unsupported;
        ARMGT_CHECK(!ResolveMetalGuestShaderBuffer(source, program, words));
    }
}

void TestTessellationStageInputs() {
    using namespace armgt;
    using Kind = MetalTessellationResourceKind;
    ShaderMemory fixture;
    fixture.Map(0, kBase, kPage);
    constexpr auto table = kBase + 0x100u;
    constexpr auto guest_buffer = kBase + 0x200u;
    constexpr std::array table_words{
        static_cast<std::uint32_t>(guest_buffer), (16u << 16) | std::uint32_t{guest_buffer >> 32},
        3u, 0u, 0xabcdef12u,
    };
    fixture.WriteCode(table, table_words);

    MetalGuestGraphicsProgram program{};
    program.words[4] = static_cast<std::uint32_t>(table);
    program.words[5] = table >> 32;
    constexpr auto identity_swizzle = 4u | (5u << 3) | (6u << 6) | (7u << 9);
    constexpr std::array image{
        static_cast<std::uint32_t>(guest_buffer >> 8), 10u << 20, 3u | (2u << 14),
        identity_swizzle | (8u << 20) | (9u << 28), 0u, 0u, 0u, 0u,
    };
    std::ranges::copy(image, program.words.begin() + 12);
    const MetalGuestViewport viewport{.control = 0x9, .xscale = -2.0f, .xoffset = 3.0f,
                                      .yscale = -4.0f, .yoffset = 5.0f};
    MetalVerifiedShaderStage stage{};
    stage.bind_shadgt_aux_data = true;
    stage.buffers.push_back({1, 4, 16, 16, 0, 36});
    stage.images.push_back({1, 8, 8, MetalGuestTextureFormat::Rgba8Unorm,
                            MetalGuestTextureType::Texture2D, 35, true});
    stage.samplers.push_back({1, 9, std::array{0u, 0u, (1u << 20) | (1u << 22), 0u}, false});
    stage.srt = MetalVerifiedShaderSrt{
        .flat_buffer = MetalVerifiedShaderSrt::Binding{1, 7, 3},
        .dword_count = 21,
        .refresh = [](const GuestMemoryMap& memory, std::span<const std::uint32_t, 16> ud,
                      std::span<std::uint32_t> output, std::string& error) {
            std::ranges::copy(ud, output.begin());
            const auto address = (std::uint64_t{ud[1]} << 32) | ud[0];
            const auto leaves = output.subspan(ud.size());
            bool gpu_written = false;
            if (!memory.ReadNonFaulting(address, leaves.data(), leaves.size_bytes(), &gpu_written) ||
                gpu_written) {
                error = "unavailable guest leaves";
                return false;
            }
            return true;
        },
    };
    const std::array bindings{
        MetalTessellationBinding{Kind::PushConstants, 0, 0, 0, {}, 1, true},
        MetalTessellationBinding{Kind::StorageBuffer, 1, 4, 1, {}, 1},
        MetalTessellationBinding{Kind::StorageBuffer, 1, 7, 2, {}, 1},
        MetalTessellationBinding{Kind::StorageBuffer, 1, 4, 3, {}, 1},
        MetalTessellationBinding{Kind::Texture, 1, 8, 0, {}, 1},
        MetalTessellationBinding{Kind::Sampler, 1, 9, 0, {}, 1},
    };
    std::string error;
    const auto prepare = [&] {
        return PrepareMetalShaderStageInputs(fixture.memory, program, stage, viewport,
                                                  bindings, error);
    };
    const auto inputs = prepare();
    ARMGT_CHECK(inputs && error.empty() && inputs->guest_buffers.size() == 1);
    ARMGT_CHECK(inputs->guest_buffers[0].address == guest_buffer &&
                inputs->guest_buffers[0].byte_size == 48);
    ARMGT_CHECK(inputs->bindings.size() == 6 && std::get<std::size_t>(inputs->bindings[1]) == 0 &&
                std::get<std::size_t>(inputs->bindings[3]) == 0);
    ARMGT_CHECK(std::holds_alternative<MetalShaderStageInputs::AuxData>(inputs->bindings[0]) &&
                std::holds_alternative<MetalShaderStageInputs::FlatBuffer>(inputs->bindings[2]));
    ARMGT_CHECK(inputs->flat_words[20] == 0xabcdef12u);
    const auto& aux = inputs->aux;
    ARMGT_CHECK(aux.xscale == -2.0f && aux.xoffset == 0.0f && aux.yscale == 1.0f && aux.yoffset == 5.0f);
    ARMGT_CHECK(aux.valid_buffers[0] == (1u << 3) && aux.valid_buffers[1] == (1u << 4));
    ARMGT_CHECK(aux.valid_images[0] == 0 && aux.valid_images[1] == (1u << 3));
    const auto& texture = *inputs->GetTexture(inputs->bindings[4]);
    ARMGT_CHECK(texture.address == guest_buffer && texture.mips[0].pitch_blocks == 64 &&
                texture.GuestReadBytes() == 768);
    const auto& sampler = std::get<MetalGuestSampler>(inputs->bindings[5]);
    ARMGT_CHECK(sampler.min_linear && !sampler.depth_compare);
    ARMGT_CHECK(std::ranges::all_of(aux.buffer_offsets, [](auto offset) { return offset == 0; }));

    fixture.WriteCode(table + 4 * sizeof(std::uint32_t), std::array{0x1234u});
    const auto changed = prepare();
    ARMGT_CHECK(changed && changed->flat_words[20] == 0x1234u && inputs->flat_words[20] == 0xabcdef12u);
    fixture.memory.MarkGpuWritten(table, sizeof(table_words));
    ARMGT_CHECK(!prepare() && error.find("unavailable guest leaves") != std::string::npos);
    fixture.memory.ClearGpuWritten(table, sizeof(table_words));

    // Blue Moon Bay supplies these words in an inactive fragment texture slot.
    constexpr std::array unreachable_image{
        0xc30baa30u, 0x403972e1u, 0xc35360ebu, 0xbd9d89eeu, 0x3f5dbb16u, 0u, 0x3effe6e9u, 0u,
    };
    std::ranges::copy(unreachable_image, program.words.begin() + 12);
    const auto unreachable = prepare();
    ARMGT_CHECK(unreachable && unreachable->aux.valid_images[1] == 0 &&
                unreachable->GetTexture(unreachable->bindings[4])->address == 0);
    std::ranges::copy(image, program.words.begin() + 12);
    program.words[13] |= 1u; // First address bit above Liverpool's 40-bit aperture.
    stage.images.front().allow_null = false;
    ARMGT_CHECK(!prepare());
    stage.images.front().allow_null = true;
    std::ranges::copy(image, program.words.begin() + 12);

    // An addressable Blue Moon Bay T# describes a 1 by 15873 cube face.
    constexpr std::array nonsquare_cube{0xbf845dc6u, 0x40a00000u, 0xbf800000u, 0xbf800000u,
                                         0u, 0x3f851d88u, 0xbf807b2eu, 0xbf7455beu};
    std::ranges::copy(nonsquare_cube, program.words.begin() + 12);
    stage.images.front().type = MetalGuestTextureType::Texture2DArray;
    const auto cube = prepare();
    ARMGT_CHECK(cube && cube->aux.valid_images[1] == 0 &&
                cube->GetTexture(cube->bindings[4])->type == MetalGuestTextureType::Texture2DArray &&
                cube->GetTexture(cube->bindings[4])->address == 0);
    stage.images.front().allow_null = false;
    ARMGT_CHECK(!prepare());
    stage.images.front().allow_null = true;
    program.words[14] = 0; // A square face still needs a supported layout.
    ARMGT_CHECK(!prepare());

    // An inactive Spa slot had square faces and a nonzero base, but
    // described 5,825 cubes. A one-face view still needs all the backing.
    constexpr std::array oversized_cube{
        0x399d4952u, 0x1c600000u, 0x700fc03fu, 0xb4d003acu,
        0xbe93f6c0u, 0x3f0c29d1u, 0x3f490a22u, 0x3811f098u,
    };
    std::ranges::copy(oversized_cube, program.words.begin() + 12);
    stage.images.front().format = MetalGuestTextureFormat::R8Unorm;
    const auto absent_cube = prepare();
    ARMGT_CHECK(absent_cube && !absent_cube->aux.valid_images[1] &&
                absent_cube->GetTexture(absent_cube->bindings[4])->address == 0);
    program.words[17] = 0;
    for (bool convert : {false, true}) {
        stage.images.front().convert_cube_to_2d_array = convert;
        for (auto cubes : {342u, 1366u, 8192u}) {
            program.words[16] = (63u << 13) | (cubes - 1u);
            const auto invalid = prepare();
            ARMGT_CHECK(invalid && !invalid->aux.valid_images[1]);
            stage.images.front().allow_null = false;
            ARMGT_CHECK(!prepare());
            stage.images.front().allow_null = true;
        }
        program.words[16] = (63u << 13) | 340u;
        ARMGT_CHECK(!prepare()); // 341 cubes fit. Report the incompatible format.
    }
    stage.images.front().convert_cube_to_2d_array = false;
    stage.images.front().format = MetalGuestTextureFormat::Rgba8Unorm;
    stage.images.front().type = MetalGuestTextureType::Texture2D;
    std::ranges::copy(image, program.words.begin() + 12);

    // Inactive Suzuka descriptors have impossible mip, face or layer intervals.
    constexpr std::array suzuka_views{
        std::array{1u, 0x1c600000u, 0x700fc03fu, 0xb4d003acu, 0xc662c200u, 0xc0080u, 0xf0u, 0x20027204u},
        std::array{0x800a0000u, 0xdc500000u, 0x703f0000u, 0x92e80000u, 0x1f0000u, 0u, 1u, 2u},
        std::array{8u, 0x807ab440u, 0u, 0xc0027600u, 0xau, 0x2c0000u, 0u, 0xc0026900u},
        std::array{0x80058000u, 0x1c400000u, 0x710dc77fu, 0xc0055000u, 0x60000000u, 0x7ad4f000u, 0x80u, 0x3022cu},
    };
    for (const auto& view : suzuka_views) {
        std::ranges::copy(view, program.words.begin() + 12);
        stage.images.front().type = (view[3] >> 28) == 9 ? MetalGuestTextureType::Texture2D
                                                        : MetalGuestTextureType::Texture2DArray;
        const auto absent_view = prepare();
        ARMGT_CHECK(absent_view && absent_view->aux.valid_images[1] == 0 &&
                    absent_view->GetTexture(absent_view->bindings[4])->address == 0);
        stage.images.front().allow_null = false;
        ARMGT_CHECK(!prepare());
        stage.images.front().allow_null = true;
    }
    stage.images.front().type = MetalGuestTextureType::Texture2D;
    std::ranges::copy(image, program.words.begin() + 12);

    // In a Blue Moon Bay material an unused 1D slot still has a valid
    // type bit but describes 16,383 texels in a pitch of only 10,240.
    constexpr std::array short_pitch{
        0x3f800000u, 0x32800000u, 0xb1fffffeu, 0x80000000u, 0x24fffffeu, 0x3f800000u, 0xb27ffffeu, 0u,
    };
    std::ranges::copy(short_pitch, program.words.begin() + 12);
    const auto inactive_view = prepare();
    ARMGT_CHECK(inactive_view && !inactive_view->aux.valid_images[1] &&
                inactive_view->GetTexture(inactive_view->bindings[4])->address == 0);
    stage.images.front().allow_null = false;
    ARMGT_CHECK(!prepare());
    stage.images.front().allow_null = true;
    program.words[16] = (16383u - 1) << 13;
    ARMGT_CHECK(!prepare()); // A legal pitch cannot hide an unsupported format.
    program.words[16] = 0;
    ARMGT_CHECK(!prepare()); // An implicit pitch uses the width.
    std::ranges::copy(image, program.words.begin() + 12);

    // A race supplies an inactive 1D array with 7,953 layers padded to
    // 8,192 and an unsupported tile mode. View selection cannot reduce
    // the layer count required by the original backing.
    constexpr std::array oversized_array{
        0x44fb37cfu, 0x4268f400u, 0xc3444e19u, 0xc34b804fu,
        0x45185f10u, 0x42726805u, 0xc33370beu, 0xc3569342u,
    };
    std::ranges::copy(oversized_array, program.words.begin() + 12);
    const auto prior_format = stage.images.front().format;
    stage.images.front().format = MetalGuestTextureFormat::Bc3Unorm;
    const auto absent_array = prepare();
    ARMGT_CHECK(absent_array && !absent_array->aux.valid_images[1] &&
                absent_array->GetTexture(absent_array->bindings[4])->address == 0);
    stage.images.front().allow_null = false;
    ARMGT_CHECK(!prepare());
    stage.images.front().allow_null = true;
    program.words[17] = 0;
    for (auto type : {12u, 13u}) {
        program.words[15] = (oversized_array[3] & 0x0fffffffu) | (type << 28);
        program.words[16] = (oversized_array[4] & ~0x1fffu) | 2048u;
        const auto over_limit = prepare();
        ARMGT_CHECK(over_limit && !over_limit->aux.valid_images[1]);
        program.words[16] = (oversized_array[4] & ~0x1fffu) | 2047u;
        ARMGT_CHECK(!prepare()); // A supported layer count must still reject the layout.
    }
    stage.images.front().format = prior_format;

    // An unused sampled slot can contain a 3D descriptor with an unsupported
    // tile mode. Validate geometry even if decoding stopped at the layout.
    constexpr std::array volume{
        0x399d4952u, 0x1c700000u, 0x7007c04fu, 0xa530032eu,
        0xbe909892u, 0x3f0c7bf2u, 0x3f496d8bu, 0x3811f099u,
    };
    const auto prior_type = stage.images.front().type;
    stage.images.front().type = MetalGuestTextureType::Texture3D;
    stage.images.front().format = MetalGuestTextureFormat::Rg11b10Float;
    std::ranges::copy(volume, program.words.begin() + 12);
    const auto absent_volume = prepare();
    ARMGT_CHECK(absent_volume && !absent_volume->aux.valid_images[1] &&
                absent_volume->GetTexture(absent_volume->bindings[4])->address == 0);
    stage.images.front().allow_null = false;
    ARMGT_CHECK(!prepare());
    stage.images.front().allow_null = true;
    program.words[16] = (127u << 13) | 2047u;
    ARMGT_CHECK(!prepare());
    for (const auto extent : {std::array{2049u, 32u, 32u}, std::array{32u, 2049u, 32u},
                              std::array{32u, 32u, 2049u}}) {
        program.words[14] = (extent[0] - 1) | ((extent[1] - 1) << 14);
        program.words[16] = ((extent[0] - 1) << 13) | (extent[2] - 1);
        const auto invalid = prepare();
        ARMGT_CHECK(invalid && !invalid->aux.valid_images[1]);
    }
    stage.images.front().type = prior_type;
    stage.images.front().format = prior_format;

    // An optional BC4 slot from a custom race carries base layer 84
    // and last layer 0. Only the absent inverted view is inactive.
    constexpr std::array inverted{
        0x4eu, 0x027ffbc0u, 0x70u, 0xc0032500u, 0x140u, 0x54u, 0x55u, 0u,
    };
    stage.images.front().format = MetalGuestTextureFormat::Bc4Unorm;
    std::ranges::copy(inverted, program.words.begin() + 12);
    const auto empty_range = prepare();
    ARMGT_CHECK(empty_range && !empty_range->aux.valid_images[1] &&
                empty_range->GetTexture(empty_range->bindings[4])->address == 0);
    stage.images.front().allow_null = false;
    ARMGT_CHECK(!prepare());
    stage.images.front().allow_null = true;
    program.words[17] |= 0x54u << 13;
    ARMGT_CHECK(!prepare()); // A nonempty range still needs a supported layout.
    program.words[17] = 0x54u;
    program.words[12] = image[0];
    ARMGT_CHECK(!prepare()); // Do not discard an addressable single-slice fetch.
    stage.images.front().format = MetalGuestTextureFormat::Rgba8Unorm;
    std::ranges::copy(image, program.words.begin() + 12);

    // An otherwise valid sampled T# can name a completely unmapped address in a race.
    program.words[12] = 0x3f800000u;
    const auto absent = prepare();
    ARMGT_CHECK(absent && absent->aux.valid_images[1] == 0 &&
                absent->GetTexture(absent->bindings[4])->address == 0);
    fixture.Map(4, 0x3f80000000ull, kPage, 0);
    const auto mapped = prepare();
    ARMGT_CHECK(mapped && mapped->aux.valid_images[1] == (1u << 3) &&
                mapped->GetTexture(mapped->bindings[4])->address == 0x3f80000000ull);
    // The second row is mapped. Subresource resolution must still see the complete view.
    --program.words[12];
    const auto partial = prepare();
    ARMGT_CHECK(partial && partial->aux.valid_images[1] == (1u << 3) &&
                partial->GetTexture(partial->bindings[4])->address == 0x3f7fffff00ull);

    // An optional, unbacked R16 PRT can outlive the previous R32 binding.
    // Stale compression flags also prevent the ordinary texture decode.
    {
        constexpr std::uint64_t base = 0x3900000200ull;
        constexpr std::array sparse_view{std::uint32_t(base >> 8), 0x00200000u,
            4095u | (4095u << 14), 0x94600924u, 13473u << 13, 0u, 0x01400000u, 0u};
        std::ranges::copy(sparse_view, program.words.begin() + 12);
        auto& descriptor = stage.images.front();
        descriptor.format = MetalGuestTextureFormat::R32Float;
        const auto inactive = prepare();
        ARMGT_CHECK(inactive && !inactive->aux.valid_images[1] &&
                    !inactive->GetTexture(inactive->bindings[4])->address);
        descriptor.allow_null = false;
        ARMGT_CHECK(!prepare());
        descriptor.allow_null = true;
        program.words[15] = 0x94800924u; // Linear, not sparse.
        ARMGT_CHECK(!prepare());
        program.words[15] = sparse_view[3];
        fixture.memory.MarkGpuWritten(base + 65536, 4);
        ARMGT_CHECK(!prepare());
        fixture.memory.ClearGpuWritten(base + 65536, 4);
        fixture.Map(6, (base & ~(kPage - 1ull)) + 65536, kPage);
        ARMGT_CHECK(!prepare());
        descriptor.format = MetalGuestTextureFormat::Rgba8Unorm;
    }

    // A storage PRT with no resident pages must suppress both reads and
    // writes. A partially resident image still reaches subresource resolution.
    {
        constexpr std::uint64_t sparse = 0xa900000000ull;
        constexpr std::array words{std::uint32_t(sparse >> 8), 0x00200000u,
            511u | (255u << 14), 0x90600924u, 511u << 13, 0u, 0u, 0u};
        std::ranges::copy(words, program.words.begin() + 12);
        auto storage = bindings;
        storage[4].kind = Kind::StorageTexture;
        storage[4].writable = true;
        auto& descriptor = stage.images.front();
        descriptor.format = MetalGuestTextureFormat::R16Unorm;
        descriptor.writable = true;
        const auto check = [&] {
            return PrepareMetalShaderStageInputs(fixture.memory, program, stage, viewport, storage, error);
        };
        auto empty = check();
        ARMGT_CHECK(empty && !empty->aux.valid_images[1] && !empty->GetTexture(empty->bindings[4])->address);
        fixture.Map(5, sparse + 65536, kPage, 0);
        auto resident = check();
        ARMGT_CHECK(resident && resident->aux.valid_images[1] == (1u << 3) &&
                    resident->GetTexture(resident->bindings[4])->address == sparse);
        descriptor.format = MetalGuestTextureFormat::Rgba8Unorm;
        descriptor.writable = false;
    }

    // The mapped base is valid. shadGT accepts exactly 4 GiB at mip zero,
    // even if later mips make the complete array larger.
    std::ranges::copy(image, program.words.begin() + 12);
    program.words[14] = 8191u | (8191u << 14);
    program.words[15] = identity_swizzle | (1u << 16) | (13u << 20) | (13u << 28);
    program.words[16] = 15u;
    program.words[17] = 15u << 13;
    stage.images.front().type = MetalGuestTextureType::Texture2DArray;
    const auto at_limit = prepare();
    ARMGT_CHECK(at_limit && at_limit->aux.valid_images[1] == (1u << 3) &&
                at_limit->GetTexture(at_limit->bindings[4])->GuestReadBytes() > (4ull << 30));
    program.words[16] = 16u;
    program.words[17] = 16u << 13;
    const auto oversized = prepare();
    ARMGT_CHECK(oversized && oversized->aux.valid_images[1] == 0 &&
                oversized->GetTexture(oversized->bindings[4])->address == 0);
    MetalShaderStageInputs raster_inputs;
    const MetalStageFastResolver raster_resolver{};
    ARMGT_CHECK(PrepareMetalShaderStageInputsInto(fixture.memory, program, stage, viewport, bindings,
                                                   raster_inputs, error, &raster_resolver));
    const auto* inactive = std::get_if<MetalShaderStageInputs::InactiveSampledImage>(&raster_inputs.bindings[4]);
    ARMGT_CHECK(inactive && inactive->type == MetalGuestTextureType::Texture2DArray &&
                inactive->format == stage.images.front().format && raster_inputs.aux.valid_images[1] == 0);
    program.words[16] = 15u;
    ARMGT_CHECK(PrepareMetalShaderStageInputsInto(fixture.memory, program, stage, viewport, bindings,
                                                   raster_inputs, error, &raster_resolver));
    ARMGT_CHECK(raster_inputs.GetTexture(raster_inputs.bindings[4]) && raster_inputs.aux.valid_images[1] == (1u << 3));
    stage.images.front().type = MetalGuestTextureType::Texture2D;
    std::ranges::copy(image, program.words.begin() + 12);
    program.words[12] = 0;
    const auto null_image = prepare();
    ARMGT_CHECK(null_image && null_image->aux.valid_images[1] == 0 &&
                null_image->GetTexture(null_image->bindings[4])->address == 0);
    stage.images.front().allow_null = false;
    ARMGT_CHECK(!prepare() && error.find("guest image format") != std::string::npos);
    // GT7's comparison sampler uses a nonzero R8 descriptor for an absent depth texture.
    constexpr std::array empty_depth{0x8000e329u, 0x100000u, 0x70000000u, 0x94800000u, 0x1fe000u, 0u, 0u, 0u};
    std::ranges::copy(empty_depth, program.words.begin() + 12);
    stage.images.front().format = MetalGuestTextureFormat::Depth32;
    stage.images.front().allow_null = true;
    const auto null_depth = prepare();
    ARMGT_CHECK(null_depth && null_depth->aux.valid_images[1] == 0 &&
                null_depth->GetTexture(null_depth->bindings[4])->address == 0);
    std::ranges::copy(image, program.words.begin() + 12);
    stage.images.front().format = MetalGuestTextureFormat::Rgba8Unorm;
    stage.images.front().allow_null = false;

    stage.buffers.front().descriptor_dword = 18;
    ARMGT_CHECK(!prepare() && error.find("exceeds its shader resource table") != std::string::npos);

    stage.buffers.front().resolve = [](const MetalGuestGraphicsProgram& draw_program,
                                       std::span<const std::uint32_t> words, const GuestMemoryMap*)
        -> std::optional<MetalGuestShaderBuffer> {
        if (words.size() <= 20 || words[20] != 0x1234u) {
            return std::nullopt;
        }
        return MetalGuestShaderBuffer{draw_program.Address() + 0x200u,
                                      std::uint64_t{words[18]} * 16, 16, words[19]};
    };
    program.words[0] = static_cast<std::uint32_t>(kBase >> 8);
    const auto resolved = prepare();
    ARMGT_CHECK(resolved && resolved->guest_buffers.size() == 1 &&
                resolved->guest_buffers[0].address == guest_buffer &&
                resolved->guest_buffers[0].byte_size == 48);
    program.words[0] += 1;
    fixture.WriteCode(table + 2 * sizeof(std::uint32_t), std::array{4u});
    const auto relocated = prepare();
    ARMGT_CHECK(relocated && relocated->guest_buffers.size() == 1 &&
                relocated->guest_buffers[0].address == guest_buffer + 0x100u &&
                relocated->guest_buffers[0].byte_size == 64);
    fixture.WriteCode(table + 3 * sizeof(std::uint32_t), std::array{1u});
    ARMGT_CHECK(!prepare() && error.find("does not match its specialization") != std::string::npos);
    fixture.WriteCode(table + 3 * sizeof(std::uint32_t), std::array{0u});

    stage.buffers.front().shader_buffer_index = 40;
    ARMGT_CHECK(!prepare() && error.find("shader buffer index") != std::string::npos);
}

void TestGuestImageLayout() {
    using namespace armgt;
    constexpr auto format = MetalGuestTextureFormat::Bc7Unorm;
    constexpr auto array = MetalGuestTextureType::Texture2DArray;
    constexpr auto identity = 4u | (5u << 3) | (6u << 6) | (7u << 9);
    std::array image{
        static_cast<std::uint32_t>(kBase >> 8), 41u << 20, 35u | (19u << 14),
        identity | (1u << 16) | (13u << 20) | (13u << 28), 3u, 1u | (2u << 13), 0u, 0u,
    };
    const auto texture = DecodeMetalGuestTexture(image, format, array);
    ARMGT_CHECK(texture && texture->address == kBase && texture->layers == 2 &&
                texture->mips.size() == 2);
    const auto& base = texture->mips[0];
    const auto& mip = texture->mips[1];
    ARMGT_CHECK(base.guest_offset == 2048 && base.guest_slice_bytes == 2048 &&
                base.pitch_blocks == 16 && base.width == 36 && base.height == 20);
    ARMGT_CHECK(mip.guest_offset == 9216 && mip.guest_slice_bytes == 1024 &&
                mip.width == 18 && mip.height == 10 && texture->GuestReadBytes() == 11264);

    std::array<std::byte, 2048> tiled{};
    std::array<std::byte, 9 * 5 * 16> pixels{};
    tiled[16] = std::byte{0x11}; // Block (1, 0).
    tiled[32] = std::byte{0x22}; // Block (0, 1).
    tiled[1024] = std::byte{0x33}; // Block (8, 0).
    tiled[16 * 32] = std::byte{0x44}; // Block (0, 4).
    ARMGT_CHECK(texture->Detile(base, tiled, pixels));
    ARMGT_CHECK(pixels[16] == std::byte{0x11} && pixels[9 * 16] == std::byte{0x22} &&
                pixels[8 * 16] == std::byte{0x33} && pixels[4 * 9 * 16] == std::byte{0x44});
    ARMGT_CHECK(!texture->Detile(base, std::span{tiled}.first<1024>(), pixels));

    image[3] += 1u << 12; // Rebase the view to mip one.
    const auto view = DecodeMetalGuestTexture(image, format, array);
    ARMGT_CHECK(view && view->mips.size() == 1 && view->mips[0].guest_offset == mip.guest_offset);
    image[3] += 1u << 20; // Macro tiling requires the bank and pipe address transform.
    ARMGT_CHECK(!DecodeMetalGuestTexture(image, format, array));
}

void TestThin2DMipChain() {
    using namespace armgt;
    using Layout = MetalGuestTextureLayout;
    using Type = MetalGuestTextureType;
    constexpr auto format = MetalGuestTextureFormat::Rg11b10Float;
    constexpr std::array words{0x800a0b00u, 0x1c600000u, 0x70ffc7ffu, 0x96eb03acu,
                               0x00ffe000u, 0u, 0u, 0u};
    constexpr std::array offsets{0u, 0x800000u, 0xa00000u, 0xa80000u, 0xaa0000u, 0xaa8000u,
                                 0xaaa000u, 0xaaa800u, 0xaaaa00u, 0xaaab00u, 0xaaac00u,
                                 0xaaad00u, 0xaaae00u};
    const auto texture = DecodeMetalGuestTexture(words, format, Type::Texture2D);
    ARMGT_CHECK(texture && texture->address == 0x800a0b0000u && texture->mips.size() == 12 &&
                texture->GuestReadBytes() == offsets.back());
    for (std::uint32_t level = 0; level < texture->mips.size(); ++level) {
        const auto& mip = texture->mips[level];
        ARMGT_CHECK(mip.guest_offset == offsets[level] &&
                    mip.guest_slice_bytes == offsets[level + 1] - offsets[level] &&
                    mip.width == (2048u >> level) && mip.height == std::max(1u, 1024u >> level) &&
                    mip.pitch_blocks == std::max(8u, 2048u >> level) &&
                    texture->MipLayout(mip) == (level < 5 ? Layout::Thin2D : Layout::Thin1D));
    }

    const auto check_texel = [](const MetalGuestTexture& view, std::size_t level, std::uint32_t layer,
                                std::uint32_t x, std::uint32_t y, std::size_t tiled_offset) {
        const auto& mip = view.mips[level];
        std::vector<std::byte> tiled(view.GuestLayerBytes(mip));
        std::vector<std::byte> linear(view.TightSliceBytes(mip));
        const std::array texel{std::byte{0x11}, std::byte{0xa9}, std::byte{0x23}, std::byte{0x33}};
        std::ranges::copy(texel, tiled.begin() + tiled_offset);
        ARMGT_CHECK(view.Detile(mip, tiled, linear, layer));
        const auto linear_offset = (y * mip.width + x) * sizeof(std::uint32_t);
        ARMGT_CHECK(std::ranges::equal(texel, std::span{linear}.subspan(linear_offset, texel.size())));
        ARMGT_CHECK(!view.Detile(mip, std::span{tiled}.first(tiled.size() - 1), linear, layer));
    };
    // Pinned tiling.comp uses bank/pipe interleaving before the downgrade, row-major microtiles after.
    check_texel(*texture, 3, 0, 128, 0, 0x9000);
    check_texel(*texture, 4, 0, 0, 8, 0x4100);
    check_texel(*texture, 5, 0, 0, 8, 0x800);
    check_texel(*texture, 8, 0, 7, 3, 0x7c);

    auto view_words = words;
    view_words[3] |= 5u << 12; // View begins at the first Thin1D mip.
    const auto view = DecodeMetalGuestTexture(view_words, format, Type::Texture2D);
    ARMGT_CHECK(view && view->mips.size() == 7 && view->mips.front() == texture->mips[5] &&
                view->MipLayout(view->mips.front()) == Layout::Thin1D);
    check_texel(*view, 0, 0, 0, 8, 0x800);

    auto array_words = words;
    array_words[3] = (array_words[3] & 0x0fffffffu) | (13u << 28);
    array_words[4] |= 2u; // Three guest layers rounded up to four for mip offsets.
    array_words[5] = 1u | (2u << 13); // View guest layers 1 and 2.
    const auto array = DecodeMetalGuestTexture(array_words, format, Type::Texture2DArray);
    ARMGT_CHECK(array && array->guest_first_layer == 1 && array->layers == 2 &&
                array->mips[4].guest_offset == offsets[4] * 4 + 0x8000u);
    check_texel(*array, 4, 0, 0, 0, 0x3800); // Absolute layer 1 rotates bank 0 to bank 7.
    check_texel(*array, 4, 1, 0, 0, 0x7000); // Absolute layer 2 rotates bank 0 to bank 14.
    check_texel(*array, 5, 1, 0, 8, 0x800);  // Thin1D mips do not rotate banks.

    MetalGuestGraphicsProgram program{};
    std::ranges::copy(array_words, program.words.begin() + 4);
    MetalVerifiedShaderStage stage{};
    stage.images.push_back({0, 0, 0, format, Type::Texture2DArray, {}, false, false, false, 1});
    const MetalTessellationBinding binding{MetalTessellationResourceKind::Texture, 0, 0, 0, {}, 1};
    GuestMemoryMap memory;
    std::string error;
    const auto inputs = PrepareMetalShaderStageInputs(memory, program, stage, {}, {&binding, 1}, error);
    ARMGT_CHECK(inputs && error.empty());
    const auto& cropped = *inputs->GetTexture(inputs->bindings.front());
    ARMGT_CHECK(cropped.layers == 1 && cropped.guest_first_layer == array->guest_first_layer &&
                cropped.mips == array->mips);
    check_texel(cropped, 4, 0, 0, 0, 0x3800);
}

void TestThin2DR8Uint() {
    using namespace armgt;
    constexpr auto extent = 768u;
    constexpr auto bytes = extent * extent;
    constexpr std::array words{0x801cd600u, 0x10100000u, 0x70bfc2ffu, 0x90e00004u,
                               0x005fe000u, 0u, 0u, 0u};
    const auto image = DecodeMetalGuestTexture(words, MetalGuestTextureFormat::R8Uint,
                                               MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(image && image->address == 0x801cd60000ull && image->mips.size() == 1 &&
                image->GuestReadBytes() == bytes);
    const auto& mip = image->mips.front();
    ARMGT_CHECK(mip.width == extent && mip.height == extent && mip.pitch_blocks == extent &&
                image->MipLayout(mip) == MetalGuestTextureLayout::Thin2D);

    struct Texel {
        std::uint32_t x;
        std::uint32_t y;
        std::uint32_t tiled_byte;
    };
    // Reference offsets from pinned shadGT tiling.comp, spanning bank rows and macrotiles.
    constexpr std::array texels{
        Texel{1, 1, 0x3}, Texel{8, 0, 0x100}, Texel{0, 8, 0x140}, Texel{0, 16, 0x280},
        Texel{0, 24, 0x3c0}, Texel{0, 32, 0x4400}, Texel{128, 0, 0x1000}, Texel{256, 0, 0xa000},
        Texel{0, 128, 0x19000}, Texel{301, 277, 0x3bfb3}, Texel{512, 512, 0x74000},
        Texel{767, 767, 0x8a9ff},
    };
    std::vector<std::byte> tiled(bytes), visible(bytes), actual(bytes);
    for (std::size_t i = 0; i < texels.size(); ++i) {
        const auto& texel = texels[i];
        const auto value = static_cast<std::byte>(0x91 + i);
        tiled[texel.tiled_byte] = value;
        visible[texel.y * extent + texel.x] = value;
    }
    ARMGT_CHECK(image->Detile(mip, tiled, actual) && actual == visible);
    ARMGT_CHECK(image->Retile(mip, visible, actual) && actual == tiled);
}

void TestR16FloatMipChain() {
    using namespace armgt;
    using Layout = MetalGuestTextureLayout;
    constexpr std::array words{0x801d2780u, 0xdc200040u, 0x703fc0ffu, 0x92e80004u,
                               0x001fe000u, 0u, 0u, 0u};
    constexpr std::array offsets{0u, 0x20000u, 0x28000u, 0x2a000u, 0x2a800u, 0x2aa00u,
                                 0x2ab00u, 0x2ac00u, 0x2ad00u, 0x2ae00u};
    const auto texture = DecodeMetalGuestTexture(words, MetalGuestTextureFormat::R16Float,
                                                   MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(texture && texture->address == 0x801d278000u && texture->mips.size() == 9 &&
                texture->GuestReadBytes() == offsets.back());
    for (std::uint32_t level = 0; level < texture->mips.size(); ++level) {
        const auto& mip = texture->mips[level];
        ARMGT_CHECK(mip.guest_offset == offsets[level] &&
                    mip.guest_slice_bytes == offsets[level + 1] - offsets[level] &&
                    mip.width == (256u >> level) && mip.height == mip.width &&
                    mip.pitch_blocks == std::max(16u, 256u >> level) &&
                    texture->MipLayout(mip) == (level < 2 ? Layout::Thin2D : Layout::Thin1D));
    }
    const auto check_texel = [&](std::size_t level, std::uint32_t y,
                                 std::size_t tiled_offset) {
        constexpr std::uint16_t texel = 0x3a00;
        const auto& mip = texture->mips[level];
        std::vector<std::uint16_t> tiled(mip.guest_slice_bytes / sizeof(texel));
        std::vector<std::uint16_t> linear(mip.width * mip.height);
        tiled[tiled_offset / sizeof(texel)] = texel;
        ARMGT_CHECK(texture->Detile(mip, std::as_bytes(std::span{tiled}),
                                   std::as_writable_bytes(std::span{linear})));
        ARMGT_CHECK(linear[y * mip.width] == texel);
    };
    check_texel(1, 8, 0x180);  // Pipe 1, bank 0, second microtile row in the bank.
    check_texel(1, 16, 0x4200); // Pipe 2, bank 8, first row in the bank.
    check_texel(2, 8, 0x400);  // Below the 128x128 macro extent, use Thin1D.
}

void TestBc4Volume() {
    using namespace armgt;
    constexpr std::array words{0x801d8db0u, 0x02600000u, 0x701fc07fu, 0xa6d70facu,
                               0x000fe07fu, 0u, 0u, 0u};
    constexpr std::array offsets{0u, 0x100000u, 0x120000u, 0x124000u, 0x126000u, 0x127000u,
                                 0x127800u, 0x127c00u, 0x127e00u};
    const auto texture = DecodeMetalGuestTexture(words, MetalGuestTextureFormat::Bc4Unorm,
                                                   MetalGuestTextureType::Texture3D);
    ARMGT_CHECK(texture && texture->address == 0x801d8db000u && texture->layers == 1 &&
                texture->mips.size() == 8 && texture->GuestReadBytes() == offsets.back());
    for (std::uint32_t level = 0; level < texture->mips.size(); ++level) {
        const auto& mip = texture->mips[level];
        ARMGT_CHECK(mip.guest_offset == offsets[level] &&
                    texture->GuestLayerBytes(mip) == offsets[level + 1] - offsets[level] &&
                    mip.width == (128u >> level) && mip.height == mip.width && mip.depth == mip.width &&
                    mip.pitch_blocks == std::max(8u, 32u >> level) &&
                    texture->MipLayout(mip) == MetalGuestTextureLayout::Thin1D);
    }
    const auto check_block = [&](std::size_t level, std::uint32_t z,
                                 std::size_t tiled_offset, std::size_t linear_offset) {
        const auto& mip = texture->mips[level];
        constexpr auto block = std::uint64_t{0x0123456789abcdefu};
        std::vector<std::byte> tiled(texture->GuestLayerBytes(mip));
        std::vector<std::byte> linear(texture->TightSliceBytes(mip) * mip.depth);
        std::memcpy(tiled.data() + z * mip.guest_slice_bytes + tiled_offset, &block, sizeof(block));
        ARMGT_CHECK(texture->Detile(mip, tiled, linear));
        std::uint64_t actual;
        std::memcpy(&actual, linear.data() + z * texture->TightSliceBytes(mip) + linear_offset,
                    sizeof(actual));
        ARMGT_CHECK(actual == block);
    };
    check_block(0, 37, 0xa08, 0x848); // Two-dimensional block (9,8) in volume slice 37.
    check_block(6, 1, 0, 0);          // A sub-block 2x2 mip retains both depth slices.
}

void TestPackedFloatVolume() {
    using namespace armgt;
    constexpr std::array words{0x801d928cu, 0x1c600000u, 0x700fc03fu, 0xa4d003acu,
                               0x7e03fu, 0u, 0u, 0u};
    const auto image = DecodeMetalGuestTexture(words, MetalGuestTextureFormat::Rg11b10Float,
                                              MetalGuestTextureType::Texture3D);
    ARMGT_CHECK(image && image->mips.size() == 1 && image->GuestReadBytes() == 64 * 64 * 64 * 4);
    const auto& mip = image->mips.front();
    ARMGT_CHECK(mip.width == 64 && mip.height == 64 && mip.depth == 64);
    std::vector<std::byte> tiled(image->GuestReadBytes()), linear(tiled.size());
    constexpr std::uint32_t pixel = 0x7abc1234u;
    // Pixel (9, 8) is lane 1 of the ninth microtile on slice 37.
    std::memcpy(tiled.data() + (37 * 4096 + 9 * 64 + 1) * 4, &pixel, sizeof(pixel));
    ARMGT_CHECK(image->Detile(mip, tiled, linear));
    std::uint32_t actual;
    std::memcpy(&actual, linear.data() + (37 * 4096 + 8 * 64 + 9) * 4, sizeof(actual));
    ARMGT_CHECK(actual == pixel);
}

void TestHdrAttachmentAlias() {
    using namespace armgt;
    constexpr std::uint32_t base = 0x72000000u;
    constexpr std::uint32_t width = 960;
    constexpr std::uint32_t height = 540;
    constexpr std::uint32_t pitch = 1024;
    constexpr std::uint32_t stored_height = 576;
    const MetalGuestColorTarget color{
        .base = base, .pitch = pitch / 8 - 1, .slice = pitch * stored_height / 64 - 1,
        .info = 0x718, .attrib = 14, .extent = width | (height << 16),
    };
    MetalGraphicsState draw;
    draw.color = color;
    draw.color_export = 4;
    draw.color_target_mask = 0x1f;
    draw.shaders.color_shader_mask = 0xf;
    draw.shaders.color_control = 0xcc0010;
    draw.shaders.color_base[1] = base + 0x100;
    std::string error;
    const auto surface = ResolveMetalDrawColor(draw, error);
    ARMGT_CHECK(surface && surface->encoding == MetalColorEncoding::Rg11b10Float);
    draw.color_export |= 4u << 4;
    auto& secondary = draw.ColorTarget(1);
    secondary = color;
    secondary.base = draw.shaders.color_base[1];
    secondary.info = 0;
    ARMGT_CHECK(ResolveMetalDrawColor(draw, error) == surface);
    secondary.info = 0x700; // number type alone does not enable an attachment
    ARMGT_CHECK(ResolveMetalDrawColor(draw, error) == surface);
    secondary.info = 16u << 2; // unsupported nonzero formats must not silently disappear
    ARMGT_CHECK(!ResolveMetalDrawColor(draw, error));
    secondary.info = color.info;
    ARMGT_CHECK(!ResolveMetalDrawColor(draw, error));
    draw.color_export = 4;
    draw.shaders.color_control = 0x660010;
    ARMGT_CHECK(!ResolveMetalDrawColor(draw, error));
    const auto backing = DescribeMetalColorBacking(*surface);
    ARMGT_CHECK(backing && backing->GuestReadBytes() == pitch * stored_height * 4);
    ARMGT_CHECK(AliasesMetalColorBacking(*surface, *backing));

    std::array<std::uint32_t, 8> image{
        base, 6u << 20 | 7u << 26, (width - 1) | ((height - 1) << 14),
        9u << 28 | 14u << 20 | 0xfacu, (pitch - 1) << 13,
    };
    const auto decode = [&] { return DecodeMetalGuestTexture(image, MetalGuestTextureFormat::Rg11b10Float,
                                                            MetalGuestTextureType::Texture2D); };
    const auto sampled = decode();
    ARMGT_CHECK(sampled && AliasesMetalColorBacking(*surface, *sampled));
    auto reverse_color = color;
    reverse_color.info = (7u << 2) | (7u << 8) | (2u << 11);
    const auto reverse_surface = ResolveMetalColorTarget(reverse_color);
    ARMGT_CHECK(reverse_surface && reverse_surface->repack_11_11_10);
    image[1] = (7u << 20) | (7u << 26);
    auto reverse_sample = decode();
    ARMGT_CHECK(reverse_sample && AliasesMetalColorBacking(*reverse_surface, *reverse_sample));
    ARMGT_CHECK(!AliasesMetalColorSubregion(*surface, *reverse_sample));
    ARMGT_CHECK(DescribeMetalColorBacking(*reverse_surface)->repack_11_11_10);
    image[1] = (6u << 20) | (7u << 26);
    image[3] |= 1u << 25;
    const auto padded = decode();
    ARMGT_CHECK(padded && padded->GuestReadBytes() == 4194304 && !AliasesMetalColorBacking(*surface, *padded));
    image[3] &= ~(1u << 25);
    ++image[0];
    const auto different_address = decode();
    ARMGT_CHECK(different_address && !AliasesMetalColorBacking(*surface, *different_address));
}

void TestDisplayImage() {
    using namespace armgt;
    constexpr std::array words{0x72818000u, 0x900000u, 0x710dc77fu, 0x94a00f2eu,
                               0xefe000u, 0u, 0u, 0u};
    const auto image = DecodeMetalGuestTexture(words, MetalGuestTextureFormat::Rgb10a2Unorm,
                                              MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(image && image->layout == MetalGuestTextureLayout::Display2DThin);
    const auto& mip = image->mips.front();
    ARMGT_CHECK(mip.width == 1920 && mip.height == 1080 && mip.pitch_blocks == 1920);
    ARMGT_CHECK(image->GuestReadBytes() == 1920u * 1088u * 4u);
    std::vector<std::uint32_t> tiled(image->GuestReadBytes() / 4);
    tiled[2086463] = 0xc00123ff;
    std::vector<std::uint32_t> linear(1920 * 1080);
    ARMGT_CHECK(image->Detile(mip, std::as_bytes(std::span{tiled}),
                              std::as_writable_bytes(std::span{linear})));
    ARMGT_CHECK(linear.back() == tiled[2086463] && linear.front() == 0);
    MetalGuestColorTarget target{words[0], 239, 1920 * 1088 / 64 - 1, 0,
                                 (9u << 2) | (1u << 11), 10, 1920 | (1080 << 16)};
    const auto surface = ResolveMetalColorTarget(target);
    ARMGT_CHECK(surface && AliasesMetalColorBacking(*surface, *image));
}

void TestResizedColorBacking() {
    using namespace armgt;
    constexpr std::uint32_t base = 0x800a0b00u;
    constexpr std::uint32_t width = 68;
    constexpr std::uint32_t pitch = 2048;
    constexpr std::uint32_t sample_height = 49;
    constexpr std::uint32_t target_height = 98;
    const auto color_target = [&](std::uint32_t height, std::uint32_t padded_height) {
        return MetalGuestColorTarget{
            .base = base, .pitch = pitch / 8 - 1, .slice = pitch * padded_height / 64 - 1,
            .info = (12u << 2) | (7u << 8), .attrib = 14, .extent = width | (height << 16),
        };
    };
    const auto small = ResolveMetalColorTarget(color_target(sample_height, 64));
    const auto large = ResolveMetalColorTarget(color_target(target_height, 128));
    ARMGT_CHECK(small && large);
    constexpr std::array<std::uint32_t, 8> image_words{
        base, (12u << 20) | (7u << 26), (width - 1) | ((sample_height - 1) << 14),
        (9u << 28) | (14u << 20) | 0xfacu, (pitch - 1) << 13,
    };
    const auto image = DecodeMetalGuestTexture(image_words, MetalGuestTextureFormat::Rgba16Float,
                                               MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(image && AliasesMetalColorBacking(*small, *image));
    ARMGT_CHECK(AliasesMetalColorSubregion(*large, *image) && !AliasesMetalColorBacking(*large, *image));
    const auto intersection = IntersectMetalColorBacking(*small, *large);
    ARMGT_CHECK(intersection && intersection->width == width && intersection->height == sample_height);

    const auto large_image = DescribeMetalColorBacking(*large);
    ARMGT_CHECK(large_image);
    const auto& small_mip = image->mips.front();
    const auto& large_mip = large_image->mips.front();
    std::vector<std::uint64_t> tiled(large_image->GuestReadBytes() / sizeof(std::uint64_t));
    for (std::size_t i = 0; i < tiled.size(); ++i) tiled[i] = i;
    const auto guest_bytes = std::as_bytes(std::span{tiled});
    std::vector<std::byte> short_pixels(image->TightSliceBytes(small_mip));
    std::vector<std::byte> tall_pixels(large_image->TightSliceBytes(large_mip));
    ARMGT_CHECK(image->Detile(small_mip, guest_bytes.first(image->GuestReadBytes()), short_pixels));
    ARMGT_CHECK(large_image->Detile(large_mip, guest_bytes, tall_pixels));
    ARMGT_CHECK(std::ranges::equal(short_pixels, std::span{tall_pixels}.first(short_pixels.size())));

    auto invalid = *image;
    invalid.mips.front().height = target_height + 1;
    ARMGT_CHECK(!AliasesMetalColorSubregion(*large, invalid));
    invalid = *image;
    invalid.mips.front().pitch_blocks /= 2;
    ARMGT_CHECK(!AliasesMetalColorSubregion(*large, invalid));
    invalid = *image;
    invalid.address += 256;
    ARMGT_CHECK(!AliasesMetalColorSubregion(*large, invalid));
    auto incompatible_target = *large;
    incompatible_target.encoding = MetalColorEncoding::Rgba16Unorm;
    ARMGT_CHECK(!IntersectMetalColorBacking(*small, incompatible_target));
}

void TestFloatDepthImage() {
    using namespace armgt;
    using Format = MetalGuestTextureFormat;
    using Type = MetalGuestTextureType;
    constexpr std::array words{
        0x80a60f80u, 0x1c400000u, 0x70ffc3ffu, 0x94000924u, 0x007fe000u, 0u, 0u, 0u,
    };
    const auto image = DecodeMetalGuestTexture(words, Format::R32Float, Type::Texture2D);
    ARMGT_CHECK(image && image->layout == MetalGuestTextureLayout::Depth2DThin64 &&
                image->GuestReadBytes() == 4 * 1024 * 1024 && image->mips.size() == 1 &&
                image->address == 0x80a60f8000ull);
    ARMGT_CHECK(std::ranges::all_of(image->swizzle, [](auto channel) {
        return channel == MetalGuestSwizzle::Red;
    }));
    const auto& mip = image->mips.front();
    ARMGT_CHECK(mip.width == 1024 && mip.height == 1024 && mip.pitch_blocks == 1024);

    struct Sample {
        std::uint32_t x;
        std::uint32_t y;
        std::uint32_t guest_offset;
    };
    constexpr std::array samples{
        Sample{4, 0, 0x104800}, Sample{0, 8, 0x140}, Sample{0, 32, 0x4400},
        Sample{0, 128, 0x21000}, Sample{256, 0, 0xa000}, Sample{1023, 1023, 0x3fc9fc},
    };
    std::vector<std::byte> guest(image->GuestReadBytes()), linear(image->TightSliceBytes(mip));
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto value = static_cast<float>(i + 1) / 8.0f;
        std::memcpy(guest.data() + samples[i].guest_offset, &value, sizeof(value));
    }
    ARMGT_CHECK(image->Detile(mip, guest, linear));
    for (std::size_t i = 0; i < samples.size(); ++i) {
        float actual;
        const auto [x, y, _] = samples[i];
        const auto offset = (y * mip.width + x) * sizeof(actual);
        std::memcpy(&actual, linear.data() + offset, sizeof(actual));
        ARMGT_CHECK(actual == static_cast<float>(i + 1) / 8.0f);
    }

    auto other_mip = words;
    other_mip[3] |= 1u << 16;
    ARMGT_CHECK(!DecodeMetalGuestTexture(other_mip, Format::R32Float, Type::Texture2D));
    auto other_layout = words;
    other_layout[6] |= 1u << 24;
    ARMGT_CHECK(!DecodeMetalGuestTexture(other_layout, Format::R32Float, Type::Texture2D));

    auto depth = DecodeMetalGuestSampledDepth(words, Format::Depth32, Type::Texture2D);
    ARMGT_CHECK(depth && AliasesMetalDepthFloatBacking(depth->surface, mip.guest_slice_bytes, *image));
    ARMGT_CHECK(!AliasesMetalDepthFloatBacking(depth->surface, mip.guest_slice_bytes + 256, *image));
    depth->surface.tile_mode = 1;
    ARMGT_CHECK(!AliasesMetalDepthFloatBacking(depth->surface, mip.guest_slice_bytes, *image));

    auto cropped_words = words;
    cropped_words[2] = 1919u | (1079u << 14);
    cropped_words[4] = 2047u << 13;
    const auto cropped = DecodeMetalGuestTexture(cropped_words, Format::R32Float, Type::Texture2D);
    const MetalGuestDepthSurface padded{image->address, 2048, 1152, Format::Depth32, 0};
    constexpr std::size_t padded_bytes = 2048 * 1152 * sizeof(float);
    ARMGT_CHECK(cropped && AliasesMetalDepthFloatBacking(padded, padded_bytes, *cropped));
    auto wrong_pitch = *cropped;
    wrong_pitch.mips.front().pitch_blocks /= 2;
    ARMGT_CHECK(!AliasesMetalDepthFloatBacking(padded, padded_bytes, wrong_pitch));
    auto taller = *cropped;
    taller.mips.front().height = 1153;
    ARMGT_CHECK(!AliasesMetalDepthFloatBacking(padded, padded_bytes, taller));

    auto array_words = words;
    array_words[2] = 255u | (255u << 14);
    array_words[3] = (13u << 28) | 0x924u;
    array_words[4] = (255u << 13) | 5u;
    array_words[5] = 1u | (5u << 13);
    const auto array = DecodeMetalGuestTexture(array_words, Format::R32Float, Type::Texture2DArray);
    constexpr auto layer_bytes = 256u * 256u * sizeof(float);
    const MetalGuestDepthSurface layered{image->address, 256, 256, Format::Depth32, 0};
    ARMGT_CHECK(array && array->layers == 5 && array->guest_first_layer == 1);
    ARMGT_CHECK(AliasesMetalDepthFloatBacking(layered, layer_bytes, *array));
    // Every Morton lane is distinct. Include partial edge tiles, nonzero
    // bank rotations, and unaligned input and output spans.
    for (auto extent : {256u, 235u}) {
        auto region = array->mips.front();
        region.width = extent;
        region.height = extent == 256 ? 256 : 211;
        const auto size = array->TightSliceBytes(region);
        std::vector<std::byte> tiled(layer_bytes + 1);
        std::vector<std::byte> pattern(size), decoded(size + 2);
        auto packed = std::span{tiled}.subspan(1);
        auto output = std::span{decoded}.subspan(1, size);
        for (std::uint32_t layer = 0; layer < array->layers; ++layer) {
            for (std::uint32_t i = 0; i < size / 4; ++i) {
                const auto word = (i + layer * 65536u) * 0x9e3779b9u;
                std::memcpy(pattern.data() + i * 4, &word, sizeof(word));
            }
            std::ranges::fill(decoded, std::byte{0xa5});
            ARMGT_CHECK(array->Retile(region, pattern, packed, layer));
            ARMGT_CHECK(array->Detile(region, packed, output, layer));
            ARMGT_CHECK(std::ranges::equal(pattern, output));
            ARMGT_CHECK(decoded.front() == std::byte{0xa5} && decoded.back() == std::byte{0xa5});
        }
    }
    auto bad_view = *array;
    bad_view.mips.front().guest_offset = 0;
    ARMGT_CHECK(!AliasesMetalDepthFloatBacking(layered, layer_bytes, bad_view));
    bad_view = *array;
    bad_view.layers = kMetalDepthSliceLimit;
    ARMGT_CHECK(!AliasesMetalDepthFloatBacking(layered, layer_bytes, bad_view));

    constexpr std::size_t stencil_bytes = 512 * 256;
    const MetalGuestTexture stencil{
        .format = Format::R8Unorm,
        .type = Type::Texture2D,
        .layout = MetalGuestTextureLayout::Depth2DThin64,
        .address = image->address,
        .swizzle = {},
        .mips = {{0, stencil_bytes, 512, 256, 1, 512}},
        .layers = 1,
    };
    std::vector<std::byte> stencil_tiled(stencil_bytes), stencil_linear(stencil_bytes);
    stencil_tiled[7] = std::byte{0x37};
    stencil_tiled[0x140] = std::byte{0x5a};
    stencil_tiled[0xa000] = std::byte{0xc6};
    ARMGT_CHECK(stencil.Detile(stencil.mips.front(), stencil_tiled, stencil_linear));
    ARMGT_CHECK(stencil_linear[512 + 3] == std::byte{0x37} && stencil_linear[8 * 512] == std::byte{0x5a} &&
                stencil_linear[256] == std::byte{0xc6});

    MetalGraphicsState draw;
    draw.color = {.base = 0x74000000u, .pitch = 3, .slice = 15, .info = 0x710, .attrib = 8};
    draw.color_export = 1;
    draw.color_target_mask = 0xf;
    draw.shaders.color_shader_mask = 1;
    draw.shaders.color_control = 0xcc0010;
    std::string error;
    const auto surface = ResolveMetalDrawColor(draw, error);
    ARMGT_CHECK(surface && surface->encoding == MetalColorEncoding::R32Float && !surface->IsScanoutFormat());
    const auto backing = DescribeMetalColorBacking(*surface);
    ARMGT_CHECK(backing && backing->GuestReadBytes() == 4096 &&
                AliasesMetalColorBacking(*surface, *backing));
    draw.shaders.color_shader_mask = 2;
    ARMGT_CHECK(!ResolveMetalDrawColor(draw, error));
}

void TestAscOversizedOutput() {
    using namespace armgt;
    using Kind = MetalTessellationResourceKind;
    ShaderMemory fixture;
    MetalGuestGraphicsProgram program{};
    constexpr std::uint64_t size = 0xb02a1479a8ull;
    program.words[4] = 0x42480000;
    program.words[5] = 712u << 16;
    program.words[6] = size / 712;
    MetalVerifiedShaderStage stage{};
    stage.bind_shadgt_aux_data = true;
    stage.buffers.push_back({0, 5, 0, 712, 0, 5, {}, true, true});
    stage.buffers.back().fast_single_load_offset = 0;
    const std::array bindings{
        MetalTessellationBinding{Kind::PushConstants, 0, 0, 0, {}, 1, true},
        MetalTessellationBinding{Kind::StorageBuffer, 0, 5, 1, {}, 1, false, true},
    };
    MetalShaderStageInputs inputs;
    MetalComputeBufferCheck check{8ull << 30, false};
    std::string error;
    const auto prepare = [&] {
        return PrepareMetalShaderStageInputsInto(fixture.memory, program, stage, {}, bindings,
                                                 inputs, error, nullptr, true, 0, &check);
    };
    ARMGT_CHECK(!prepare() && check.invalid_address == 0x42480000 && check.invalid_size == size);
    program.words[6] = 3;
    ARMGT_CHECK(prepare() && inputs.guest_buffers.size() == 1 && inputs.aux.valid_buffers[0] == 32);
    check.final_attempt = true;
    program.words[6] = size / 712;
    ARMGT_CHECK(prepare() && inputs.guest_buffers.empty() && inputs.aux.valid_buffers[0] == 0 &&
                std::holds_alternative<MetalShaderStageInputs::NullBuffer>(inputs.bindings[1]));
    fixture.Map(1, program.words[4], kPage);
    ARMGT_CHECK(prepare() && inputs.guest_buffers.size() == 1 && inputs.guest_buffers[0].byte_size == size);
}

void TestPixelSamplers() {
    using namespace armgt;
    using Kind = MetalTessellationResourceKind;
    // Leave the image and sampler indices different so a mask indexed by
    // image, S# binding, or MSL variable number cannot accidentally pass.
    constexpr auto slot = 1u << 3;
    constexpr std::array edge{2u | (2u << 3) | (1u << 15), 0x00fff000u, 1u << 24, 0u};
    ShaderMemory fixture;
    MetalGuestGraphicsProgram program{};
    std::ranges::copy(edge, program.words.begin() + 4);
    MetalVerifiedShaderStage stage{};
    stage.bind_shadgt_aux_data = true;
    stage.samplers.push_back({0, 5, 0u});
    std::array bindings{
        MetalTessellationBinding{Kind::PushConstants, 0, 0, 0, {}, 1, true},
        MetalTessellationBinding{Kind::Sampler, 0, 5, 3, {}, 1},
    };
    MetalShaderStageInputs inputs;
    std::string error;
    const auto bind = [&](unsigned candidates, const MetalStageFastResolver* cache = nullptr) {
        ARMGT_CHECK(PrepareMetalShaderStageInputsInto(fixture.memory, program, stage, {}, bindings,
                                                       inputs, error, cache, true, candidates));
        return inputs.aux.pixel_samplers[0];
    };
    ARMGT_CHECK(bind(slot) == slot);
    ARMGT_CHECK(bind(0u) == 0u && bind(1u) == 0u);
    MetalStageFastResolver cache{};
    cache.try_sampler = [](void*, std::size_t, std::span<const std::uint32_t, 4> words, bool depth,
                           bool lowered, MetalGuestSampler& result) {
        result = DecodeMetalGuestSampler(words, depth, lowered).value();
        return true;
    };
    ARMGT_CHECK(bind(slot, &cache) == slot);
    ARMGT_CHECK(std::holds_alternative<MetalShaderStageInputs::CachedSampler>(inputs.bindings[1]));
    auto stale_cache = cache;
    stale_cache.try_sampler = [](void*, std::size_t, std::span<const std::uint32_t, 4> words, bool depth,
                                 bool lowered, MetalGuestSampler& result) {
        result = DecodeMetalGuestSampler(words, depth, lowered).value();
        result.min_linear = true;
        return true;
    };
    ARMGT_CHECK(bind(slot, &stale_cache) == 0u);
    bindings[0].metal_index = 2;
    ARMGT_CHECK(bind(slot, &cache) == 0u);
    bindings[0].metal_index = 0;
    stage.samplers.push_back({0, 7, 0u});
    ARMGT_CHECK(bind(slot) == slot);
    // Stale inputs may be rejected or take the normal sampler path.
    const auto rejects_pixel_path = [&](std::span<const MetalTessellationBinding> layout) {
        const auto ok = PrepareMetalShaderStageInputsInto(fixture.memory, program, stage, {}, layout,
                                                            inputs, error, &cache, true, slot);
        return !ok || !inputs.aux.pixel_samplers[0];
    };
    stage.samplers.back().descriptor_binding = 5;
    ARMGT_CHECK(rejects_pixel_path(bindings));
    stage.samplers.back().descriptor_binding = 7;
    stage.samplers.front().descriptor_binding = 6;
    ARMGT_CHECK(rejects_pixel_path(bindings));
    stage.samplers.front().descriptor_binding = 5;
    stage.binding_lookup_cache.reset();
    auto duplicate = std::array{bindings[0], bindings[1], bindings[1]};
    duplicate.back().descriptor_binding = 7;
    ARMGT_CHECK(rejects_pixel_path(duplicate));
    bindings[1].descriptor_binding = 8;
    ARMGT_CHECK(rejects_pixel_path(bindings));
    bindings[1].descriptor_binding = 5;
    ARMGT_CHECK(bind(slot, &cache) == slot);
    for (unsigned bit : {1u, 4u, 15u, 29u, 32u, 64u, 84u, 86u, 90u}) {
        program.words[4 + bit / 32] ^= 1u << (bit % 32);
        ARMGT_CHECK(bind(slot) == 0u && bind(slot, &cache) == 0u);
        program.words[4 + bit / 32] ^= 1u << (bit % 32);
    }
    stage.samplers.front().depth_comparison = true;
    ARMGT_CHECK(bind(slot) == 0u);
    stage.samplers.front().depth_comparison = false;
    stage.samplers.front().lowered_2d_addressing = true;
    ARMGT_CHECK(bind(slot) == 0u);
    stage.samplers.front().lowered_2d_addressing = false;
    stage.samplers.front().source = edge;
    ARMGT_CHECK(bind(slot) == slot);

    std::string msl = R"(struct AuxData
{
    float xoffset;
    float yoffset;
    float xscale;
    float yscale;
    uint4 buf_offsets0;
    uint4 buf_offsets1;
    uint2 buf_offsets2;
    uint2 valid_buffers;
    uint2 valid_images;
};
fragment float4 f(constant AuxData& push_data [[buffer(0)]], texture2d<float> fs_img2 [[texture(2)]], sampler fs_samp7 [[sampler(3)]])
{
    float _1 = 1.5;
    float _2 = 2.5;
    bool _3 = (push_data.valid_images.x & 4u) != 0u;
)";
    for (unsigned i = 0; i < 8; ++i) {
        const auto size = "_" + std::to_string(10 + i);
        const auto dest = "_" + std::to_string(20 + i);
        msl += "    uint4 " + size + ";\n    if (_3)\n    {\n        " + size +
               " = uint4(uint2(fs_img2.get_width(0u), fs_img2.get_height(0u)), 0u, 0u);\n"
               "    }\n    else\n    {\n        " + size + " = uint4(0u);\n    }\n    float4 " +
               dest + ";\n    if (_3)\n    {\n        " + dest + " = fs_img2.sample(fs_samp7, float2(_1 / float(" +
               size + ".x), _2 / float(" + size + ".y)), int2(-1, 0));\n    }\n";
    }
    msl += "    return _27;\n}\n";
    auto stale = msl;
    stale.replace(stale.find("fs_img2.get_width"), 7, "fs_img1");
    const auto original = stale;
    ARMGT_CHECK(!metal::pixels::Patch(stale) && stale == original);
    ARMGT_CHECK(metal::pixels::Patch(msl) == slot);
    ARMGT_CHECK(msl.find("push_data.armgt_pixel_samplers.x & 8u") != std::string::npos);
    ARMGT_CHECK(msl.find("fs_img2.sample(armgt_pixel, float2(_1, _2), int2(-1, 0))") != std::string::npos);
    ARMGT_CHECK(msl.find("fs_img2.sample(fs_samp7, float2(_1 / float(") != std::string::npos);
    ARMGT_CHECK(!metal::pixels::Patch(msl));
}

void TestGuestSamplerState() {
    using namespace armgt;
    constexpr std::array words{
        6u | (6u << 3) | (3u << 9) | (3u << 12),
        512u | (256u << 12),
        0x3f80u | (3u << 20) | (3u << 22) | (2u << 26),
        2u << 30,
    };
    const auto sampler = DecodeMetalGuestSampler(words, true);
    ARMGT_CHECK(sampler && sampler->address[0] == MetalGuestClamp::Border &&
                sampler->address[2] == MetalGuestClamp::Repeat &&
                sampler->mip_filter == MetalGuestMipFilter::Linear &&
                sampler->border == MetalGuestBorder::White && sampler->depth_compare == 3 &&
                sampler->anisotropy == 8 && sampler->min_linear && sampler->mag_linear &&
                sampler->min_lod == 2.0f && sampler->max_lod == 2.0f && sampler->lod_bias == -0.5f);
    ARMGT_CHECK(!DecodeMetalGuestSampler(words, false)->depth_compare);
    auto invalid = words;
    invalid[3] = 3u << 30;
    ARMGT_CHECK(!DecodeMetalGuestSampler(invalid, true));
    invalid = words;
    invalid[2] |= 1u << 26;
    ARMGT_CHECK(!DecodeMetalGuestSampler(invalid, true));
    invalid = words;
    invalid[0] = (invalid[0] & ~7u) | 5u;
    ARMGT_CHECK(!DecodeMetalGuestSampler(invalid, true));
    constexpr std::array garage{0x358e0000u, 0x3de678f8u, 0x3a524c00u, 0x3f800000u};
    auto reduction = garage;
    const auto trilinear = DecodeMetalGuestSampler(garage, false);
    ARMGT_CHECK(trilinear && trilinear->reduction == MetalGuestReduction::Minimum &&
                trilinear->min_linear && trilinear->mag_linear && trilinear->mip_filter == MetalGuestMipFilter::Linear);
    ARMGT_CHECK(!DecodeMetalGuestSampler(garage, true));
    reduction[0] |= 3u << 29;
    ARMGT_CHECK(!DecodeMetalGuestSampler(reduction, false));
    reduction = {2u << 29, 0u, 1u << 26, 0u};
    ARMGT_CHECK(DecodeMetalGuestSampler(reduction, false)->reduction == MetalGuestReduction::Maximum);
    reduction[2] |= 1u << 22;
    ARMGT_CHECK(!DecodeMetalGuestSampler(reduction, false)); // Bilinear minification with point magnification.
    reduction[2] = 2u << 26;
    ARMGT_CHECK(!DecodeMetalGuestSampler(reduction, false)); // Two mips even with nearest texels.
    reduction[2] = 2u << 22;
    reduction[0] |= 1u << 9;
    ARMGT_CHECK(!DecodeMetalGuestSampler(reduction, false)); // Two anisotropic taps.
    // ASC shader 0xcf5d2c10 uses half-border in S and T, with wrapping in R.
    const auto half = DecodeMetalGuestSampler(std::array{0x24u, 0xfff000u, 0x2500000u, 0u}, false);
    ARMGT_CHECK(half && half->address[0] == MetalGuestClamp::Border &&
                half->address[1] == MetalGuestClamp::Border && half->address[2] == MetalGuestClamp::Repeat);
}

void TestSparseDepth16Tiling() {
    using namespace armgt;
    // The D16 pipe and bank pattern resets at every 256x128 sparse page.
    // Check an independent address calculation even at cropped tile edges.
    for (const auto width : {255u, 256u, 511u, 512u}) {
        const auto height = width / 2;
        const auto pitch = (width + 255u) & ~255u;
        const auto bytes = pitch * ((height + 127u) & ~127u) * 2u;
        const MetalGuestTexture image{
            .format = MetalGuestTextureFormat::R16Unorm, .type = MetalGuestTextureType::Texture2D,
            .layout = MetalGuestTextureLayout::Depth2DThinPrt256, .address = 0x200000000ull,
            .swizzle = {}, .mips = {{0, bytes, width, height, 1, pitch}}, .layers = 1,
        };
        std::vector<std::byte> tiled(bytes, std::byte{0x73}), expected = tiled;
        std::vector<std::byte> pixels(width * height * 2u), result(pixels.size());
        for (unsigned y = 0; y < height; ++y) {
            for (unsigned x = 0; x < width; ++x) {
                const auto px = x % 256u, py = y % 128u;
                const auto page = y / 128u * (pitch / 256u) + x / 256u;
                const auto pipe = (((px ^ py) >> 3) ^ ((px >> 4) & 1u)) & 7u;
                const auto bank = (px >> 6) | ((py & 64u) >> 4) | ((py & 32u) >> 2);
                unsigned morton = 0;
                for (unsigned bit = 0; bit < 3; ++bit) {
                    morton |= ((px >> bit) & 1u) << (bit * 2);
                    morton |= ((py >> bit) & 1u) << (bit * 2 + 1);
                }
                const auto guest = page * 65536u + ((py & 16u) << 11) + bank * 2048u +
                                   pipe * 256u + ((py & 8u) << 4) + morton * 2u;
                const auto linear = (y * width + x) * 2u;
                const auto value = (x * 0x8327u + y * 0xf13u) ^ (x * y * 7u);
                expected[guest] = pixels[linear] = std::byte(value);
                expected[guest + 1] = pixels[linear + 1] = std::byte(value >> 8);
            }
        }
        ARMGT_CHECK(image.Retile(image.mips.front(), pixels, tiled) && tiled == expected);
        ARMGT_CHECK(image.Detile(image.mips.front(), tiled, result) && result == pixels);
    }
}

void TestThinPrtBc7AndAllBpps() {
    using Format = armgt::MetalGuestTextureFormat;
    using Type = armgt::MetalGuestTextureType;
    using Layout = armgt::MetalGuestTextureLayout;

    // Exact Watkins Glen 2048x2048 BC7 ThinThinPrt (tile_idx=16) descriptor observed in GT7.
    constexpr std::array watkins_bc7{0x30038400u, 0x02900000u, 0x71ffc7ffu, 0x970b0facu,
                                     0x00ffe000u, 0u, 0u, 0u};
    const auto bc7 = armgt::DecodeMetalGuestTexture(watkins_bc7, Format::Bc7Unorm, Type::Texture2D);
    ARMGT_CHECK(bc7.has_value());
    ARMGT_CHECK(bc7->layout == Layout::ThinPrt);
    ARMGT_CHECK(bc7->mips.size() == 12);
    // 2048x2048 BC7 = 512x512 blocks; macrotile is 64x64 blocks -> mips 0..3 are ThinPrt, 4..11 downgrade to Thin1D.
    for (std::size_t level = 0; level < bc7->mips.size(); ++level) {
        ARMGT_CHECK(bc7->MipLayout(bc7->mips[level]) == (level < 4 ? Layout::ThinPrt : Layout::Thin1D));
    }

    // Verify lossless bijective Retile <-> Detile for both ThinPrt (16) and Thin2DPrt (17) across all 5 bpp sizes.
    constexpr std::array formats{
        Format::R8Unorm,     // 1 Bpp (256x256 macrotile = 64 KiB)
        Format::R16Unorm,    // 2 Bpp (256x128 macrotile = 64 KiB)
        Format::Rgba8Unorm,  // 4 Bpp (128x128 macrotile = 64 KiB)
        Format::Rgba16Float, // 8 Bpp (128x64 macrotile  = 64 KiB)
        Format::Bc7Unorm,    // 16 Bpb (64x64 blocks = 256x256 px = 64 KiB)
    };
    for (const std::uint32_t tile_idx : {16u, 17u}) {
        for (const Format fmt : formats) {
            const std::uint32_t extent = (fmt == Format::Bc7Unorm) ? 4u : 1u;
            const std::uint32_t w = 256u * extent;
            const std::uint32_t h = 256u * extent;
            const std::uint32_t raw_fmt = fmt == Format::R8Unorm ? 1u
                                        : fmt == Format::R16Unorm ? 2u
                                        : fmt == Format::Rgba8Unorm ? 10u
                                        : fmt == Format::Rgba16Float ? 12u
                                        : 41u;
            const std::uint32_t raw_num = fmt == Format::Rgba16Float ? 7u : 0u;
            const std::array words{
                0x10000000u,
                (raw_fmt << 20) | (raw_num << 26),
                (w - 1u) | ((h - 1u) << 14),
                0x90000facu | (tile_idx << 20),
                ((w - 1u) << 13),
                0u, 0u, 0u,
            };
            const auto tex = armgt::DecodeMetalGuestTexture(words, fmt, Type::Texture2D);
            ARMGT_CHECK(tex.has_value());
            ARMGT_CHECK(tex->layout == (tile_idx == 16u ? Layout::ThinPrt : Layout::Thin2DPrt));
            const auto& mip = tex->mips[0];
            std::vector<std::byte> tight(tex->TightSliceBytes(mip));
            for (std::size_t i = 0; i < tight.size(); ++i) {
                tight[i] = static_cast<std::byte>((i * 131u + 17u) & 0xffu);
            }
            std::vector<std::byte> tiled(tex->GuestLayerBytes(mip), std::byte{0xee});
            std::vector<std::byte> roundtrip(tight.size(), std::byte{0x00});
            ARMGT_CHECK(tex->Retile(mip, tight, tiled, 0));
            ARMGT_CHECK(tex->Detile(mip, tiled, roundtrip, 0));
            ARMGT_CHECK(roundtrip == tight);
        }
    }
}

void TestThinPrtBc7TileOffsets() {
    // Both pipe layouts split a BC7 microtile into four 256-byte groups.
    // Use fixed byte offsets so inverse errors in Retile and Detile cannot cancel.
    constexpr unsigned width = 69, height = 71;
    for (const auto mode : {16u, 17u}) {
        const std::array words{
            0x10000000u, 41u << 20, (4 * width - 1) | ((4 * height - 1) << 14),
            0x90000facu | (mode << 20), (4 * width - 1) << 13, 0u, 0u, 0u,
        };
        const auto texture = armgt::DecodeMetalGuestTexture(
            words, armgt::MetalGuestTextureFormat::Bc7Unorm, armgt::MetalGuestTextureType::Texture2D);
        ARMGT_CHECK(texture && texture->mips.size() == 1);
        const auto& mip = texture->mips.front();
        ARMGT_CHECK(mip.pitch_blocks == 128 && texture->GuestLayerBytes(mip) == 4 * 65536);
        std::vector<std::byte> guest(texture->GuestLayerBytes(mip));
        std::vector<std::byte> tight(texture->TightSliceBytes(mip));
        const auto mark = [&](unsigned x, unsigned y, unsigned offset, unsigned value) {
            for (unsigned i = 0; i < 16; ++i) {
                guest[offset + i] = tight[(y * width + x) * 16 + i] = std::byte(value + i);
            }
        };
        mark(0, 0, 0, 1);
        mark(4, 0, 16384, 17);
        mark(0, 4, 32768, 33);
        mark(4, 4, 49152, 49);
        mark(7, 7, 49152 + 240, 65);
        mark(8, 0, mode == 16 ? 512 : 256, 81);
        mark(64, 0, 65536, 97);
        mark(0, 64, 2 * 65536, 113);
        mark(68, 70, 3 * 65536 + 49152 + 128, 129);
        std::vector<std::byte> decoded(tight.size()), encoded(guest.size());
        ARMGT_CHECK(texture->Detile(mip, guest, decoded, 0) && decoded == tight);
        ARMGT_CHECK(texture->Retile(mip, tight, encoded, 0) && encoded == guest);
    }
}

void TestScalarPointerBuffer() {
    using namespace armgt;
    ShaderMemory fixture;
    fixture.Map(0, kBase, 2 * kPage);
    constexpr auto address = kBase + 0x180;
    MetalGuestGraphicsProgram program{};
    MetalVerifiedShaderBuffer source{0, 0, 0, 0, 0, 0};
    source.relaxed_bounds = true;
    source.fast_graphics = true;
    source.fast_address_mode = MetalVerifiedShaderBuffer::AddressMode::ScalarPointer;
    source.fast_single_load_offset = 2;
    // Tag bits and trailing registers must never turn into a stride, count or type.
    std::array<std::uint32_t, 8> words{
        0, 0, std::uint32_t(address), std::uint32_t(address >> 32) | 0xfedc0000u, 5, 0xc0000000u, 0, 0};
    const auto resolve = [&] {
        return ResolveMetalGuestShaderBuffer(source, program, words, &fixture.memory, true);
    };
    const auto direct = resolve();
    ARMGT_CHECK(direct && direct->address == address && direct->open_ended);
    ARMGT_CHECK(direct->byte_size == 2 * kPage - 0x180 && direct->stride == 0 && !direct->swizzled);
    ARMGT_CHECK(!ResolveMetalGuestShaderBuffer(source, program, words, nullptr));
    ARMGT_CHECK(!ResolveMetalGuestShaderBuffer(source, program, std::span{words}.first(5), &fixture.memory));

    source.fast_single_load_offset = UINT32_MAX;
    source.fast_multi_load = MetalVerifiedShaderBuffer::FastMultiLoad{
        {2, 3, 0, 0}, {0, 0, 7, 0xffffffffu}, 3};
    const auto gathered = resolve();
    ARMGT_CHECK(gathered && gathered->address == address && gathered->byte_size == direct->byte_size);
    source.read_extent = std::make_shared<const MetalShaderBufferExtent>(MetalShaderBufferExtent{40, {}});
    const auto prefix = resolve();
    ARMGT_CHECK(prefix && prefix->byte_size == 40 && !prefix->open_ended);
    source.read_extent.reset();

    words[3] |= 0x100u;
    ARMGT_CHECK(!resolve());
    source.null_descriptor = true;
    const auto invalid = resolve();
    ARMGT_CHECK(invalid && !invalid->address && !invalid->byte_size && !invalid->open_ended);
    words[3] &= ~0x100u;
    ARMGT_CHECK(!resolve());
    source.null_descriptor = false;
    ARMGT_CHECK(fixture.memory.UnmapRegion(0) == Status::Ok);
    ARMGT_CHECK(!resolve());
    fixture.Map(0, kBase, kPage);
    const auto smaller = resolve();
    ARMGT_CHECK(smaller && smaller->byte_size == kPage - 0x180);
}

void TestFastSingleLoadBufferAndColorCache() {
    using namespace armgt;
    ShaderMemory fixture;
    fixture.Map(0, kBase, 2 * kPage, 0);
    const std::uint64_t addr = kBase + 0x100;
    const std::uint32_t w0 = static_cast<std::uint32_t>(addr & 0xffffffffu);
    const std::uint32_t w1 = static_cast<std::uint32_t>((addr >> 32) & 0xffu) | (16u << 16);
    const std::uint32_t w2 = 4u; // 4 records x 16 bytes = 64 bytes
    const std::uint32_t w3 = 0u;
    std::array<std::uint32_t, 8> words{0, 0, w0, w1, w2, w3, 0, 0};
    MetalGuestGraphicsProgram prog{};
    MetalVerifiedShaderBuffer spec{0, 0, 0, 16u, w3, 0, {}, false, true};
    spec.fast_single_load_offset = 2u;
    spec.fast_graphics = true;
    const auto bounded = ResolveMetalGuestShaderBuffer(spec, prog, words, &fixture.memory);
    ARMGT_CHECK(bounded && bounded->address == addr && bounded->byte_size == 64u && !bounded->open_ended);

    // Open-ended (UINT32_MAX records) clamps to MappedAreaEnd.
    words[4] = std::numeric_limits<std::uint32_t>::max();
    const auto open = ResolveMetalGuestShaderBuffer(spec, prog, words, &fixture.memory);
    ARMGT_CHECK(open && open->address == addr && open->open_ended &&
                open->byte_size == (2 * kPage - 0x100));

    auto loop = spec;
    loop.stride = 0;
    loop.fast_single_load_offset = UINT32_MAX;
    loop.fast_multi_load.emplace();
    loop.fast_multi_load->offsets = {2, 3, 0, 0};
    loop.fast_multi_load->load_mask = 3;
    loop.fast_multi_load->immediates = {0, 0, UINT32_MAX, w3};
    loop.read_extent = std::make_shared<const MetalShaderBufferExtent>(
        MetalShaderBufferExtent{512, {}, MetalShaderFlatWord{7, 8}});
    auto flat = words;
    flat[3] &= 0xff;
    for (auto count : {0u, 1u, 8u, 9u, UINT32_MAX}) {
        flat[7] = count;
        const auto resolved = ResolveMetalGuestShaderBuffer(loop, prog, flat, &fixture.memory);
        ARMGT_CHECK(resolved && resolved->address == addr);
        ARMGT_CHECK(resolved->byte_size == (count <= 8 ? 512 : open->byte_size));
        ARMGT_CHECK(resolved->open_ended == (count > 8));
    }
    flat[7] = 4;
    const auto missing = ResolveMetalGuestShaderBuffer(loop, prog, std::span{flat}.first(7), &fixture.memory);
    ARMGT_CHECK(missing && missing->open_ended);
    loop.writable = true;
    const auto writable = ResolveMetalGuestShaderBuffer(loop, prog, flat, &fixture.memory);
    ARMGT_CHECK(writable && writable->open_ended);

    // An unchanged V# can have a different live range when another SRT word changes.
    spec.read_extent = std::make_shared<const MetalShaderBufferExtent>(
        MetalShaderBufferExtent{40, {{0, 0}, {7, 0}}});
    const auto narrowed = ResolveMetalGuestShaderBuffer(spec, prog, words, &fixture.memory);
    ARMGT_CHECK(narrowed && narrowed->byte_size == 40 && !narrowed->open_ended);
    std::array checks{spec, spec};
    checks.front().kind = MetalVerifiedShaderBuffer::Kind::GdsBuffer;
    checks.front().stride = 739u;
    ARMGT_CHECK(MatchMetalGuestShaderBuffers(checks, prog, words, fixture.memory));
    checks.back().stride = 17u;
    ARMGT_CHECK(!MatchMetalGuestShaderBuffers(checks, prog, words, fixture.memory));
    checks.back().stride = spec.stride;
    words[7] = 1;
    // Extent guards select how much to copy, without specializing the program.
    ARMGT_CHECK(MatchMetalGuestShaderBuffers(checks, prog, words, fixture.memory));
    const auto full = ResolveMetalGuestShaderBuffer(spec, prog, words, &fixture.memory);
    ARMGT_CHECK(full && full->byte_size == open->byte_size && full->open_ended);
    words[7] = 0;
    const auto truncated = ResolveMetalGuestShaderBuffer(spec, prog, std::span{words}.first(7), &fixture.memory);
    ARMGT_CHECK(truncated && truncated->open_ended && truncated->byte_size == open->byte_size);
    ARMGT_CHECK(MatchMetalGuestShaderBuffers(checks, prog, std::span{words}.first(7), fixture.memory));
    ARMGT_CHECK(!MatchMetalGuestShaderBuffers(checks, prog, std::span{words}.first(5), fixture.memory));
    words[4] = 2;
    const auto small = ResolveMetalGuestShaderBuffer(spec, prog, words, &fixture.memory);
    ARMGT_CHECK(small && small->byte_size == 32);
    words[4] = 4;
    spec.writable = true;
    const auto write = ResolveMetalGuestShaderBuffer(spec, prog, words, &fixture.memory);
    ARMGT_CHECK(write && write->byte_size == 64);
    spec.writable = false;
    auto callback = spec;
    callback.fast_single_load_offset = UINT32_MAX;
    callback.resolve = [bounded](const auto&, auto, const auto*) { return bounded; };
    const auto resolved = ResolveMetalGuestShaderBuffer(callback, prog, words, &fixture.memory);
    ARMGT_CHECK(resolved && resolved->byte_size == 40);
    spec.read_extent.reset();

    // Stride mismatch rejects before mapping check.
    words[4] = 4u;
    spec.stride = 32u;
    ARMGT_CHECK(!ResolveMetalGuestShaderBuffer(spec, prog, words, &fixture.memory));
    spec.stride = 16u;

    // Unmapped address rejects non-null graphics buffer and accepts null_descriptor.
    const std::uint64_t unmapped_addr = kBase + 16 * kPage;
    words[2] = static_cast<std::uint32_t>(unmapped_addr & 0xffffffffu);
    words[3] = static_cast<std::uint32_t>((unmapped_addr >> 32) & 0xffu) | (16u << 16);
    ARMGT_CHECK(!ResolveMetalGuestShaderBuffer(spec, prog, words, &fixture.memory));
    ARMGT_CHECK(!MatchMetalGuestShaderBuffers(checks, prog, words, fixture.memory));
    spec.null_descriptor = true;
    const auto null_buf = ResolveMetalGuestShaderBuffer(spec, prog, words, &fixture.memory);
    ARMGT_CHECK(null_buf && null_buf->address == 0 && null_buf->byte_size == 0);
    auto active_words = words;
    active_words[2] = static_cast<std::uint32_t>(kBase);
    active_words[3] = static_cast<std::uint32_t>(kBase >> 32) | (16u << 16);
    ARMGT_CHECK(MetalRasterBindingReuse::BufferChanged(spec, words, active_words));
    ARMGT_CHECK(!ResolveMetalGuestShaderBuffer(spec, prog, active_words, &fixture.memory, true));
    ARMGT_CHECK(ResolveMetalGuestShaderBuffer(spec, prog, words, &fixture.memory, true));

    // ResolveMetalColorTarget cache returns exact results across distinct color targets.
    MetalGuestColorTarget t0{};
    t0.base = static_cast<std::uint32_t>(kBase >> 8);
    t0.pitch = (256u / 8u) - 1u;
    t0.slice = ((256u * 128u) / 64u) - 1u;
    t0.info = (10u << 2) | (0u << 8); // RGBA8_UNORM
    t0.attrib = 8u; // DisplayLinearAligned
    MetalGuestColorTarget t1 = t0;
    t1.base = static_cast<std::uint32_t>((kBase + 0x80000) >> 8);
    t1.pitch = (512u / 8u) - 1u;
    t1.slice = ((512u * 256u) / 64u) - 1u;
    const auto r0a = ResolveMetalColorTarget(t0);
    const auto r1a = ResolveMetalColorTarget(t1);
    const auto r0b = ResolveMetalColorTarget(t0);
    const auto r1b = ResolveMetalColorTarget(t1);
    ARMGT_CHECK(r0a && r1a && r0b && r1b);
    ARMGT_CHECK(*r0a == *r0b && *r1a == *r1b && r0a->address != r1a->address && r0a->pitch == 256u && r1a->pitch == 512u);

    // Multi-load with a program-relative address, fast buffer resolver and verified refresh.
    MetalGuestGraphicsProgram prog2{};
    const std::uint64_t prog_base = kBase;
    prog2.words[0] = static_cast<std::uint32_t>(prog_base >> 8);
    prog2.words[1] = static_cast<std::uint32_t>(prog_base >> 40);
    const std::uint64_t rel_off = 0x200u;
    std::array<std::uint32_t, 16> ml_words{};
    ml_words[1] = static_cast<std::uint32_t>(rel_off);
    ml_words[5] = 8u; // num_records
    MetalVerifiedShaderBuffer ml_spec{};
    ml_spec.stride = 16u;
    ml_spec.control_word = 0x00020000u;
    ml_spec.fast_graphics = true;
    ml_spec.fast_address_mode = MetalVerifiedShaderBuffer::AddressMode::ProgramRelative;
    ml_spec.fast_multi_load = MetalVerifiedShaderBuffer::FastMultiLoad{
        .offsets = {1u, 0u, 5u, 0u},
        .immediates = {0u, (16u << 16), 0u, 0x00020000u},
        .load_mask = 0b0101u,
    };
    const auto ml_res = ResolveMetalGuestShaderBuffer(ml_spec, prog2, ml_words, &fixture.memory);
    ARMGT_CHECK(ml_res && ml_res->address == prog_base + rel_off && ml_res->byte_size == 128u);
    auto ml_guarded = ml_spec;
    ml_guarded.relaxed_bounds = true;
    ml_guarded.read_extent = std::make_shared<const MetalShaderBufferExtent>(
        MetalShaderBufferExtent{80, {{11, 0}}});
    const auto ml_short = ResolveMetalGuestShaderBuffer(ml_guarded, prog2, ml_words, &fixture.memory, true);
    ARMGT_CHECK(ml_short && ml_short->address == prog_base + rel_off && ml_short->byte_size == 80);

    // PrepareMetalShaderStageInputsInto: specialization_verified calls refresh_verified and try_buffer intercepts.
    MetalVerifiedShaderStage stg{};
    stg.buffers.push_back(ml_spec);
    stg.buffers.back().descriptor_set = 0;
    stg.buffers.back().descriptor_binding = 0;
    bool used_verified_refresh = false;
    bool used_slow_refresh = false;
    stg.srt = MetalVerifiedShaderSrt{
        .flat_buffer = std::nullopt,
        .dword_count = 16,
        .refresh = [&](const MetalShaderInputMemory&, std::span<const std::uint32_t, 16>,
                       std::span<std::uint32_t>, std::string&) {
            used_slow_refresh = true;
            return true;
        },
        .refresh_verified = [&](const MetalShaderInputMemory&, std::span<const std::uint32_t, 16>,
                                std::span<std::uint32_t> flat) {
            used_verified_refresh = true;
            std::ranges::copy(ml_words, flat.begin());
            return true;
        },
    };
    std::uint64_t intercepted_addr = 0;
    std::uint64_t intercepted_size = 0;
    struct BufInterceptCtx { std::uint64_t* a; std::uint64_t* s; } bctx{&intercepted_addr, &intercepted_size};
    MetalStageFastResolver fres{};
    fres.ctx = &bctx;
    fres.try_buffer = [](void* ctx, std::size_t, std::uint64_t a, std::uint64_t s) {
        auto* c = static_cast<BufInterceptCtx*>(ctx);
        *c->a = a;
        *c->s = s;
        return true;
    };
    MetalTessellationBinding bnd{};
    bnd.kind = MetalTessellationResourceKind::StorageBuffer;
    bnd.descriptor_set = 0;
    bnd.descriptor_binding = 0;
    bnd.count = 1;
    const std::array bnds{bnd};
    MetalShaderStageInputs out_inputs{};
    std::string prep_err;
    ARMGT_CHECK(PrepareMetalShaderStageInputsInto(
        MetalShaderInputMemory{fixture.memory}, prog2, stg, MetalGuestViewport{}, bnds, out_inputs, prep_err,
        &fres, /*specialization_verified=*/true));
    ARMGT_CHECK(used_verified_refresh && !used_slow_refresh);
    ARMGT_CHECK(intercepted_addr == prog_base + rel_off && intercepted_size == 128u);
    ARMGT_CHECK(out_inputs.guest_buffers.empty() && out_inputs.bindings.size() == 1 &&
                std::holds_alternative<MetalShaderStageInputs::CachedBuffer>(out_inputs.bindings[0]));
    const auto& cached = std::get<MetalShaderStageInputs::CachedBuffer>(out_inputs.bindings[0]);
    ARMGT_CHECK(cached.address == intercepted_addr && cached.byte_size == intercepted_size);
    ARMGT_CHECK(out_inputs.pending_bindings.empty());
    fres.try_buffer = nullptr;
    ARMGT_CHECK(PrepareMetalShaderStageInputsInto(
        MetalShaderInputMemory{fixture.memory}, prog2, stg, MetalGuestViewport{}, bnds, out_inputs, prep_err,
        &fres, /*specialization_verified=*/true));
    ARMGT_CHECK(out_inputs.pending_bindings == std::vector<std::size_t>{0});
}

void TestRasterBindingReuse() {
    using namespace armgt;
    using Kind = MetalTessellationResourceKind;
    MetalVerifiedShaderStage stage{};
    stage.srt.emplace();
    stage.srt->dword_count = 64;
    stage.srt->flat_buffer = MetalVerifiedShaderSrt::Binding{0, 7, 0};
    stage.buffers.resize(1);
    auto& buffer = stage.buffers.front();
    buffer.descriptor_binding = 8;
    buffer.fast_single_load_offset = 28;
    stage.images.resize(2);
    stage.images[0].descriptor_dword = 16;
    auto& loads = stage.images[1].multi_load.emplace();
    loads.load_mask = 0x85;
    loads.offsets = {46, 1, 23, 2, 3, 4, 5, 6};
    stage.samplers.push_back({0, 3, 24u});
    std::array bindings{
        MetalTessellationBinding{Kind::StorageBuffer, 0, 7, 0, {}, 1},
        MetalTessellationBinding{Kind::StorageBuffer, 0, 8, 1, {}, 1},
    };
    const MetalRasterBindingReuse layout(stage, bindings);
    std::array<std::uint32_t, 64> words{};
    ARMGT_CHECK(layout.Enabled() && layout.Flat() == 0 && layout.Buffers().size() == 1);
    ARMGT_CHECK(layout.Buffers()[0].source == 0 && layout.Buffers()[0].binding == 1);
    ARMGT_CHECK(!layout.FastMasks()); // Missing SRT reader.
    {
        auto live = stage;
        live.srt->refresh = [](const auto&, auto, auto, auto&) { return true; };
        live.bind_shadgt_aux_data = true;
        live.buffers[0].shader_buffer_index = 34;
        std::array direct{bindings[0], bindings[1],
            MetalTessellationBinding{Kind::PushConstants, 0, 0, 2, {}, 1, true}};
        const MetalRasterBindingReuse plan(live, direct);
        ARMGT_CHECK(plan.Aux() == 2 && plan.Flat() == 0 && plan.FastMasks());
        ARMGT_CHECK(plan.FastMasks()->buffers[0] == 1 && plan.FastMasks()->buffers[1] == 4);
        live.buffers[0].shader_buffer_index.reset();
        ARMGT_CHECK(!MetalRasterBindingReuse(live, direct).FastMasks());
        live.buffers[0].shader_buffer_index = 2;
        live.buffers[0].null_descriptor = true;
        ARMGT_CHECK(!MetalRasterBindingReuse(live, direct).FastMasks());
        ARMGT_CHECK(!MetalRasterBindingReuse(live, direct).FastMasks(true, false));
        ARMGT_CHECK(!MetalRasterBindingReuse(live, bindings).FastMasks(false, true)); // No aux.
        for (std::uint32_t i = 0; i <= 64; ++i) {
            live.buffers[0].shader_buffer_index = i;
            const MetalRasterBindingReuse null_plan(live, direct);
            const auto& masks = null_plan.FastMasks(false, true);
            // Index 0 conflicts with the flat buffer. 64 is outside the mask.
            ARMGT_CHECK(bool(masks) == (i > 0 && i < 64));
            if (masks) {
                ARMGT_CHECK(masks->null_buffers && masks->buffers[0] == 1 && masks->buffers[1] == 0);
            }
        }
        live.buffers[0].shader_buffer_index.reset();
        ARMGT_CHECK(!MetalRasterBindingReuse(live, direct).FastMasks(true, true));
        // A live binding must fit the 40 offset slots as well as the validity mask.
        live.buffers[0].shader_buffer_index = 39;
        auto mixed = live;
        mixed.buffers.push_back(live.buffers[0]);
        mixed.buffers.back().descriptor_binding = 9;
        mixed.buffers.back().null_descriptor = false;
        std::array more{direct[0], direct[1], direct[2],
            MetalTessellationBinding{Kind::StorageBuffer, 0, 9, 3, {}, 1}};
        ARMGT_CHECK(!MetalRasterBindingReuse(mixed, more).FastMasks(true, true));
        std::swap(more[1], more[3]);
        ARMGT_CHECK(!MetalRasterBindingReuse(mixed, more).FastMasks(true, true));
        mixed.buffers.back().shader_buffer_index = 40;
        ARMGT_CHECK(!MetalRasterBindingReuse(mixed, more).FastMasks(true, true));
        mixed.buffers.back().shader_buffer_index = 38;
        const MetalRasterBindingReuse mixed_plan(mixed, more);
        ARMGT_CHECK(mixed_plan.FastMasks(true, true) &&
                    mixed_plan.FastMasks(true, true)->buffers[1] == (1u << 6));
        live.buffers[0].null_descriptor = false;
        live.buffers.push_back(live.buffers[0]);
        ARMGT_CHECK(!MetalRasterBindingReuse(live, direct).Enabled());
        live.buffers.back().descriptor_binding = 7;
        ARMGT_CHECK(!MetalRasterBindingReuse(live, direct).Enabled());
    }
    ARMGT_CHECK(layout.Matches(words, words));
    ARMGT_CHECK(!layout.Matches(words, std::span{words}.first(63)));
    for (std::size_t i = 0; i < words.size(); ++i) {
        auto current = words;
        current[i] = 1u;
        const bool fixed = i == 6 || (i >= 16 && i < 28) || i == 46;
        ARMGT_CHECK(layout.Matches(words, current) == !fixed);
        ARMGT_CHECK(layout.BufferChanged(buffer, words, current) == (i >= 28 && i < 32));
    }
    buffer.fast_single_load_offset = UINT32_MAX;
    buffer.fast_multi_load.emplace();
    buffer.fast_multi_load->offsets = {7, 8, 9, 10};
    buffer.fast_multi_load->load_mask = 5;
    auto current = words;
    current[8] = 2;
    ARMGT_CHECK(!layout.BufferChanged(buffer, words, current));
    current[9] = 3;
    ARMGT_CHECK(layout.BufferChanged(buffer, words, current));
    buffer.read_extent = std::make_shared<const MetalShaderBufferExtent>(
        MetalShaderBufferExtent{20, {{13, 0}}});
    current = words;
    ARMGT_CHECK(!layout.BufferChanged(buffer, words, current));
    current[13] = 1;
    ARMGT_CHECK(layout.BufferChanged(buffer, words, current));
    ARMGT_CHECK(layout.BufferChanged(buffer, words, std::span{words}.first(13)));
    buffer.read_extent = std::make_shared<const MetalShaderBufferExtent>(
        MetalShaderBufferExtent{512, {}, MetalShaderFlatWord{13, 8}});
    auto before_loop = words;
    before_loop[13] = 0;
    current = before_loop;
    current[13] = 8;
    ARMGT_CHECK(!layout.BufferChanged(buffer, before_loop, current));
    current[13] = 9;
    ARMGT_CHECK(layout.BufferChanged(buffer, before_loop, current));
    ARMGT_CHECK(layout.BufferChanged(buffer, current, before_loop));
    ARMGT_CHECK(layout.BufferChanged(buffer, before_loop, std::span{current}.first(13)));
    ARMGT_CHECK(!layout.HasCallbacks());
    buffer.fast_multi_load.reset();
    buffer.read_extent.reset();
    std::uint64_t live_base = kBase;
    buffer.resolve = [&](const auto&, auto, const auto*) {
        return std::optional{MetalGuestShaderBuffer{live_base, 64, 0, 0}};
    };
    buffer.relaxed_bounds = true;
    const MetalRasterBindingReuse dynamic(stage, bindings);
    ARMGT_CHECK(dynamic.Enabled() && dynamic.HasCallbacks() && dynamic.Matches(words, words));
    const auto first = ResolveMetalGuestShaderBuffer(buffer, {}, words, nullptr);
    live_base += 64;
    ARMGT_CHECK(dynamic.BufferChanged(buffer, words, words));
    const auto next = ResolveMetalGuestShaderBuffer(buffer, {}, words, nullptr);
    ARMGT_CHECK(first && next && first->address != next->address);
    loads.offsets[0] = 64;
    ARMGT_CHECK(!MetalRasterBindingReuse(stage, bindings).Enabled());
    loads.offsets[0] = 46;
    bindings[1].writable = true;
    ARMGT_CHECK(!MetalRasterBindingReuse(stage, bindings).Enabled());
}

void TestLoweredCubeAddressing() {
    using namespace armgt;
    ShaderMemory fixture;
    MetalGuestGraphicsProgram program{};
    program.words[4] = 0x24; // Half border in both dimensions.
    program.words[5] = 0xfff000;
    program.words[6] = 0xa500000;
    const std::array bindings{MetalTessellationBinding{MetalTessellationResourceKind::Sampler, 0, 7, 0, {}, 1}};
    MetalVerifiedShaderStage stage{};
    stage.samplers.push_back({0, 7, 0u});
    std::vector<MetalGraphicsImageSampleUsage> usage;
    for (std::uint32_t slot : {1u, 2u}) {
        stage.images.push_back({0, slot, slot * 8, MetalGuestTextureFormat::Rg11b10Float,
                                MetalGuestTextureType::Texture2DArray});
        stage.program.quick_desc_words.push_back({slot * 8 + 3, 0xf0000000u, 11u << 28});
        usage.push_back({0, slot});
        usage.back().paired_samplers.set(7);
    }
    stage.cached_image_sample_usage = std::make_shared<const decltype(usage)>(usage);
    const auto check = [&](MetalGuestClamp expected) {
        std::string error;
        auto inputs = PrepareMetalShaderStageInputs(fixture.memory, program, stage, {}, bindings, error);
        ARMGT_CHECK(inputs && inputs->bindings.size() == 1);
        const auto& sampler = std::get<MetalGuestSampler>(inputs->bindings[0]);
        ARMGT_CHECK(sampler.address[0] == expected && sampler.address[1] == expected);
        ARMGT_CHECK(sampler.address[2] == MetalGuestClamp::Repeat);
        ARMGT_CHECK(sampler.min_linear && sampler.mag_linear && sampler.mip_filter == MetalGuestMipFilter::Linear);
    };
    check(MetalGuestClamp::Edge);
    ARMGT_CHECK(program.words[4] == 0x24);
    program.words[4] |= 1u << 28; // A live S# can disable cube wrapping.
    check(MetalGuestClamp::Border);
    program.words[4] = 0x24;
    stage.binding_lookup_cache.reset();
    stage.program.quick_desc_words.back().value = 13u << 28; // Shared with an ordinary 2D array.
    check(MetalGuestClamp::Border);
    stage.binding_lookup_cache.reset();
    stage.program.quick_desc_words.pop_back(); // Unproven type.
    check(MetalGuestClamp::Border);
    stage.binding_lookup_cache.reset();
    stage.images.pop_back();
    usage.pop_back();
    stage.cached_image_sample_usage = std::make_shared<const decltype(usage)>(usage);
    stage.samplers[0].source = std::array{0x24u, 0xfff000u, 0xa500000u, 0u};
    check(MetalGuestClamp::Edge);
}

void TestRefreshAroundInactiveImage() {
    using namespace armgt;
    using Kind = MetalTessellationResourceKind;
    using Inputs = MetalShaderStageInputs;
    using Format = MetalGuestTextureFormat;
    using Type = MetalGuestTextureType;
    MetalVerifiedShaderStage stage{};
    stage.srt.emplace();
    stage.srt->dword_count = 48;
    stage.srt->refresh = [](const auto&, auto, auto, auto&) { return true; };
    stage.bind_shadgt_aux_data = true;
    stage.images.push_back({0, 5, 16, Format::Bc7Unorm, Type::Texture2D, 0, true});
    auto& gather = stage.images.back().multi_load.emplace();
    gather.load_mask = 0xff;
    gather.offsets = {23, 22, 21, 20, 19, 18, 17, 16};
    stage.images.push_back({0, 6, 24, Format::Bc7Unorm, Type::Texture2D, 1, true});
    stage.images.push_back({0, 7, 32, Format::Depth32, Type::Texture2D, 2});
    stage.samplers.push_back({0, 4, 40u, false, false});
    std::array bindings{
        MetalTessellationBinding{Kind::PushConstants, 0, 0, 0, {}, 1, true},
        MetalTessellationBinding{Kind::Sampler, 0, 4, 0, {}, 1},
        MetalTessellationBinding{Kind::Texture, 0, 5, 0, {}, 1},
        MetalTessellationBinding{Kind::Texture, 0, 6, 1, {}, 1},
        MetalTessellationBinding{Kind::Texture, 0, 7, 2, {}, 1},
    };
    std::array<std::uint32_t, 48> words{};
    std::array live_words{0x30038400u, 0x02900000u, 0x71ffc7ffu, 0x970b0facu, 0u, 0u, 0u, 0u};
    std::ranges::copy(live_words, words.begin() + 24);
    constexpr std::array depth_words{0x3000u, (4u << 20) | (7u << 26), 255u | (127u << 14),
                                     (9u << 28) | 0xfacu, 255u << 13, 0u, 0u, 0u};
    std::ranges::copy(depth_words, words.begin() + 32);
    const auto depth = DecodeMetalGuestSampledDepth(depth_words, Format::Depth32, Type::Texture2D);
    ARMGT_CHECK(depth);
    Inputs inputs;
    inputs.aux.valid_images[0] = 6;
    inputs.bindings = {Inputs::AuxData{}, Inputs::CachedSampler{},
                       Inputs::InactiveSampledImage{Format::Bc7Unorm, Type::Texture2D},
                       Inputs::CachedTexture{}, *depth};
    const MetalRasterBindingReuse plan(stage, bindings);
    ARMGT_CHECK(plan.FastMasks(true, true));
    ARMGT_CHECK(!plan.CanRefreshSampled(inputs, &stage));
    ARMGT_CHECK(!plan.StableInactiveImages(stage, inputs, words, false));
    const auto inactive = plan.StableInactiveImages(stage, inputs, words, true);
    ARMGT_CHECK(inactive == 4);
    struct Probe {
        unsigned calls{};
        bool found{true};
    } probe;
    MetalStageFastResolver resolver{&probe};
    resolver.try_texture = [](void* p, std::size_t i, std::span<const std::uint32_t, 8>,
                              Format, Type, std::uint32_t) {
        auto& state = *static_cast<Probe*>(p);
        state.calls |= 1u << i;
        return state.found;
    };
    resolver.try_sampler = [](void* p, std::size_t i, std::span<const std::uint32_t, 4>, bool,
                              bool, MetalGuestSampler&) {
        auto& state = *static_cast<Probe*>(p);
        state.calls |= 1u << i;
        return state.found;
    };
    auto next = words;
    next[24] += 0x100;
    next[41] += 1;
    ARMGT_CHECK(plan.RefreshSampled(stage, words, next, resolver, inactive));
    ARMGT_CHECK(probe.calls == 10);
    probe = {};
    ARMGT_CHECK(plan.RefreshSampled(stage, words, words, resolver, inactive) && !probe.calls);
    for (std::uint32_t i = 16; i < 24; ++i) {
        auto changed = next;
        changed[i] ^= 1u;
        ARMGT_CHECK(!plan.RefreshSampled(stage, words, changed, resolver, inactive));
        ARMGT_CHECK(!probe.calls);
    }
    auto resident = words;
    std::reverse_copy(live_words.begin(), live_words.end(), resident.begin() + 16);
    ARMGT_CHECK(!plan.StableInactiveImages(stage, inputs, resident, true));
    ARMGT_CHECK(!plan.RefreshSampled(stage, words, resident, resolver, inactive));
    ARMGT_CHECK(!probe.calls);
    auto null = words;
    null[24] = 0;
    ARMGT_CHECK(!plan.RefreshSampled(stage, words, null, resolver, inactive));
    auto changed_depth = words;
    changed_depth[32] ^= 0x100;
    ARMGT_CHECK(!plan.RefreshSampled(stage, words, changed_depth, resolver, inactive));
    probe.found = false;
    ARMGT_CHECK(!plan.RefreshSampled(stage, words, next, resolver, inactive));
    ARMGT_CHECK(!plan.RefreshSampled(stage, words, std::span{next}.first(47), resolver, inactive));
    ARMGT_CHECK(!plan.StableInactiveImages(stage, inputs, std::span{words}.first(47), true));
    auto bad = inputs;
    bad.aux.valid_images[0] |= 1;
    ARMGT_CHECK(!plan.StableInactiveImages(stage, bad, words, true));
    bad = inputs;
    std::get<MetalGuestSampledDepth>(bad.bindings[4]).crop.emplace();
    ARMGT_CHECK(!plan.StableInactiveImages(stage, bad, words, true));
    bad = inputs;
    std::get<Inputs::InactiveSampledImage>(bad.bindings[2]).type = Type::Texture2DArray;
    ARMGT_CHECK(!plan.StableInactiveImages(stage, bad, words, true));
    bad = inputs;
    bad.bindings[3] = Inputs::TextureIndex{0};
    ARMGT_CHECK(!plan.StableInactiveImages(stage, bad, words, true));
    bad.bindings.clear();
    ARMGT_CHECK(!plan.StableInactiveImages(stage, bad, words, true));
    stage.images[0].allow_null = false;
    ARMGT_CHECK(!plan.StableInactiveImages(stage, inputs, words, true));
    stage.images[0].allow_null = true;
    stage.images[0].multi_load.reset();
    const MetalRasterBindingReuse direct(stage, bindings);
    ARMGT_CHECK(direct.StableInactiveImages(stage, inputs, words, true) == inactive);
    for (std::uint32_t i = 16; i < 24; ++i) {
        auto changed = next;
        changed[i] ^= 1u;
        probe = {};
        ARMGT_CHECK(!direct.RefreshSampled(stage, words, changed, resolver, inactive));
        ARMGT_CHECK(!probe.calls);
    }
    // Differential checks on current versus previously validated slots.
    // Changing a raw inactive word, depth or live validity invalidates reuse.
    for (unsigned bits = 0; bits < 128; ++bits) {
        auto candidate = words;
        if (bits & 1) candidate[16 + ((bits >> 1) & 7)] ^= 1;
        if (bits & 2) candidate[24] += 0x100;
        if (bits & 4) candidate[40 + ((bits >> 3) & 3)] ^= 1;
        if (bits & 8) candidate[32] += 0x100;
        if (bits & 16) candidate[24] = 0;
        if (bits & 32) candidate[44] ^= 0xf;
        if (bits & 64) candidate[2] ^= 0xc;
        probe = {};
        const auto ok = direct.RefreshSampled(stage, words, candidate, resolver, inactive);
        ARMGT_CHECK(ok == !(bits & (1 | 8 | 16)));
        if (ok) ARMGT_CHECK(probe.calls == ((bits & 2 ? 8u : 0u) | (bits & 4 ? 2u : 0u)));
    }
    stage.images[0].convert_cube_to_2d_array = true;
    auto converted = words;
    std::ranges::copy(live_words, converted.begin() + 16);
    converted[19] &= 0x0fffffffu;
    ARMGT_CHECK(!direct.StableInactiveImages(stage, inputs, converted, true));
    stage.images[0].convert_cube_to_2d_array = false;
    auto many = std::vector<MetalTessellationBinding>(bindings.begin(), bindings.end());
    const auto sampler = many[1];
    many.insert(many.begin()+1, 62, sampler);
    inputs.bindings.insert(inputs.bindings.begin()+1, 62, Inputs::CachedSampler{});
    MetalRasterBindingReuse wide(stage, many);
    ARMGT_CHECK(wide.Enabled());
    ARMGT_CHECK(!wide.StableInactiveImages(stage, inputs, words, true));
    many.erase(many.begin()+1);
    inputs.bindings.erase(inputs.bindings.begin()+1);
    MetalRasterBindingReuse edge(stage, many);
    const auto high = edge.StableInactiveImages(stage, inputs, words, true);
    ARMGT_CHECK(high == (std::uint64_t{1} << 63));
    ARMGT_CHECK(!edge.RefreshSampled(stage, words, resident, resolver, high));
}

void TestRefreshSampledBindings() {
    using namespace armgt;
    using Kind = MetalTessellationResourceKind;
    using Inputs = MetalShaderStageInputs;
    MetalVerifiedShaderStage stage{};
    stage.srt.emplace();
    stage.srt->dword_count = 40;
    stage.images.push_back({0, 5, 16, MetalGuestTextureFormat::Bc7Unorm, MetalGuestTextureType::Texture2D, 0});
    stage.images.push_back({0, 9, 24, MetalGuestTextureFormat::Bc7Unorm, MetalGuestTextureType::Texture2D, 1});
    auto& gather = stage.images[1].multi_load.emplace();
    gather.load_mask = 0x0f;
    gather.offsets = {29, 28, 27, 26};
    stage.images[1].sampled_layer_prefix = 2;
    stage.samplers.push_back({0, 4, 32u, true, false});
    std::array bindings{
        MetalTessellationBinding{Kind::Sampler, 0, 4, 0, {}, 1},
        MetalTessellationBinding{Kind::Texture, 0, 9, 0, {}, 1},
        MetalTessellationBinding{Kind::Texture, 0, 5, 1, {}, 1},
    };
    const MetalRasterBindingReuse layout(stage, bindings);
    Inputs inputs;
    inputs.bindings = {Inputs::CachedSampler{}, Inputs::CachedTexture{}, Inputs::CachedTexture{}};
    ARMGT_CHECK(layout.CanRefreshSampled(inputs));
    inputs.bindings[1] = Inputs::InactiveSampledImage{};
    ARMGT_CHECK(!layout.CanRefreshSampled(inputs));
    inputs.bindings[1] = Inputs::CachedTexture{};
    struct Probe {
        std::size_t changed = 0;
        std::uint32_t prefix = 0;
        bool hit = true;
    } probe;
    MetalStageFastResolver resolver{&probe};
    resolver.try_texture = [](void* ctx, std::size_t i, std::span<const std::uint32_t, 8> image,
                              MetalGuestTextureFormat format, MetalGuestTextureType type, std::uint32_t prefix) {
        auto& p = *static_cast<Probe*>(ctx);
        p.changed |= 1u << i;
        p.prefix = prefix;
        return p.hit && image[0] == 0x30038800u && format == MetalGuestTextureFormat::Bc7Unorm &&
               type == MetalGuestTextureType::Texture2D;
    };
    resolver.try_sampler = [](void* ctx, std::size_t i, std::span<const std::uint32_t, 4> words, bool depth,
                              bool lowered, MetalGuestSampler&) {
        auto& p = *static_cast<Probe*>(ctx);
        p.changed |= 1u << i;
        return p.hit && depth && !lowered && words[2] == 77;
    };
    std::array<std::uint32_t, 40> words{};
    words[16] = words[29] = 0x30038400u;
    words[17] = words[28] = 0x02900000u;
    words[18] = words[27] = 0x71ffc7ffu;
    words[19] = words[26] = 0x970b0facu;
    auto current = words;
    current[31] = 44;
    ARMGT_CHECK(layout.RefreshSampled(stage, words, current, resolver) && probe.changed == 0);
    current[29] = 0x30038800u;
    current[34] = 77;
    ARMGT_CHECK(layout.RefreshSampled(stage, words, current, resolver) && probe.changed == 3 && probe.prefix == 2);
    probe.changed = 0;
    current[16] = 0x30038800u;
    ARMGT_CHECK(layout.RefreshSampled(stage, words, current, resolver) && probe.changed == 7 && !probe.prefix);
    {
        auto z = stage;
        z.srt->refresh = [](const auto&, auto, auto, auto&) { return true; };
        z.images[0].format = MetalGuestTextureFormat::Depth32;
        z.binding_lookup_cache = std::make_shared<MetalVerifiedShaderStage::BindingLookupCache>();
        z.binding_lookup_cache->img_count = z.images.size();
        z.binding_lookup_cache->smp_count = z.samplers.size();
        const MetalRasterBindingReuse plan(z, bindings);
        auto previous = words;
        constexpr std::array depth_words{0x3000u, (4u << 20) | (7u << 26), 255u | (127u << 14),
                                         (9u << 28) | 0xfacu, 255u << 13, 0u, 0u, 0u};
        std::ranges::copy(depth_words, previous.begin() + 16);
        const auto depth = DecodeMetalGuestSampledDepth(depth_words, MetalGuestTextureFormat::Depth32,
                                                       MetalGuestTextureType::Texture2D);
        ARMGT_CHECK(depth);
        auto live = inputs;
        live.bindings[2] = *depth;
        ARMGT_CHECK(!plan.CanRefreshSampled(live));
        ARMGT_CHECK(!layout.CanRefreshSampled(live, &stage));
        ARMGT_CHECK(plan.CanRefreshSampled(live, &z));
        ARMGT_CHECK(!plan.FastMasks() && plan.FastMasks(true));
        std::get<MetalGuestSampledDepth>(live.bindings[2]).crop.emplace();
        ARMGT_CHECK(!plan.CanRefreshSampled(live, &z));
        live.bindings[2] = *depth;
        std::get<MetalGuestSampledDepth>(live.bindings[2]).surface.format = MetalGuestTextureFormat::Depth16;
        ARMGT_CHECK(!plan.CanRefreshSampled(live, &z));
        live.bindings[2] = Inputs::InactiveSampledImage{};
        ARMGT_CHECK(!plan.CanRefreshSampled(live, &z));
        auto next = previous;
        next[29] = 0x30038800u;
        next[34] = 77;
        probe = {};
        ARMGT_CHECK(plan.RefreshSampled(z, previous, next, resolver) && probe.changed == 3);
        for (std::size_t i = 16; i != 24; ++i) {
            auto different = next;
            different[i] ^= 1;
            ARMGT_CHECK(!plan.RefreshSampled(z, previous, different, resolver));
        }
        const auto bind_depth = +[](void* ctx, std::size_t i, const MetalGuestSampledDepth& image) {
            auto& p = *static_cast<Probe*>(ctx);
            p.changed |= 1u << i;
            return p.hit && image.surface.address == 0x300000u && image.slices.count == 1;
        };
        probe = {};
        ARMGT_CHECK(!plan.BindSampled(z, next, resolver) && !probe.changed);
        ARMGT_CHECK(plan.BindSampled(z, next, resolver, bind_depth) && probe.changed == 7);
        const auto miss = +[](void*, std::size_t, const MetalGuestSampledDepth&) { return false; };
        ARMGT_CHECK(!plan.BindSampled(z, next, resolver, miss));
        auto mixed = z;
        mixed.bind_shadgt_aux_data = true;
        mixed.buffers.resize(1);
        mixed.buffers[0].descriptor_binding = 8;
        mixed.buffers[0].fast_single_load_offset = 36;
        mixed.buffers[0].shader_buffer_index = 33;
        mixed.buffers[0].null_descriptor = true;
        mixed.binding_lookup_cache = std::make_shared<MetalVerifiedShaderStage::BindingLookupCache>();
        mixed.binding_lookup_cache->img_count = mixed.images.size();
        mixed.binding_lookup_cache->smp_count = mixed.samplers.size();
        mixed.binding_lookup_cache->buf_count = mixed.buffers.size();
        std::array more{bindings[0], bindings[1], bindings[2],
            MetalTessellationBinding{Kind::StorageBuffer, 0, 8, 1, {}, 1},
            MetalTessellationBinding{Kind::PushConstants, 0, 0, 2, {}, 1, true}};
        const MetalRasterBindingReuse mixed_plan(mixed, more);
        probe = {};
        ARMGT_CHECK(!mixed_plan.BindSampled(mixed, next, resolver, bind_depth));
        ARMGT_CHECK(!mixed_plan.BindSampled(mixed, next, resolver, nullptr, true));
        ARMGT_CHECK(!probe.changed && mixed_plan.FastMasks(true, true)->buffers[1] == 0);
        ARMGT_CHECK(mixed_plan.BindSampled(mixed, next, resolver, bind_depth, true) && probe.changed == 7);
        ARMGT_CHECK(!mixed_plan.BindSampled(mixed, next, resolver, miss, true));
        next[16] = 0;
        ARMGT_CHECK(!plan.BindSampled(z, next, resolver, bind_depth));
    }
    // On a pass switch no resources may be borrowed. All slots must
    // resolve again, including a sampler baked into the guest shader.
    {
        auto live = stage;
        live.bind_shadgt_aux_data = true;
        live.srt->refresh = [](const auto&, auto, auto, auto&) { return true; };
        live.images[0].shader_image_index = 33;
        live.samplers[0].source = std::array{0u, 0u, 77u, 0u};
        const MetalRasterBindingReuse plan(live, bindings);
        ARMGT_CHECK(plan.FastMasks() && plan.HasSampled());
        ARMGT_CHECK(plan.FastMasks()->images[0] == 2 && plan.FastMasks()->images[1] == 2);
        probe = {};
        ARMGT_CHECK(!plan.BindSampled(live, current, resolver) && !probe.changed);
        live.binding_lookup_cache = std::make_shared<MetalVerifiedShaderStage::BindingLookupCache>();
        auto& table = *live.binding_lookup_cache;
        table.img_count = live.images.size();
        table.smp_count = live.samplers.size();
        ARMGT_CHECK(plan.BindSampled(live, current, resolver) && probe.changed == 7);
        ARMGT_CHECK(!plan.BindSampled(live, std::span{current}.first(38), resolver));
        auto absent = current;
        absent[29] = 0;
        ARMGT_CHECK(!plan.BindSampled(live, absent, resolver));
        probe.hit = false;
        ARMGT_CHECK(!plan.BindSampled(live, current, resolver));
        live.images[0].shader_image_index.reset();
        ARMGT_CHECK(!MetalRasterBindingReuse(live, bindings).FastMasks());
        live.images[0].shader_image_index = 33;
        live.images[0].format = MetalGuestTextureFormat::Depth16;
        ARMGT_CHECK(!MetalRasterBindingReuse(live, bindings).FastMasks());
    }
    probe.hit = false;
    ARMGT_CHECK(!layout.RefreshSampled(stage, words, current, resolver));
    current = words;
    current[34] = 77;
    ARMGT_CHECK(!layout.RefreshSampled(stage, words, current, resolver));
    probe = {};
    current = words;
    current[29] = 0;
    ARMGT_CHECK(!layout.RefreshSampled(stage, words, current, resolver) && !probe.changed);
    current = words;
    current[19] &= 0x7fffffffu;
    ARMGT_CHECK(!layout.RefreshSampled(stage, words, current, resolver) && !probe.changed);
    ARMGT_CHECK(!layout.RefreshSampled(stage, words, std::span{words}.first(39), resolver));
    stage.images.push_back(stage.images.front());
    ARMGT_CHECK(!MetalRasterBindingReuse(stage, bindings).CanRefreshSampled(inputs));
}

void TestImageMinLodDecoding() {
    using namespace armgt;
    constexpr std::array base_words{0x30038400u, 0x02900000u, 0x71ffc7ffu, 0x970b0facu,
                                    0x00ffe000u, 0u, 0u, 0u};
    const auto lod0 = DecodeMetalGuestTexture(base_words, MetalGuestTextureFormat::Bc7Unorm,
                                              MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(lod0 && lod0->min_lod_fixed == 0 && lod0->MinLodLevel() == 0);
    auto lod3_words = base_words;
    lod3_words[1] |= (0x380u << 8); // 3.5 in 4.8 fixed point
    const auto lod3 = DecodeMetalGuestTexture(lod3_words, MetalGuestTextureFormat::Bc7Unorm,
                                              MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(lod3 && lod3->min_lod_fixed == 0x380u && lod3->MinLodLevel() == 3u);
    ARMGT_CHECK(!(*lod0 == *lod3));
    ARMGT_CHECK(MetalGuestTextureHash{}(*lod0) != MetalGuestTextureHash{}(*lod3));
}

void TestCompactCompiledWords() {
    using armgt::MetalShaderWords;
    MetalShaderWords empty;
    ARMGT_CHECK(!empty.Compact() && empty.empty() && empty.Hash() == 0);
    MetalShaderWords small{0x07230203u, 1u};
    ARMGT_CHECK(!small.Compact() && small.size() == 2);

    std::vector<std::uint32_t> words(32769);
    for (std::size_t i = 0; i < words.size(); ++i) words[i] = (i % 23) * 157u;
    words.front() = 0x07230203;
    words.back() = 0xbadf00du;
    MetalShaderWords code(words);
    const auto hash = std::hash<std::string_view>{}(
        {reinterpret_cast<const char*>(words.data()), words.size() * sizeof(words[0])});
    ARMGT_CHECK(code.Hash() == hash);
    {
        const auto live = code;
        ARMGT_CHECK(!code.Compact() && live.data() == code.data());
    }
    ARMGT_CHECK(code.Compact() > words.size() * sizeof(words[0]) / 2);
    ARMGT_CHECK(code.Hash() == hash);
    ARMGT_CHECK(!code.empty() && code.size() == words.size());
    ARMGT_CHECK(!code.Compact());
    auto other_words = words;
    other_words.back() ^= 1u;
    MetalShaderWords other(other_words);
    ARMGT_CHECK(other.Compact());
    const auto copy = code;
    std::array<const std::uint32_t*, 8> addresses{};
    std::vector<std::jthread> workers;
    for (std::size_t i = 0; i < addresses.size(); ++i) {
        workers.emplace_back([&, i] {
            const auto& source = i & 1 ? code : copy;
            addresses[i] = source.data();
            ARMGT_CHECK(std::ranges::equal(source, words));
        });
    }
    workers.clear();
    for (const auto* p : addresses) ARMGT_CHECK(p == copy.data());
    ARMGT_CHECK(code == copy && code == words && !code.Compact());
    ARMGT_CHECK(code != other && other == other_words && code != empty);
    code = {};
    ARMGT_CHECK(code.empty() && copy == words);

    // Publishing compiler output must keep active consumers pinned. A cache
    // hit after all live consumers retire must reconstruct identical words.
    MetalShaderWords active(words);
    auto cold = active.CacheCopy();
    ARMGT_CHECK(cold.Hash() == hash);
    auto sibling = active;
    const auto* original = active.data();
    auto hit = cold;
    hit.PinCachedSource();
    ARMGT_CHECK(hit.data() == original && sibling.data() == original);
    active.Compact();
    sibling.Compact();
    ARMGT_CHECK(hit.data() == original && hit == words);
    hit = {};
    for (std::size_t i = 0; i < addresses.size(); ++i) {
        workers.emplace_back([&, i] {
            auto reader = i & 1 ? cold : sibling;
            reader.PinCachedSource();
            ARMGT_CHECK(reader.Hash() == hash);
            addresses[i] = reader.data();
            ARMGT_CHECK(reader == words);
        });
    }
    workers.clear();
    for (auto* p : addresses) ARMGT_CHECK(p == active.data());
    ARMGT_CHECK(cold == active && cold == words && small.CacheCopy() == small);
}

void TestSharedCompiledWords() {
    using namespace armgt;
    const std::vector<std::uint32_t> guest{0x7e000287u, 0xbf810000u};
    std::vector<std::uint32_t> words(8192, 0x12345678);
    words.front() = 0x07230203;
    MetalVerifiedShaderStage first;
    first.program.gcn = guest;
    first.program.spirv = words;
    first.program.resources1 = 7;
    auto other = first;
    other.program.resources1 = 9;
    ARMGT_CHECK(other.program.gcn.data() == first.program.gcn.data());
    ARMGT_CHECK(other.program.spirv.data() == first.program.spirv.data());
    ARMGT_CHECK(first.program.resources1 == 7);
    std::array<MetalVerifiedShaderProgram, 4> compiled;
    std::vector<std::jthread> workers;
    for (auto& program : compiled) {
        workers.emplace_back([&words, &guest, &program] {
            program.gcn = guest;
            program.spirv = words;
        });
    }
    workers.clear();
    for (const auto& program : compiled) {
        ARMGT_CHECK(program.gcn.data() == first.program.gcn.data());
        ARMGT_CHECK(program.spirv.data() == first.program.spirv.data());
    }
    other.program.gcn = {0x7e000288u, 0xbf810000u};
    ARMGT_CHECK(other.program.gcn != first.program.gcn);
    ARMGT_CHECK(first.program.gcn == guest);
    const auto* original = first.program.spirv.data();
    words.back() ^= 1;
    other.program.spirv = words;
    ARMGT_CHECK(other.program.spirv.data() != original);
    ARMGT_CHECK(first.program.spirv.data()[words.size() - 1] == 0x12345678);
    first = {};
    for (const auto& program : compiled) {
        ARMGT_CHECK(program.spirv.data() == original);
        ARMGT_CHECK(program.spirv.data()[words.size() - 1] == 0x12345678);
    }
}

} // namespace

int main() {
    TestAscOversizedOutput();
    TestCompactCompiledWords();
    TestSharedCompiledWords();
    TestRasterBindingReuse();
    TestLoweredCubeAddressing();
    TestRefreshAroundInactiveImage();
    TestRefreshSampledBindings();
    // The GT7 glyph PS reads an R8_UNORM texture through the alpha selector.
    constexpr std::array glyph{0xec049040u, 0x00100000u, 0x7004c03fu, 0x94800e49u,
                               0x0007e000u, 0u, 0u, 0u};
    const auto texture = armgt::DecodeMetalGuestTexture(glyph, armgt::MetalGuestTextureFormat::R8Unorm,
                                                        armgt::MetalGuestTextureType::Texture2D);
    using S = armgt::MetalGuestSwizzle;
    ARMGT_CHECK(texture && (texture->swizzle == std::array{S::One, S::One, S::One, S::Red}));
    TestLiteralBeyondFallbackWindow();
    TestFallbackBoundary();
    TestTruncatedAndInvalidRecords();
    TestSplitMetadataAndOwnership();
    TestCodeMustBeFullyMapped();
    TestDirectOnlyPassRetries();
    TestDirectContextDemand();
    TestDirectRefresh();
    TestDirectDescriptorRetry();
    TestDirectAsyncFallback();
    TestDirectResolveAdmission();
    TestDirectRefusedRotation();
    TestDirectStarvedAdmission();
    TestDirectQueuePressure();
    TestShaderSelection();
    TestLinearBufferDescriptors();
    TestBufferRecipeBounds();
    TestTessellationStageInputs();
    TestGuestImageLayout();
    TestThin2DMipChain();
    TestThin2DR8Uint();
    TestSparseDepth16Tiling();
    TestThinPrtBc7AndAllBpps();
    TestThinPrtBc7TileOffsets();
    TestImageMinLodDecoding();
    TestR16FloatMipChain();
    TestBc4Volume();
    TestPackedFloatVolume();
    TestHdrAttachmentAlias();
    TestResizedColorBacking();
    TestDisplayImage();
    TestFloatDepthImage();
    TestPixelSamplers();
    TestGuestSamplerState();
    TestScalarPointerBuffer();
    TestFastSingleLoadBufferAndColorCache();
    std::puts("[PASS] test_metal_guest_shader");
    return 0;
}
