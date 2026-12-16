#include "armgt/metal_backend.hpp"
#include "armgt/guest_memory_map.hpp"
#include "metal_geometry_pipeline.h"
#include "metal_msl_library.h"
#include "metal_pipeline_archives.h"
#include "test_check.hpp"

#include <array>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <optional>
#include <string_view>

namespace {

using namespace armgt;

constexpr std::array fixture_names{"export.comp", "geometry.comp", "pull.vert", "fragment.frag", "feedback.frag"};
constexpr std::array fixtures{
    R"GLSL(
#version 450
layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 3) readonly buffer Assembly { uint words[]; } packet;
layout(std430, set = 0, binding = 4) buffer Ring { uint words[]; } ring;
layout(std430, set = 0, binding = 9) readonly buffer Guest { uint words[]; } guest;

void main() {
    uint endpoint = gl_GlobalInvocationID.x;
    if (endpoint >= (packet.words.length() - 4) / 4 || endpoint >= ring.words.length() / 4) return;
    uint endpoint_offset = endpoint * 4;
    ring.words[endpoint_offset] = packet.words[4 + endpoint_offset] + guest.words[0];
    ring.words[endpoint_offset + 1] = packet.words[4 + endpoint_offset + 1];
}
)GLSL",
    R"GLSL(
#version 450
layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 6) readonly buffer Ring { uint words[]; } ring;
layout(std430, set = 0, binding = 7) buffer Scratch { uint words[]; } scratch_out;

const uint index_offset = 4 + 4 * 9;
const uint stride = index_offset + 6;

void main() {
    uint primitive = gl_GlobalInvocationID.x;
    if (primitive >= ring.words.length() / 8 || primitive >= scratch_out.words.length() / stride) return;
    uint base = primitive * stride;
    uint vertex = ring.words[primitive * 8];
    uint kind = ring.words[primitive * 8 + 1];
    uint layer = ring.words[primitive * 8 + 5];
    const vec4 corners[4] = vec4[4](vec4(-0.5, -0.5, 0, 1), vec4(0.5, -0.5, 0, 1),
                                   vec4(-0.5, 0.5, 0, 1), vec4(0.5, 0.5, 0, 1));
    bool triangle = kind == 4;
    vec4 color = vertex % 2 == 0 ? vec4(1, 0, 0, 1) : vec4(0, 1, 0, 1);
    if (triangle) color.b = 1;
    scratch_out.words[base] = triangle ? 3 : 4;
    scratch_out.words[base + 1] = kind == 1 ? 0 : triangle ? 3 : 6;
    scratch_out.words[base + 2] = kind == 2 ? 1 : 0;
    scratch_out.words[base + 3] = 0;
    for (uint i = 0; i < 4; ++i) {
        uint vertex_offset = base + 4 + i * 9;
        for (uint c = 0; c < 4; ++c) {
            scratch_out.words[vertex_offset + c] = floatBitsToUint(corners[i][c]);
            scratch_out.words[vertex_offset + 5 + c] = floatBitsToUint(color[c]);
        }
        scratch_out.words[vertex_offset + 4] = layer;
    }
    const uint order[6] = uint[6](0, 1, 2, 2, 1, 3);
    for (uint i = 0; i < 6; ++i) {
        scratch_out.words[base + index_offset + i] = primitive * 4 + order[i];
    }
    if (kind == 3) scratch_out.words[base + index_offset + 5] = primitive * 4 + 4;
}
)GLSL",
    R"GLSL(
#version 450
#extension GL_ARB_shader_viewport_layer_array : require
layout(std430, set = 0, binding = 2) readonly buffer Scratch { uint words[]; } scratch_in;
layout(location = 0) out vec4 color;

const uint stride = 4 + 4 * 9 + 6;

void main() {
    uint index = uint(gl_VertexIndex);
    uint primitive = index / 4;
    if (primitive >= scratch_in.words.length() / stride) {
        gl_Position = vec4(0, 0, 0, 1);
        gl_Layer = 0;
        color = vec4(0);
        return;
    }
    uint at = primitive * stride + 4 + (index % 4) * 9;
    gl_Position = vec4(uintBitsToFloat(scratch_in.words[at]),
                       uintBitsToFloat(scratch_in.words[at + 1]),
                       uintBitsToFloat(scratch_in.words[at + 2]),
                       uintBitsToFloat(scratch_in.words[at + 3]));
    gl_Layer = int(scratch_in.words[at + 4]);
    color = vec4(uintBitsToFloat(scratch_in.words[at + 5]),
                 uintBitsToFloat(scratch_in.words[at + 6]),
                 uintBitsToFloat(scratch_in.words[at + 7]),
                 uintBitsToFloat(scratch_in.words[at + 8]));
}
)GLSL",
    R"GLSL(
#version 450
layout(location = 0) in vec4 color;
layout(location = 0) out vec4 output_color;
void main() {
    output_color = color.b > 0.5
        ? vec4(gl_FragCoord.xy * (2.0 / 255.0), gl_FrontFacing ? 1 : 0, 1)
        : color;
}
)GLSL",
    R"GLSL(
#version 450
#extension GL_EXT_samplerless_texture_functions : require
layout(set = 0, binding = 0) uniform texture2D previous;
layout(location = 0) in vec4 color;
layout(location = 0) out vec4 result;
void main() {
    result = vec4(texelFetch(previous, ivec2(16), 0).bgr, color.a);
}
)GLSL",
};

void WriteFixtures(std::string_view directory) {
    for (std::size_t i = 0; i < fixtures.size(); ++i) {
        std::ofstream file(std::string(directory) + "/" + fixture_names[i]);
        ARMGT_CHECK(file << fixtures[i]);
    }
}

std::vector<std::uint32_t> ReadSpirv(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    ARMGT_CHECK(file);
    const auto size = static_cast<std::streamoff>(file.tellg());
    ARMGT_CHECK(size > 0 && size % sizeof(std::uint32_t) == 0 && size <= 8 * 1024 * 1024);
    std::vector<std::uint32_t> words(size / sizeof(std::uint32_t));
    file.seekg(0);
    ARMGT_CHECK(file.read(reinterpret_cast<char*>(words.data()), size));
    return words;
}

using Pixel = std::array<std::uint8_t, 4>;
constexpr Pixel red{255, 0, 0, 255};
constexpr Pixel green{0, 255, 0, 255};
constexpr Pixel blue{0, 0, 255, 255};

enum class LastRecord : std::uint32_t { Quad, Empty, Overflow, InvalidIndex, Triangle };

struct DrawCase {
    const char* name;
    std::uint32_t primitives = 1;
    LastRecord last_record = LastRecord::Quad;
    std::uint32_t layer = 0;
    std::uint32_t target_layers = 1;
    MetalColorSlices color_slices;
    std::optional<MetalDepthSlices> stencil_slices;
    bool invalid_assembly = false;
    bool cull_front = false;
    bool cull_back = false;
    bool clockwise = false;
    std::optional<MTLViewport> viewport;
    std::uint32_t sample_x = 16;
    std::uint32_t sample_y = 16;
    std::uint32_t index_count = 6;
    std::uint32_t error = 0;
    Pixel first_slice = red;
    Pixel second_slice = blue;
};

void CheckDraw(id<MTLCommandQueue> queue, const MetalGeometryPipeline& pipeline, const DrawCase& test) {
    id<MTLDevice> device = queue.device;
    const auto endpoints = test.primitives * 2;
    const auto bytes = (4 + endpoints * 4) * sizeof(std::uint32_t);
    constexpr auto offset = 16u;
    id<MTLBuffer> packet = [device newBufferWithLength:bytes + 64 options:MTLResourceStorageModeShared];
    ARMGT_CHECK(packet);
    // Reserve non-draw bytes before and after the exact endpoint packet.
    std::memset(packet.contents, 0xf0, packet.length);
    auto* assembly = static_cast<std::uint32_t*>(packet.contents) + offset / sizeof(std::uint32_t);
    std::memset(assembly, 0, bytes);
    assembly[0] = test.invalid_assembly;
    for (std::uint32_t primitive = 0; primitive < test.primitives; ++primitive) {
        assembly[4 + primitive * 8] = primitive + 1;
        assembly[4 + primitive * 8 + 5] = test.layer;
    }
    assembly[4 + (test.primitives - 1) * 8 + 1] = static_cast<std::uint32_t>(test.last_record);
    const std::uint32_t guest_data = 1;
    id<MTLBuffer> guest = [device newBufferWithBytes:&guest_data length:sizeof(guest_data)
                                             options:MTLResourceStorageModeShared];
    ARMGT_CHECK(guest);
    const std::array<MetalTessellationResource, 1> resources{
        MetalTessellationBuffer{guest, 0, guest.length},
    };

    auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                          width:32 height:32 mipmapped:NO];
    descriptor.usage = MTLTextureUsageRenderTarget;
    if (test.target_layers > 1) {
        descriptor.textureType = MTLTextureType2DArray;
        descriptor.arrayLength = test.target_layers;
    }
    id<MTLTexture> color = [device newTextureWithDescriptor:descriptor];
    ARMGT_CHECK(color);
    if (test.target_layers > 1) {
        std::array<Pixel, 32 * 32> guard;
        guard.fill(green);
        for (std::uint32_t slice = 0; slice < test.target_layers; ++slice) {
            [color replaceRegion:MTLRegionMake2D(0, 0, 32, 32) mipmapLevel:0 slice:slice
                       withBytes:guard.data() bytesPerRow:32 * sizeof(Pixel) bytesPerImage:sizeof(guard)];
        }
    }
    MetalRasterTarget target{
        .color = color, .clear_color = MTLClearColorMake(0, 0, 1, 1), .viewport = test.viewport,
        .color_slices = test.color_slices,
    };
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    constexpr NSUInteger stencil_row_bytes = 256;
    constexpr auto stencil_layer_bytes = stencil_row_bytes * 32;
    id<MTLBuffer> stencil_readback = nil;
    std::uint32_t covered_stencil_layer = 0;
    if (test.stencil_slices) {
        descriptor.pixelFormat = MTLPixelFormatStencil8;
        descriptor.storageMode = MTLStorageModePrivate;
        target.stencil = [device newTextureWithDescriptor:descriptor];
        target.stencil_slices = *test.stencil_slices;
        target.stencil_refs = {0x80, 0x80};
        const MetalStencilFace test_bit{
            .compare = MetalDepthCompare::Equal, .pass = MetalStencilOp::Zero, .read_mask = 0x80, .write_mask = 0xff,
        };
        target.depth_state = CreateMetalDepthState(device, MetalDepthCompare::Always, false,
                                                   MetalStencilState{test_bit, test_bit});
        ARMGT_CHECK(target.stencil && target.depth_state);
        covered_stencil_layer = test.stencil_slices->first + test.layer;
        for (std::uint32_t slice = 0; slice < test.target_layers; ++slice) {
            auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.stencilAttachment.texture = target.stencil;
            pass.stencilAttachment.slice = slice;
            pass.stencilAttachment.loadAction = MTLLoadActionClear;
            pass.stencilAttachment.storeAction = MTLStoreActionStore;
            pass.stencilAttachment.clearStencil = slice == covered_stencil_layer ? 0x81 : 0x11;
            id<MTLRenderCommandEncoder> clear = [commands renderCommandEncoderWithDescriptor:pass];
            ARMGT_CHECK(clear);
            [clear endEncoding];
        }
    }
    std::size_t budget = 2 * 1024 * 1024;
    MetalGeometryDrawStatus status;
    std::string error;
    if (!pipeline.Encode(commands, target, {packet, offset, bytes}, endpoints, test.cull_front, test.cull_back,
                         test.clockwise, resources, {}, {}, budget, status, error)) {
        std::fprintf(stderr, "%s encoding failed: %s\n", test.name, error.c_str());
        std::abort();
    }
    if (target.stencil) {
        stencil_readback = [device newBufferWithLength:test.target_layers * stencil_layer_bytes
                                               options:MTLResourceStorageModeShared];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        ARMGT_CHECK(stencil_readback && blit);
        for (std::uint32_t slice = 0; slice < test.target_layers; ++slice) {
            [blit copyFromTexture:target.stencil sourceSlice:slice sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(32, 32, 1) toBuffer:stencil_readback destinationOffset:slice * stencil_layer_bytes
           destinationBytesPerRow:stencil_row_bytes destinationBytesPerImage:stencil_layer_bytes];
        }
        [blit endEncoding];
    }
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "%s GPU command failed: %s\n", test.name,
                     commands.error.localizedDescription.UTF8String);
        std::abort();
    }
    if (status.Error() != test.error || status.IndexCount() != test.index_count) {
        std::fprintf(stderr, "%s produced %u indices and error %u, expected %u indices and error %u\n",
                     test.name, status.IndexCount(), status.Error(), test.index_count, test.error);
        std::abort();
    }
    const std::array expected{test.first_slice, test.second_slice};
    for (std::uint32_t layer = 0; layer < test.target_layers; ++layer) {
        Pixel pixel{};
        [color getBytes:pixel.data() bytesPerRow:pixel.size() bytesPerImage:pixel.size()
              fromRegion:MTLRegionMake2D(test.sample_x, test.sample_y, 1, 1) mipmapLevel:0 slice:layer];
        const auto wanted = layer >= test.color_slices.first && layer < test.color_slices.End()
            ? expected[layer - test.color_slices.first] : green;
        if (pixel != wanted) {
            std::fprintf(stderr, "%s layer %u produced RGBA %u,%u,%u,%u, expected %u,%u,%u,%u\n",
                         test.name, layer, pixel[0], pixel[1], pixel[2], pixel[3],
                         wanted[0], wanted[1], wanted[2], wanted[3]);
            std::abort();
        }
        if (stencil_readback) {
            const auto* data = static_cast<const std::uint8_t*>(stencil_readback.contents) + layer * stencil_layer_bytes;
            const bool covered = layer == covered_stencil_layer;
            ARMGT_CHECK(data[test.sample_y * stencil_row_bytes + test.sample_x] == (covered ? 0 : 0x11));
            ARMGT_CHECK(data[0] == (covered ? 0x81 : 0x11));
        }
    }
}

void CheckGeometryFeedback(MetalVerifiedGeometryPrograms programs, bool sample_mirror) {
    constexpr std::uint64_t base = 0x7201000000;
    constexpr auto color = base + kPs4PageSize;
    constexpr auto readback = color + kPs4PageSize;
    constexpr auto mirror = readback + kPs4PageSize;
    const auto sample = sample_mirror ? mirror : color;
    char path[] = "/tmp/armgt-geometry-feedback.XXXXXX";
    GuestMemoryMap memory;
    const auto fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, 3 * kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(0, base, 3 * kPs4PageSize, 0, 3, path, false) == Status::Ok);
    if (sample_mirror)
        ARMGT_CHECK(memory.MapRegion(1, mirror, kPs4PageSize, kPs4PageSize, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    constexpr std::uint32_t end = 0xbf810000u;
    std::array<std::uint8_t, 28> orb{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
    const std::uint32_t length = sizeof(end) << 8;
    std::memcpy(orb.data() + 8, &length, sizeof(length));
    ARMGT_CHECK(memory.WriteDirect(base, &end, sizeof(end)));
    ARMGT_CHECK(memory.WriteDirect(base + sizeof(end), orb.data(), orb.size()));
    for (auto* program : {&programs.export_stage.program, &programs.geometry_stage.program,
                          &programs.copy_shader, &programs.fragment.program}) program->gcn = {end};
    programs.export_stage.buffers.push_back({0, 9, 0, 4, 0, {}});
    programs.fragment.images.push_back({0, 0, 0, MetalGuestTextureFormat::Rgba8Unorm,
                                       MetalGuestTextureType::Texture2D, {}});
    MetalBackendConfig config{.create_window = false};
    config.verified_geometry_programs.push_back(std::move(programs));
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    std::array<Pixel, 32 * 32> pixels;
    pixels.fill(red);
    ARMGT_CHECK(memory.WriteDirect(color, pixels.data(), sizeof(pixels)));
    const std::array setup{
        0xc0047600u, 0x08u, std::uint32_t(base >> 8), 0u, 0u, 0u,
        0xc0047600u, 0x48u, std::uint32_t(base >> 8), 0u, 0u, 0u,
        0xc0047600u, 0x88u, std::uint32_t(base >> 8), 0u, 0u, 0u,
        0xc0047600u, 0xc8u, std::uint32_t(base >> 8), 0u, 0u, 0u,
        0xc0047600u, 0xccu, std::uint32_t(base + 0x800), std::uint32_t(base >> 32) | (4u << 16), 1u, 0u,
        0xc0087600u, 0x0cu, std::uint32_t(sample >> 8), 10u << 20, 31u | (31u << 14),
        (9u << 28) | (8u << 20) | 0xfacu, 31u << 13, 0u, 0u, 0u,
        0xc0017900u, 0x242u, 2u, 0xc0016900u, 0x2d5u, 0xb0u,
        0xc0016900u, 0x1c5u, 9u, 0xc0026900u, 0x08eu, 0xfu, 0xfu,
        0xc0016900u, 0x200u, 0u, 0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0066900u, 0x318u, std::uint32_t(color >> 8), 3u, 15u, 0u, 0x28u, 8u,
    };
    backend.SubmitGfx(setup.data(), setup.size(), nullptr, 0);
    constexpr std::array draw{0xc0012d00u, 2u, 2u};
    constexpr std::array dma{0xc0055000u, 0u, std::uint32_t(color), std::uint32_t(color >> 32),
        std::uint32_t(readback), std::uint32_t(readback >> 32), std::uint32_t(sizeof(pixels))};
    unsigned submitted = 0;
    for (auto count : {2u, 1u, 2u}) {
        submitted += count;
        std::vector<std::uint32_t> draws;
        for (unsigned i = 0; i < count; ++i) draws.insert(draws.end(), draw.begin(), draw.end());
        backend.SubmitGfx(draws.data(), draws.size(), nullptr, 0);
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        if (backend.GetTelemetry().graphics_submissions_rejected)
            std::fprintf(stderr, "Geometry feedback rejected: %s\n", backend.LastError().c_str());
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
        ARMGT_CHECK(backend.GetTelemetry().geometry_draws_encoded == submitted);
        ARMGT_CHECK(memory.ReadNonFaulting(readback, pixels.data(), sizeof(pixels)));
        // Each draw swaps the quad's red and blue channels. Pixels outside it stay red.
        for (unsigned y = 0; y < 32; ++y) {
            for (unsigned x = 0; x < 32; ++x) {
                const auto expected = (submitted % 2) && x >= 8 && x < 24 && y >= 8 && y < 24 ? blue : red;
                if (pixels[y * 32 + x] != expected)
                    std::fprintf(stderr, "%u geometry draws, pixel (%u,%u) red=%u blue=%u\n",
                                 count, x, y, pixels[y * 32 + x][0], pixels[y * 32 + x][2]);
                ARMGT_CHECK(pixels[y * 32 + x] == expected);
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--write-fixtures") {
        WriteFixtures(argv[2]);
        return 0;
    }
    ARMGT_CHECK(argc == 6);
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        ARMGT_CHECK(device);
        MetalVerifiedGeometryPrograms programs;
        programs.export_stage.program.spirv = ReadSpirv(argv[1]);
        programs.geometry_stage.program.spirv = ReadSpirv(argv[2]);
        programs.vertex_pull_spirv = ReadSpirv(argv[3]);
        programs.fragment.program.spirv = ReadSpirv(argv[4]);
        programs.layout = {
            .input_vertex_dwords = 4,
            .max_vertices = 4,
            .max_indices = 6,
            .component_count = 9,
            .layer_component = 4,
            .es_input_binding = 3,
            .es_output_binding = 4,
            .gs_input_binding = 6,
            .gs_output_binding = 7,
            .pull_scratch_binding = 2,
        };
        std::string error;
        auto feedback = programs;
        feedback.fragment.program.spirv = ReadSpirv(argv[5]);
        CheckGeometryFeedback(feedback, false);
        CheckGeometryFeedback(std::move(feedback), true);
        char directory[] = "/tmp/armgt-geometry-archive-XXXXXX";
        ARMGT_CHECK(::mkdtemp(directory));
        MetalFunctionCache functions;
        MetalPipelineArchives archives;
        const auto build = [&](bool flip, bool stencil = false) {
            return MetalGeometryPipeline::Create(device, programs, MTLPixelFormatRGBA8Unorm,
                MTLPixelFormatInvalid, {}, flip, functions, archives, error, stencil);
        };
        // The memory-limited launcher disables archives. Exercise that path
        // before checking persistence with a nonzero archive budget.
        ARMGT_CHECK(::setenv("ARMGT_MAX_ARCHIVE_MB", "0", 1) == 0);
        archives.Open(device, directory);
        ARMGT_CHECK(build(true));
        archives.Flush();
        ARMGT_CHECK(archives.Hits() == 0 && archives.Misses() == 0);
        ARMGT_CHECK(std::filesystem::is_empty(directory));
        functions.Clear();
        ARMGT_CHECK(::setenv("ARMGT_MAX_ARCHIVE_MB", "32", 1) == 0);
        archives.Open(device, directory);
        ARMGT_CHECK(build(true) && archives.Misses() == 4);
        archives.Flush();
        functions.Clear();
        archives.Open(device, directory);
        const auto pipeline = build(true);
        if (!pipeline) {
            std::fprintf(stderr, "Geometry pipeline creation failed: %s\n", error.c_str());
            return 1;
        }
        ARMGT_CHECK(archives.Hits() == 4 && archives.Misses() == 0);
        ARMGT_CHECK(pipeline->ExportBindings().size() == 1 &&
                    pipeline->ExportBindings()[0].descriptor_binding == 9);
        ARMGT_CHECK(pipeline->GeometryBindings().empty() && pipeline->FragmentBindings().empty());
        id<MTLCommandQueue> queue = [device newCommandQueue];
        ARMGT_CHECK(queue);

        constexpr std::array cases{
            DrawCase{.name = "Single quad"},
            DrawCase{.name = "Primitive order at the endpoint limit", .primitives = 4096,
                     .index_count = 24576, .first_slice = green},
            DrawCase{.name = "Empty last primitive", .primitives = 130, .last_record = LastRecord::Empty, .index_count = 774},
            DrawCase{.name = "Late GS overflow", .primitives = 130, .last_record = LastRecord::Overflow,
                     .index_count = 0, .error = 8, .first_slice = blue},
            DrawCase{.name = "Late out of bounds index", .primitives = 130, .last_record = LastRecord::InvalidIndex,
                     .index_count = 0, .error = 16, .first_slice = blue},
            DrawCase{.name = "Invalid assembly", .invalid_assembly = true, .index_count = 0, .error = 1, .first_slice = blue},
            DrawCase{.name = "Invalid target layer", .layer = 1, .index_count = 0, .error = 32, .first_slice = blue},
            DrawCase{.name = "Layered render", .layer = 1, .target_layers = 2,
                     .color_slices = {0, 2}, .first_slice = blue, .second_slice = red},
            DrawCase{.name = "Layer relative to nonzero first slice", .layer = 1, .target_layers = 6,
                     .color_slices = {2, 2}, .first_slice = blue, .second_slice = red},
            DrawCase{.name = "Both faces culled", .cull_front = true, .cull_back = true, .first_slice = blue},
        };
        for (const auto& test : cases) {
            CheckDraw(queue, *pipeline, test);
        }
        const auto stencil_pipeline = build(true, true);
        ARMGT_CHECK(stencil_pipeline);
        CheckDraw(queue, *stencil_pipeline, {
            .name = "Geometry layer relative to an independent stencil view", .layer = 1, .target_layers = 6,
            .color_slices = {2, 2}, .stencil_slices = MetalDepthSlices{1, 2}, .first_slice = blue, .second_slice = red,
        });

        // The two guest Y scales (+10 and -10) share the Metal viewport rectangle.
        // The triangle's framebuffer winding changes with the sign.
        constexpr MTLViewport viewport{8, 10, 24, 20, 0, 1};
        const auto unflipped_pipeline = build(false);
        ARMGT_CHECK(unflipped_pipeline);
        archives.Flush();
        std::filesystem::remove_all(directory);
        CheckDraw(queue, *pipeline, {
            .name = "Positive Y clockwise front", .last_record = LastRecord::Triangle, .cull_back = true,
            .clockwise = true, .viewport = viewport, .sample_x = 24, .sample_y = 15,
            .index_count = 3, .first_slice = {49, 31, 255, 255},
        });
        CheckDraw(queue, *pipeline, {
            .name = "Positive Y counterclockwise back", .last_record = LastRecord::Triangle, .cull_back = true,
            .viewport = viewport, .sample_x = 24, .sample_y = 15, .index_count = 3, .first_slice = blue,
        });
        CheckDraw(queue, *pipeline, {
            .name = "Positive Y back survives front culling", .last_record = LastRecord::Triangle, .cull_front = true,
            .viewport = viewport, .sample_x = 24, .sample_y = 15,
            .index_count = 3, .first_slice = {49, 31, 0, 255},
        });
        CheckDraw(queue, *unflipped_pipeline, {
            .name = "Negative Y counterclockwise front", .last_record = LastRecord::Triangle, .cull_back = true,
            .viewport = viewport, .sample_x = 24, .sample_y = 24,
            .index_count = 3, .first_slice = {49, 49, 255, 255},
        });
        CheckDraw(queue, *unflipped_pipeline, {
            .name = "Negative Y clockwise back", .last_record = LastRecord::Triangle, .cull_back = true,
            .clockwise = true, .viewport = viewport, .sample_x = 24, .sample_y = 24,
            .index_count = 3, .first_slice = blue,
        });
    }
}
