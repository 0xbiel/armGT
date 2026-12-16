#include "capture.hpp"
#include "capture_pm4.hpp"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_color_attachment.hpp"
#include "armgt/metal_draw_geometry.hpp"
#include "armgt/metal_tessellation_shader.hpp"

#include <algorithm>
#include <charconv>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace armgt::compare {
namespace {

using Address = std::uint64_t;
using Word = std::uint32_t;
using Blob = std::vector<std::byte>;
using Stage = MetalGuestGraphicsStage;
constexpr Address MiB = 1u << 20;
constexpr Address limit = Address{1} << 40;
constexpr Address page_mask = kPs4PageSize - 1;
constexpr Address max_output = 64 * MiB;
constexpr Address max_raw_commands = 4 * MiB;
constexpr std::string_view lut_digest = "977fca0d6ab63915d53f1c8c55358795c26f6dda7ec7add27355d0692350c0ed";

std::optional<Address> Option(const char* key, bool hexadecimal = false) {
    const auto* text = std::getenv(key);
    if (!text) return {};
    std::string_view value{text};
    const bool hex = value.starts_with("0x");
    if (hex) value.remove_prefix(2);
    Address n = 0;
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, n, (hex || hexadecimal) ? 16 : 10);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("invalid capture selector");
    return n;
}

std::string Digest(const MetalGuestShader& shader) {
    if (shader.code.empty() || shader.code.size() > kMaxMetalGraphicsShaderWords) return {};
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> bytes{};
    CC_SHA256(shader.code.data(), static_cast<CC_LONG>(shader.code.size() * sizeof(Word)), bytes.data());
    std::string hex;
    for (auto v : bytes) {
        hex += "0123456789abcdef"[v >> 4];
        hex += "0123456789abcdef"[v & 15];
    }
    return hex;
}

bool RoomFor(const char* path, Address bytes) {
    struct statvfs space{};
    return ::statvfs(path, &space) == 0 && space.f_frsize &&
           space.f_bavail >= (bytes + space.f_frsize - 1) / space.f_frsize;
}

bool DestinationReady(const std::string& path, Address budget) {
    struct stat st{};
    if (path.empty() || path.front() != '/' || path.back() == '/' ||
        ::lstat(path.c_str(), &st) == 0 || errno != ENOENT) return false;
    const auto parent = std::filesystem::canonical(std::filesystem::path(path).parent_path());
    for (auto dir = parent; dir.has_relative_path(); dir = dir.parent_path()) {
        if (!std::filesystem::exists(dir / ".git")) continue;
        if (*parent.lexically_relative(dir).begin() != "local" ||
            !std::filesystem::exists(dir / "compare/replay.mm")) return false;
        break;
    }
    const auto required = budget + max_raw_commands + 16 * MiB;
    return RoomFor(parent.c_str(), required) && RoomFor("/", 25'000'000'000ull + required);
}

// Exclusive, owner-only creation. Publish the manifest last. Never open
// existing files for writing, even if a stale trigger survived a crash.
struct File {
    int fd;
    explicit File(int fd) : fd(fd) {
        if (fd < 0) throw std::runtime_error("private capture file creation failed");
    }
    File(const File&) = delete;
    ~File() { if (fd >= 0) ::close(fd); }
    void Write(std::span<const std::byte> bytes) {
        while (!bytes.empty()) {
            const auto written = ::write(fd, bytes.data(), bytes.size());
            if (written < 0 && errno == EINTR) continue;
            if (written <= 0) throw std::runtime_error("capture write failed");
            bytes = bytes.subspan(static_cast<std::size_t>(written));
        }
    }
    void Finish() {
        if (::close(std::exchange(fd, -1)) != 0) throw std::runtime_error("capture close failed");
    }
};

struct Output {
    std::string name;
    const char* kind;
    Address address;
    Address size;
    std::string_view format = "bytes";
    Address width = 0, height = 0, layers = 1, row = 0;
};

std::string_view LinearFormat(const MetalColorSurface& target) {
    if (target.tiling != MetalColorTiling::Linear || target.IsMultisampled()) return "bytes";
    switch (target.encoding) {
    case MetalColorEncoding::Srgb:
    case MetalColorEncoding::Unorm:
        return target.order == MetalColorOrder::Rgba ? "rgba8" : "bgra8";
    case MetalColorEncoding::R32Float: return "r32f";
    case MetalColorEncoding::R16Float: return "r16f";
    case MetalColorEncoding::Rgba16Float: return "rgba16f";
    case MetalColorEncoding::Rgba32Float: return "rgba32f";
    default: return "bytes";
    }
}

// One immutable input image shared by the ordered draws in a single
// pre-encode slice. Every read passes through the normal GPU ownership
// protocol. Round up mappings only, never the bytes written to disk.
class Snapshot {
public:
    Snapshot(const MetalShaderInputMemory& memory, Address budget)
        : memory_(memory), generation_(memory.map.MappingGeneration()), budget_(budget) {}

    bool Issue(const char* reason) {
        if (std::ranges::find(issues_, reason) == issues_.end()) issues_.emplace_back(reason);
        return false;
    }

    bool Read(Address addr, Address size, const char* reason, std::span<std::byte> copy = {}) {
        if (!addr || !size || addr >= limit || size > limit - addr ||
            (!copy.empty() && copy.size() != size)) return Issue(reason);
        auto next = inputs_.upper_bound(addr);
        if (next != inputs_.begin()) {
            const auto& [start, data] = *std::prev(next);
            const auto offset = addr - start;
            if (offset <= data.size() && size <= data.size() - offset) {
                if (!copy.empty()) std::memcpy(copy.data(), data.data() + offset, size);
                return true;
            }
        }
        if (size > budget_ - bytes_ || inputs_.size() >= 8192) return Issue("input-budget");
        if (!memory_.map.HasUniqueMappedCoverage({addr, size})) return Issue(reason);
        Blob data(size);
        bool gpu = false;
        if (memory_.HasReader() ? !memory_.Read(addr, data)
                                : !memory_.map.ReadSubresource(addr, data.data(), size, &gpu) || gpu)
            return Issue(reason);
        if (!copy.empty()) std::memcpy(copy.data(), data.data(), size);
        auto& dst = inputs_[addr];
        bytes_ += size - dst.size();
        dst = std::move(data);
        return true;
    }

    bool Shader(const MetalGuestGraphicsProgram& program) {
        // FindMetadata may search memory for OrbShdr. Persist the verified
        // executable and its exact record only, never that search window.
        const auto address = program.Address();
        auto binary = ReadMetalGuestShader(memory_.map, address, kMaxMetalGraphicsShaderWords);
        if (!binary || binary->record_offset >= limit - address)
            return Issue("shader-code-or-metadata");
        return Read(address, binary->code.size() * sizeof(Word), "shader-code") &&
               Read(address + binary->record_offset, binary->record.size(), "shader-metadata");
    }

    // Only the actual SRT interpreter and compiler can request these small
    // fetch program / descriptor table reads. Disable all fast-read reuse.
    MetalShaderInputMemory TracedMemory() {
        return {memory_.map, [this](Address address, std::span<std::byte> bytes) noexcept {
            try {
                if (bytes.size() > 256 * 1024 || ++table_reads_ > 65536)
                    return Issue("descriptor-budget");
                return Read(address, bytes.size(), "shader-table", bytes);
            } catch (...) {
                reader_failed_ = true;
                return false;
            }
        }};
    }

    void Bind(const MetalShaderInputMemory& traced, const MetalGuestGraphicsProgram& program,
              const MetalGuestViewport& viewport, const MetalVerifiedShaderStage& stage) {
        // Resolve every verified descriptor, including those optimized out
        // by the reference compiler. The Direct compiler can still use them.
        using Kind = MetalTessellationResourceKind;
        std::vector<MetalTessellationBinding> bindings;
        for (const auto& buffer : stage.buffers) {
            if (buffer.kind == MetalVerifiedShaderBuffer::Kind::GdsBuffer)
                Issue("gds-contents");
            else if (buffer.kind == MetalVerifiedShaderBuffer::Kind::Guest)
                bindings.push_back({Kind::StorageBuffer, buffer.descriptor_set, buffer.descriptor_binding,
                                    0, {}, 1, false, buffer.writable});
        }
        const auto first_image = bindings.size();
        for (const auto& image : stage.images)
            bindings.push_back({image.writable ? Kind::StorageTexture : Kind::Texture, image.descriptor_set,
                                image.descriptor_binding, 0, {}, 1, false, image.writable});
        if (stage.bind_shadgt_aux_data) bindings.push_back({Kind::PushConstants, 0, 0, 0, {}, 1, true});
        std::string error;
        const auto inputs = PrepareMetalShaderStageInputs(traced, program, stage, viewport, bindings, error);
        if (!inputs) {
            Issue("shader-binding");
            return;
        }
        for (std::size_t i = 0; i < inputs->guest_buffers.size(); ++i) {
            const auto& source = inputs->guest_buffers[i];
            if (source.open_ended) Issue("open-ended-buffer");
            else if (Read(source.address, source.byte_size, "shader-buffer") && inputs->guest_buffer_writable[i])
                AddOutput({"buffer", "compute", source.address, source.byte_size});
        }
        for (std::size_t i = 0; i < stage.images.size(); ++i) {
            if (!stage.images[i].writable) continue;
            const auto* image = inputs->GetTexture(inputs->bindings.at(first_image + i));
            if (!image || !image->address || image->mips.empty()) {
                Issue("storage-texture");
                continue;
            }
            for (const auto& mip : image->mips) {
                const auto size = image->GuestLayerBytes(mip) * image->layers;
                const auto addr = image->address + mip.guest_offset;
                if (Read(addr, size, "storage-mip")) AddOutput({"image", "compute", addr, size});
            }
        }
        for (const auto& image : inputs->textures) {
            if (!image.address || image.mips.empty()) {
                Issue("unbacked-texture");
                continue;
            }
            for (const auto& mip : image.mips) {
                const auto bytes = image.GuestLayerBytes(mip);
                if (image.address >= limit || mip.guest_offset >= limit - image.address ||
                    !image.layers || !bytes || bytes > budget_ / image.layers)
                    Issue("texture-extent");
                else Read(image.address + mip.guest_offset, bytes * image.layers, "texture-mip");
            }
        }
        for (const auto& binding : inputs->bindings) {
            if (const auto* depth = std::get_if<MetalGuestSampledDepth>(&binding)) {
                const auto stride = depth->FeedbackSliceBytes();
                if (!stride || !depth->slices.count || stride > budget_ / depth->slices.End())
                    Issue("sampled-depth-extent");
                else Read(depth->surface.address + stride * depth->slices.first,
                          stride * depth->slices.count, "sampled-depth");
            }
        }
    }

    void Programs(const MetalGuestDraw& draw, const MetalGraphicsProgramCompilers& compilers) {
        if (compilers.direct_only) {
            Issue("raster-requires-reference-capture");
            return;
        }
        const auto shader = [&](Stage which) { return Shader(draw.state.Program(which)); };
        const auto traced = TracedMemory();
        const auto bind = [&](Stage which, const MetalVerifiedShaderStage& stage) {
            Bind(traced, draw.state.Program(which), draw.state.viewport, stage);
        };
        std::string error;
        if (IsMetalPatchDraw(draw)) {
            constexpr std::array stages{Stage::Ls, Stage::Hs, Stage::Vs, Stage::Ps};
            if (!std::ranges::all_of(stages, shader)) return;
            if (compilers.patch) {
                if (const auto p = compilers.patch(traced, draw, error)) {
                    const auto verified = p->Stages();
                    for (std::size_t i = 0; i < stages.size(); ++i)
                        bind(stages[i], *verified[i]);
                    return;
                }
            }
            Issue("patch-verification");
        } else if (IsMetalGeometryLineDraw(draw)) {
            if (!shader(Stage::Es) || !shader(Stage::Gs) || !shader(Stage::Vs) || !shader(Stage::Ps)) return;
            if (compilers.geometry) {
                if (const auto g = compilers.geometry(traced, draw, error)) {
                    bind(Stage::Es, g->export_stage);
                    bind(Stage::Gs, g->geometry_stage);
                    bind(Stage::Ps, g->fragment);
                    return;
                }
            }
            Issue("geometry-verification");
        } else {
            if (draw.state.stage_enable) {
                Issue("unknown-graphics-stages");
                return;
            }
            const bool ps = draw.state.Program(Stage::Ps).Address() != 0;
            if (!shader(Stage::Vs) || (ps && !shader(Stage::Ps))) return;
            if (compilers.raster) {
                if (const auto p = compilers.raster(traced, draw, error)) {
                    bind(Stage::Vs, p->vertex);
                    if (p->fragment) bind(Stage::Ps, *p->fragment);
                    else if (ps) Issue("fragment-verification");
                    return;
                }
            }
            Issue("raster-verification");
        }
    }

    void AddOutput(Output out) {
        for (const auto& old : outputs_) {
            if (out.address == old.address && out.size == old.size && out.format == old.format &&
                out.width == old.width && out.height == old.height && out.layers == old.layers) return;
            if (out.address < old.address + old.size && old.address < out.address + out.size) {
                Issue("overlapping-output-views");
                return;
            }
        }
        if (outputs_.size() >= 64 || out.size > max_output - output_bytes_) {
            Issue("output-budget");
            return;
        }
        output_bytes_ += out.size;
        out.name += std::to_string(outputs_.size());
        outputs_.push_back(std::move(out));
    }

    void Attachments(const MetalGraphicsState& state) {
        std::string error;
        for (std::size_t i = 0; i < kMetalColorTargetCount; ++i) {
            const auto mask = 15u << (4 * i);
            if (!(state.color_export & mask) || !(state.color_target_mask & mask) ||
                !state.ColorTarget(i).base) continue;
            const auto c = ResolveMetalDrawColor(state, i, error);
            if (!c || !c->GuestBackingBytes()) {
                Issue("color-layout");
                continue;
            }
            const auto stride = *c->GuestSliceBytes();
            const auto address = c->address + stride * c->slices.first;
            const auto size = stride * c->slices.count;
            if (Read(address, size, "color-seed")) {
                Output out{"color", "color", address, size};
                const auto row = Address(c->pitch) * c->BytesPerPixel();
                if (const auto fmt = LinearFormat(*c); fmt != "bytes" && row * c->height == stride)
                    out = {"color", "color", address, size, fmt, c->width, c->height, c->slices.count, row};
                AddOutput(std::move(out));
            }
            if (c->cmask) Read(c->cmask->address, c->cmask->bytes, "color-cmask");
            if (c->fmask) Read(c->fmask->address, c->fmask->bytes, "color-fmask");
        }
        const auto depth = ResolveMetalGuestDepth(state.depth, error);
        if (!depth) {
            Issue("depth-layout");
            return;
        }
        if (depth->surface) {
            const auto stride = depth->guest_slice_bytes;
            const auto addr = depth->surface->address + stride * depth->slices.first;
            const auto size = stride * depth->slices.count;
            if (Read(addr, size, "depth-seed")) AddOutput({"depth", "depth", addr, size});
            // An explicit clear replaces the depth plane before the backend
            // would restore any HTILE bytes, including when its VA is zero.
            if (!depth->clear && (state.depth.z_info & (1u << 29)) && state.depth.htile_base) {
                // Same 512-texel padding and eight-by-eight blocks as TiledHtileSliceBytes.
                const auto align = [](Address n) { return (n + 511u) & ~Address{511u}; };
                const auto s = align(depth->surface->width) * align(depth->surface->height) / 16;
                Read((Address(state.depth.htile_base) << 8) + s * depth->slices.first,
                     s * depth->slices.count, "depth-htile");
            }
        }
        if (depth->stencil) {
            const auto& st = *depth->stencil;
            const auto stride = Address(st.width) * st.height * st.sample_count;
            const auto addr = st.address + stride * st.slices.first;
            const auto size = stride * st.slices.count;
            if (Read(addr, size, "stencil-seed")) AddOutput({"stencil", "buffer", addr, size});
        }
    }

    void Draw(const MetalGuestDraw& draw, const MetalGraphicsProgramCompilers& compilers) {
        if (draw.indirect_args_address || draw.first_instance) {
            Issue("unresolved-indirect");
            return;
        }
        if (draw.indices) {
            const auto& idx = *draw.indices;
            if (draw.state.index_type > 1 || idx.first_index > idx.capacity ||
                draw.count > idx.capacity - idx.first_index) {
                Issue("invalid-index-range");
                return;
            }
            const Address stride = draw.state.index_type ? 4 : 2;
            Read(idx.address + idx.first_index * stride, draw.count * stride, "index-buffer");
        }
        Attachments(draw.state);
        Programs(draw, compilers);
    }

    // This exact kernel has 21 immediate S_BUFFER_LOADs from V#8. Its
    // largest end offset is 176. Use the same scalar Liverpool checks as
    // Buffer::Resolve. Never interpret a shader pointer as a linear buffer
    // solely on the strength of the register number or a short hash.
    void ColorLut(const MetalGuestComputeDispatch& d) {
        constexpr std::array<Word, 3> wg{4, 4, 4}, grid{16, 16, 16}, zero{};
        constexpr Address table_size = 176, volume_size = 64 * 64 * 64 * 8;
        const auto& u = d.user_data;
        const auto texture = DecodeMetalGuestTexture(std::span{u}.first<8>(),
            MetalGuestTextureFormat::Rgba16Float, MetalGuestTextureType::Texture3D);
        if (d.indirect_args_address || d.group_start != zero || d.partial_workgroup_size != zero ||
            d.workgroup_size != wg || d.group_count != grid ||
            d.pgm_rsrc1 != 0x2c00c4u || d.pgm_rsrc2 != 0x1398u || !texture ||
            texture->layout != MetalGuestTextureLayout::Thick1D || texture->layers != 1 ||
            texture->mips.size() != 1 || texture->mips[0].guest_offset ||
            texture->mips[0].width != 64 || texture->mips[0].height != 64 ||
            texture->mips[0].depth != 64 || texture->GuestReadBytes() != volume_size ||
            (u[3] & 0xFFFu) != 0x977u) {
            Issue("lut-dispatch-or-image");
            return;
        }
        Word hi = u[9];
        const auto* raw = std::getenv("ARMGT_DIRECT_LIVERPOOL_RAW");
        if (raw && std::strcmp(raw, "1") == 0) hi &= ~0xff00u;
        const auto stride = (hi >> 16) & 0x3fffu;
        const auto address = Address{u[8]} | (Address{hi & 255u} << 32);
        const auto output = texture->address;
        if (!address || (address & 3u) || (hi & 0xc000ff00u) || (u[11] & 0xc7800000u) ||
            address > limit - table_size || Address{u[10]} * std::max(1u, stride) < table_size ||
            (address < output + volume_size && output < address + table_size)) {
            Issue("lut-scalar-table");
            return;
        }
        Read(address, table_size, "lut-table");
        // The shader can take a no-store branch. Preserve the seed so a
        // matching empty output can never be mistaken for an overwrite.
        if (Read(output, volume_size, "lut-volume-seed"))
            AddOutput({"lut", "compute", output, volume_size});
    }

    void Compute(const MetalBackendConfig& config, const MetalGuestComputeDispatch& d,
                 const MetalGuestGraphicsProgram& shim, const MetalGuestShader& shader,
                 std::string_view digest) {
        if (!Shader(shim)) return;
        if (!memory_.map.MatchesCpuSnapshot(d.shader_address, std::as_bytes(std::span{shader.code}), true)) {
            Issue("compute-code-changed");
            return;
        }
        if (d.indirect_args_address) Read(d.indirect_args_address, 12, "dispatch-arguments");
        if (digest == lut_digest) {
            ColorLut(d);
            return;
        }
        if (config.compile_graphics_programs.direct_only || !config.compile_compute_program) {
            Issue("compute-requires-reference-capture");
            return;
        }
        auto traced = TracedMemory();
        traced.queue = MetalShaderInputMemory::Queue::Compute;
        std::string error;
        const auto program = config.compile_compute_program(memory_.map, d, error, traced.read);
        if (!program || program->unresolved_storage_descriptor) {
            Issue("compute-verification");
            return;
        }
        Bind(traced, shim, {}, program->stage);
    }

    void Save(const std::string& path, Address frame, std::span<const Word> commands, bool raw,
              std::size_t draw_count, std::size_t prefix, bool direct, Word queue = 0,
              std::string_view cs = {}) {
        if (reader_failed_) Issue("reader-error");
        if (outputs_.empty()) Issue("no-readable-output");
        if (memory_.map.MappingGeneration() != generation_) Issue("mapping-changed");
        std::vector<GuestMemoryRange> regions;
        for (const auto& [addr, data] : inputs_) {
            if (!memory_.map.MatchesCpuSnapshot(addr, data, true)) Issue("input-changed-or-unpublished");
            const auto first = addr & ~page_mask;
            const auto end = (addr + data.size() + page_mask) & ~page_mask;
            if (regions.empty() || first > regions.back().address + regions.back().size)
                regions.push_back({first, end - first});
            else
                regions.back().size = std::max(regions.back().size, end - regions.back().address);
        }
        // Each read adds at most two partial pages. At 8192 inputs even
        // the worst-case 64 MiB snapshot maps far below the wire limit.
        if (regions.size() > 4096) {
            Issue("region-budget");
            regions.clear();
            inputs_.clear();
            outputs_.clear();
        }
        std::ostringstream json;
        json.imbue(std::locale::classic());
        const auto stage = cs.empty() ? "raster" : "compute";
        // Selecting a slice cannot turn a fixture or a substituted input
        // into evidence from a live session. The offline runner supplies
        // the validated origin after clearing inherited capture settings.
        const char* source = std::getenv("ARMGT_COMPARE_CAPTURE_SOURCE_ORIGIN");
        const std::string_view origin = source ? source : "captured";
        if (origin != "synthetic" && origin != "derived" && origin != "captured")
            throw std::invalid_argument("invalid source origin");
        json << R"({"version":1,"name":")" << stage << R"(-slice","origin":")"
             << origin << R"(","complete":)"
             << (issues_.empty() ? "true" : "false") << R"(,"issues":[)";
        const char* comma = "";
        for (const auto& issue : issues_) {
            json << comma << '"' << issue << '"';
            comma = ",";
        }
        json << R"(],"capture":{"frame":)" << frame << R"(,"stage":")" << stage
             << R"(","backend":")" << (direct ? "direct" : "legacy") << '"';
        if (source) json << R"(,"source_origin":")" << origin << '"';
        if (!cs.empty()) {
            json << R"(,"cs_sha256":")" << cs << R"(","queue":)" << queue << R"(,"dispatches":1)";
        }
        json << R"(,"draws":)" << draw_count
             << R"(,"leading_draws":)" << prefix
             << R"(,"commands":")" << (raw ? "original" : "reconstructed") << R"("},"regions":[)";
        comma = "";
        for (const auto& [addr, size] : regions) {
            json << comma << R"({"address":)" << addr << R"(,"size":)" << size << '}';
            comma = ",";
        }
        json << R"(],"steps":[)";
        Address offset = commands.size_bytes();
        for (const auto& [addr, data] : inputs_) {
            json << R"({"op":"write","address":)" << addr << R"(,"offset":)" << offset
                 << R"(,"size":)" << data.size() << "},";
            offset += data.size();
        }
        if (queue) json << R"({"op":"asc","queue":)" << queue;
        else json << R"({"op":"gfx")";
        json << R"(,"offset":0,"size":)" << commands.size_bytes()
             << R"(},{"op":"done"},{"op":"sync"}],"outputs":[)";
        comma = "";
        for (const auto& out : outputs_) {
            json << comma << R"({"name":")" << out.name << R"(","kind":")" << out.kind
                 << R"(","address":)" << out.address << R"(,"size":)" << out.size
                 << R"(,"format":")" << out.format << '"';
            if (out.format != "bytes") {
                json << R"(,"width":)" << out.width << R"(,"height":)" << out.height
                     << R"(,"depth":)" << out.layers << R"(,"row_bytes":)" << out.row;
            }
            json << '}';
            comma = ",";
        }
        json << "]}\n";
        const auto text = json.str();
        if (!DestinationReady(path, budget_) || ::mkdir(path.c_str(), 0700) != 0)
            throw std::runtime_error("destination unavailable");
        File dir{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW)};
        constexpr auto flags = O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW;
        File data{::openat(dir.fd, "data.bin", flags, 0600)};
        data.Write(std::as_bytes(commands));
        for (const auto& [addr, bytes] : inputs_) data.Write(bytes);
        data.Finish();
        File manifest{::openat(dir.fd, "workload.json.tmp", flags, 0600)};
        manifest.Write(std::as_bytes(std::span{text}));
        manifest.Finish();
        if (::renameatx_np(dir.fd, "workload.json.tmp", dir.fd, "workload.json", RENAME_EXCL) != 0)
            throw std::runtime_error("manifest publication failed");
        std::fprintf(stderr, "[armgt-compare] capture frame=%llu stage=%s draws=%zu commands=%s bytes=%llu %s\n",
                     static_cast<unsigned long long>(frame), stage, draw_count, raw ? "original" : "reconstructed",
                     static_cast<unsigned long long>(offset), issues_.empty() ? "complete" : "incomplete");
    }

private:
    const MetalShaderInputMemory& memory_;
    Address generation_, budget_, bytes_ = 0, output_bytes_ = 0;
    std::map<Address, Blob> inputs_;
    std::vector<Output> outputs_;
    std::vector<std::string> issues_;
    std::size_t table_reads_ = 0;
    bool reader_failed_ = false;
};

} // namespace

std::unique_ptr<Capture> Capture::FromEnvironment() noexcept {
    const auto* path = std::getenv("ARMGT_COMPARE_CAPTURE_DIR");
    if (!path || !*path) return {};
    try {
        auto c = std::make_unique<Capture>();
        c->destination_ = path;
        c->marker_ = c->destination_ + ".trigger";
        c->frame_ = Option("ARMGT_COMPARE_CAPTURE_FRAME");
        c->skip_ = Option("ARMGT_COMPARE_CAPTURE_DRAW").value_or(0);
        c->count_ = Option("ARMGT_COMPARE_CAPTURE_COUNT").value_or(1);
        c->bytes_ = Option("ARMGT_COMPARE_CAPTURE_BYTES").value_or(c->bytes_);
        c->ps_hash_ = Option("ARMGT_COMPARE_CAPTURE_PS_HASH", true);
        c->ps_words_ = Option("ARMGT_COMPARE_CAPTURE_PS_WORDS");
        c->width_ = Option("ARMGT_COMPARE_CAPTURE_WIDTH");
        c->height_ = Option("ARMGT_COMPARE_CAPTURE_HEIGHT");
        if (const auto* stage = std::getenv("ARMGT_COMPARE_CAPTURE_STAGE")) {
            c->compute_ = !std::strcmp(stage, "compute");
            if (!c->compute_ && std::strcmp(stage, "raster")) throw std::invalid_argument("capture stage");
        }
        c->cs_hash_ = Option("ARMGT_COMPARE_CAPTURE_CS_HASH", true);
        c->cs_words_ = Option("ARMGT_COMPARE_CAPTURE_CS_WORDS");
        if (const auto* digest = std::getenv("ARMGT_COMPARE_CAPTURE_CS_SHA256")) {
            c->cs_digest_ = digest;
            if (c->cs_digest_.size() != 64 || c->cs_digest_.find_first_not_of("0123456789abcdef") !=
                std::string::npos) throw std::invalid_argument("invalid SHA-256");
        }
        struct stat st{};
        if (!c->bytes_ || c->bytes_ > 64 * MiB || !c->count_ || c->count_ > 64 ||
            (c->compute_ && (c->count_ != 1 || c->width_ || c->height_ || c->ps_hash_ || c->ps_words_)) ||
            (!c->compute_ && (c->cs_hash_ || c->cs_words_ || !c->cs_digest_.empty())) ||
            !DestinationReady(c->destination_, c->bytes_) ||
            (!c->frame_ && (::lstat(c->marker_.c_str(), &st) == 0 || errno != ENOENT))) {
            std::fputs("[armgt-compare] Capture disabled, check destination, trigger and limits\n", stderr);
            return {};
        }
        std::fprintf(stderr, "[armgt-compare] Awaiting %s for one %s slice\n",
                     c->frame_ ? "frame" : "manual trigger", c->compute_ ? "compute" : "raster");
        return c;
    } catch (...) {
        std::fputs("[armgt-compare] Capture disabled, invalid configuration\n", stderr);
        return {};
    }
}

bool Capture::Armed(Address frame) noexcept {
    if (frame_) return frame >= *frame_;
    if (checked_frame_ == frame) return false;
    checked_frame_ = frame;
    struct stat st{};
    if (::lstat(marker_.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() || st.st_size)
        return false;
    frame_ = frame;
    return true;
}

void Capture::Remember(Address frame, std::span<const MetalGraphicsBatchOp> ops,
                       std::span<const Word> dcb, std::span<const Word> ccb) noexcept {
    if (!Armed(frame)) return;
    source_ = nullptr;
    dcb_.clear();
    if (ops.size() != 1 || !ccb.empty() || dcb.empty() || dcb.size_bytes() > max_raw_commands) return;
    const auto* batch = std::get_if<MetalGraphicsDrawBatch>(&ops.front());
    if (compute_) {
        if (!std::holds_alternative<MetalGraphicsPm4Dispatch>(ops.front())) return;
    } else if (!batch || batch->draws.size() > 64 || batch->draws.size() < count_) return;
    try {
        dcb_.assign(dcb.begin(), dcb.end());
        if (batch) source_ = batch->draws.data();
    } catch (...) {
        // Recreate a canonical DCB from the selected draw state instead.
    }
}

bool Capture::Matches(const GuestMemoryMap& memory, const MetalGuestDraw& draw) const {
    if (width_ || height_) {
        const auto target = ResolveMetalColorTarget(draw.state.color);
        if (!target || (width_ && *width_ != target->width) ||
            (height_ && *height_ != target->height)) return false;
    }
    if (ps_words_ || ps_hash_) {
        const auto addr = draw.state.Program(Stage::Ps).Address();
        const auto binary = ReadMetalGuestShader(memory, addr, kMaxMetalGraphicsShaderWords);
        if (!binary || (ps_words_ && *ps_words_ != binary->code.size()) ||
            (ps_hash_ && *ps_hash_ != binary->hash)) return false;
    }
    return true;
}

bool Capture::Observe(Address frame, const MetalShaderInputMemory& memory,
                      const MetalGraphicsProgramCompilers& compilers,
                      std::span<const MetalGuestDraw> draws) noexcept {
    if (compute_ || !Armed(frame)) return false;
    try {
        for (std::size_t i = 0; i < draws.size(); ++i) {
            if (!Matches(memory.map, draws[i])) continue;
            if (skip_) {
                --skip_;
                continue;
            }
            Snapshot snapshot{memory, bytes_};
            const auto count = std::min<std::size_t>(count_, draws.size() - i);
            if (count != count_) snapshot.Issue("slice-crosses-submission-or-poll-boundary");
            // Earlier draws in this pre-encode batch have not run yet. Even
            // when only the last draw was requested, an attachment, SSBO or
            // texture can depend on that prefix. Never seed it with stale bytes.
            const auto prefix = i + count <= 64 ? i : 0;
            if (i && !prefix) snapshot.Issue("unrecorded-draw-prefix");
            const auto slice = draws.subspan(i - prefix, prefix + count);
            const bool raw = slice.data() == source_ && pm4_slice::RoundTrips(dcb_, slice);
            if (!raw) {
                dcb_.clear();
                for (const auto& draw : slice) pm4_slice::Append(dcb_, draw);
                if (!pm4_slice::RoundTrips(dcb_, slice)) snapshot.Issue("draw-state-roundtrip");
            }
            for (const auto& draw : slice) snapshot.Draw(draw, compilers);
            snapshot.Save(destination_, frame, dcb_, raw, slice.size(), prefix, compilers.direct_only);
            return true;
        }
    } catch (...) {
        std::fputs("[armgt-compare] Capture failed, no replayable manifest published\n", stderr);
        return true;
    }
    return false;
}

bool Capture::ObserveCompute(Address frame, const MetalShaderInputMemory& memory,
                             const MetalBackendConfig& config, const MetalGuestComputeDispatch& dispatch,
                             const MetalGuestGraphicsProgram& shim, const MetalGuestShader& shader,
                             Word queue) noexcept {
    if (!compute_ || !Armed(frame) || (cs_hash_ && *cs_hash_ != shader.hash) ||
        (cs_words_ && *cs_words_ != shader.code.size())) return false;
    try {
        const auto digest = Digest(shader);
        if (digest.empty() || (!cs_digest_.empty() && cs_digest_ != digest)) return false;
        if (skip_) {
            --skip_;
            return false;
        }
        Snapshot snapshot{memory, bytes_};
        const bool raw = !queue && !dcb_.empty() && pm4_slice::RoundTrips(dcb_, dispatch, queue);
        if (!raw) {
            dcb_ = pm4_slice::DispatchCommands(dispatch);
            if (!pm4_slice::RoundTrips(dcb_, dispatch, queue)) snapshot.Issue("dispatch-state-roundtrip");
        }
        snapshot.Compute(config, dispatch, shim, shader, digest);
        snapshot.Save(destination_, frame, dcb_, raw, 0, 0,
                      config.compile_graphics_programs.direct_only, queue, digest);
    } catch (...) {
        std::fputs("[armgt-compare] Compute capture failed, no replayable manifest published\n", stderr);
    }
    return true;
}

} // namespace armgt::compare
