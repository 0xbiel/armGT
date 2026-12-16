#pragma once

#include "metal_direct_buffers.h"
#include "metal_direct_selector_probe.h"
#include "armgt/direct/air_vertex.hpp"
#include "armgt/metal_guest_depth.hpp"

namespace armgt::metal {

// One primary reason per failed vertex capture. Resource role counters
// distinguish fetch-table entries from VS-body descriptors. No guest data.
struct DirectVertexTrace {
    std::uint64_t shape{}, root{}, budget{}, mapping{}, backing{}, gpu{}, pending{}, read{}, stale{};
    std::uint64_t descriptor{}, short_range{}, address{}, binding{}, typed{}, fetch{}, dummy{}, clipped{};
    std::uint64_t role_fetch{}, role_body{}, role_root{}, exception{};
    std::uint64_t zero{}, unaligned{}, root_overflow{}, buffer_overflow{}, normalized_raw{};
};

// Shape-only probes distinguish an all-zero descriptor, a zero-length
// live buffer, control drift and a valid short view. Never log addresses,
// register data or the contents of the bound parameter buffer.
inline void ProbeDirectVertexShape(std::string_view reason, const direct::ResolvedResource& value,
                                   std::uint32_t expected = 0, std::uint32_t channels = 0) {
    static const auto enabled = [] {
        const char* dir = std::getenv("ARMGT_DIRECT_PASS_PROBE");
        return dir && *dir;
    }();
    if (!enabled) return;
    struct Shape {
        std::string_view reason;
        std::uint32_t expected, channels, control, stride;
        bool unbound, empty, exact_empty, clipped, oversized;
        bool operator==(const Shape&) const = default;
    };
    static std::array<Shape, 80> seen{};
    static std::size_t used{};
    static std::mutex mutex;
    const Shape shape{reason, expected, channels, value.words[3], value.buffer ? value.buffer->stride : 0u,
        bool(value.buffer && value.buffer->unbound), value.dummy, direct::air::vertex::EmptyFetch(value),
        bool(value.buffer && value.byte_length != value.buffer->byte_length),
        bool(value.buffer && value.buffer->byte_length > DirectBufferUpload::kPerBinding)};
    std::unique_lock lock(mutex, std::try_to_lock);
    // Preserve the final slots for the paired proof even if diverse mesh
    // formats have already filled the ordinary descriptor sample.
    if (!lock || used == seen.size() ||
        (used >= seen.size()-16 && !reason.starts_with("guard-"))) return;
    for (std::size_t i = 0; i < used; ++i) if (seen[i] == shape) return;
    seen[used++] = shape;
    const auto c = shape.control;
    std::fprintf(stderr, "[armgt-direct-vertex-shape] phase=%.*s lanes=%u selectors=%x format=%u/%u "
        "flags=%x expected=%x/%u/%u stride=%u unbound=%u empty=%u exact_empty=%u clipped=%u large=%u\n",
        int(reason.size()), reason.data(), channels, c & 4095u, (c >> 15) & 15u, (c >> 12) & 7u,
        (c >> 19) & 255u, expected & 4095u, (expected >> 15) & 15u, (expected >> 12) & 7u,
        shape.stride, unsigned(shape.unbound), unsigned(shape.empty), unsigned(shape.exact_empty),
        unsigned(shape.clipped), unsigned(shape.oversized));
}

// Rules known before any upload or Metal compilation. Keep mutable values,
// including descriptor words and all memory permissions, draw-local.
inline const char* DirectVertexStaticError(const direct::air::VertexEntry& entry) {
    using Upload = DirectBufferUpload;
    using Resource = direct::ResourceKind;
    const auto align = [](std::size_t n) { return (n + Upload::kAlignment - 1) & ~(Upload::kAlignment - 1); };
    std::size_t total = entry.uses_parameters ? align(sizeof(direct::Parameters)) : 0;
    std::array<bool, 16> roots{};
    for (const auto& binding : entry.bindings) {
        const auto& r = binding.resource;
        if (r.kind == Resource::Buffer) continue;
        if (r.kind != Resource::RootMemory || r.dynamic || r.formatted || !r.min_bytes ||
            r.min_bytes > Upload::kPerBinding || (r.min_bytes & 3u))
            return "Unsupported Direct vertex root";
        const auto low = r.words[0].value;
        if (low >= roots.size() || roots[low]) return "Invalid Direct vertex root";
        roots[low] = true;
        total += align(r.min_bytes);
        if (total > Upload::kPerDraw) return "Oversized Direct vertex roots";
    }
    return nullptr;
}

// Draw-local. Only constants are staged here. A zero-length slice is a
// full vertex buffer view at plan->resources[rows[i].descriptor_binding].
// The encoder must pin that exact view and check Stable before submission.
struct DirectVertexUpload {
    std::vector<std::byte> bytes;
    std::vector<DirectBufferUpload::Slice> slices;
    std::optional<direct::BindingPlan> plan;
    std::uint64_t mapping{}, writes{};
    std::vector<GuestMemoryRange> reads;

    [[nodiscard]] bool Stable(const GuestMemoryMap& map) const noexcept {
        if (mapping != map.MappingGeneration()) return false;
        const auto end = map.RendererWriteSequence();
        if (writes == end) return true;
        // During resolution keep the strict sequence check. Once the full
        // plan exists, unrelated attachment writes cannot change its inputs.
        if (!plan) return false;
        for (auto range : reads) if (map.WrittenSince(writes, range)) return false;
        return mapping == map.MappingGeneration() && end == map.RendererWriteSequence();
    }
};

// DB_DEPTH_VIEW.SLICE_START belongs to the attachment. POS1.Z and the
// ancillary layer input are relative to that view. Check the exact root
// bytes uploaded to the VS so an out-of-bounds index never wraps to zero.
inline bool DirectDepthLayer(const direct::air::VertexEntry& entry,
                             std::span<const MetalTessellationBinding> rows,
                             const DirectVertexUpload& upload, MetalDepthSlices view) {
    if (!view.Valid() || !entry.output.layer || !entry.layer_load ||
        rows.size() != upload.slices.size()) return false;
    const auto [index, offset] = *entry.layer_load;
    if (index >= entry.fetch_begin || index >= entry.bindings.size() || (offset & 3u)) return false;
    const auto& binding = entry.bindings[index];
    const auto& root = binding.resource;
    if (root.kind != direct::ResourceKind::RootMemory || root.dynamic || root.formatted ||
        root.word_count != 2 || root.min_bytes < std::uint64_t{offset} + 4) return false;
    bool found = false;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        if (row.descriptor_binding != index) continue;
        const auto [start, length] = upload.slices[i];
        if (found || row.kind != MetalTessellationResourceKind::StorageBuffer ||
            row.metal_index != binding.slot || length != root.min_bytes ||
            start > upload.bytes.size() || length > upload.bytes.size() - start) return false;
        std::uint32_t packed{};
        std::memcpy(&packed, upload.bytes.data() + start + offset, sizeof(packed));
        if ((packed & 0x7ffu) >= view.count) return false;
        found = true;
    }
    return found;
}

inline bool DirectVertexShape(const direct::air::VertexEntry& entry,
                              std::span<const MetalTessellationBinding> rows) {
    using Kind = MetalTessellationResourceKind;
    using Resource = direct::ResourceKind;
    const auto count = entry.bindings.size();
    if (entry.failure != direct::Failure::None || count >= direct::kBufferSlots ||
        rows.size() != count + unsigned(entry.uses_parameters) || (count && !entry.uses_parameters) ||
        entry.fetch_begin > count || entry.buffer_controls.size() > entry.fetch_begin ||
        (entry.fetch ? entry.fetch->bindings.size() != count - entry.fetch_begin
                     : entry.fetch_begin != count)) return false;

    std::array<bool, direct::kBufferSlots> slots{}, seen{}, typed{};
    for (const auto& c : entry.buffer_controls) {
        if (c.resource >= entry.fetch_begin || typed[c.resource] ||
            (c.required_flags && (!c.explicit_float4 || (c.required_flags & ~3u))) ||
            (c.PixelSource() != direct::air::PixelFlagSource{} &&
             (!c.required_flags || !c.PixelSource().Valid()))) return false;
        typed[c.resource] = true;
    }
    for (const auto& row : rows) {
        const auto slot = row.metal_index;
        const auto index = row.descriptor_binding;
        if (row.descriptor_set || row.count != 1 || row.sampler_index || row.shadgt_aux_data ||
            row.writable || row.runtime_array_at_zero || slot >= slots.size() || slots[slot]) return false;
        slots[slot] = true;
        if (index == MetalDirectFragment::kParametersBinding) {
            if (slot || !entry.uses_parameters || row.kind != Kind::UniformBuffer) return false;
            continue;
        }
        if (!slot || index >= count || seen[index] || row.kind != Kind::StorageBuffer) return false;
        seen[index] = true;
        const auto& binding = entry.bindings[index];
        const auto& r = binding.resource;
        if (binding.slot != slot || binding.image || binding.metadata_only ||
            r.formatted != (typed[index] || index >= entry.fetch_begin)) return false;
        if (r.kind == Resource::RootMemory) {
            // The SGPR pair does not convey a length for dynamic root loads.
            if (r.dynamic || r.formatted || !r.min_bytes || r.min_bytes > DirectBufferUpload::kPerBinding)
                return false;
        } else if (r.kind != Resource::Buffer) {
            return false;
        }
    }
    return true;
}

// A paired VS may leave an export undefined only when its PS cannot use
// it. Test the exact immutable PS copy already selected for this draw.
// Never substitute another guest read, a stale snapshot or a no-copy view.
struct DirectVertexPixelEvidence {
    const direct::FragmentInfo* info{};
    const DirectBufferUpload* upload{};
    std::span<const MetalTessellationBinding> rows{};

    [[nodiscard]] std::optional<std::uint32_t> Flags(
        const GuestMemoryMap& map, direct::air::PixelFlagSource source) const {
        if (!info || !upload || !source.Valid() || !upload->Stable(map) ||
            upload->slices.size() != rows.size() || !DirectBufferShape(*info, rows)) return {};
        std::optional<std::uint32_t> result;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto index = rows[i].descriptor_binding;
            if (index >= info->bindings.size()) continue;
            const auto& binding = info->bindings[index];
            const auto& r = binding.resource;
            if (!source.Matches(r)) continue;
            const auto [offset, length] = upload->slices[i];
            if (result || binding.metadata_only || binding.root_alias || r.min_bytes < 4 ||
                length < r.min_bytes || offset > upload->bytes.size() || length > upload->bytes.size() - offset ||
                (!upload->views.empty() && (i >= upload->views.size() || upload->views[i].size))) return {};
            std::uint32_t value{};
            std::memcpy(&value, upload->bytes.data() + offset, sizeof(value));
            result = value;
        }
        return result;
    }
};

template<class Ready>
std::optional<DirectVertexUpload> CaptureDirectVertex(
    const MetalShaderInputMemory& memory, const MetalGuestGraphicsProgram& vs,
    const direct::air::VertexEntry& entry, std::span<const MetalTessellationBinding> rows,
    DirectBufferBudget& budget, const Ready& ready, DirectVertexTrace* trace = nullptr,
    bool liverpool_raw_buffers = false, DirectVertexPixelEvidence pixel = {},
    const DirectReadCache* shared = nullptr, const MetalGuestDraw* draw = nullptr) try {
    using Stats = DirectVertexTrace;
    using Reason = std::uint64_t Stats::*;
    using Error = direct::BindingError;
    Reason fault = nullptr;
    const auto fail = [&](Reason reason) { fault = reason; return false; };
    const auto reject = [&](Reason reason, std::size_t index = SIZE_MAX) -> std::optional<DirectVertexUpload> {
        if (trace) {
            ++(trace->*(fault ? fault : reason));
            if (index < entry.bindings.size()) {
                if (index >= entry.fetch_begin) ++trace->role_fetch;
                else if (entry.bindings[index].resource.kind == direct::ResourceKind::RootMemory) ++trace->role_root;
                else ++trace->role_body;
            }
        }
        return std::nullopt;
    };
    using Resource = direct::ResourceKind;
    using Upload = DirectBufferUpload;
    using Address = std::uint64_t;
    constexpr auto parameters = MetalDirectFragment::kParametersBinding;
    constexpr auto limit = direct::kBindingAddressLimit;
    const auto users = (vs.Resources2() >> 1) & 31u;
    if (users > vs.UserData().size() || (users && !entry.uses_parameters) ||
        !DirectVertexShape(entry, rows)) return reject(&Stats::shape);

    DirectVertexUpload upload;
    upload.mapping = memory.map.MappingGeneration();
    upload.writes = memory.map.RendererWriteSequence();
    upload.slices.resize(rows.size());
    const auto align = [](std::size_t n) {
        return (n + Upload::kAlignment - 1) & ~(Upload::kAlignment - 1);
    };
    std::array<Upload::Slice, 16> roots{};
    std::size_t total = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto index = rows[i].descriptor_binding;
        std::size_t length = sizeof(direct::Parameters);
        if (index != parameters) {
            const auto& r = entry.bindings[index].resource;
            if (r.kind == Resource::Buffer) continue;
            const auto low = r.words[0].value;
            if (low >= users || roots[low].length) return reject(&Stats::root, index);
            length = r.min_bytes;
            roots[low] = {align(total), length};
        }
        total = align(total);
        upload.slices[i] = {total, length};
        total += length;
        if (total > Upload::kPerDraw) return reject(&Stats::root, index);
    }
    if (align(total) > budget.bytes) return reject(&Stats::budget);
    upload.bytes.resize(total);

    const auto safe = [&](GuestMemoryRange range) {
        if (!upload.Stable(memory.map)) return fail(&Stats::stale);
        if (!memory.map.HasUniqueBacking(range)) return fail(&Stats::backing);
        if (memory.map.IsSubresourceGpuWritten(range.address, range.size)) return fail(&Stats::gpu);
        if (!ready(range)) return fail(&Stats::pending);
        upload.reads.push_back(range);
        return upload.Stable(memory.map) || fail(&Stats::stale);
    };
    const auto copy = [&](Address base, std::span<std::byte> out) {
        if (!memory.HasReader()) return fail(&Stats::read);
        if (!safe({base, out.size()})) return false;
        if (shared && shared->Read(memory, pixel.upload, base, out))
            return upload.Stable(memory.map) || fail(&Stats::stale);
        if (!budget.Take(out.size())) return fail(&Stats::budget);
        if (!memory.Read(base, out)) return fail(&Stats::read);
        return upload.Stable(memory.map) || fail(&Stats::stale);
    };
    direct::BindingReader reader;
    reader.batch_adjacent_words = shared != nullptr;
    reader.extent = [&](std::uint32_t index, Resource kind, std::uint32_t low,
                        Address base) -> std::optional<Address> {
        if (!upload.Stable(memory.map)) { fail(&Stats::stale); return {}; }
        if (index >= entry.bindings.size() || base >= limit) return {};
        Address size = std::min<Address>(limit - base, UINT32_MAX);
        if (kind == Resource::RootMemory) {
            if (low >= users) return {};
            const auto [offset, length] = roots[low];
            if (length) {
                // One immutable copy serves the shader and descriptor decoding.
                if (length > size || !copy(base, std::span(upload.bytes).subspan(offset, length))) return {};
                return length;
            }
            size = 0;
            for (const auto& b : entry.bindings) {
                for (const auto& w : b.resource.words) {
                    if (w.source == direct::WordSource::RootWord && w.root_sgpr == low)
                        size = std::max(size, (Address{w.value} + 1) * 4);
                }
            }
            if (!size || size > Upload::kPerBinding || size > limit - base) return {};
        }
        const auto end = memory.map.MappedAreaEnd(base, base + size);
        if (end <= base) { fail(&Stats::mapping); return {}; }
        return end - base;
    };
    reader.read = [&](auto, std::uint32_t low, Address address,
                      std::span<std::uint32_t> words) -> std::size_t {
        if (low >= users || users - low < 2) return 0;
        if (!upload.Stable(memory.map)) { fail(&Stats::stale); return 0; }
        const auto [offset, length] = roots[low];
        if (!length) return copy(address, std::as_writable_bytes(words)) ? words.size() : 0;
        const auto base = Address{vs.UserData()[low]} | (Address{vs.UserData()[low + 1]} << 32);
        const auto delta = address - base;
        if (delta > length || words.size_bytes() > length - delta) return 0;
        std::memcpy(words.data(), upload.bytes.data() + offset + delta, words.size_bytes());
        return words.size();
    };

    auto plan = direct::ResolveBindings(entry.bindings, vs.UserData().first(users), reader,
                                       {.liverpool_raw_buffers = liverpool_raw_buffers});
    if (!plan || plan.resources.size() != entry.bindings.size()) {
        Reason reason = &Stats::binding;
        switch (plan.error) {
        case Error::BadBuffer: reason = &Stats::descriptor; break;
        case Error::ShortRange: reason = &Stats::short_range; break;
        case Error::BadAddress: case Error::Misaligned: case Error::Overflow:
            reason = &Stats::address;
            if (trace) {
                if (plan.error == Error::BadAddress) ++trace->zero;
                else if (plan.error == Error::Misaligned) ++trace->unaligned;
                else if (plan.error_at_root) ++trace->root_overflow;
                else ++trace->buffer_overflow;
            }
            break;
        case Error::NoExtent: reason = &Stats::mapping; break;
        case Error::NoReader: case Error::ShortRead: reason = &Stats::read; break;
        default: break;
        }
        return reject(reason, plan.error_resource);
    }
    for (const auto& c : entry.buffer_controls) {
        const auto& live = plan.resources[c.resource];
        if (c.explicit_float4 ? !direct::air::vertex::MatchesExplicitFloat4(c.control, live)
                              : !direct::air::vertex::MatchesFormatted(c.control, live))
            return reject(&Stats::typed, c.resource);
        if (c.required_flags) {
            const auto row = std::ranges::find_if(rows, [&](const auto& binding) {
                return binding.descriptor_binding == c.resource;
            });
            const auto length = live.byte_length;
            total = align(total);
            if (row == rows.end() || length < 16 || length > Upload::kPerBinding ||
                total > Upload::kPerDraw - length) {
                ProbeDirectVertexShape("guard-size", live);
                return reject(&Stats::typed, c.resource);
            }
            upload.slices[row - rows.begin()] = {total, length};
            upload.bytes.resize(total + length);
            auto bytes = std::span(upload.bytes).subspan(total, length);
            if (!copy(live.address, bytes)) return reject(fault, c.resource);
            std::uint32_t flags{};
            std::memcpy(&flags, bytes.data(), sizeof(flags));
            if (const auto missing = c.required_flags & ~flags) {
                const auto ps = pixel.Flags(memory.map, c.PixelSource());
                if (!ps || (*ps & missing)) {
                    ProbeDirectVertexShape(c.pixel_flags == direct::kNoSgpr ? "guard-inactive" :
                                           ps ? "guard-live" : "guard-no-proof", live);
                    return reject(&Stats::typed, c.resource);
                }
                ProbeDirectVertexShape("guard-paired", live);
            } else {
                ProbeDirectVertexShape("guard-verified", live);
            }
            total += length;
        }
    }
    if (entry.fetch && !direct::air::vertex::MatchesFetch(
            *entry.fetch, std::span(plan.resources).subspan(entry.fetch_begin))) {
        for (std::size_t j = 0; j < entry.fetch->attributes.size() && j < plan.resources.size()-entry.fetch_begin; ++j) {
            const auto& a = entry.fetch->attributes[j];
            ProbeDirectVertexShape("bind-fetch", plan.resources[entry.fetch_begin+j], a.control, a.count);
        }
        return reject(&Stats::fetch, entry.fetch_begin);
    }
    for (std::size_t i = 0; i < plan.resources.size(); ++i) {
        const auto& x = plan.resources[i];
        if (x.provenance.kind != Resource::Buffer) continue;
        if (x.dummy && entry.fetch && i >= entry.fetch_begin &&
            !entry.fetch->attributes[i - entry.fetch_begin].control &&
            direct::air::vertex::EmptyFetch(x)) {
            const auto row = std::ranges::find_if(rows, [i](const auto& binding) {
                return binding.descriptor_binding == i;
            });
            constexpr std::size_t size = 16;
            total = align(total);
            if (row == rows.end() || total > Upload::kPerDraw - size)
                return reject(&Stats::shape, i);
            upload.slices[row - rows.begin()] = {total, size};
            total += size;
            upload.bytes.resize(total);
            continue;
        }
        if (!x.buffer || x.dummy || !x.byte_length) return reject(&Stats::dummy, i);
        if (x.byte_length != x.buffer->byte_length) return reject(&Stats::clipped, i);
        if (!safe({x.address, x.byte_length})) return reject(&Stats::pending, i);
    }
    if (entry.requires_selector_guard) {
        // The shader indexes this attribute with the unmodified Metal vertex ID.
        // Pack only this stream; the other attributes can retain their UMA views.
        if (!draw || draw->indices || draw->indirect_args_address || draw->state.primitive != 6 ||
            !draw->count || !entry.fetch || entry.fetch->adjust || entry.fetch->attributes.size() < 3)
            return reject(&Stats::shape);
        const auto& a = entry.fetch->attributes[2];
        const auto index = entry.fetch_begin + 2;
        const auto& x = plan.resources[index];
        const auto row = std::ranges::find_if(rows, [index](const auto& r) { return r.descriptor_binding == index; });
        if (row == rows.end() || a.destination != 12 || a.count != 4 || !x.buffer || x.dummy ||
            (a.control != 0x20077fac && a.control != 0x20067fac)) {
            ProbeDirectVertexShape("guard-selector-format", x);
            return reject(&Stats::fetch, index);
        }
        const unsigned width = a.control == 0x20077fac ? 16 : 8;
        const auto stride = x.buffer->stride;
        const Address first = stride ? draw->state.index_offset : 0;
        const unsigned count = stride ? draw->count : 1;
        const Address packed = (first + count) * width;
        const Address start = first * stride, length = Address(count - 1) * stride + width;
        total = align(total);
        if (packed > Upload::kPerBinding || total > Upload::kPerDraw - packed ||
            start + length > x.byte_length || length > 4 * Upload::kPerBinding)
            return reject(&Stats::short_range, index);
        // Snapshot interleaved rows in bounded chunks. No second guest read
        // between checking Y and submitting the bytes the check authorized.
        upload.bytes.resize(total + packed);
        auto* dst = upload.bytes.data() + total + first * width;
        std::vector<std::byte> chunk(std::min<Address>(length, Upload::kPerBinding));
        for (unsigned j = 0; j < count;) {
            const unsigned n = stride ? std::min<unsigned>(count-j, 1 + (chunk.size()-width)/stride) : 1;
            if (!copy(x.address + start + Address(j)*stride, std::span(chunk).first((n-1)*stride+width)))
                return reject(&Stats::read, index);
            for (unsigned k = 0; k < n; ++k)
                std::memcpy(dst + (j+k)*width, chunk.data() + k*stride, width);
            j += n;
        }
        const auto bins = SelectorClasses({dst, count*width}, width, count, a.control);
        if (bins[0] + bins[1] + bins[2] != count) {
            ProbeDirectVertexShape("guard-selector-outside", x);
            return reject(&Stats::fetch, index);
        }
        ProbeDirectVertexShape("guard-selector-ready", x);
        upload.slices[row - rows.begin()] = {total, std::size_t(packed)};
        plan.parameters.bytes[a.slot] = packed;
        plan.parameters.stride[a.slot] = stride ? width : 0;
        total += packed;
    }
    if (!upload.Stable(memory.map)) return reject(&Stats::stale);
    if (total && !budget.Take(align(total))) return reject(&Stats::budget);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].descriptor_binding == parameters)
            std::memcpy(upload.bytes.data() + upload.slices[i].offset, &plan.parameters, sizeof(plan.parameters));
    }
    if (trace) trace->normalized_raw += plan.normalized_raw;
    upload.plan = std::move(plan);
    return upload;
} catch (...) {
    if (trace) ++trace->exception;
    return std::nullopt;
}

} // namespace armgt::metal
