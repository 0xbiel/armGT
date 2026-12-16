#include <armgt/direct/bind.hpp>

#include <algorithm>
#include <bit>
#include <new>
#include <tuple>
#include <type_traits>
#include <utility>

namespace armgt::direct {
namespace {

using U = std::uint32_t;
using Wide = std::uint64_t;
using Error = BindingError;
using Kind = ResourceKind;
constexpr Wide kLimit = kBindingAddressLimit;
constexpr U kUser = 16;

// Liverpool V# bits 40..47 are padding. Only recognize an entire raw
// descriptor from one contiguous source. Do not mask an S# pointer or an
// address assembled by the shader from independent values.
bool ContiguousRawBuffer(const Resource& r) {
    if (r.kind != Kind::Buffer || r.formatted || r.word_count != 4) return false;
    const auto& base = r.words[0];
    if ((base.source != WordSource::RootWord && base.source != WordSource::UserSGPR) ||
        (base.value & 3u)) return false;
    for (U j = 1; j < 4; ++j) {
        const auto& word = r.words[j];
        if (word.source != base.source || word.root_sgpr != base.root_sgpr ||
            word.value != base.value + j) return false;
    }
    return true;
}

BindingPlan Failure(Error e, U i = kNoResource) {
    BindingPlan p;
    p.error = e;
    p.error_resource = i;
    return p;
}

struct Root {
    U owner{kNoResource};
    Wide address{};
    Wide required{};
    Wide statically_read{};
    U available{};
    bool explicit_root{};
};

struct Request {
    U root, dword, consumer, lane;
};

// The extent provider authorizes an interval on one stable draw snapshot.
// Always reject a wrapping interval before clipping it to a smaller budget.
Error Extent(const BindingReader& reader, U index, Kind kind, U root, Wide base,
             Wide required, U budget, U& available) {
    if (!base) return Error::BadAddress;
    if (base & 3u) return Error::Misaligned;
    if (base >= kLimit || required > kLimit - base) return Error::Overflow;
    if (required > budget || !budget) return Error::Limit;
    if (!reader.extent) return Error::NoExtent;
    const auto extent = reader.extent(index, kind, root, base);
    if (!extent) return Error::NoExtent;
    if (*extent > kLimit - base) return Error::Overflow;
    if (!*extent || *extent < required) return Error::ShortRange;
    available = static_cast<U>(std::min<Wide>(*extent, budget));
    return Error::None;
}

struct Slots {
    U next_buf{1}, next_image{}, next_sampler{};
    std::array<bool, kBufferSlots> buffers{};
    std::array<bool, 128> images{};
    std::array<bool, 16> samplers{};

    Error Assign(Kind kind, U& slot, bool explicit_slot) {
        auto put = [&](auto& used, U& next) {
            if (!explicit_slot) slot = next++;
            if (slot >= used.size() || used[slot]) return Error::BadSlot;
            used[slot] = true;
            return Error::None;
        };
        switch (kind) {
        case Kind::RootMemory: case Kind::Buffer:
            if (explicit_slot && slot == 0) return Error::BadSlot;
            return put(buffers, next_buf);
        case Kind::Image: return put(images, next_image);
        case Kind::Sampler: return put(samplers, next_sampler);
        }
        return Error::BadPlan;
    }
};

Error Shape(const Resource& r) {
    if (r.min_bytes > ~U{0}) return Error::Overflow;
    switch (r.kind) {
    case Kind::RootMemory:
        if (r.word_count == 2 && !r.formatted && r.min_bytes && !(r.min_bytes & 3u) &&
            r.words[0].source == WordSource::UserSGPR &&
            r.words[1].source == WordSource::UserSGPR &&
            !(r.words[0].value & 1u) && r.words[1].value == r.words[0].value + 1)
            return Error::None;
        break;
    case Kind::Buffer:
        if (r.word_count == 4) return Error::None;
        break;
    case Kind::Image: case Kind::Sampler:
        if (!r.dynamic && !r.formatted && !r.min_bytes &&
            (r.word_count == 4 || (r.kind == Kind::Image && r.word_count == 8)))
            return Error::None;
        break;
    }
    return Error::BadPlan;
}

struct Snapshot {
    BindingPlan result;
    std::array<Root, kUser/2> roots{};
    std::vector<Request> requests;
    U active{kNoResource};
    static_assert(kBufferSlots <= 32);
    U checked_raw_slots{}, r32_float_slots{};
    U zero_stride_prefix_slots{};

    Error Stage(U i, U users, BindingLimits limits) {
        auto& out = result.resources[i];
        const auto& r = out.provenance;
        if (auto e = Shape(r); e != Error::None) return e;
        out.flat_dword = BindingDword(i);
        out.word_count = r.word_count;
        for (U lane = 0; lane < r.word_count; ++lane) {
            const auto& w = r.words[lane];
            if (w.source != WordSource::RootWord && w.root_sgpr != kNoSgpr) return Error::BadPlan;
            switch (w.source) {
            case WordSource::Constant: out.words[lane] = w.value; break;
            case WordSource::UserSGPR:
                if (w.value >= users) return Error::BadRegister;
                out.words[lane] = result.parameters.user[w.value];
                break;
            case WordSource::RootWord: {
                const U low = w.root_sgpr;
                if ((low & 1u) || low >= users || users - low < 2) return Error::BadRegister;
                const Wide end = (Wide{w.value} + 1) * 4;
                if (end > ~U{0}) return Error::Overflow;
                if (end > limits.max_root_bytes) return Error::Limit;
                auto& root = roots[low / 2];
                if (root.owner == kNoResource) root.owner = i;
                root.required = std::max(root.required, end);
                requests.push_back({low, w.value, i, lane});
                break;
            }
            default: return Error::BadPlan;
            }
        }
        if (r.kind == Kind::RootMemory) {
            auto& root = roots[r.words[0].value / 2];
            if (root.explicit_root) return Error::BadPlan;
            root.explicit_root = true;
            root.owner = i;
            root.statically_read = r.min_bytes;
        }
        return Error::None;
    }

    Error Authorize(const BindingReader& reader, BindingLimits limits) {
        const auto& user = result.parameters.user;
        for (U low = 0; low < kUser; low += 2) {
            auto& root = roots[low/2];
            if (root.owner == kNoResource) continue;
            active = root.owner;
            if (root.explicit_root && root.required > root.statically_read)
                return Error::BadPlan;
            root.required = std::max(root.required, root.statically_read);
            root.address = Wide{user[low]} | (Wide{user[low+1]} << 32);
            if (!root.address) return Error::BadAddress;
            if (root.address & 3u) return Error::Misaligned;
            if (root.address >= kLimit || root.required > kLimit-root.address) return Error::Overflow;
            if (root.required > limits.max_root_bytes) return Error::Limit;
        }
        if (!requests.empty() && !reader.read) {
            active = roots[requests.front().root / 2].owner;
            return Error::NoReader;
        }
        for (U low = 0; low < kUser; low += 2) {
            auto& root = roots[low/2];
            if (root.owner == kNoResource) continue;
            active = root.owner;
            const auto e = Extent(reader, active, Kind::RootMemory, low, root.address,
                                  root.required, limits.max_root_bytes, root.available);
            if (e != Error::None) return e;
            if (root.explicit_root) {
                auto& out = result.resources[active];
                out.address = root.address;
                out.byte_length = out.provenance.dynamic ? (root.available & ~3u)
                                                         : static_cast<U>(root.statically_read);
            }
        }
        return Error::None;
    }

    Error Materialize(const BindingReader& reader) {
        // A descriptor may contain mixed source kinds. Coalesce only demanded
        // adjacent words. Never inspect a gap between requested intervals.
        std::sort(requests.begin(), requests.end(), [](Request a, Request b) {
            return std::tie(a.root, a.dword, a.consumer, a.lane) <
                   std::tie(b.root, b.dword, b.consumer, b.lane);
        });
        std::array<U, 128> copy;
        const U width = reader.batch_adjacent_words ? U(copy.size()) : 8u;
        for (std::size_t pos=0; pos<requests.size();) {
            const U low = requests[pos].root, first = requests[pos].dword;
            auto& root = roots[low/2];
            U last = first;
            auto end = pos+1;
            while (end < requests.size() && requests[end].root == low &&
                   requests[end].dword <= last+1 && requests[end].dword-first < width) {
                last = requests[end++].dword;
            }
            const U count = last-first+1;
            const Wide offset = Wide{first} * 4;
            active = root.owner;
            if (offset > root.available || Wide{count}*4 > root.available-offset)
                return Error::ShortRange;
            std::fill_n(copy.begin(), count, 0u);
            if (reader.read(active, low, root.address+offset, std::span(copy).first(count)) != count)
                return Error::ShortRead;
            while (pos < end) {
                const auto& req = requests[pos++];
                result.resources[req.consumer].words[req.lane] = copy[req.dword-first];
            }
        }
        return Error::None;
    }

    Error Finish(const BindingReader& reader, BindingLimits limits) {
        for (active = 0; active < result.resources.size(); ++active) {
            auto& x = result.resources[active];
            const auto& r = x.provenance;
            std::copy_n(x.words.begin(), x.word_count, result.flat_words.begin()+x.flat_dword);
            if (r.kind == Kind::Image || r.kind == Kind::Sampler) continue;
            if (r.kind == Kind::Buffer) {
                const bool checked = limits.allow_checked_empty && (checked_raw_slots & (1u << x.slot));
                auto descriptor = x.Words();
                std::array<U,4> canonical;
                if (limits.liverpool_raw_buffers && (x.words[1] & 0xff00u) && x.words[2] &&
                    (x.words[0] || (x.words[1] & 0xffu)) && ContiguousRawBuffer(r)) {
                    // Keep the original root, flat words and user registers intact.
                    std::copy_n(x.words.begin(), 4, canonical.begin());
                    canonical[1] &= ~0xff00u;
                    descriptor = canonical;
                    ++result.normalized_raw;
                }
                x.buffer = checked ? DecodeCheckedRawBuffer(descriptor) : DecodeBuffer(descriptor);
                if (!x.buffer) {
                    if (checked && x.words[2] && !(x.words[0] | (x.words[1] & 0xffffu)))
                        return Error::NullBufferAddress;
                    return Error::BadBuffer;
                }
                const auto& b = *x.buffer;
                if ((r32_float_slots & (1u << x.slot)) &&
                    (x.words[3] != 0x20027204u || !b.stride || (b.stride & 3u) || !b.num_records))
                    return Error::BadBuffer;
                // Some scalar loads have no shader-side range check. A
                // zeroed descriptor cannot stand in for a required read.
                if (b.address >= kLimit || b.byte_length > kLimit-b.address) return Error::Overflow;
                // For checked dword loads bytes=0 returns zero before any
                // pointer is formed. Never waive the minimum for a short,
                // nonempty range, an unsupported descriptor or scalar reads.
                if (b.byte_length < r.min_bytes && !(checked && !b.num_records))
                    return Error::ShortRange;
                if (b.unbound || !b.byte_length) {
                    x.dummy = true;
                } else {
                    U allowed{};
                    auto e = Extent(reader, active, Kind::Buffer, kNoSgpr, b.address,
                                    r.min_bytes, limits.max_buffer_bytes, allowed);
                    if (e != Error::None) return e;
                    x.address = b.address;
                    // Extent has already checked the complete prefix against
                    // both the authorized mapping and the unchanged budget.
                    // Keep the guest descriptor intact for later draw checks.
                    x.bounded_open_ended = !b.stride && b.num_records == ~U{0} &&
                                           (zero_stride_prefix_slots & (1u << x.slot));
                    x.byte_length = x.bounded_open_ended ? static_cast<U>(r.min_bytes)
                                                        : std::min(b.byte_length, allowed);
                }
                if ((r32_float_slots & (1u << x.slot)) && x.byte_length != b.byte_length)
                    return Error::ShortRange;
                result.parameters.stride[x.slot] = b.stride;
            }
            result.parameters.bytes[x.slot] = x.byte_length;
        }
        return Error::None;
    }
};

template<class Item>
BindingPlan Resolve(std::span<const Item> input, std::span<const U> users,
                    const BindingReader& reader, BindingLimits limits) noexcept {
    Snapshot snapshot;
    auto& p = snapshot.result;
    try {
        if (input.size() > kMaxBindingResources) return Failure(Error::Limit);
        if (users.size() > kUser) return Failure(Error::BadRegister);
        p.flat_words.resize(BindingDwords(input.size()));
        std::copy(users.begin(), users.end(), p.flat_words.begin());
        std::copy(users.begin(), users.end(), p.parameters.user);
        p.resources.resize(input.size());
        Slots slots;
        // Freeze every provenance and user word before invoking a callback.
        for (U i=0; i<input.size(); ++i) {
            auto& x = p.resources[i];
            constexpr bool compiled = std::is_same_v<Item, Binding>;
            if constexpr (compiled) {
                x.provenance = input[i].resource;
                x.slot = input[i].slot;
            } else {
                x.provenance = input[i];
            }
            if (auto e = slots.Assign(x.provenance.kind,x.slot,compiled); e != Error::None)
                return Failure(e, i);
            if constexpr (compiled) {
                if (input[i].require_r32_float) {
                    if (x.provenance.kind != Kind::Buffer || !x.provenance.formatted)
                        return Failure(Error::BadPlan, i);
                    snapshot.r32_float_slots |= 1u << x.slot;
                }
                if (input[i].checked_raw_only) {
                    if (x.provenance.kind != Kind::Buffer || x.provenance.formatted)
                        return Failure(Error::BadPlan, i);
                    snapshot.checked_raw_slots |= 1u << x.slot;
                }
                // AnalyzeResources merges all reachable reads of the same
                // descriptor. min_bytes is an upper bound only for static
                // offsets, or for index-only terms once stride is known zero.
                const auto& b = input[i];
                const auto& r = x.provenance;
                if (limits.bounded_open_ended && r.kind == Kind::Buffer && !r.formatted &&
                    !b.root_alias && !b.metadata_only && !b.image && r.min_bytes && !(r.min_bytes & 3u) &&
                    (!r.dynamic || (b.checked_raw_only && b.index_only)))
                    snapshot.zero_stride_prefix_slots |= 1u << x.slot;
            }
            if (auto e = snapshot.Stage(i, static_cast<U>(users.size()), limits); e != Error::None)
                return Failure(e, i);
        }
        if (auto e = snapshot.Authorize(reader, limits); e != Error::None) {
            auto failure = Failure(e, snapshot.active);
            failure.error_at_root = true;
            return failure;
        }
        if (auto e = snapshot.Materialize(reader); e != Error::None)
            return Failure(e, snapshot.active);
        if (auto e = snapshot.Finish(reader, limits); e != Error::None)
            return Failure(e, snapshot.active);
        return std::move(p);
    } catch (const std::bad_alloc&) { return Failure(Error::Allocation, snapshot.active); }
    catch (...) { return Failure(Error::Callback, snapshot.active); }
}
} // namespace

BindingPlan ResolveBindings(std::span<const Resource> resources, std::span<const U> users,
                            const BindingReader& reader, BindingLimits limits) noexcept {
    return Resolve(resources, users, reader, limits);
}

BindingPlan ResolveBindings(std::span<const Binding> bindings, std::span<const U> users,
                            const BindingReader& reader, BindingLimits limits) noexcept {
    return Resolve(bindings, users, reader, limits);
}

std::optional<U> CheckedScalarIndex(const ResolvedResource& r, U offset, U width) noexcept {
    if ((r.provenance.kind != Kind::RootMemory && r.provenance.kind != Kind::Buffer) ||
        r.dummy || !r.address || (r.address & 3u) || r.address >= kLimit ||
        r.byte_length > kLimit-r.address || !std::has_single_bit(width) || width < 4 || width > 64)
        return {};
    const U aligned = offset & ~3u;
    if (width > r.byte_length || aligned > r.byte_length-width) return {};
    return aligned/4;
}
} // namespace armgt::direct
