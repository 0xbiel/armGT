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

thread_local ShortRangeInfo g_short{};
void NoteShort(U site, Wide need, Wide have, bool formatted = false, U stride = 0) {
    g_short = {site, static_cast<U>(std::min<Wide>(need, ~U{0})), static_cast<U>(std::min<Wide>(have, ~U{0})),
               stride, formatted};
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
    if (!reader.extent_fn && !reader.extent) return Error::NoExtent;
    const auto extent = reader.extent_fn ? reader.extent_fn(reader.extent_ctx, index, kind, root, base)
                                         : reader.extent(index, kind, root, base);
    if (!extent) return Error::NoExtent;
    if (*extent > kLimit - base) return Error::Overflow;
    if (!*extent || *extent < required) {
        NoteShort(1, required, *extent);
        return Error::ShortRange;
    }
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

struct SingleRequests {
    std::array<Request, 8> rows;
    std::size_t count{};
    auto begin() { return rows.begin(); }
    auto end() { return rows.begin() + count; }
    auto size() const { return count; }
    bool empty() const { return !count; }
    const Request& front() const { return rows.front(); }
    const Request& operator[](std::size_t i) const { return rows[i]; }
    void push_back(Request r) { rows[count++] = r; }
};

template<class Requests>
struct Snapshot {
    std::span<ResolvedResource> resources;
    std::span<U> flat_words;
    Parameters& parameters;
    std::uint8_t& normalized_raw;
    std::array<Root, kUser/2> roots{};
    Requests requests{};
    U active{kNoResource};
    static_assert(kBufferSlots <= 32);
    U checked_raw_slots{}, r32_float_slots{};
    U zero_stride_prefix_slots{};

    Error Stage(U i, U users, BindingLimits limits) {
        auto& out = resources[i];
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
                out.words[lane] = parameters.user[w.value];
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
        const auto& user = parameters.user;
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
        if (!requests.empty() && !reader.read_fn && !reader.read) {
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
                auto& out = resources[active];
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
        const auto cmp = [](Request a, Request b) {
            return std::tie(a.root, a.dword, a.consumer, a.lane) <
                   std::tie(b.root, b.dword, b.consumer, b.lane);
        };
        if (!std::is_sorted(requests.begin(), requests.end(), cmp)) {
            std::sort(requests.begin(), requests.end(), cmp);
        }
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
            if (offset > root.available || Wide{count}*4 > root.available-offset) {
                NoteShort(2, offset + Wide{count}*4, root.available);
                return Error::ShortRange;
            }
            std::fill_n(copy.begin(), count, 0u);
            const auto got = reader.read_fn
                ? reader.read_fn(reader.read_ctx, active, low, root.address+offset, std::span(copy).first(count))
                : reader.read(active, low, root.address+offset, std::span(copy).first(count));
            if (got != count)
                return Error::ShortRead;
            while (pos < end) {
                const auto& req = requests[pos++];
                resources[req.consumer].words[req.lane] = copy[req.dword-first];
            }
        }
        return Error::None;
    }

    Error Finish(const BindingReader& reader, BindingLimits limits) {
        for (active = 0; active < resources.size(); ++active) {
            auto& x = resources[active];
            const auto& r = x.provenance;
            if (!flat_words.empty()) std::copy_n(x.words.begin(), x.word_count, flat_words.begin()+x.flat_dword);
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
                    ++normalized_raw;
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
                // Padding is opt-in and only for a bound, unformatted range,
                // including an empty one (every read past it is zero); the
                // caller supplies the zeros GCN would return.
                const bool pad = limits.pad_short_buffers && b.byte_length < r.min_bytes &&
                                 !b.unbound && !r.formatted && !checked &&
                                 !(r32_float_slots & (1u << x.slot));
                if (b.byte_length < r.min_bytes && !(checked && !b.num_records) && !pad) {
                    NoteShort(3, r.min_bytes, b.byte_length, r.formatted, b.stride);
                    return Error::ShortRange;
                }
                if (b.unbound || !b.byte_length) {
                    x.dummy = true;
                    x.short_padded = pad; // empty: an all-zero copy of min_bytes
                } else {
                    U allowed{};
                    auto e = Extent(reader, active, Kind::Buffer, kNoSgpr, b.address,
                                    pad ? b.byte_length : r.min_bytes, limits.max_buffer_bytes, allowed);
                    x.short_padded = pad;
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
                if ((r32_float_slots & (1u << x.slot)) && x.byte_length != b.byte_length) {
                    NoteShort(4, b.byte_length, x.byte_length, r.formatted, b.stride);
                    return Error::ShortRange;
                }
                parameters.stride[x.slot] = b.stride;
            }
            parameters.bytes[x.slot] = x.byte_length;
        }
        return Error::None;
    }
};

struct BindingPlanPool {
    static constexpr std::size_t kMaxDepth = 8;
    std::array<std::vector<ResolvedResource>, kMaxDepth> res;
    std::size_t res_n{};
    std::array<std::vector<U>, kMaxDepth> words;
    std::size_t words_n{};
    bool* alive{};
    explicit BindingPlanPool(bool& flag) noexcept : alive(&flag) { *alive = true; }
    ~BindingPlanPool() noexcept { if (alive) *alive = false; }
};
thread_local bool g_plan_pool_alive = false;
BindingPlanPool& PlanPool() noexcept {
    static thread_local BindingPlanPool pool{g_plan_pool_alive};
    return pool;
}

template<class Item>
BindingPlan Resolve(std::span<const Item> input, std::span<const U> users,
                    const BindingReader& reader, BindingLimits limits) noexcept {
    BindingPlan p;
    {
        auto& pool = PlanPool();
        if (pool.res_n) p.resources = std::move(pool.res[--pool.res_n]);
        if (pool.words_n) p.flat_words = std::move(pool.words[--pool.words_n]);
    }
    static thread_local std::vector<Request> tls_requests;
    tls_requests.clear();
    Snapshot<std::vector<Request>> snapshot{{}, {}, p.parameters, p.normalized_raw, {}, std::move(tls_requests)};
    struct ReturnRequests {
        std::vector<Request>& dst;
        std::vector<Request>& src;
        ~ReturnRequests() {
            src.clear();
            if (src.capacity() <= 2048) dst = std::move(src);
        }
    } return_requests{tls_requests, snapshot.requests};
    try {
        if (input.size() > kMaxBindingResources) return Failure(Error::Limit);
        if (users.size() > kUser) return Failure(Error::BadRegister);
        p.flat_words.resize(BindingDwords(input.size()));
        std::copy(users.begin(), users.end(), p.flat_words.begin());
        std::copy(users.begin(), users.end(), p.parameters.user);
        p.resources.resize(input.size());
        snapshot.resources = p.resources;
        snapshot.flat_words = p.flat_words;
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

ShortRangeInfo LastShortRange() noexcept { return g_short; }

BindingPlan::~BindingPlan() {
    if (!g_plan_pool_alive) return;
    auto& pool = PlanPool();
    if (resources.capacity() > 0 && resources.capacity() <= 512 && pool.res_n < BindingPlanPool::kMaxDepth) {
        resources.clear();
        pool.res[pool.res_n++] = std::move(resources);
    }
    if (flat_words.capacity() > 0 && flat_words.capacity() <= 2048 && pool.words_n < BindingPlanPool::kMaxDepth) {
        flat_words.clear();
        pool.words[pool.words_n++] = std::move(flat_words);
    }
}

BindingPlan ResolveBindings(std::span<const Resource> resources, std::span<const U> users,
                            const BindingReader& reader, BindingLimits limits) noexcept {
    return Resolve(resources, users, reader, limits);
}

BindingPlan ResolveBindings(std::span<const Binding> bindings, std::span<const U> users,
                            const BindingReader& reader, BindingLimits limits) noexcept {
    return Resolve(bindings, users, reader, limits);
}

std::optional<ResolvedResource> ResolveSingleBinding(
    const Resource& resource, std::span<const U> users, const BindingReader& reader,
    BindingLimits limits, BindingError* error) noexcept {
    if (error) *error = Error::None;
    const auto fail = [&](Error e) -> std::optional<ResolvedResource> {
        if (error) *error = e;
        return std::nullopt;
    };
    try {
        if (users.size() > kUser) return fail(Error::BadRegister);
        ResolvedResource out{resource};
        Parameters parameters{};
        std::uint8_t normalized_raw{};
        std::copy(users.begin(), users.end(), parameters.user);
        // Shape permits at most eight request lanes in a single binding.
        Snapshot<SingleRequests> snapshot{{&out, 1}, {}, parameters, normalized_raw};
        Slots slots;
        if (auto e = slots.Assign(out.provenance.kind, out.slot, false); e != Error::None) return fail(e);
        if (auto e = snapshot.Stage(0, static_cast<U>(users.size()), limits); e != Error::None) return fail(e);
        if (auto e = snapshot.Authorize(reader, limits); e != Error::None) return fail(e);
        if (auto e = snapshot.Materialize(reader); e != Error::None) return fail(e);
        if (auto e = snapshot.Finish(reader, limits); e != Error::None) return fail(e);
        return out;
    } catch (const std::bad_alloc&) { return fail(Error::Allocation); }
    catch (...) { return fail(Error::Callback); }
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
