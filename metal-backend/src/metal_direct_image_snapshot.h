#pragma once

#include "armgt/direct/bind.hpp"
#include "armgt/direct/flow.hpp"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_direct_images.hpp"

#include "armgt/direct/image.hpp"
#include "armgt/direct/vertex_fetch.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <optional>
#include <string>

namespace armgt { struct MetalShaderInputMemory; }

namespace armgt::metal {

// ResolveBinding copies these eight words entirely from the draw's captured
// SGPRs or literal constants. It cannot call the guest reader for this shape.
inline bool InlineImageDescriptor(const direct::ResolvedResource& resolved) {
    const auto& r = resolved.provenance;
    return r.kind == direct::ResourceKind::Image && !r.dynamic && !r.formatted && !r.min_bytes &&
           r.word_count == 8 && resolved.word_count == 8 && !resolved.dummy &&
           std::ranges::all_of(r.words, [](const auto& w) {
               return w.root_sgpr == direct::kNoSgpr && (w.source == direct::WordSource::Constant ||
                      (w.source == direct::WordSource::UserSGPR && w.value < 16));
           });
}

// ResolveBinding coalesces one contiguous V# or T# into a single read.
// Unrelated writes may be ignored only when we can name and revalidate
// all of its bytes. Pixel/vertex data still has separate draw-time checks.
inline bool StableRootDescriptor(const GuestMemoryMap& map, std::uint64_t before,
                                 const direct::ResolvedResource& resolved,
                                 std::span<const std::uint32_t> users) {
    const auto& r = resolved.provenance;
    const auto first = r.words[0];
    const auto low = first.root_sgpr;
    if (r.dynamic || r.formatted || r.min_bytes || resolved.dummy ||
        r.word_count != resolved.word_count || first.source != direct::WordSource::RootWord ||
        (low & 1u) || low >= 16 || users.size() < low + 2) return false;
    if (r.kind == direct::ResourceKind::Buffer) {
        if (r.word_count != 4 || !resolved.buffer || low != 2 || first.value > 252 || (first.value & 3))
            return false;
    } else if (r.kind != direct::ResourceKind::Image || r.word_count != 8 || first.value > 16384 - 8) {
        return false;
    }
    for (unsigned i = 1; i < r.word_count; ++i)
        if (r.words[i] != direct::ResourceWord{first.source, first.value + i, low}) return false;
    const auto base = users[low] | (std::uint64_t{users[low + 1]} << 32);
    constexpr auto limit = direct::kBindingAddressLimit;
    const auto offset = first.value * 4;
    const auto size = r.word_count * 4;
    if (!base || (base & 3) || base >= limit || offset + size > limit - base) return false;
    const GuestMemoryRange range{base + offset, size};
    return map.RendererWriteSequence() - before <= 32 && !map.RangeMayFileAlias(range.address, range.size) &&
           map.HasUniqueBacking(range) && !map.IsSubresourceGpuWritten(range.address, range.size) &&
           !map.WrittenSince(before, range);
}

// Descriptor words may come from several disjoint reads. Discard the whole
// result on a concurrent renderer write, even when only one read raced. The
// single retry redoes the provenance and ownership checks, never compilation.
template<class Read>
[[nodiscard]] std::optional<direct::ResolvedResource> ReadStableImageDescriptor(
    const GuestMemoryMap& map, bool retry, std::string* issue, Read&& read, bool* raced = nullptr,
    std::span<const std::uint32_t> users = {}) {
    if (raced) *raced = false;
    const auto mapping = map.MappingGeneration();
    const unsigned attempts = retry ? 2u : 1u;
    for (unsigned attempt = 0; attempt < attempts; ++attempt) {
        const auto writes = map.RendererWriteSequence();
        auto descriptor = read();
        if (!descriptor) return std::nullopt;
        const bool stable = writes == map.RendererWriteSequence() ||
            (retry && !users.empty() && StableRootDescriptor(map, writes, *descriptor, users));
        if (mapping != map.MappingGeneration()) {
            if (issue) *issue = "mapping";
            return std::nullopt;
        }
        if (stable || InlineImageDescriptor(*descriptor)) return descriptor;
    }
    if (raced) *raced = retry;
    if (issue) *issue = "writes";
    return std::nullopt;
}

inline MetalDirectImageOptions DirectImageOptions(bool comparison, const char** label = nullptr) {
    static const bool allow_null = [] {
        const char* flag = std::getenv("ARMGT_DIRECT_NULL_DEPTH");
        return flag && std::strcmp(flag,"1")==0;
    }();
    static const bool allow_null_images = [] {
        const char* flag = std::getenv("ARMGT_DIRECT_NULL_IMAGES");
        return flag && std::strcmp(flag,"1")==0;
    }();
    const bool allow_prt_color = !comparison && MetalDirectPrtColorEnabled();
    return {
        .allow_resident_prt = comparison || allow_prt_color, .sparse_depth_status = comparison,
        .null_depth_comparison = allow_null, .null_images = allow_null_images,
        .defer_prt_color = allow_prt_color, .rejection = label};
}

// Only descriptor locations established from the shader's own provenance.
// Neither a table pointer, a texture address nor guest bytes leave the reader.
struct DirectImageSlot {
    std::uint16_t first;
    std::uint8_t root;
    bool comparison, array;

    bool operator==(const DirectImageSlot&) const = default;
    static std::optional<DirectImageSlot> From(const direct::Resource& r, bool comparison, bool array) {
        if (r.kind != direct::ResourceKind::Image ||
            r.word_count != 8 || r.dynamic || r.formatted || r.min_bytes) return {};
        const auto& start = r.words[0];
        if (start.root_sgpr > 14 || (start.root_sgpr & 1u) || start.value > 16384-8) return {};
        for (unsigned j=0; j<8; ++j) {
            const auto& word = r.words[j];
            if (word.source != direct::WordSource::RootWord ||
                word.root_sgpr != start.root_sgpr || word.value != start.value+j) return {};
        }
        return DirectImageSlot{std::uint16_t(start.value), std::uint8_t(start.root_sgpr), comparison, array};
    }

    bool Read(const GuestMemoryMap& map, std::span<const std::uint32_t> users,
              direct::ResolvedResource& probe) const {
        if (root > 14 || (root & 1u) || users.size() <= root + 1u) return false;
        const auto base = users[root] | (std::uint64_t{users[root+1]} << 32);
        constexpr auto limit = direct::kBindingAddressLimit;
        constexpr std::size_t bytes = 8*sizeof(std::uint32_t);
        const std::uint64_t end = std::uint64_t{first} * 4 + bytes;
        if (!base || (base & 3u) || base >= limit || end > limit-base || end > 65536) return false;
        const auto address = base + end - bytes;
        const auto mapping = map.MappingGeneration(), writes = map.RendererWriteSequence();
        if (map.MappedAreaEnd(base,base+end) != base+end || !map.HasUniqueBacking({address,bytes}) ||
            map.IsSubresourceGpuWritten(address,bytes)) return false;
        probe.provenance.kind = direct::ResourceKind::Image;
        probe.provenance.word_count = probe.word_count = 8;
        bool gpu = false;
        return map.ReadSubresource(address, probe.words.data(), bytes, &gpu) && !gpu &&
               map.MappingGeneration() == mapping && map.RendererWriteSequence() == writes;
    }
};

struct DirectImageShape {
    DirectImageSlot slot;
    direct::ImageView view;
};
struct DirectFetchFormat {
    std::uint32_t offset{}, control{};
};
struct DirectImageShapes {
    std::vector<DirectImageShape> images;
    std::vector<DirectFetchFormat> formats;
    [[nodiscard]] bool empty() const { return images.empty() && formats.empty(); }
};

// Compile-time ABI only. No addresses, buffer sizes or guest pointers survive.
std::vector<DirectFetchFormat> CaptureFetchFormats(const MetalShaderInputMemory& memory,
    std::span<const std::uint32_t> users, std::uint64_t slots);

// A delayed Direct reader can see an unrelated table after the ring wraps.
// Keep only the rejected image's register-relative location and fingerprint.
// This is a retry hint, never an image, binding or permission to draw.
struct DirectImageFailure {
    std::uint64_t fingerprint{};
    std::uint16_t first{};
    std::uint8_t root{0xff};
    enum class Probe : std::uint8_t { Changed, Stable, Active2D };
    bool comparison{}, array{};
    Probe condition{};
    MetalDirectImageOptions options{};

    static std::uint64_t Fingerprint(const std::array<std::uint32_t,8>& words) {
        std::uint64_t h = 0xcbf29ce484222325ull;
        for (auto word : words) h = (h ^ word) * 0x100000001b3ull;
        return h;
    }

    std::vector<DirectImageSlot> table;
    std::uint64_t fetch_slots{};

    // At retry admission the SRT still belongs to this draw. Resolve the
    // image ABI now, never texels or bindings. Revalidate each live draw.
    DirectImageShapes Capture(const GuestMemoryMap& map, std::span<const std::uint32_t> users) const {
        DirectImageShapes result;
        const auto mapping = map.MappingGeneration(), writes = map.RendererWriteSequence();
        result.images.reserve(table.size());
        for (const auto& slot : table) {
            direct::ResolvedResource probe{};
            if (!slot.Read(map, users, probe)) return {};
            const auto view = ResolveMetalDirectImage(probe,slot.comparison,slot.array,{},
                                                      DirectImageOptions(slot.comparison));
            if (!view) return {};
            result.images.push_back({slot,*view});
        }
        if (map.MappingGeneration() != mapping || map.RendererWriteSequence() != writes) return {};
        return result;
    }

    bool Changed(const GuestMemoryMap& map, std::span<const std::uint32_t> users) const {
        direct::ResolvedResource probe{};
        if (!DirectImageSlot{first,root,comparison,array}.Read(map, users, probe) ||
            (condition == Probe::Changed && Fingerprint(probe.words) == fingerprint)) return false;
        // Different garbage, an incomplete write or an unsupported live
        // format must not spend a fresh compiler slot.
        const auto image = ResolveMetalDirectImage(probe,comparison,array,{},options);
        return image && (condition != Probe::Active2D ||
                         (image->kind == direct::ImageKind::D2 && !image->IsInactive()));
    }
};

// Active only during the strict reader's synchronous capture. Do not carry
// guest pointers or the caller's rejection-label pointer into a queued job.
class DirectImageFailureScope {
public:
    explicit DirectImageFailureScope(DirectImageFailure* target, const DirectImageShapes* shapes = nullptr) noexcept
        : previous_shapes_(shapes_), previous_(active_) {
        active_ = target;
        shapes_ = target && shapes && !shapes->empty() ? shapes : nullptr;
    }
    ~DirectImageFailureScope() { active_ = previous_; shapes_ = previous_shapes_; }
    DirectImageFailureScope(const DirectImageFailureScope&) = delete;

    // Rediscover the remaining static image slots only after a failed
    // capture. A valid program's resource scan stays on its normal path.
    static void ObserveFetch(std::span<const std::uint32_t> fetch) {
        if (active_ && active_->root==0xff)
            active_->fetch_slots=direct::air::vertex::FetchDescriptorSlots(fetch);
    }

    static void ObserveTable(std::span<const std::uint32_t> code, unsigned users,
                             std::span<const std::uint32_t> fetch = {}) {
        if (!active_ || active_->root == 0xff) return;
        const auto program = direct::AnalyzeFlow(code);
        if (!program) return;
        const auto plan = direct::AnalyzeResources(code,program.instructions,users);
        if (!plan) return;
        std::vector<DirectImageSlot> table;
        for (std::size_t n=0; n<plan.resources.size(); ++n) {
            if (plan.resources[n].kind != direct::ResourceKind::Image) continue;
            bool comparison=false, array=false;
            for (std::size_t i=0; i<plan.uses.size(); ++i) {
                if (plan.uses[i].resource != n) continue;
                const auto op = direct::DecodeImage(program,i);
                if (!op) return;
                comparison |= op->comparison;
                array |= op->da;
            }
            const auto slot = DirectImageSlot::From(plan.resources[n],comparison,array);
            if (!slot) continue;
            if (table.size() == 64) return;
            table.push_back(*slot);
        }
        active_->table = std::move(table);
        active_->fetch_slots = direct::air::vertex::FetchDescriptorSlots(fetch);
    }

    static std::optional<std::uint32_t> CapturedFetch(std::uint32_t low, std::uint32_t offset) {
        if (!shapes_ || low != 2) return {};
        const auto it = std::ranges::find(shapes_->formats,offset,&DirectFetchFormat::offset);
        if (it == shapes_->formats.end()) return {};
        return it->control;
    }

    static std::optional<direct::ImageView> Captured(const direct::Resource& r, bool comparison, bool array) {
        if (!shapes_) return {};
        const auto slot = DirectImageSlot::From(r,comparison,array);
        if (!slot) return {};
        const auto it = std::ranges::find(shapes_->images,*slot,&DirectImageShape::slot);
        if (it == shapes_->images.end()) return {};
        return it->view;
    }

    static void Observe(const direct::ResolvedResource& descriptor, bool comparison, bool array,
                        MetalDirectImageOptions options) {
        if (!active_ || descriptor.dummy || descriptor.word_count != 8) return;
        Record(descriptor.provenance,comparison,array,options,DirectImageFailure::Probe::Changed,
               DirectImageFailure::Fingerprint(descriptor.words));
    }

    // Both reads raced renderer writes. There is no trustworthy fingerprint
    // to compare against. Remember only where to recheck a stable descriptor.
    static void ObserveRace(const direct::Resource& r, bool comparison, bool array,
                            MetalDirectImageOptions options) {
        Record(r,comparison,array,options,DirectImageFailure::Probe::Stable);
    }

    // One non-array color sample could otherwise read an open VINTRP sum.
    // The failed view was inactive or non-2D. An active 2D result therefore
    // proves a shape change without retaining any descriptor bytes.
    static void ObserveFailed2D(std::span<const std::uint32_t> code, const direct::FragmentState& state,
                                const direct::FragmentInfo& failure) {
        if (!active_ || failure.failure != direct::Failure::Interface || !failure.error_pc ||
            !state.io.allow_deferred_sample_width || failure.error_pc >= code.size()) return;
        // Reconstruct only the failed binding. No descriptor read, shader
        // emission or string matching, and no work on the successful path.
        const auto p = direct::AnalyzeFlow(code);
        if (!p) return;
        const auto ins = std::ranges::find(p.instructions,failure.error_pc,&direct::Instruction::pc);
        if (ins == p.instructions.end() || ins->format != direct::Format::Mimg || ins->opcode != 32) return;
        const auto index = static_cast<std::size_t>(ins-p.instructions.begin());
        const auto io = direct::PlanIo(state.io,p.instructions);
        if (!io || !io.steps[index].requires_2d_sample) return;
        const auto plan = direct::AnalyzeResources(code,p.instructions,state.user_sgprs);
        if (!plan) return;
        const auto id = plan.uses[index].resource;
        if (id >= plan.resources.size() ||
            std::ranges::count(plan.uses,id,&direct::ResourceUse::resource) != 1) return;
        const bool prt = MetalDirectPrtColorEnabled();
        Record(plan.resources[id],false,false,{.allow_resident_prt=prt,.defer_prt_color=prt},
               DirectImageFailure::Probe::Active2D);
    }

private:
    static void Record(const direct::Resource& r, bool comparison, bool array,
                       MetalDirectImageOptions options, DirectImageFailure::Probe probe,
                       std::uint64_t fingerprint = 0) {
        if (!active_) return;
        const auto slot = DirectImageSlot::From(r,comparison,array);
        if (!slot) return;
        options.rejection = nullptr;
        *active_ = {fingerprint,slot->first,slot->root,comparison,array,probe,options};
    }

    const DirectImageShapes* previous_shapes_;
    static inline thread_local const DirectImageShapes* shapes_{};
    DirectImageFailure* previous_;
    static inline thread_local DirectImageFailure* active_{};
};

} // namespace armgt::metal
