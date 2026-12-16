#pragma once

#include "armgt/direct/bind.hpp"
#include "armgt/direct/flow.hpp"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_direct_images.hpp"

#include <algorithm>
#include <optional>
#include <string>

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

// The fetch compiler consumes only the V# format. ResolveBinding coalesces
// a contiguous four-word V# into one read; the vertex buffer is bound and
// validated separately on each draw. Do not retry on unrelated traffic.
inline bool StableFetchDescriptor(const GuestMemoryMap& map, std::uint64_t before,
                                  const direct::ResolvedResource& resolved,
                                  std::span<const std::uint32_t> users) {
    const auto& r = resolved.provenance;
    if (r.kind != direct::ResourceKind::Buffer || r.word_count != 4 || r.dynamic || r.formatted ||
        r.min_bytes || resolved.word_count != 4 || resolved.dummy || !resolved.buffer) return false;
    const auto first = r.words[0];
    if (first.source != direct::WordSource::RootWord || first.root_sgpr != 2 || users.size() < 4 ||
        first.value > 252 || (first.value & 3)) return false;
    for (unsigned i = 1; i < 4; ++i)
        if (r.words[i] != direct::ResourceWord{first.source, first.value + i, 2}) return false;
    const auto base = users[2] | (std::uint64_t{users[3]} << 32);
    constexpr auto limit = direct::kBindingAddressLimit;
    const auto offset = first.value * 4;
    if (!base || (base & 3) || base >= limit || offset + 16 > limit - base) return false;
    const GuestMemoryRange range{base + offset, 16};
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
            (retry && !users.empty() && StableFetchDescriptor(map, writes, *descriptor, users));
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

    bool Changed(const GuestMemoryMap& map, std::span<const std::uint32_t> users) const {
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
        direct::ResolvedResource probe{};
        probe.provenance.kind = direct::ResourceKind::Image;
        probe.provenance.word_count = probe.word_count = 8;
        bool gpu = false;
        if (!map.ReadSubresource(address,probe.words.data(),bytes,&gpu) || gpu ||
            map.MappingGeneration() != mapping || map.RendererWriteSequence() != writes ||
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
    explicit DirectImageFailureScope(DirectImageFailure* target) noexcept : previous_(active_) { active_ = target; }
    ~DirectImageFailureScope() { active_ = previous_; }
    DirectImageFailureScope(const DirectImageFailureScope&) = delete;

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
        if (!active_ || r.kind != direct::ResourceKind::Image ||
            r.word_count != 8 || r.dynamic || r.formatted || r.min_bytes) return;
        const auto& start = r.words[0];
        if (start.root_sgpr > 14 || (start.root_sgpr & 1u) || start.value > 16384-8) return;
        for (unsigned j=0; j<8; ++j) {
            const auto& word = r.words[j];
            if (word.source != direct::WordSource::RootWord ||
                word.root_sgpr != start.root_sgpr || word.value != start.value+j) return;
        }
        options.rejection = nullptr;
        *active_ = {fingerprint,std::uint16_t(start.value),
                    std::uint8_t(start.root_sgpr),comparison,array,probe,options};
    }

    DirectImageFailure* previous_;
    static inline thread_local DirectImageFailure* active_{};
};

} // namespace armgt::metal
