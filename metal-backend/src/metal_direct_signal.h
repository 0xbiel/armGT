#pragma once

#import <Metal/Metal.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace armgt::metal {

// Anonymous totals only. The GPU discards every sample after classifying
// its RGB channels. A small bright feature between grid points can be missed.
struct DirectSignalCounts {
    std::uint32_t samples{}, nonblack{}, lit{}, nonfinite{}, varied{}, bright{}, cyan{};
};

class DirectSignal {
public:
    using Completion = void (^)(DirectSignalCounts);

    // Prepare once before rendering. Disabled unless both Direct-only and
    // ARMGT_DIRECT_SIGNAL=1 are selected. No compilation occurs in Encode.
    bool Prepare(id<MTLDevice> device, bool direct_only);
    [[nodiscard]] bool Due(std::uint64_t seq) const {
        return pipeline_ && seq && (seq <= 4 || seq % interval_ == 0);
    }
    bool Encode(id<MTLCommandBuffer> commands, id<MTLTexture> source,
                std::uint64_t native_frame, Completion completion = nil) const;

private:
    id<MTLComputePipelineState> pipeline_ = nil, volume_ = nil;
    unsigned interval_ = 120;
};

// A scene change must not consume another display program's first samples.
struct DirectCompositeSeries {
    static constexpr std::size_t count = 2;
    static constexpr std::size_t Index(std::size_t words) {
        return words == 539 ? 0 : words == 573 ? 1 : count;
    }
    static constexpr bool Tracks(std::size_t words) { return Index(words) < count; }
    std::uint64_t Next(std::size_t words) {
        const auto i = Index(words);
        return i < count ? ++sequences[i] : 0;
    }

private:
    std::array<std::uint64_t, count> sequences{};
};

// Keep a bounded set of sampled inputs until the render encoder closes
// naturally. They are read on its command buffer before the next writer.
struct DirectCompositeSignal {
    DirectSignal signal;
    std::uint64_t sequence{};
    std::size_t words{};
    struct Input { unsigned slot{}; id<MTLTexture> view = nil; };
    std::array<Input, 4> inputs{};
    std::size_t count{};
    // Other draws may share this pass. Its final color includes those draws.
    id<MTLTexture> output = nil;
    struct Controls {
        const char* overlay = "unknown";
        const char* fade = "unknown";
        const char* gain = "unknown";
    } controls{};
    void Add(unsigned slot, id<MTLTexture> view);
    void Classify(std::span<const std::byte> upload);
    bool Encode(id<MTLCommandBuffer> commands) const;
};

} // namespace armgt::metal
