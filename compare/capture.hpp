#pragma once

#include "armgt/metal_backend.hpp"

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace armgt::compare {

// One-shot development recorder. Called under the backend's graphics lock.
// Command storage is borrowed only for the duration of a call.
class Capture {
public:
    static std::unique_ptr<Capture> FromEnvironment() noexcept;

    void Remember(std::uint64_t frame, std::span<const MetalGraphicsBatchOp> ops,
                  std::span<const std::uint32_t> dcb, std::span<const std::uint32_t> ccb) noexcept;

    // True retires the recorder, including after a failed write. A pending
    // request is otherwise kept until its trigger and selection match.
    bool Observe(std::uint64_t frame, const MetalShaderInputMemory& memory,
                 const MetalGraphicsProgramCompilers& compilers,
                 std::span<const MetalGuestDraw> draws) noexcept;
    bool ObserveCompute(std::uint64_t frame, const MetalShaderInputMemory& memory,
                        const MetalBackendConfig& config, const MetalGuestComputeDispatch& dispatch,
                        const MetalGuestGraphicsProgram& shim, const MetalGuestShader& shader,
                        std::uint32_t queue) noexcept;

private:
    bool Armed(std::uint64_t frame) noexcept;
    bool Matches(const GuestMemoryMap& memory, const MetalGuestDraw& draw) const;

    std::string destination_, marker_;
    std::optional<std::uint64_t> frame_, ps_hash_, ps_words_, width_, height_, checked_frame_;
    std::optional<std::uint64_t> cs_hash_, cs_words_;
    std::string cs_digest_;
    bool compute_ = false;
    std::uint64_t skip_ = 0, count_ = 1, bytes_ = 64ull << 20;
    // A successful DecodeBatches transfers this vector unchanged to the
    // pending op. Only use the original DCB if a new decoder reproduces
    // every register and draw in the selected span.
    const MetalGuestDraw* source_ = nullptr;
    std::vector<std::uint32_t> dcb_;
};

} // namespace armgt::compare
