#pragma once

#include "armgt/metal_backend.hpp"

#include <filesystem>
#include <optional>
#include <string>

namespace armgt {

struct MetalGuestDraw;

// Loads and enables append-on-miss persistence for translated GCN graphics shader stages.
void OpenMetalGraphicsStageCache(const std::filesystem::path& directory);

[[nodiscard]] std::optional<MetalVerifiedRasterPrograms> RestoreMetalRasterPrograms(
    const MetalRecordedRasterProgram& recorded);

[[nodiscard]] std::optional<MetalRecordedRasterProgram::Stage> FindMetalFragmentTransition(
    const MetalRecordedRasterProgram::Stage& current);

[[nodiscard]] std::optional<MetalVerifiedRasterPrograms> CompileMetalRasterPrograms(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw, std::string& error);

[[nodiscard]] std::optional<MetalVerifiedGeometryPrograms> CompileMetalGeometryPrograms(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw, std::string& error);

// Compiles the draw's hull program and describes the bindings used by the Metal encoder.
[[nodiscard]] std::optional<MetalVerifiedShaderStage> CompileMetalHullStage(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw, std::string& error);

// Compiles Local, Hull, Domain and Fragment with independent Metal binding indices.
[[nodiscard]] std::optional<std::array<std::vector<std::uint32_t>, 4>> CompileMetalPatchSpirv(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw, std::string& error);

[[nodiscard]] std::optional<MetalVerifiedTessellationPrograms> CompileMetalPatchPrograms(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw, std::string& error);

[[nodiscard]] std::optional<MetalVerifiedComputeProgram> CompileMetalComputeProgram(
    const GuestMemoryMap& memory, const MetalGuestComputeDispatch& dispatch, std::string& error,
    const MetalShaderInputReader& read_input = {});

} // namespace armgt
