#pragma once

#include "shader_recompiler/backend/spirv/geometry_compute_config.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/runtime_info.h"

#include <span>
#include <string>
#include <vector>

namespace armgt {

[[nodiscard]] AmdGpu::ShaderProgram DecodeGcnProgramResources(u32 resources1, u32 resources2);
void SetGcnStageResources(Shader::RuntimeInfo& runtime, const AmdGpu::ShaderProgram& program);
[[nodiscard]] bool ConfigureGcnHullRuntime(Shader::RuntimeInfo& runtime,
                                           const AmdGpu::ShaderProgram& program,
                                           u32 ls_hs_config, u32 tess_config);

struct NativeStoreCoverageInputs {
    bool pure = false;
    u16 user_data_mask = 0;
    std::vector<u32> flat_dwords;
    std::vector<std::pair<u32, u32>> const_buf_dwords;
    bool value_pure = false;
    u16 value_user_data_mask = 0;
    std::vector<u32> value_flat_dwords;
    std::vector<std::pair<u32, u32>> value_const_buf_dwords;
};

// The caller supplies a checked guest reader and a recoverable assertion scope.
// Fragment attributes that need the corners of the triangle (see adapt_shader_memory.cmake).
[[nodiscard]] u32 FragmentFirstCornerParams(std::span<const u32> code);

[[nodiscard]] std::vector<u32> EmitNativeGcnStage(Shader::Info& info, Shader::RuntimeInfo& runtime,
                                                  std::span<const u32> code, std::string& error,
                                                  bool bind_guest_buffers = false,
                                                  Shader::Backend::SPIRV::GeometryComputeConfig* geometry = nullptr,
                                                  bool* has_only_raster_effects = nullptr,
                                                  std::optional<std::array<u32, 2>>* store_coverage = nullptr,
                                                  NativeStoreCoverageInputs* coverage_inputs = nullptr);

} // namespace armgt
