#include "armgt/shadgt_recompiler_bridge.hpp"

#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/runtime_info.h"

#include <algorithm>
#include <array>
#include <exception>
#include <span>

namespace armgt {

bool CompileGcnComputeToSpirv(const std::uint32_t* gcn_words,
                              std::size_t word_count,
                              std::uint32_t wg_x,
                              std::uint32_t wg_y,
                              std::uint32_t wg_z,
                              std::vector<std::uint32_t>& out_spirv,
                              std::string& out_error,
                              std::span<const std::uint32_t> user_data) {
    if (!gcn_words || word_count == 0) {
        out_error = "empty GCN shader";
        return false;
    }
    std::array<u32, 16> initial_user_data{};
    if (user_data.size() > initial_user_data.size()) {
        out_error = "GCN shader user data exceeds 16 registers";
        return false;
    }
    std::ranges::copy(user_data, initial_user_data.begin());
    try {
        Shader::Pools pools;
        Shader::RuntimeInfo runtime_info{};
        runtime_info.Initialize(Shader::HwStage::Compute, Shader::SwStage::Compute);
        runtime_info.props.num_user_data = static_cast<u32>(user_data.size());
        runtime_info.hw.cs.workgroup_size = {wg_x, wg_y, wg_z};
        runtime_info.hw.cs.tgid_enable = {true, false, false};

        Shader::Profile profile{};
        profile.supported_spirv = 0x00010500u; // SPIR-V 1.5 (Vulkan 1.2 / MoltenVK)
        profile.subgroup_size = 32;            // Apple Silicon SIMD-group width
        profile.max_viewport_width = 16384;
        profile.max_viewport_height = 16384;
        profile.max_shared_memory_size = 32768;
        profile.support_int8 = true;
        profile.support_int16 = true;
        profile.support_int64 = true;
        profile.support_float16 = true;

        const std::span<const u32> code_span(gcn_words, word_count);
        Shader::ShaderParams params{
            .user_data = std::span<const u32, 16>(initial_user_data),
            .code = code_span,
            .hash = 0xA4A60001ull,
        };
        Shader::Info info(Shader::HwStage::Compute, Shader::SwStage::Compute, params);

        Shader::IR::Program program =
            Shader::TranslateProgram(code_span, pools, info, runtime_info, profile);

        Shader::Backend::Bindings binding{};
        out_spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, runtime_info, program, binding);
        return !out_spirv.empty();
    } catch (const std::exception& e) {
        out_error = e.what();
        return false;
    }
}

bool CompileMinimalGcnComputeToSpirv(std::vector<std::uint32_t>& out_spirv,
                                     std::string& out_error) {
    // PS4 GCN SOPP s_endpgm (0xBF810000)
    static constexpr std::uint32_t kMinimalCompute[] = {
        0xBF810000u,
    };
    return CompileGcnComputeToSpirv(kMinimalCompute, 1, 64, 1, 1, out_spirv, out_error);
}

} // namespace armgt
