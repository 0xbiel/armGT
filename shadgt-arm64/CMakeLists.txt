# Native arm64-apple-darwin build of RyGT7's pinned shadGT shader recompiler and full Vulkan renderer.
# Reads shadGT sources from ARMGT_SHADGT_DIR without modifying that repository.

enable_language(OBJC OBJCXX)

set(SHADGT "${ARMGT_SHADGT_DIR}")

# ---- 1. Core externals (all static, lean subset needed by shader_recompiler + video_core) ----
set(BUILD_SHARED_LIBS OFF)
set(BUILD_TESTING OFF)

# sirit (SPIR-V assembler)
set(SIRIT_TESTS OFF CACHE BOOL "" FORCE)
set(SIRIT_USE_SYSTEM_SPIRV_HEADERS OFF CACHE BOOL "" FORCE)
add_subdirectory("${SHADGT}/externals/sirit" "${CMAKE_CURRENT_BINARY_DIR}/sirit" EXCLUDE_FROM_ALL)

# ---- 2. armgt_shadgt_recompiler (pure GCN -> IR -> SPIR-V + arm64 MAP_JIT SRT walker) ----
set(ARMGT_PATCHED_SHADER "${CMAKE_CURRENT_BINARY_DIR}/patched_shader")
include(cmake/adapt_shader_memory.cmake)

set(ARMGT_SHADGT_RECOMPILER_SOURCES
    "${ARMGT_PATCHED_SHADER}/shader_recompiler/recompiler.cpp"
    "${ARMGT_PATCHED_SHADER}/shader_recompiler/backend/spirv/emit_spirv.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_atomic.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_barriers.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_bitwise_conversion.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_composite.cpp"
    "${ARMGT_PATCHED_SHADER}/shader_recompiler/backend/spirv/emit_spirv_context_get_set.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_convert.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_discard_frag.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_floating_point.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_image.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_integer.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_logical.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_quad_rect.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_select.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_shared_memory.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_special.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_undefined.cpp"
    "${SHADGT}/src/shader_recompiler/backend/spirv/emit_spirv_warp.cpp"
    "${ARMGT_PATCHED_SHADER}/shader_recompiler/backend/spirv/spirv_emit_context.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/translate/data_share.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/translate/export.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/translate/scalar_alu.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/translate/scalar_flow.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/translate/scalar_memory.cpp"
    "${ARMGT_PATCHED_SHADER}/shader_recompiler/frontend/translate/translate.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/translate/vector_alu.cpp"
    "${ARMGT_PATCHED_SHADER}/shader_recompiler/frontend/translate/vector_interpolation.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/translate/vector_memory.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/control_flow_graph.cpp"
    "${ARMGT_PATCHED_SHADER}/shader_recompiler/frontend/copy_shader.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/decode.cpp"
    "${ARMGT_PATCHED_SHADER}/shader_recompiler/frontend/fetch_shader.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/format.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/instruction.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/structured_control_flow.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/constant_propagation_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/dead_code_elimination_pass.cpp"
    src/flatten_extended_userdata_arm64.cpp
    "${SHADGT}/src/shader_recompiler/ir/passes/guarded_resource_proof_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/hoist_wave64_sections_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/hull_shader_transform.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/inject_clip_distance_attributes.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/inverse_ballot_elimination_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/lower_buffer_format_to_raw.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/lower_fp64_to_fp32.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/lower_hardware_intrinsics.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/lower_user_clip_planes.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/lower_wave64_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/phi_simplification_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/readlane_elimination_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/resource_discover_pass.cpp"
    "${ARMGT_PATCHED_SHADER}/shader_recompiler/ir/passes/resource_patching_pass.cpp"
    "${ARMGT_PATCHED_SHADER}/shader_recompiler/ir/passes/ring_access_elimination.cpp"
    "${ARMGT_PATCHED_SHADER}/shader_recompiler/ir/passes/shader_info_collection_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/shared_memory_barrier_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/shared_memory_simplify_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/shared_memory_to_storage_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/lower_phis_to_regs_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/ssa_repair_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/passes/ssa_rewrite_pass.cpp"
    "${SHADGT}/src/shader_recompiler/ir/abstract_syntax_list.cpp"
    "${SHADGT}/src/shader_recompiler/ir/basic_block.cpp"
    "${SHADGT}/src/shader_recompiler/ir/dominance.cpp"
    "${SHADGT}/src/shader_recompiler/ir/ir_emitter.cpp"
    "${SHADGT}/src/shader_recompiler/ir/microinstruction.cpp"
    "${SHADGT}/src/shader_recompiler/ir/opcodes.cpp"
    "${SHADGT}/src/shader_recompiler/ir/patch.cpp"
    "${SHADGT}/src/shader_recompiler/ir/post_order.cpp"
    "${SHADGT}/src/shader_recompiler/ir/program.cpp"
    "${SHADGT}/src/shader_recompiler/ir/attribute.cpp"
    "${SHADGT}/src/shader_recompiler/ir/type.cpp"
    "${SHADGT}/src/shader_recompiler/ir/value.cpp"
    "${SHADGT}/src/video_core/amdgpu/pixel_format.cpp"
    "${ARMGT_PATCHED_SHADER}/video_core/renderer_vulkan/geometry_vertex_pull.cpp"
    src/shadgt_recompiler_bridge.cpp
    src/shadgt_graphics_bridge.cpp
)

file(GLOB ARMGT_BOOST_INCLUDES "${SHADGT}/externals/ext-boost/libs/*/include")

set(ARMGT_SHADGT_COMMON_INCLUDES
    "${ARMGT_PATCHED_SHADER}"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/include_override"
    "${SHADGT}"
    "${SHADGT}/src"
    "${SHADGT}/externals/fmt/include"
    "${SHADGT}/externals/spdlog/include"
    "${SHADGT}/externals/ext-boost"
    ${ARMGT_BOOST_INCLUDES}
    "${SHADGT}/externals/magic_enum/include"
    "${SHADGT}/externals/json/include"
    "${SHADGT}/externals/robin-map/include"
    "${SHADGT}/externals/xxhash"
    "${SHADGT}/externals/half/include"
    "${SHADGT}/externals/gcn/include"
    "${SHADGT}/externals/vma/include"
    "${SHADGT}/externals/stb"
    "${SHADGT}/externals/renderdoc"
    "${SHADGT}/externals/toml11/include"
    "${SHADGT}/externals/tracy/public"
    "${SHADGT}/externals/imgui"
    "${SHADGT}/externals/abseil-cpp"
    "${SHADGT}/externals/sirit/include"
)

add_library(armgt_shadgt_recompiler STATIC ${ARMGT_SHADGT_RECOMPILER_SOURCES})
set_property(TARGET armgt_shadgt_recompiler PROPERTY CXX_STANDARD 23)
set_property(TARGET armgt_shadgt_recompiler PROPERTY CXX_STANDARD_REQUIRED ON)
target_compile_definitions(armgt_shadgt_recompiler PRIVATE
    FMT_HEADER_ONLY
    ICL_USE_BOOST_MOVE_IMPLEMENTATION
    XXH_INLINE_ALL
    RYTY_GPU=1
    RYTY_HAS_VIDEO_CORE=1
)
target_include_directories(armgt_shadgt_recompiler
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${ARMGT_SHADGT_COMMON_INCLUDES}
)
target_link_libraries(armgt_shadgt_recompiler PRIVATE sirit)

add_library(armgt_live_pad STATIC src/live_pad_publisher.cpp)
target_include_directories(armgt_live_pad PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include "${SHADGT}"
                                         PRIVATE ${ARMGT_SHADGT_COMMON_INCLUDES})
target_link_libraries(armgt_live_pad PUBLIC armgt_protocol)

add_library(armgt_shadgt_metal_graphics STATIC src/shadgt_metal_graphics.cpp)
target_compile_features(armgt_shadgt_metal_graphics PRIVATE cxx_std_23)
target_include_directories(armgt_shadgt_metal_graphics PRIVATE ${ARMGT_SHADGT_COMMON_INCLUDES})
target_compile_definitions(armgt_shadgt_metal_graphics PRIVATE
    FMT_HEADER_ONLY ICL_USE_BOOST_MOVE_IMPLEMENTATION XXH_INLINE_ALL RYTY_GPU=1 RYTY_HAS_VIDEO_CORE=1
)
target_link_libraries(armgt_shadgt_metal_graphics
    PUBLIC armgt_metal_backend armgt_shadgt_recompiler
    PRIVATE compression
)

# Lightweight runtime definitions for recompiler-only consumers.
add_library(armgt_recompiler_standalone_stubs STATIC
    src/recompiler_standalone_stubs.cpp
    "${SHADGT}/src/common/error.cpp"
    "${SHADGT}/src/common/io_file.cpp"
    "${SHADGT}/src/common/perf_monitor.cpp"
)
set_property(TARGET armgt_recompiler_standalone_stubs PROPERTY CXX_STANDARD 23)
target_compile_definitions(armgt_recompiler_standalone_stubs PRIVATE
    FMT_HEADER_ONLY
    ICL_USE_BOOST_MOVE_IMPLEMENTATION
    XXH_INLINE_ALL
)
target_include_directories(armgt_recompiler_standalone_stubs PRIVATE ${ARMGT_SHADGT_COMMON_INCLUDES})

# ---- 3. Full native arm64 shadGT renderer (VIDEO_CORE + SDL3 Metal + VMA + ImGui + VideoOut) ----
if(ARMGT_BUILD_SHADGT_RENDERER)
    find_package(ZLIB REQUIRED)
    set(OPENSSL_ROOT_DIR "/opt/homebrew/opt/openssl@3" CACHE PATH "")
    find_package(OpenSSL REQUIRED)

    # SDL3 (native arm64 Cocoa + Metal)
    set(SDL_SHARED OFF CACHE BOOL "" FORCE)
    set(SDL_STATIC ON CACHE BOOL "" FORCE)
    set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
    set(SDL_TESTS OFF CACHE BOOL "" FORCE)
    set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SDL_PIPEWIRE OFF CACHE BOOL "" FORCE)
    set(SDL_AVX512F OFF CACHE BOOL "" FORCE)
    set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
    add_subdirectory("${SHADGT}/externals/sdl3" "${CMAKE_CURRENT_BINARY_DIR}/sdl3" EXCLUDE_FROM_ALL)

    # Zydis (portable C99 x86 instruction decoder used by signals.cpp / page_manager.cpp)
    set(ZYDIS_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(ZYDIS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(ZYDIS_BUILD_MAN OFF CACHE BOOL "" FORCE)
    set(ZYDIS_BUILD_DOXYGEN OFF CACHE BOOL "" FORCE)
    add_subdirectory("${SHADGT}/externals/zydis" "${CMAKE_CURRENT_BINARY_DIR}/zydis" EXCLUDE_FROM_ALL)

    # libpng (static, uses system ZLIB)
    set(PNG_SHARED OFF CACHE BOOL "" FORCE)
    set(PNG_STATIC ON CACHE BOOL "" FORCE)
    set(PNG_TESTS OFF CACHE BOOL "" FORCE)
    set(PNG_TOOLS OFF CACHE BOOL "" FORCE)
    add_subdirectory("${SHADGT}/externals/libpng" "${CMAKE_CURRENT_BINARY_DIR}/libpng" EXCLUDE_FROM_ALL)

    # FreeType (static, for ImGui font stack)
    set(FT_DISABLE_BZIP2 ON CACHE BOOL "" FORCE)
    set(FT_DISABLE_BROTLI ON CACHE BOOL "" FORCE)
    set(FT_DISABLE_HARFBUZZ ON CACHE BOOL "" FORCE)
    set(FT_DISABLE_PNG ON CACHE BOOL "" FORCE)
    add_subdirectory("${SHADGT}/externals/freetype" "${CMAKE_CURRENT_BINARY_DIR}/freetype" EXCLUDE_FROM_ALL)

    # fmt + spdlog v2 (compiled with exact fmt::v12 ABI)
    add_subdirectory("${SHADGT}/externals/fmt" "${CMAKE_CURRENT_BINARY_DIR}/fmt" EXCLUDE_FROM_ALL)
    file(GLOB_RECURSE ARMGT_SPDLOG_SOURCES "${SHADGT}/externals/spdlog/src/*.cpp")
    list(FILTER ARMGT_SPDLOG_SOURCES EXCLUDE REGEX "wincolor|os_windows|win_|msvc|android|systemd|qt_sink|mongo|kafka")
    add_library(armgt_spdlog STATIC ${ARMGT_SPDLOG_SOURCES})
    set_property(TARGET armgt_spdlog PROPERTY CXX_STANDARD 20)
    target_include_directories(armgt_spdlog PUBLIC "${SHADGT}/externals/spdlog/include")
    target_compile_definitions(armgt_spdlog PUBLIC
        SPDLOG_NO_EXCEPTIONS
        SPDLOG_DISABLE_GLOBAL_LOGGER
        SPDLOG_FMT_EXTERNAL
        SPDLOG_FUNCTION=__func__
    )
    target_link_libraries(armgt_spdlog PUBLIC fmt::fmt)

    # miniz + pugixml + abseil (flat_hash_map / flat_hash_set)
    add_subdirectory("${SHADGT}/externals/miniz" "${CMAKE_CURRENT_BINARY_DIR}/miniz" EXCLUDE_FROM_ALL)
    set(PUGIXML_NO_EXCEPTIONS ON CACHE BOOL "" FORCE)
    add_subdirectory("${SHADGT}/externals/pugixml" "${CMAKE_CURRENT_BINARY_DIR}/pugixml" EXCLUDE_FROM_ALL)
    add_subdirectory("${SHADGT}/externals/abseil-cpp" "${CMAKE_CURRENT_BINARY_DIR}/abseil" EXCLUDE_FROM_ALL)

    # xxHash + Dear ImGui
    add_library(armgt_xxhash STATIC "${SHADGT}/externals/xxhash/xxhash.c")
    target_include_directories(armgt_xxhash PUBLIC "${SHADGT}/externals/xxhash")

    add_library(armgt_dear_imgui STATIC
        "${SHADGT}/externals/imgui/imgui.cpp"
        "${SHADGT}/externals/imgui/imgui_demo.cpp"
        "${SHADGT}/externals/imgui/imgui_draw.cpp"
        "${SHADGT}/externals/imgui/imgui_tables.cpp"
        "${SHADGT}/externals/imgui/imgui_widgets.cpp"
    )
    target_include_directories(armgt_dear_imgui PUBLIC "${SHADGT}/externals/imgui" PRIVATE "${SHADGT}/src")
    target_compile_definitions(armgt_dear_imgui PRIVATE IMGUI_USER_CONFIG="imgui/imgui_config.h")

    # Embedded PNG/WAV resources via CMakeRC
    include("${SHADGT}/cmake/CMakeRC.cmake")
    cmrc_add_resource_library(armgt_embedded_resources
        ALIAS armgt_res::embedded
        NAMESPACE res
        WHENCE "${SHADGT}"
        "${SHADGT}/src/resources/big_picture/controller.png"
        "${SHADGT}/src/resources/big_picture/experimental.png"
        "${SHADGT}/src/resources/big_picture/folder.png"
        "${SHADGT}/src/resources/big_picture/graphics.png"
        "${SHADGT}/src/resources/big_picture/log.png"
        "${SHADGT}/src/resources/big_picture/profiles.png"
        "${SHADGT}/src/resources/big_picture/settings.png"
        "${SHADGT}/src/resources/big_picture/trophy.png"
        "${SHADGT}/src/resources/bronze.png"
        "${SHADGT}/src/resources/gold.png"
        "${SHADGT}/src/resources/platinum.png"
        "${SHADGT}/src/resources/shadps4.png"
        "${SHADGT}/src/resources/silver.png"
        "${SHADGT}/src/resources/trophy.wav"
    )

    # Host shaders compiled to C headers via prebuilt arm64 glslangValidator
    find_program(ARMGT_GLSLANG_VALIDATOR NAMES glslangValidator glslang
        HINTS "${ARMGT_SPIRV_ROOT}/bin" "${ARMGT_VULKAN_SDK_MAC}/bin" REQUIRED)
    set(ARMGT_HOST_SHADERS_INCLUDE "${CMAKE_CURRENT_BINARY_DIR}/host_shaders_gen/include")
    set(ARMGT_HOST_SHADERS_OUT "${ARMGT_HOST_SHADERS_INCLUDE}/video_core/host_shaders")
    set(ARMGT_HOST_SHADER_HEADERS "")

    function(armgt_add_host_shader FILENAME SHADER_NAME)
        set(OUT_HDR "${ARMGT_HOST_SHADERS_OUT}/${SHADER_NAME}.h")
        string(TOUPPER "${SHADER_NAME}" SYMBOL)
        set(SHADER_DEFINES ${ARGN})
        list(TRANSFORM SHADER_DEFINES PREPEND "-D")
        add_custom_command(
            OUTPUT "${OUT_HDR}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${ARMGT_HOST_SHADERS_OUT}"
            COMMAND "${ARMGT_GLSLANG_VALIDATOR}" --target-env vulkan1.3
                    -o "${OUT_HDR}" --vn "${SYMBOL}"
                    ${SHADER_DEFINES} "${SHADGT}/src/video_core/host_shaders/${FILENAME}"
            COMMAND ${CMAKE_COMMAND} "-DHEADER_FILE=${OUT_HDR}"
                    -P "${SHADGT}/src/video_core/host_shaders/AddShaderHeaderInclude.cmake"
            DEPENDS "${SHADGT}/src/video_core/host_shaders/${FILENAME}"
                    "${SHADGT}/src/video_core/host_shaders/AddShaderHeaderInclude.cmake"
            COMMENT "armGT host shader ${FILENAME} -> ${SHADER_NAME}.h"
            VERBATIM
        )
        list(APPEND ARMGT_HOST_SHADER_HEADERS "${OUT_HDR}")
        set(ARMGT_HOST_SHADER_HEADERS "${ARMGT_HOST_SHADER_HEADERS}" PARENT_SCOPE)
    endfunction()

    armgt_add_host_shader(color_to_ms_depth.frag color_to_ms_depth_frag)
    armgt_add_host_shader(ms_image_blit.frag ms_image_blit_frag)
    armgt_add_host_shader(ms_image_blit.frag ms_image_blit_msaa_frag SRC_MSAA=1)
    armgt_add_host_shader(fault_buffer_process.comp fault_buffer_process_comp)
    armgt_add_host_shader(fs_tri.vert fs_tri_vert)
    armgt_add_host_shader(fsr.comp fsr_easu_comp SAMPLE_EASU=1)
    armgt_add_host_shader(fsr.comp fsr_rcas_comp SAMPLE_RCAS=1)
    armgt_add_host_shader(post_process.frag post_process_frag)
    armgt_add_host_shader(reorder_11_11_10.comp reorder_11_11_10_comp)
    armgt_add_host_shader(geometry/assemble_lines.comp geometry_assemble_lines_comp)
    armgt_add_host_shader(geometry/compact_lines.comp geometry_compact_lines_comp)
    foreach(BPP IN ITEMS 8 16 32 64 96 128)
        armgt_add_host_shader(tiling.comp tiling_micro_${BPP}_comp BITS_PER_PIXEL=${BPP} IS_MACRO_TILED=0)
        armgt_add_host_shader(tiling.comp tiling_macro_${BPP}_comp BITS_PER_PIXEL=${BPP} IS_MACRO_TILED=1)
    endforeach()
    add_custom_target(armgt_host_shaders DEPENDS ${ARMGT_HOST_SHADER_HEADERS})

    # ImGui embedded fonts (compressed C arrays)
    add_executable(armgt_imgui_font_embed "${SHADGT}/externals/imgui/misc/fonts/binary_to_compressed_c.cpp")
    set(ARMGT_IMGUI_FONTS_INCLUDE "${CMAKE_CURRENT_BINARY_DIR}/imgui_fonts_gen")
    set(ARMGT_FONT_LIST
        NotoSansArabic-Regular.ttf
        NotoSansCJK-Regular.ttc
        NotoSans-Regular.ttf
        NotoSansSymbols2-Regular.ttf
        NotoSansThai-Regular.ttf
        ProggyVector-Regular.ttf
    )
    set(ARMGT_IMGUI_FONT_SOURCES "")
    foreach(FONT_FILE ${ARMGT_FONT_LIST})
        string(REGEX REPLACE "-" "_" fontname "${FONT_FILE}")
        string(TOLOWER "${fontname}" fontname)
        string(REGEX REPLACE "\\.(ttf|otf|ttc)$" "" fontname_cpp "${fontname}")
        set(fontname_cpp "imgui_font_${fontname_cpp}")
        set(OUT_FONT "${ARMGT_IMGUI_FONTS_INCLUDE}/imgui_fonts/${fontname}.g.cpp")
        add_custom_command(
            OUTPUT "${OUT_FONT}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${ARMGT_IMGUI_FONTS_INCLUDE}/imgui_fonts"
            COMMAND $<TARGET_FILE:armgt_imgui_font_embed> -nostatic
                    "${SHADGT}/src/imgui/renderer/fonts/${FONT_FILE}" "${fontname_cpp}" > "${OUT_FONT}"
            DEPENDS armgt_imgui_font_embed "${SHADGT}/src/imgui/renderer/fonts/${FONT_FILE}"
            COMMENT "armGT embedding font ${FONT_FILE}"
        )
        list(APPEND ARMGT_IMGUI_FONT_SOURCES "${OUT_FONT}")
    endforeach()
    add_library(armgt_imgui_resources STATIC ${ARMGT_IMGUI_FONT_SOURCES})

    # Generate build-time macOS arm64 LP64 compatibility copies for the 2 shadGT files that mix VAddr (uintptr_t) and u64
    # without modifying external/shadGT (kept 100% read-only).
    set(ARMGT_PATCHED_SHADGT "${CMAKE_CURRENT_BINARY_DIR}/patched_shadgt")
    file(MAKE_DIRECTORY "${ARMGT_PATCHED_SHADGT}/video_core/amdgpu")
    file(MAKE_DIRECTORY "${ARMGT_PATCHED_SHADGT}/video_core/buffer_cache")
    file(MAKE_DIRECTORY "${ARMGT_PATCHED_SHADGT}/video_core/renderer_vulkan")

    file(READ "${SHADGT}/src/video_core/renderer_vulkan/vk_rasterizer.cpp" _rast_src)
    string(REPLACE
        "static_assert(std::is_nothrow_constructible_v<std::optional<SelectedPipeline>,\n                                                          SelectedPipeline&&>);"
        "/* armGT: libc++ optional(T&&) noexcept differs from MSVC/libstdc++ */"
        _rast_src "${_rast_src}")
    file(WRITE "${ARMGT_PATCHED_SHADGT}/video_core/renderer_vulkan/vk_rasterizer.cpp" "${_rast_src}")

    # The upstream scratch pools have process lifetime. Release their Vulkan buffers
    # after the presenter's schedulers finish and before destroying the device allocator.
    file(READ "${SHADGT}/src/video_core/renderer_vulkan/vk_geometry_expansion.cpp" _geometry_src)
    string(APPEND _geometry_src [=[
namespace Vulkan {
void ReleaseGeometryScratchForShutdown() {
    std::scoped_lock lock{GeometryGraveyardMutex()};
    GeometryGraveyard().clear();
    GeometryScratchFreeList().clear();
}
}
]=])
    file(WRITE "${ARMGT_PATCHED_SHADGT}/video_core/renderer_vulkan/vk_geometry_expansion.cpp"
        "${_geometry_src}")
    file(READ "${SHADGT}/src/video_core/renderer_vulkan/vk_instance.cpp" _instance_src)
    string(REPLACE "Instance::~Instance() {"
        "void ReleaseGeometryScratchForShutdown();\n\nInstance::~Instance() {\n    ReleaseGeometryScratchForShutdown();"
        _instance_src "${_instance_src}")
    file(WRITE "${ARMGT_PATCHED_SHADGT}/video_core/renderer_vulkan/vk_instance.cpp"
        "${_instance_src}")

    # Keep the launcher-selected ICD when shadGT supplies its executable-directory fallback.
    set(_platform_file "${SHADGT}/src/video_core/renderer_vulkan/vk_platform.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_platform_file}")
    file(READ "${_platform_file}" _platform_src)
    string(REPLACE [=[setenv("VK_DRIVER_FILES", icd_path.c_str(), true);]=]
        [=[setenv("VK_DRIVER_FILES", icd_path.c_str(), false);]=]
        _platform_src "${_platform_src}")
    file(CONFIGURE OUTPUT "${ARMGT_PATCHED_SHADGT}/video_core/renderer_vulkan/vk_platform.cpp"
        CONTENT "${_platform_src}" @ONLY)

    file(READ "${SHADGT}/src/video_core/amdgpu/pm4_cmds.h" _pm4_cmds_src)
    string(REPLACE
        "return reinterpret_cast<T>(addr64);"
        "if constexpr (std::is_integral_v<T>) { return static_cast<T>(addr64); } else { return reinterpret_cast<T>(addr64); }"
        _pm4_cmds_src "${_pm4_cmds_src}")
    string(REPLACE
        "return reinterpret_cast<T>(address_lo | u64(address_hi) << 32);"
        "const u64 _armgt_addr = address_lo | (u64(address_hi) << 32); if constexpr (std::is_integral_v<T>) { return static_cast<T>(_armgt_addr); } else { return reinterpret_cast<T>(_armgt_addr); }"
        _pm4_cmds_src "${_pm4_cmds_src}")
    file(WRITE "${ARMGT_PATCHED_SHADGT}/video_core/amdgpu/pm4_cmds.h" "${_pm4_cmds_src}")

    file(READ "${SHADGT}/src/video_core/buffer_cache/buffer_cache.cpp" _bc_src)
    string(REPLACE
        "std::min(request + request_size, readback.address + readback.size)"
        "std::min<u64>(request + request_size, readback.address + readback.size)"
        _bc_src "${_bc_src}")
    string(REPLACE
        "std::max(request, readback.address)"
        "std::max<u64>(request, readback.address)"
        _bc_src "${_bc_src}")
    string(REPLACE
        "std::min(end, page + 4_KB)"
        "std::min<u64>(end, page + 4_KB)"
        _bc_src "${_bc_src}")
    string(REPLACE
        "std::min(window_end, Common::AlignUp(device_addr + size, 4_KB))"
        "std::min<u64>(window_end, Common::AlignUp(device_addr + size, 4_KB))"
        _bc_src "${_bc_src}")
    string(REPLACE
        "std::min(upload->begin, arena->cpu_addr + copy.dstOffset)"
        "std::min<u64>(upload->begin, arena->cpu_addr + copy.dstOffset)"
        _bc_src "${_bc_src}")
    string(REPLACE
        "std::max(upload->end, arena->cpu_addr + copy.dstOffset + copy.size)"
        "std::max<u64>(upload->end, arena->cpu_addr + copy.dstOffset + copy.size)"
        _bc_src "${_bc_src}")
    file(WRITE "${ARMGT_PATCHED_SHADGT}/video_core/buffer_cache/buffer_cache.cpp" "${_bc_src}")

    # Full native arm64 shadGT renderer sources
    set(ARMGT_SHADGT_RENDERER_SOURCES
        # Common (excluding Windows-only ntapi.cpp and x86-only srt_preflight.cpp)
        "${SHADGT}/src/common/logging/classes.cpp"
        "${SHADGT}/src/common/logging/log.cpp"
        "${SHADGT}/src/common/assert.cpp"
        "${SHADGT}/src/common/decoder.cpp"
        "${SHADGT}/src/common/error.cpp"
        "${SHADGT}/src/common/io_file.cpp"
        "${SHADGT}/src/common/native_clock.cpp"
        "${SHADGT}/src/common/number_utils.cpp"
        "${SHADGT}/src/common/path_util.cpp"
        "${SHADGT}/src/common/perf_monitor.cpp"
        "${SHADGT}/src/common/rdtsc.cpp"
        "${SHADGT}/src/common/read_capture.cpp"
        "${SHADGT}/src/common/recursive_lock.cpp"
        "${SHADGT}/src/common/sampling_profiler.cpp"
        "${SHADGT}/src/common/slot_vector.cpp"
        "${SHADGT}/src/common/spin_lock.cpp"
        "${SHADGT}/src/common/stb.cpp"
        "${SHADGT}/src/common/string_util.cpp"
        "${SHADGT}/src/common/thread.cpp"
        # Core settings / signals / state / videoout
        "${SHADGT}/src/core/debug_state.cpp"
        "${SHADGT}/src/core/emulator_settings.cpp"
        "${SHADGT}/src/core/emulator_state.cpp"
        "${SHADGT}/src/core/signals.cpp"
        "${SHADGT}/src/core/user_manager.cpp"
        "${SHADGT}/src/core/user_settings.cpp"
        "${SHADGT}/src/core/libraries/kernel/sync/mutex.cpp"
        "${SHADGT}/src/core/libraries/videoout/driver.cpp"
        # Input + SDL3 Metal Window + ImGui Vulkan Renderer
        "${SHADGT}/src/sdl_window.cpp"
        "${SHADGT}/src/input/controller.cpp"
        "${SHADGT}/src/input/controller_state.cpp"
        "${SHADGT}/src/input/input_handler.cpp"
        "${SHADGT}/src/input/input_mouse.cpp"
        "${SHADGT}/src/imgui/renderer/imgui_core.cpp"
        "${SHADGT}/src/imgui/renderer/imgui_impl_sdl3.cpp"
        "${SHADGT}/src/imgui/renderer/imgui_impl_vulkan.cpp"
        "${SHADGT}/src/imgui/renderer/font_data.cpp"
        "${SHADGT}/src/imgui/renderer/font_stack.cpp"
        "${SHADGT}/src/imgui/renderer/texture_manager.cpp"
        # VIDEO_CORE (excluding proto_import.cpp and prepared_cache_file_win32.cpp)
        "${SHADGT}/src/video_core/amdgpu/draw_pipe.cpp"
        "${SHADGT}/src/video_core/amdgpu/liverpool.cpp"
        "${SHADGT}/src/video_core/amdgpu/read_ahead_states.cpp"
        "${SHADGT}/src/video_core/amdgpu/regs.cpp"
        "${SHADGT}/src/video_core/amdgpu/tiling.cpp"
        "${SHADGT}/src/video_core/buffer_cache/buffer.cpp"
        "${ARMGT_PATCHED_SHADGT}/video_core/buffer_cache/buffer_cache.cpp"
        "${SHADGT}/src/video_core/buffer_cache/direct_memory.cpp"
        "${SHADGT}/src/video_core/buffer_cache/fault_manager.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/liverpool_to_vk.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_common.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_compute_pipeline.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp"
        "${ARMGT_PATCHED_SHADGT}/video_core/renderer_vulkan/vk_instance.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp"
        "${SHADGT}/src/video_core/native_driver_cache_export.cpp"
        "${SHADGT}/src/video_core/prepared_cache_file_unavailable.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_pipeline_common.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/shader_info_identity.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_pipeline_serialization.cpp"
        "${ARMGT_PATCHED_SHADGT}/video_core/renderer_vulkan/vk_platform.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_presenter.cpp"
        "${ARMGT_PATCHED_SHADGT}/video_core/renderer_vulkan/vk_rasterizer.cpp"
        "${ARMGT_PATCHED_SHADGT}/video_core/renderer_vulkan/vk_geometry_expansion.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_resource_pool.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_runtime.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_scheduler.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/gpu_command_timestamps.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_gpu_command_timestamps.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_semaphore.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_shader_hle.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_shader_util.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_staging_buffer_pool.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/vk_swapchain.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/host_passes/fsr_pass.cpp"
        "${SHADGT}/src/video_core/renderer_vulkan/host_passes/pp_pass.cpp"
        "${SHADGT}/src/video_core/texture_cache/blit_helper.cpp"
        "${SHADGT}/src/video_core/texture_cache/host_compatibility.cpp"
        "${SHADGT}/src/video_core/texture_cache/image.cpp"
        "${SHADGT}/src/video_core/texture_cache/image_info.cpp"
        "${SHADGT}/src/video_core/texture_cache/image_view.cpp"
        "${SHADGT}/src/video_core/texture_cache/sampler.cpp"
        "${SHADGT}/src/video_core/texture_cache/texture_cache.cpp"
        "${SHADGT}/src/video_core/texture_cache/tile_manager.cpp"
        "${SHADGT}/src/video_core/cache_storage.cpp"
        "${SHADGT}/src/video_core/page_manager.cpp"
        "${SHADGT}/src/video_core/renderdoc.cpp"
        # armGT native arm64 shims and engine
        src/armgt_core_shims.cpp
        src/armgt_shadgt_engine.cpp
        src/renderer_status.mm
    )

    add_library(armgt_shadgt_renderer STATIC ${ARMGT_SHADGT_RENDERER_SOURCES})
    set_source_files_properties(src/renderer_status.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    add_dependencies(armgt_shadgt_renderer armgt_host_shaders armgt_imgui_resources)
    set_property(TARGET armgt_shadgt_renderer PROPERTY CXX_STANDARD 23)
    set_property(TARGET armgt_shadgt_renderer PROPERTY CXX_STANDARD_REQUIRED ON)

    target_compile_definitions(armgt_shadgt_renderer PRIVATE
        SPDLOG_FMT_EXTERNAL
        SPDLOG_NO_EXCEPTIONS
        SPDLOG_DISABLE_GLOBAL_LOGGER
        SPDLOG_FUNCTION=__func__
        ICL_USE_BOOST_MOVE_IMPLEMENTATION
        XXH_INLINE_ALL
        RYTY_GPU=1
        RYTY_HAS_VIDEO_CORE=1
        IMGUI_USER_CONFIG="imgui/imgui_config.h"
        SHADGT_TRANSLATOR_REVISION="armgt-arm64-v1"
        BOOST_ASIO_STANDALONE
    )
    target_compile_options(armgt_shadgt_renderer PRIVATE
        -Wno-invalid-offsetof
        -Wno-deprecated-declarations
    )

    target_link_libraries(armgt_shadgt_renderer PRIVATE armgt_live_pad)
    target_include_directories(armgt_shadgt_renderer
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        PRIVATE
            "${ARMGT_PATCHED_SHADGT}"
            ${ARMGT_SHADGT_COMMON_INCLUDES}
            "${ARMGT_VULKAN_HEADERS_DIR}"
            "${ARMGT_HOST_SHADERS_INCLUDE}"
            "${ARMGT_IMGUI_FONTS_INCLUDE}"
            "${SHADGT}/externals/miniz"
            "${SHADGT}/externals/pugixml/src"
            "${SHADGT}/externals/libpng"
            "${CMAKE_CURRENT_BINARY_DIR}/libpng"
            "${SHADGT}/externals/freetype/include"
            "${SHADGT}/externals/zydis/include"
            "${SHADGT}/externals/zydis/dependencies/zycore/include"
            "${CMAKE_CURRENT_BINARY_DIR}/zydis"
            "${CMAKE_CURRENT_BINARY_DIR}/zydis/zycore"
            "${SHADGT}/externals/sdl3/include"
            "${CMAKE_CURRENT_BINARY_DIR}/sdl3/include-revision"
    )

    target_link_libraries(armgt_shadgt_renderer
        PUBLIC
            armgt_shadgt_recompiler
            armgt_daemon_core
        PRIVATE
            armgt_spdlog
            fmt::fmt
            SDL3::SDL3-static
            Zydis
            png_static
            freetype
            miniz
            pugixml-static
            armgt_xxhash
            armgt_dear_imgui
            armgt_res::embedded
            armgt_imgui_resources
            absl::flat_hash_map
            absl::flat_hash_set
            OpenSSL::Crypto
            ZLIB::ZLIB
            "-framework Cocoa"
            "-framework Metal"
            "-framework QuartzCore"
            "-framework IOKit"
            "-framework CoreVideo"
            "-framework CoreFoundation"
            "-framework CoreAudio"
            "-framework AudioToolbox"
            "-framework ForceFeedback"
            "-framework Carbon"
            "-framework GameController"
            "-framework CoreHaptics"
            "-framework UniformTypeIdentifiers"
    )

    # Generate MoltenVK_icd.json so vk_platform.cpp (which sets VK_DRIVER_FILES to exe dir) finds native arm64 MoltenVK.
    # is_portability_driver=false lets shadGT's standard Vulkan instance create succeed without portability_enumeration bit.
    set(ARMGT_MVK_ICD_CONTENT "{\n    \"file_format_version\": \"1.0.0\",\n    \"ICD\": {\n        \"library_path\": \"${ARMGT_VULKAN_SDK_MAC}/lib/libMoltenVK.dylib\",\n        \"api_version\": \"1.4.0\",\n        \"is_portability_driver\": false\n    }\n}\n")
    file(WRITE "${CMAKE_BINARY_DIR}/tests/MoltenVK_icd.json" "${ARMGT_MVK_ICD_CONTENT}")
    file(WRITE "${CMAKE_BINARY_DIR}/daemon/MoltenVK_icd.json" "${ARMGT_MVK_ICD_CONTENT}")
endif()
