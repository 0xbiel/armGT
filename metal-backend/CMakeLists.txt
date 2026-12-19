# Optional native Apple Silicon Direct Metal backend for armGT (replaces MoltenVK when --backend metal).

set(ARMGT_DISPLAY_DETILE "${CMAKE_CURRENT_SOURCE_DIR}/src/metal_display_detile.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ARMGT_DISPLAY_DETILE}")
file(READ "${ARMGT_DISPLAY_DETILE}" ARMGT_METAL_DISPLAY_SOURCE)
configure_file(src/metal_display_shader.h.in generated/metal_display_shader.h @ONLY)

set(ARMGT_COLOR_REINTERPRET "${CMAKE_CURRENT_SOURCE_DIR}/src/metal_color_reinterpret.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ARMGT_COLOR_REINTERPRET}")
file(READ "${ARMGT_COLOR_REINTERPRET}" ARMGT_METAL_COLOR_REINTERPRET_SOURCE)
configure_file(src/metal_color_reinterpret_source.h.in generated/metal_color_reinterpret_source.h @ONLY)

set(ARMGT_GEOMETRY_COMPACT "${CMAKE_CURRENT_SOURCE_DIR}/src/metal_geometry_compact.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ARMGT_GEOMETRY_COMPACT}")
file(READ "${ARMGT_GEOMETRY_COMPACT}" ARMGT_METAL_GEOMETRY_COMPACT_SOURCE)
configure_file(src/metal_geometry_compact_source.h.in generated/metal_geometry_compact_source.h @ONLY)

set(ARMGT_METALFX_FLOW "${CMAKE_CURRENT_SOURCE_DIR}/src/metal_metalfx_flow.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ARMGT_METALFX_FLOW}")
file(READ "${ARMGT_METALFX_FLOW}" ARMGT_METALFX_FLOW_SOURCE)
configure_file(src/metal_metalfx_flow_source.h.in generated/metal_metalfx_flow_source.h @ONLY)

add_library(armgt_metal_backend STATIC
    src/metal_backend.mm
    src/metal_host_pad.mm
    src/metal_direct.mm
    src/metal_direct_quad.mm
    src/metal_direct_compute.cpp
    src/metal_direct_geometry.cpp
    src/metal_direct_link.cpp
    src/metal_direct_images.cpp
    src/metal_direct_preflight.cpp
    src/metal_direct_image_view.mm
    src/metal_direct_signal.mm
    src/metal_color_attachment.cpp
    src/metal_color_reinterpret.mm
    src/metal_color_surface.cpp
    src/metal_compute_image_lod.cpp
    src/metal_compute_pm4.cpp
    src/metal_depth_float_copy.mm
    src/metal_draw_geometry.cpp
    src/metal_fragment_alias.cpp
    src/metal_fragment_direct.cpp
    src/metal_fragment_alias_index.cpp
    src/metal_geometry_pipeline.mm
    src/metal_graphics_pm4.cpp
    src/metal_guest_depth.cpp
    src/metal_guest_shader.cpp
    src/metal_shader_selection.cpp
    src/metal_guest_texture.cpp
    src/metal_guest_texture_upload.mm
    src/metal_metalfx.mm
    src/metal_msl_library.mm
    src/metal_shader_preparation.mm
    src/metal_pipeline_catalog.mm
    src/metal_pipeline_archives.mm
    src/metal_race_archive.mm
    src/metal_race_warmup.mm
    src/metal_raster_pipeline.mm
    src/metal_deferred_encoder.mm
    src/metal_shader_sampled_layers.cpp
    src/metal_shader_buffer_bounds.cpp
    src/metal_shader_vertex_selector.cpp
    src/metal_shader_reduction.cpp
    src/metal_image_table.cpp
    src/metal_spirv_compiler.cpp
    src/metal_tessellation_shader.cpp
    src/metal_tessellation_pipeline.mm
)

set_target_properties(armgt_metal_backend PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    OBJCXX_STANDARD 20
    OBJCXX_STANDARD_REQUIRED ON
)

target_compile_options(armgt_metal_backend PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc;-Wno-deprecated-declarations>
)

target_include_directories(armgt_metal_backend
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/generated"
        "${ARMGT_SPIRV_ROOT}/include"
)

# The native shadGT checkout provides xxHash. Keep the standalone Metal
# build independent of that checkout.
if(ARMGT_ENABLE_SHADGT_ARM64 AND EXISTS "${ARMGT_SHADGT_DIR}/externals/xxhash/xxhash.h")
    set_source_files_properties(src/metal_guest_texture_upload.mm PROPERTIES
        INCLUDE_DIRECTORIES "${ARMGT_SHADGT_DIR}/externals/xxhash"
        COMPILE_DEFINITIONS ARMGT_HAS_XXHASH=1)
endif()

if(EXISTS "${ARMGT_SPIRV_ROOT}/lib/libspirv-cross-c-shared.dylib")
    set(ARMGT_SPIRV_CROSS_LIBS "${ARMGT_SPIRV_ROOT}/lib/libspirv-cross-c-shared.dylib")
else()
    set(ARMGT_SPIRV_CROSS_LIBS
        "${ARMGT_SPIRV_ROOT}/lib/libspirv-cross-c.a"
        "${ARMGT_SPIRV_ROOT}/lib/libspirv-cross-msl.a"
        "${ARMGT_SPIRV_ROOT}/lib/libspirv-cross-glsl.a"
        "${ARMGT_SPIRV_ROOT}/lib/libspirv-cross-hlsl.a"
        "${ARMGT_SPIRV_ROOT}/lib/libspirv-cross-cpp.a"
        "${ARMGT_SPIRV_ROOT}/lib/libspirv-cross-reflect.a"
        "${ARMGT_SPIRV_ROOT}/lib/libspirv-cross-core.a"
        "${ARMGT_SPIRV_ROOT}/lib/libspirv-cross-util.a"
    )
endif()
if(EXISTS "${ARMGT_SPIRV_ROOT}/lib/libSPIRV-Tools-opt.a")
    set(ARMGT_SPIRV_TOOLS_LIBS
        "${ARMGT_SPIRV_ROOT}/lib/libSPIRV-Tools-opt.a"
        "${ARMGT_SPIRV_ROOT}/lib/libSPIRV-Tools.a"
    )
else()
    set(ARMGT_SPIRV_TOOLS_LIBS
        "${ARMGT_SPIRV_ROOT}/lib/libSPIRV-Tools-opt.dylib"
        "${ARMGT_SPIRV_ROOT}/lib/libSPIRV-Tools.dylib"
    )
endif()

target_link_libraries(armgt_metal_backend
    PUBLIC
        armgt_daemon_core
    PRIVATE
        armgt_direct
        ${ARMGT_SPIRV_CROSS_LIBS}
        ${ARMGT_SPIRV_TOOLS_LIBS}
        compression
        "-framework Metal"
        "-framework MetalFX"
        "-framework QuartzCore"
        "-framework Cocoa"
        "-framework GameController"
        "-framework CoreHaptics"
        "-framework ImageIO"
        "-framework CoreGraphics"
        "-framework UniformTypeIdentifiers"
)
