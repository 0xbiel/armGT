if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    add_executable(test_aot_ime test_aot_ime.cpp)
    target_include_directories(test_aot_ime PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
    target_link_libraries(test_aot_ime PRIVATE armgt_protocol)
    add_test(NAME aot_ime COMMAND test_aot_ime)

    add_executable(test_aot_biquad test_aot_biquad.cpp)
    target_include_directories(test_aot_biquad PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
    add_test(NAME aot_biquad COMMAND test_aot_biquad)

    if(IS_DIRECTORY "${ARMGT_SHADGT_DIR}/externals/stb")
        find_package(ZLIB REQUIRED)
        add_executable(test_aot_image_encode test_aot_image_encode.cpp)
        target_include_directories(test_aot_image_encode PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64"
            "${ARMGT_SHADGT_DIR}/externals/stb")
        target_link_libraries(test_aot_image_encode PRIVATE armgt_protocol ZLIB::ZLIB)
        add_test(NAME aot_image_encode COMMAND test_aot_image_encode)
    endif()

    add_executable(test_aot_livery test_aot_livery.cpp)
    target_include_directories(test_aot_livery PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
    add_test(NAME aot_livery COMMAND test_aot_livery)

    add_executable(test_aot_local_shop test_aot_local_shop.cpp)
    target_include_directories(test_aot_local_shop PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
    add_test(NAME aot_local_shop COMMAND test_aot_local_shop)
    add_executable(test_aot_race_display test_aot_race_display.cpp)
    target_include_directories(test_aot_race_display PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
    add_test(NAME aot_race_display COMMAND test_aot_race_display)
    add_executable(test_aot_local_style test_aot_local_style.cpp)
    target_include_directories(test_aot_local_style PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
    add_test(NAME aot_local_style COMMAND test_aot_local_style)

    if(IS_DIRECTORY "${ARMGT_SHADGT_DIR}/externals/stb")
        find_package(ZLIB REQUIRED)
        add_executable(test_aot_garage_pictures test_aot_garage_pictures.cpp)
        target_include_directories(test_aot_garage_pictures PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64"
            "${ARMGT_SHADGT_DIR}/externals/stb")
        target_link_libraries(test_aot_garage_pictures PRIVATE ZLIB::ZLIB)
        add_test(NAME aot_garage_pictures COMMAND test_aot_garage_pictures)
    endif()

    add_executable(test_aot_debug_settings test_aot_debug_settings.cpp)
    target_include_directories(test_aot_debug_settings PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
    add_test(NAME aot_debug_settings COMMAND test_aot_debug_settings)

    add_executable(test_aot_direct_output test_aot_direct_output.cpp
        "${PROJECT_SOURCE_DIR}/cpu-arm64/native_direct_memory.cpp")
    target_include_directories(test_aot_direct_output PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
    target_link_libraries(test_aot_direct_output PRIVATE armgt_protocol)
    add_test(NAME aot_direct_output COMMAND test_aot_direct_output)
endif()

add_executable(test_protocol_ring test_protocol_ring.cpp)
target_link_libraries(test_protocol_ring PRIVATE armgt_protocol)
add_test(NAME protocol_ring COMMAND test_protocol_ring)

add_executable(test_host_pad_motion test_host_pad_motion.cpp)
target_include_directories(test_host_pad_motion PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/include")
target_link_libraries(test_host_pad_motion PRIVATE armgt_protocol)
add_test(NAME host_pad_motion COMMAND test_host_pad_motion)

add_executable(test_host_keys test_host_keys.cpp)
target_include_directories(test_host_keys PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/include")
add_test(NAME host_keys COMMAND test_host_keys)

add_executable(test_aot_wheel test_aot_wheel.cpp)
target_include_directories(test_aot_wheel PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
add_test(NAME aot_wheel COMMAND test_aot_wheel)

if(APPLE)
    add_executable(test_aot_wheel_usb test_aot_wheel_usb.cpp)
    target_include_directories(test_aot_wheel_usb PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
    target_link_libraries(test_aot_wheel_usb PRIVATE "-framework IOKit" "-framework CoreFoundation")
    add_test(NAME aot_wheel_usb COMMAND test_aot_wheel_usb)
endif()

add_executable(test_aot_target_index test_aot_target_index.cpp)
target_include_directories(test_aot_target_index PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
add_test(NAME aot_target_index COMMAND test_aot_target_index)

add_executable(test_aot_pause test_aot_pause.cpp)
target_include_directories(test_aot_pause PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
add_test(NAME aot_pause COMMAND test_aot_pause)

add_executable(test_aot_audio_pacing test_aot_audio_pacing.cpp)
target_include_directories(test_aot_audio_pacing PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
add_test(NAME aot_audio_pacing COMMAND test_aot_audio_pacing)

add_executable(test_aot_page_protection test_aot_page_protection.cpp)
target_include_directories(test_aot_page_protection PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
add_test(NAME aot_page_protection COMMAND test_aot_page_protection)

add_executable(test_guest_memory_map test_guest_memory_map.cpp)
target_link_libraries(test_guest_memory_map PRIVATE armgt_daemon_core)
add_test(NAME guest_memory_map COMMAND test_guest_memory_map)

add_executable(test_video_out_sync test_video_out_sync.cpp)
target_link_libraries(test_video_out_sync PRIVATE armgt_daemon_core armgt_client)
add_test(NAME video_out_sync COMMAND test_video_out_sync)

add_executable(test_cross_process_e2e test_cross_process_e2e.cpp)
target_link_libraries(test_cross_process_e2e PRIVATE armgt_client)
add_dependencies(test_cross_process_e2e armgt-daemon)
add_test(NAME cross_process_e2e COMMAND test_cross_process_e2e $<TARGET_FILE:armgt-daemon>)

if(ARMGT_BUILD_SHADGT_RENDERER)
    add_executable(test_arm64_moltenvk test_arm64_moltenvk.cpp)
    target_link_libraries(test_arm64_moltenvk PRIVATE armgt_daemon_core)
    if(ARMGT_HAVE_SHADGT_ARM64)
        target_compile_definitions(test_arm64_moltenvk PRIVATE ARMGT_HAVE_SHADGT_ARM64=1)
        target_link_libraries(test_arm64_moltenvk PRIVATE armgt_shadgt_recompiler armgt_recompiler_standalone_stubs)
    endif()
    add_test(NAME arm64_moltenvk COMMAND test_arm64_moltenvk)
endif()

if(ARMGT_HAVE_SHADGT_ARM64)
    add_executable(test_arm64_srt_walker test_arm64_srt_walker.cpp)
    set_property(TARGET test_arm64_srt_walker PROPERTY CXX_STANDARD 23)
    get_target_property(shadgt_includes armgt_shadgt_recompiler INCLUDE_DIRECTORIES)
    get_target_property(shadgt_definitions armgt_shadgt_recompiler COMPILE_DEFINITIONS)
    target_include_directories(test_arm64_srt_walker PRIVATE ${shadgt_includes})
    target_compile_definitions(test_arm64_srt_walker PRIVATE ${shadgt_definitions})
    target_link_libraries(test_arm64_srt_walker PRIVATE armgt_shadgt_recompiler armgt_recompiler_standalone_stubs)
    add_test(NAME arm64_srt_walker COMMAND test_arm64_srt_walker)

    add_executable(test_arm64_geometry_pull test_arm64_geometry_pull.cpp)
    set_property(TARGET test_arm64_geometry_pull PROPERTY CXX_STANDARD 23)
    target_include_directories(test_arm64_geometry_pull PRIVATE ${shadgt_includes})
    target_compile_definitions(test_arm64_geometry_pull PRIVATE ${shadgt_definitions})
    target_link_libraries(test_arm64_geometry_pull PRIVATE armgt_shadgt_recompiler armgt_recompiler_standalone_stubs)
    add_test(NAME arm64_geometry_pull COMMAND test_arm64_geometry_pull)

    add_executable(test_arm64_recoverable_assert test_arm64_recoverable_assert.cpp)
    set_property(TARGET test_arm64_recoverable_assert PROPERTY CXX_STANDARD 23)
    target_include_directories(test_arm64_recoverable_assert PRIVATE ${shadgt_includes})
    target_compile_definitions(test_arm64_recoverable_assert PRIVATE ${shadgt_definitions})
    target_link_libraries(test_arm64_recoverable_assert PRIVATE armgt_shadgt_recompiler armgt_recompiler_standalone_stubs)
    add_test(NAME arm64_recoverable_assert COMMAND test_arm64_recoverable_assert)

    if(TARGET armgt_shadgt_renderer)
        add_executable(test_arm64_window_smoke test_arm64_window_smoke.cpp)
        set_property(TARGET test_arm64_window_smoke PROPERTY CXX_STANDARD 23)
        set_target_properties(test_arm64_window_smoke PROPERTIES
            BUILD_RPATH "${ARMGT_VULKAN_SDK_MAC}/lib"
        )
        target_link_libraries(test_arm64_window_smoke PRIVATE armgt_shadgt_renderer)
        add_test(NAME arm64_window_smoke COMMAND test_arm64_window_smoke)
    endif()

    if(TARGET armgt_metal_backend)
        add_executable(test_arm64_direct_metal test_arm64_direct_metal.cpp)
        target_include_directories(test_arm64_direct_metal PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
        set_property(TARGET test_arm64_direct_metal PROPERTY CXX_STANDARD 20)
        target_link_libraries(test_arm64_direct_metal PRIVATE
            armgt_metal_backend
            armgt_shadgt_recompiler
            armgt_recompiler_standalone_stubs
        )
        add_test(NAME arm64_direct_metal COMMAND test_arm64_direct_metal)
        add_test(NAME arm64_metal_video_out_registration
            COMMAND test_arm64_direct_metal --video-out-registration)

        add_executable(test_arm64_gcn_metal_raster test_arm64_gcn_metal_raster.mm)
        set_target_properties(test_arm64_gcn_metal_raster PROPERTIES
            OBJCXX_STANDARD 20
            OBJCXX_STANDARD_REQUIRED ON
        )
        target_compile_options(test_arm64_gcn_metal_raster PRIVATE -fobjc-arc)
        target_include_directories(test_arm64_gcn_metal_raster PRIVATE
            "${PROJECT_SOURCE_DIR}/metal-backend/src"
            "${PROJECT_SOURCE_DIR}/shadgt-arm64/src"
        )
        target_link_libraries(test_arm64_gcn_metal_raster PRIVATE
            armgt_shadgt_metal_graphics
            armgt_recompiler_standalone_stubs
        )
        add_test(NAME arm64_gcn_metal_raster COMMAND test_arm64_gcn_metal_raster)
        add_test(NAME arm64_gcn_graphics_prepare COMMAND test_arm64_gcn_metal_raster --prepare-only)
        find_package(Python3 QUIET COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            add_test(NAME arm64_native_launch COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/test_native_launch.py")
            add_test(NAME runtime_update COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/test_runtime_update.py")
            add_test(NAME jump_tables COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/test_jump_tables.py")
            set_tests_properties(jump_tables PROPERTIES SKIP_RETURN_CODE 77)
            add_test(NAME game_elf COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/test_game_elf.py")
            add_test(NAME metal_offline_selection COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/test_precompile_metal_libraries.py")
            add_test(NAME metal_shader_preparation COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/test_prepare_metal_shaders.py" $<TARGET_FILE:armgt-daemon>)
            set_tests_properties(metal_shader_preparation PROPERTIES SKIP_RETURN_CODE 77)
            add_test(NAME native_shown_frames COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/test_score_shown_frames.py")
            add_test(NAME native_renderer_cpu COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/test_score_renderer_cpu.py")
        endif()
    endif()
endif()

if(TARGET armgt_metal_backend)
    add_executable(test_metal_library_cache test_metal_library_cache.mm)
    set_target_properties(test_metal_library_cache PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_compile_options(test_metal_library_cache PRIVATE -fobjc-arc)
    target_include_directories(test_metal_library_cache PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_library_cache PRIVATE armgt_metal_backend)
    add_test(NAME metal_library_cache COMMAND test_metal_library_cache
        "${PROJECT_SOURCE_DIR}/scripts/precompile_metal_libraries.py")
    set_tests_properties(metal_library_cache PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_metal_fragment_alias test_metal_fragment_alias.cpp)
    target_include_directories(test_metal_fragment_alias PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_fragment_alias PRIVATE armgt_metal_backend)
    add_test(NAME metal_fragment_alias COMMAND test_metal_fragment_alias)

    add_executable(test_metal_fragment_partners test_metal_fragment_partners.cpp)
    target_include_directories(test_metal_fragment_partners PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_fragment_partners PRIVATE armgt_metal_backend)
    add_test(NAME metal_fragment_partners COMMAND test_metal_fragment_partners)

    add_executable(test_metal_fragment_direct test_metal_fragment_direct.cpp)
    target_include_directories(test_metal_fragment_direct PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_fragment_direct PRIVATE armgt_metal_backend)
    add_test(NAME metal_fragment_direct COMMAND test_metal_fragment_direct)

    add_executable(test_metal_shared_outputs test_metal_shared_outputs.mm)
    set_target_properties(test_metal_shared_outputs PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_compile_options(test_metal_shared_outputs PRIVATE -fobjc-arc)
    target_include_directories(test_metal_shared_outputs PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_shared_outputs PRIVATE armgt_metal_backend)
    add_test(NAME metal_shared_outputs COMMAND test_metal_shared_outputs)

    add_executable(test_metal_fragment_queue test_metal_fragment_queue.cpp)
    target_include_directories(test_metal_fragment_queue PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_fragment_queue PRIVATE armgt_metal_backend)
    foreach(limit IN ITEMS 0 2 4 03)
        add_test(NAME metal_fragment_queue_${limit} COMMAND test_metal_fragment_queue ${limit})
        set_tests_properties(metal_fragment_queue_${limit} PROPERTIES TIMEOUT 20)
    endforeach()

    add_executable(test_metal_fragment_batch test_metal_fragment_batch.mm)
    set_target_properties(test_metal_fragment_batch PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_compile_options(test_metal_fragment_batch PRIVATE -fobjc-arc)
    target_include_directories(test_metal_fragment_batch PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_fragment_batch PRIVATE armgt_metal_backend)
    add_test(NAME metal_fragment_batch COMMAND test_metal_fragment_batch)
    set_tests_properties(metal_fragment_batch PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

    add_executable(test_metal_gpu_intervals test_metal_gpu_intervals.cpp)
    target_include_directories(test_metal_gpu_intervals PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_gpu_intervals COMMAND test_metal_gpu_intervals)

    add_executable(test_metal_hybrid_archive test_metal_hybrid_archive.mm)
    set_target_properties(test_metal_hybrid_archive PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_include_directories(test_metal_hybrid_archive PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_compile_options(test_metal_hybrid_archive PRIVATE -fobjc-arc)
    target_link_libraries(test_metal_hybrid_archive PRIVATE armgt_metal_backend)
    add_test(NAME metal_hybrid_archive COMMAND test_metal_hybrid_archive)
    set_tests_properties(metal_hybrid_archive PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_metal_live_catalog test_metal_live_catalog.cpp)
    target_include_directories(test_metal_live_catalog PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_live_catalog COMMAND test_metal_live_catalog)

    add_executable(test_metal_archive_blocks test_metal_archive_blocks.cpp)
    target_include_directories(test_metal_archive_blocks PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_archive_blocks COMMAND test_metal_archive_blocks)
    set_tests_properties(metal_archive_blocks PROPERTIES TIMEOUT 20)

    add_executable(test_metal_slim_textures test_metal_slim_textures.cpp)
    target_include_directories(test_metal_slim_textures PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_slim_textures COMMAND test_metal_slim_textures)

    add_executable(test_metal_color_seed_word test_metal_color_seed_word.cpp)
    target_include_directories(test_metal_color_seed_word PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_color_seed_word COMMAND test_metal_color_seed_word)

    add_executable(test_metal_pso_admission test_metal_pso_admission.cpp)
    target_include_directories(test_metal_pso_admission PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_pso_admission COMMAND test_metal_pso_admission)

    add_executable(test_metal_pipeline_trace test_metal_pipeline_trace.cpp)
    target_include_directories(test_metal_pipeline_trace PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_pipeline_trace COMMAND test_metal_pipeline_trace)

    add_executable(test_metal_pipeline_schedule test_metal_pipeline_schedule.cpp)
    target_include_directories(test_metal_pipeline_schedule PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_pipeline_schedule PRIVATE armgt_metal_backend)
    add_test(NAME metal_pipeline_schedule COMMAND test_metal_pipeline_schedule)
    set_tests_properties(metal_pipeline_schedule PROPERTIES TIMEOUT 15)

    add_executable(test_metal_cache_limits test_metal_cache_limits.cpp)
    target_include_directories(test_metal_cache_limits PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_cache_limits COMMAND test_metal_cache_limits)

    add_executable(test_metal_frame_pacer test_metal_frame_pacer.cpp)
    target_include_directories(test_metal_frame_pacer PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_frame_pacer COMMAND test_metal_frame_pacer)

    add_executable(test_metal_retained_textures test_metal_retained_textures.cpp)
    target_include_directories(test_metal_retained_textures PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_retained_textures COMMAND test_metal_retained_textures)

    add_executable(test_metal_compute_hazards test_metal_compute_hazards.cpp)
    target_include_directories(test_metal_compute_hazards PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_compute_hazards COMMAND test_metal_compute_hazards)

    add_executable(test_metal_compute_reduction test_metal_compute_reduction.cpp)
    target_include_directories(test_metal_compute_reduction PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_compute_reduction COMMAND test_metal_compute_reduction)

    add_executable(test_metal_compute_reduction_dispatch test_metal_compute_reduction_dispatch.mm)
    set_target_properties(test_metal_compute_reduction_dispatch PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_compile_options(test_metal_compute_reduction_dispatch PRIVATE -fobjc-arc)
    target_include_directories(test_metal_compute_reduction_dispatch PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_compute_reduction_dispatch PRIVATE armgt_metal_backend)
    add_test(NAME metal_compute_reduction_dispatch COMMAND test_metal_compute_reduction_dispatch)
    set_tests_properties(metal_compute_reduction_dispatch PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_metal_protected_pages test_metal_protected_pages.cpp)
    target_include_directories(test_metal_protected_pages PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_protected_pages PRIVATE armgt_metal_backend)
    add_test(NAME metal_protected_pages COMMAND test_metal_protected_pages)

    add_executable(test_metal_display_detile test_metal_display_detile.cpp)
    target_include_directories(test_metal_display_detile PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_display_detile PRIVATE armgt_metal_backend)
    add_test(NAME metal_display_detile COMMAND test_metal_display_detile)

    add_executable(test_metal_color_reinterpret test_metal_color_reinterpret.mm)
    set_target_properties(test_metal_color_reinterpret PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_compile_options(test_metal_color_reinterpret PRIVATE -fobjc-arc)
    target_include_directories(test_metal_color_reinterpret PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_color_reinterpret PRIVATE armgt_metal_backend)
    add_test(NAME metal_color_reinterpret COMMAND test_metal_color_reinterpret)

    add_executable(test_arm64_metalfx test_arm64_metalfx.mm)
    set_target_properties(test_arm64_metalfx PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_compile_options(test_arm64_metalfx PRIVATE -fobjc-arc)
    target_include_directories(test_arm64_metalfx PRIVATE
        "${PROJECT_SOURCE_DIR}/metal-backend/src"
        "${PROJECT_BINARY_DIR}/metal-backend/generated"
    )
    target_link_libraries(test_arm64_metalfx PRIVATE armgt_metal_backend)
    add_test(NAME arm64_metalfx COMMAND test_arm64_metalfx)

    add_executable(test_metal_graphics_pm4 test_metal_graphics_pm4.cpp)
    target_link_libraries(test_metal_graphics_pm4 PRIVATE armgt_metal_backend)
    target_include_directories(test_metal_graphics_pm4 PRIVATE "${ARMGT_SHADGT_DIR}/src")
    add_test(NAME metal_graphics_pm4 COMMAND test_metal_graphics_pm4)

    add_executable(test_metal_compute_pm4 test_metal_compute_pm4.cpp)
    target_link_libraries(test_metal_compute_pm4 PRIVATE armgt_metal_backend)
    add_test(NAME metal_compute_pm4 COMMAND test_metal_compute_pm4)

    add_executable(test_metal_sampler test_metal_sampler.mm)
    set_target_properties(test_metal_sampler PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_compile_options(test_metal_sampler PRIVATE -fobjc-arc)
    target_include_directories(test_metal_sampler PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src" "${ARMGT_SPIRV_ROOT}/include")
    target_link_libraries(test_metal_sampler PRIVATE armgt_metal_backend)
    add_test(NAME metal_sampler COMMAND test_metal_sampler)

    add_executable(test_metal_fault_finder test_metal_fault_finder.cpp)
    target_include_directories(test_metal_fault_finder PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_fault_finder COMMAND test_metal_fault_finder)
    add_executable(test_metal_guest_shader test_metal_guest_shader.cpp)
    target_include_directories(test_metal_guest_shader PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_guest_shader PRIVATE armgt_metal_backend)
    add_test(NAME metal_guest_shader COMMAND test_metal_guest_shader)

    add_executable(test_metal_shader_buffer_bounds test_metal_shader_buffer_bounds.cpp)
    target_include_directories(test_metal_shader_buffer_bounds PRIVATE
        "${PROJECT_SOURCE_DIR}/metal-backend/src"
        "${ARMGT_SPIRV_ROOT}/include"
    )
    target_link_libraries(test_metal_shader_buffer_bounds PRIVATE armgt_metal_backend)
    add_test(NAME metal_shader_buffer_bounds COMMAND test_metal_shader_buffer_bounds)

    add_executable(test_metal_image_table test_metal_image_table.cpp)
    target_include_directories(test_metal_image_table PRIVATE
        "${PROJECT_SOURCE_DIR}/metal-backend/src"
        "${ARMGT_SPIRV_ROOT}/include"
    )
    target_link_libraries(test_metal_image_table PRIVATE armgt_metal_backend)
    add_test(NAME metal_image_table COMMAND test_metal_image_table)

    add_executable(test_metal_compute_image_lod test_metal_compute_image_lod.cpp)
    target_include_directories(test_metal_compute_image_lod PRIVATE
        "${PROJECT_SOURCE_DIR}/metal-backend/src"
        "${ARMGT_SPIRV_ROOT}/include"
    )
    target_link_libraries(test_metal_compute_image_lod PRIVATE armgt_metal_backend)
    add_test(NAME metal_compute_image_lod COMMAND test_metal_compute_image_lod)
    add_test(NAME metal_guarded_image_dispatch COMMAND test_metal_compute_image_lod --dispatch)

    find_program(ARMGT_RASTER_GLSLANG_VALIDATOR NAMES glslangValidator glslang
        HINTS "${ARMGT_SPIRV_ROOT}/bin" REQUIRED)

    add_executable(test_metal_tessellation_shader test_metal_tessellation_shader.cpp)
    target_link_libraries(test_metal_tessellation_shader PRIVATE armgt_metal_backend)
    set(tess_fixture_directory "${CMAKE_CURRENT_BINARY_DIR}/metal-tessellation-fixtures")
    set(tess_fixture_binaries)
    set(tess_fixture_commands)
    foreach(fixture IN ITEMS patch.vert patch.tesc patch.tese patch.frag patch_mrt.frag patch_readback.comp
                             mismatch.frag depth.vert)
        list(APPEND tess_fixture_binaries "${tess_fixture_directory}/${fixture}.spv")
        list(APPEND tess_fixture_commands
            COMMAND "${ARMGT_RASTER_GLSLANG_VALIDATOR}" -V
                "${tess_fixture_directory}/${fixture}" -o "${tess_fixture_directory}/${fixture}.spv")
    endforeach()
    set(tess_passthrough "${tess_fixture_directory}/passthrough.tesc.spv")
    list(APPEND tess_fixture_binaries "${tess_passthrough}")
    list(APPEND tess_fixture_commands
        COMMAND "${ARMGT_RASTER_GLSLANG_VALIDATOR}" -V -DOUTPUT_POINTS=4
            "${tess_fixture_directory}/patch.tesc" -o "${tess_passthrough}")
    set(tess_domain_ballot "${tess_fixture_directory}/ballot.tese.spv")
    set(tess_domain_table "${tess_fixture_directory}/image-table.tese.spv")
    list(APPEND tess_fixture_binaries "${tess_domain_table}")
    list(APPEND tess_fixture_commands
        COMMAND test_metal_image_table --write-domain "${tess_domain_table}")
    list(APPEND tess_fixture_binaries "${tess_domain_ballot}")
    list(APPEND tess_fixture_commands
        COMMAND "${ARMGT_RASTER_GLSLANG_VALIDATOR}" -V --target-env vulkan1.1 -DDOMAIN_BALLOT=1
            "${tess_fixture_directory}/patch.tese" -o "${tess_domain_ballot}")
    add_custom_command(
        OUTPUT ${tess_fixture_binaries}
        COMMAND ${CMAKE_COMMAND} -E make_directory "${tess_fixture_directory}"
        COMMAND test_metal_tessellation_shader --write-fixtures "${tess_fixture_directory}"
        ${tess_fixture_commands}
        DEPENDS test_metal_tessellation_shader test_metal_image_table "${ARMGT_RASTER_GLSLANG_VALIDATOR}"
        VERBATIM
    )
    add_custom_target(armgt_metal_tessellation_fixtures ALL DEPENDS ${tess_fixture_binaries})
    add_test(NAME metal_tessellation_shader
        COMMAND test_metal_tessellation_shader
            "${tess_fixture_directory}/patch.vert.spv" "${tess_fixture_directory}/patch.tesc.spv"
            "${tess_fixture_directory}/patch.tese.spv" "${tess_fixture_directory}/patch.frag.spv"
            "${tess_fixture_directory}/mismatch.frag.spv" "${tess_passthrough}")

    add_executable(test_arm64_metal_tessellation_pipeline test_arm64_metal_tessellation_pipeline.mm)
    set_target_properties(test_arm64_metal_tessellation_pipeline PROPERTIES
        OBJCXX_STANDARD 20
        OBJCXX_STANDARD_REQUIRED ON
    )
    target_compile_options(test_arm64_metal_tessellation_pipeline PRIVATE -fobjc-arc)
    target_include_directories(test_arm64_metal_tessellation_pipeline PRIVATE
        "${PROJECT_SOURCE_DIR}/metal-backend/src"
    )
    target_link_libraries(test_arm64_metal_tessellation_pipeline PRIVATE armgt_metal_backend)
    add_dependencies(test_arm64_metal_tessellation_pipeline armgt_metal_tessellation_fixtures)
    add_test(NAME arm64_metal_tessellation_pipeline COMMAND test_arm64_metal_tessellation_pipeline
        "${tess_fixture_directory}/patch.vert.spv" "${tess_fixture_directory}/patch.tesc.spv"
        "${tess_fixture_directory}/patch.tese.spv" "${tess_fixture_directory}/patch.frag.spv"
        "${tess_fixture_directory}/depth.vert.spv" "${tess_fixture_directory}/patch_mrt.frag.spv"
        "${tess_fixture_directory}/patch_readback.comp.spv" "${tess_domain_table}")
    add_test(NAME arm64_metal_tessellation_pipeline_ballot COMMAND test_arm64_metal_tessellation_pipeline
        "${tess_fixture_directory}/patch.vert.spv" "${tess_fixture_directory}/patch.tesc.spv"
        "${tess_domain_ballot}" "${tess_fixture_directory}/patch.frag.spv"
        "${tess_fixture_directory}/depth.vert.spv" "${tess_fixture_directory}/patch_mrt.frag.spv"
        "${tess_fixture_directory}/patch_readback.comp.spv")

    add_executable(test_arm64_metal_geometry_pipeline test_arm64_metal_geometry_pipeline.mm)
    set_target_properties(test_arm64_metal_geometry_pipeline PROPERTIES
        OBJCXX_STANDARD 20
        OBJCXX_STANDARD_REQUIRED ON
    )
    target_compile_options(test_arm64_metal_geometry_pipeline PRIVATE -fobjc-arc)
    target_include_directories(test_arm64_metal_geometry_pipeline PRIVATE
        "${PROJECT_SOURCE_DIR}/metal-backend/src"
    )
    target_link_libraries(test_arm64_metal_geometry_pipeline PRIVATE armgt_metal_backend)

    set(geometry_fixture_directory "${CMAKE_CURRENT_BINARY_DIR}/metal-geometry-fixtures")
    set(geometry_fixture_binaries)
    set(geometry_fixture_commands)
    foreach(fixture IN ITEMS export.comp geometry.comp pull.vert fragment.frag feedback.frag)
        list(APPEND geometry_fixture_binaries "${geometry_fixture_directory}/${fixture}.spv")
        list(APPEND geometry_fixture_commands
            COMMAND "${ARMGT_RASTER_GLSLANG_VALIDATOR}" -V --target-env vulkan1.2
                "${geometry_fixture_directory}/${fixture}" -o "${geometry_fixture_directory}/${fixture}.spv")
    endforeach()
    add_custom_command(
        OUTPUT ${geometry_fixture_binaries}
        COMMAND ${CMAKE_COMMAND} -E make_directory "${geometry_fixture_directory}"
        COMMAND test_arm64_metal_geometry_pipeline --write-fixtures "${geometry_fixture_directory}"
        ${geometry_fixture_commands}
        DEPENDS test_arm64_metal_geometry_pipeline "${ARMGT_RASTER_GLSLANG_VALIDATOR}"
        VERBATIM
    )
    add_custom_target(armgt_metal_geometry_fixtures ALL DEPENDS ${geometry_fixture_binaries})
    add_test(NAME arm64_metal_geometry_pipeline
        COMMAND test_arm64_metal_geometry_pipeline ${geometry_fixture_binaries})

    add_executable(test_arm64_metal_raster_pipeline test_arm64_metal_raster_pipeline.mm)
    set_target_properties(test_arm64_metal_raster_pipeline PROPERTIES
        OBJCXX_STANDARD 20
        OBJCXX_STANDARD_REQUIRED ON
    )
    target_compile_options(test_arm64_metal_raster_pipeline PRIVATE -fobjc-arc)
    target_include_directories(test_arm64_metal_raster_pipeline PRIVATE
        "${PROJECT_SOURCE_DIR}/metal-backend/src"
    )
    target_link_libraries(test_arm64_metal_raster_pipeline PRIVATE armgt_metal_backend)

    set(raster_fixture_directory "${CMAKE_CURRENT_BINARY_DIR}/metal-raster-fixtures")
    set(raster_fixture_names triangle.vert triangle.frag bound.frag attribute.vert mrt.frag depth_read.frag masked_color.frag depth_compare.frag garage_write.frag)
    set(raster_fixture_binaries)
    set(raster_fixture_commands)
    foreach(fixture IN LISTS raster_fixture_names)
        list(APPEND raster_fixture_binaries "${raster_fixture_directory}/${fixture}.spv")
        list(APPEND raster_fixture_commands
            COMMAND "${ARMGT_RASTER_GLSLANG_VALIDATOR}" -V
                "${raster_fixture_directory}/${fixture}" -o "${raster_fixture_directory}/${fixture}.spv")
    endforeach()
    add_custom_command(
        OUTPUT ${raster_fixture_binaries}
        COMMAND ${CMAKE_COMMAND} -E make_directory "${raster_fixture_directory}"
        COMMAND test_arm64_metal_raster_pipeline --write-fixtures "${raster_fixture_directory}"
        ${raster_fixture_commands}
        DEPENDS test_arm64_metal_raster_pipeline "${ARMGT_RASTER_GLSLANG_VALIDATOR}"
        VERBATIM
    )
    add_custom_target(armgt_metal_raster_fixtures ALL DEPENDS ${raster_fixture_binaries})
    add_test(NAME arm64_metal_raster_pipeline
        COMMAND test_arm64_metal_raster_pipeline ${raster_fixture_binaries})
    add_test(NAME arm64_metal_raster_prepare
        COMMAND test_arm64_metal_raster_pipeline --prepare-only ${raster_fixture_binaries})
endif()

if(TARGET armgt-recompile)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME arm64_guest_cpu COMMAND "${Python3_EXECUTABLE}"
             "${CMAKE_CURRENT_SOURCE_DIR}/test_arm64_guest_cpu.py" $<TARGET_FILE:armgt-recompile>)
    set_tests_properties(arm64_guest_cpu PROPERTIES TIMEOUT 45)
endif()

if(TARGET armgt_metal_backend)
    add_executable(test_armgt_keyboard test_armgt_keyboard.mm)
    target_compile_options(test_armgt_keyboard PRIVATE -fobjc-arc)
    set_target_properties(test_armgt_keyboard PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_include_directories(test_armgt_keyboard PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_armgt_keyboard PRIVATE armgt_protocol "-framework AppKit" "-framework QuartzCore")
    add_test(NAME armgt_keyboard COMMAND test_armgt_keyboard)

    add_executable(test_metal_window_close test_metal_window_close.mm)
    target_compile_options(test_metal_window_close PRIVATE -fobjc-arc)
    set_target_properties(test_metal_window_close PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_include_directories(test_metal_window_close PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_window_close PRIVATE armgt_metal_backend)
    add_test(NAME metal_window_close COMMAND test_metal_window_close close)
    add_test(NAME metal_window_quit COMMAND test_metal_window_close quit)
    set_tests_properties(metal_window_close metal_window_quit PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 15
        PASS_REGULAR_EXPRESSION "armGT main loop resumed and closed the window")

endif()

add_executable(test_aot_unwind test_aot_unwind.cpp)
target_include_directories(test_aot_unwind PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
target_compile_options(test_aot_unwind PRIVATE -UNDEBUG)
add_test(NAME aot_unwind COMMAND test_aot_unwind)

add_executable(test_aot_server test_aot_server.cpp)
target_include_directories(test_aot_server PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64" "${PROJECT_SOURCE_DIR}/protocol/include")
target_compile_options(test_aot_server PRIVATE -UNDEBUG)
add_test(NAME aot_server COMMAND test_aot_server)

add_executable(test_server_view test_server_view.cpp)
target_include_directories(test_server_view PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
target_compile_options(test_server_view PRIVATE -UNDEBUG)
add_test(NAME server_view COMMAND test_server_view)

add_executable(test_native_sync test_native_sync.cpp "${PROJECT_SOURCE_DIR}/cpu-arm64/native_sync.cpp")
target_include_directories(test_native_sync PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
add_test(NAME native_sync COMMAND test_native_sync)
set_tests_properties(native_sync PROPERTIES TIMEOUT 10)
