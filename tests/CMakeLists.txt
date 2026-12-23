add_executable(test_protocol_ring test_protocol_ring.cpp)
target_link_libraries(test_protocol_ring PRIVATE armgt_protocol)
add_test(NAME protocol_ring COMMAND test_protocol_ring)

add_executable(test_host_pad_motion test_host_pad_motion.cpp)
target_include_directories(test_host_pad_motion PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/include")
target_link_libraries(test_host_pad_motion PRIVATE armgt_protocol)
add_test(NAME host_pad_motion COMMAND test_host_pad_motion)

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

if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    add_executable(test_aot_direct_output test_aot_direct_output.cpp
        "${PROJECT_SOURCE_DIR}/cpu-arm64/native_direct_memory.cpp")
    target_include_directories(test_aot_direct_output PRIVATE "${PROJECT_SOURCE_DIR}/cpu-arm64")
    target_link_libraries(test_aot_direct_output PRIVATE armgt_protocol)
    add_test(NAME aot_direct_output COMMAND test_aot_direct_output)
endif()

add_executable(test_guest_memory_map test_guest_memory_map.cpp)
target_link_libraries(test_guest_memory_map PRIVATE armgt_daemon_core)
add_test(NAME guest_memory_map COMMAND test_guest_memory_map)

add_executable(test_video_out_sync test_video_out_sync.cpp)
target_link_libraries(test_video_out_sync PRIVATE armgt_daemon_core armgt_client)
add_test(NAME video_out_sync COMMAND test_video_out_sync)

add_executable(test_cross_process_e2e test_cross_process_e2e.cpp)
target_link_libraries(test_cross_process_e2e PRIVATE armgt_client)
# Synthetic PM4 exercises the headless decoder, not the Metal-only gameplay daemon.
add_executable(test_headless_daemon ../daemon/src/main.cpp ../daemon/src/self_profiler.cpp)
target_link_libraries(test_headless_daemon PRIVATE armgt_daemon_core)
add_dependencies(test_cross_process_e2e test_headless_daemon)
add_test(NAME cross_process_e2e COMMAND test_cross_process_e2e $<TARGET_FILE:test_headless_daemon>)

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
        if(TARGET armgt_direct)
            add_executable(test_arm64_direct_raster test_arm64_direct_raster.mm)
            set_target_properties(test_arm64_direct_raster PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
            target_compile_options(test_arm64_direct_raster PRIVATE -fobjc-arc)
            target_link_libraries(test_arm64_direct_raster PRIVATE
                armgt_direct armgt_shadgt_metal_graphics armgt_recompiler_standalone_stubs)
            add_test(NAME arm64_direct_prepare COMMAND test_arm64_direct_raster --prepare-only)
            add_test(NAME arm64_direct_raster COMMAND test_arm64_direct_raster)
            add_test(NAME arm64_direct_only COMMAND test_arm64_direct_raster --direct-only)
            add_test(NAME arm64_direct_color_source COMMAND test_arm64_direct_raster --direct-color-source)
            set_tests_properties(arm64_direct_color_source PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 25
                ENVIRONMENT "MTL_DEBUG_LAYER=1;ARMGT_DIRECT_TRACE=1;ARMGT_DIRECT_VERTEX_CACHE=1;ARMGT_DIRECT_COMBINE_STAGES=1;ARMGT_DIRECT_DENSE_RANGES=1;ARMGT_DIRECT_COLOR_SOURCE=1;ARMGT_DIRECT_COLOR_REGION=1")
            set_tests_properties(arm64_direct_only PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 25
                ENVIRONMENT "MTL_DEBUG_LAYER=1;ARMGT_DIRECT_TRACE=1;ARMGT_DIRECT_VERTEX_CACHE=1;ARMGT_DIRECT_COMBINE_STAGES=1")
        endif()
        find_package(Python3 QUIET COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            add_test(NAME arm64_native_launch COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/test_native_launch.py")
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
    add_executable(test_metal_window_close test_metal_window_close.mm)
    target_compile_options(test_metal_window_close PRIVATE -fobjc-arc)
    set_target_properties(test_metal_window_close PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_include_directories(test_metal_window_close PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_window_close PRIVATE armgt_metal_backend)
    add_test(NAME metal_window_close COMMAND test_metal_window_close close)
    add_test(NAME metal_window_quit COMMAND test_metal_window_close quit)
    set_tests_properties(metal_window_close metal_window_quit PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 15
        PASS_REGULAR_EXPRESSION "armGT main loop resumed and closed the window")

    add_executable(test_metal_direct_buffers test_metal_direct_buffers.cpp)
    target_include_directories(test_metal_direct_buffers PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_buffers PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_buffers COMMAND test_metal_direct_buffers)
    add_executable(test_metal_direct_pixel_views test_metal_direct_pixel_views.cpp)
    target_include_directories(test_metal_direct_pixel_views PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_pixel_views PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_pixel_views COMMAND test_metal_direct_pixel_views)
    add_executable(test_metal_direct_vertex_bindings test_metal_direct_vertex_bindings.cpp)
    target_include_directories(test_metal_direct_vertex_bindings PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_vertex_bindings PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_vertex_bindings COMMAND test_metal_direct_vertex_bindings)
    add_executable(test_metal_direct_link test_metal_direct_link.cpp)
    target_include_directories(test_metal_direct_link PRIVATE
        "${PROJECT_SOURCE_DIR}/metal-backend/src"
        "${PROJECT_SOURCE_DIR}/direct/tests")
    target_link_libraries(test_metal_direct_link PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_link COMMAND test_metal_direct_link)
    add_executable(test_metal_direct_ui test_metal_direct_ui.cpp)
    target_include_directories(test_metal_direct_ui PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_ui PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_ui COMMAND test_metal_direct_ui)
    add_test(NAME metal_direct_rgb_polygon COMMAND test_metal_direct_ui)
    set_tests_properties(metal_direct_rgb_polygon PROPERTIES ENVIRONMENT "ARMGT_DIRECT_RGB_POLYGON=1")
    add_executable(test_metal_direct_geometry test_metal_direct_geometry.cpp)
    target_include_directories(test_metal_direct_geometry PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_geometry PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_geometry COMMAND test_metal_direct_geometry)
    add_executable(test_metal_direct_geometry_pm4 test_metal_direct_geometry_pm4.mm)
    target_compile_options(test_metal_direct_geometry_pm4 PRIVATE -fobjc-arc)
    set_target_properties(test_metal_direct_geometry_pm4 PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_link_libraries(test_metal_direct_geometry_pm4 PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_geometry_pm4 COMMAND test_metal_direct_geometry_pm4)
    set_tests_properties(metal_direct_geometry_pm4 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 45)
    add_executable(test_metal_direct_compute test_metal_direct_compute.cpp)
    target_include_directories(test_metal_direct_compute PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_compute PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_compute COMMAND test_metal_direct_compute)
    add_test(NAME metal_direct_generic_overwrite COMMAND test_metal_direct_compute --generic-overwrite)
    set_tests_properties(metal_direct_generic_overwrite PROPERTIES ENVIRONMENT "ARMGT_DIRECT_COMPUTE_GENERIC=1;ARMGT_DIRECT_GENERIC_OVERWRITE=1")
    add_executable(test_metal_direct_reflection test_metal_direct_reflection.cpp)
    target_include_directories(test_metal_direct_reflection PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_reflection PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_reflection COMMAND test_metal_direct_reflection)
    foreach(feature IN ITEMS compute_gpu depth signal pixel_sampler)
        set(test_name metal_direct_${feature})
        add_executable(test_${test_name} test_${test_name}.mm)
        target_compile_options(test_${test_name} PRIVATE -fobjc-arc)
        set_target_properties(test_${test_name} PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
        target_include_directories(test_${test_name} PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
        target_link_libraries(test_${test_name} PRIVATE armgt_direct armgt_metal_backend)
        add_test(NAME ${test_name} COMMAND test_${test_name})
        set_tests_properties(${test_name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 45
            ENVIRONMENT "MTL_DEBUG_LAYER=1")
    endforeach()
    add_executable(test_metal_direct_vertex_output test_metal_direct_vertex_output.cpp)
    target_include_directories(test_metal_direct_vertex_output PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_vertex_output PRIVATE armgt_direct armgt_metal_backend)
    target_compile_options(test_metal_direct_vertex_output PRIVATE -UNDEBUG)
    add_test(NAME metal_direct_vertex_output COMMAND test_metal_direct_vertex_output)
    add_executable(test_metal_direct_bind test_metal_direct_bind.cpp)
    target_link_libraries(test_metal_direct_bind PRIVATE armgt_direct armgt_metal_backend)
    target_compile_options(test_metal_direct_bind PRIVATE -UNDEBUG)
    add_test(NAME metal_direct_bind COMMAND test_metal_direct_bind)
    add_executable(test_metal_direct_images test_metal_direct_images.cpp)
    target_link_libraries(test_metal_direct_images PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_images COMMAND test_metal_direct_images)
    add_test(NAME metal_direct_cube_arrays COMMAND test_metal_direct_images)
    set_tests_properties(metal_direct_cube_arrays PROPERTIES ENVIRONMENT "ARMGT_DIRECT_CUBE_ARRAYS=1")
    add_executable(test_metal_direct_preflight test_metal_direct_preflight.cpp)
    target_link_libraries(test_metal_direct_preflight PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_preflight COMMAND test_metal_direct_preflight)
    add_test(NAME metal_direct_cube_prefix COMMAND test_metal_direct_preflight)
    set_tests_properties(metal_direct_cube_prefix PROPERTIES
        ENVIRONMENT "ARMGT_DIRECT_CUBE_ARRAYS=1;ARMGT_DIRECT_CUBE_PREFIX=1")
    add_executable(test_metal_direct_eqaa test_metal_direct_eqaa.mm)
    target_compile_options(test_metal_direct_eqaa PRIVATE -fobjc-arc -Wno-deprecated-declarations)
    set_target_properties(test_metal_direct_eqaa PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_include_directories(test_metal_direct_eqaa PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_eqaa PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_eqaa COMMAND test_metal_direct_eqaa)
    add_test(NAME metal_direct_deferred_resolve COMMAND test_metal_direct_eqaa --deferred-resolve)
    add_test(NAME metal_direct_eqaa_blend COMMAND test_metal_direct_eqaa --eqaa-blend)
    add_test(NAME metal_direct_eqaa_depth COMMAND test_metal_direct_eqaa --eqaa-z)
    add_test(NAME metal_direct_eqaa_padded COMMAND test_metal_direct_eqaa --eqaa-pad)
    add_test(NAME metal_direct_eqaa_sample COMMAND test_metal_direct_eqaa --eqaa-sample)
    set_tests_properties(metal_direct_eqaa metal_direct_eqaa_sample metal_direct_eqaa_padded metal_direct_deferred_resolve metal_direct_eqaa_blend metal_direct_eqaa_depth PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30
        ENVIRONMENT "MTL_DEBUG_LAYER=1;ARMGT_DIRECT_VERTEX_CACHE=1;ARMGT_DIRECT_COMBINE_STAGES=1")
    add_executable(test_metal_direct_rg test_metal_direct_rg.mm)
    target_compile_options(test_metal_direct_rg PRIVATE -fobjc-arc -Wno-deprecated-declarations)
    set_target_properties(test_metal_direct_rg PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_include_directories(test_metal_direct_rg PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_rg PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_rg COMMAND test_metal_direct_rg)
    set_tests_properties(metal_direct_rg PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 45)
    add_executable(test_metal_direct_float_targets test_metal_direct_float_targets.mm)
    target_compile_options(test_metal_direct_float_targets PRIVATE -fobjc-arc -Wno-deprecated-declarations)
    set_target_properties(test_metal_direct_float_targets PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_include_directories(test_metal_direct_float_targets PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_float_targets PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_float_targets COMMAND test_metal_direct_float_targets)
    add_test(NAME metal_direct_float_targets_off COMMAND test_metal_direct_float_targets --disabled)
    set_tests_properties(metal_direct_float_targets metal_direct_float_targets_off PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 60
        ENVIRONMENT "MTL_DEBUG_LAYER=1;ARMGT_DIRECT_VERTEX_CACHE=1;ARMGT_DIRECT_COMBINE_STAGES=1")
    add_executable(test_metal_direct_volume_archive test_metal_direct_volume_archive.mm)
    target_compile_options(test_metal_direct_volume_archive PRIVATE -fobjc-arc -Wno-deprecated-declarations)
    set_target_properties(test_metal_direct_volume_archive PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_include_directories(test_metal_direct_volume_archive PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_volume_archive PRIVATE armgt_direct armgt_metal_backend)
    foreach(archive IN ITEMS 0 1)
        add_test(NAME metal_direct_volume_archive_${archive} COMMAND test_metal_direct_volume_archive)
        set_tests_properties(metal_direct_volume_archive_${archive} PROPERTIES
            SKIP_RETURN_CODE 77 TIMEOUT 60
            ENVIRONMENT "MTL_DEBUG_LAYER=1;ARMGT_DIRECT_VOLUME_ARCHIVE=${archive}")
    endforeach()
    add_executable(test_metal_direct_view test_metal_direct_view.mm)
    target_compile_options(test_metal_direct_view PRIVATE -fobjc-arc)
    set_target_properties(test_metal_direct_view PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_include_directories(test_metal_direct_view PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_direct_view PRIVATE armgt_direct armgt_metal_backend)
    add_test(NAME metal_direct_view COMMAND test_metal_direct_view)
    set_tests_properties(metal_direct_view PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
    add_test(NAME metal_direct_cube_upload COMMAND test_metal_direct_view --upload)
    set_tests_properties(metal_direct_cube_upload PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30
        ENVIRONMENT "ARMGT_DIRECT_CUBE_ARRAYS=1;MTL_DEBUG_LAYER=1")

    add_executable(test_metal_hybrid_archive test_metal_hybrid_archive.mm)
    set_target_properties(test_metal_hybrid_archive PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    target_include_directories(test_metal_hybrid_archive PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_compile_options(test_metal_hybrid_archive PRIVATE -fobjc-arc)
    target_link_libraries(test_metal_hybrid_archive PRIVATE armgt_metal_backend)
    add_test(NAME metal_hybrid_archive COMMAND test_metal_hybrid_archive)
    set_tests_properties(metal_hybrid_archive PROPERTIES SKIP_RETURN_CODE 77)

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

    add_executable(test_metal_live_catalog test_metal_live_catalog.cpp)
    target_include_directories(test_metal_live_catalog PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_live_catalog COMMAND test_metal_live_catalog)

    add_executable(test_metal_archive_blocks test_metal_archive_blocks.cpp)
    target_include_directories(test_metal_archive_blocks PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    add_test(NAME metal_archive_blocks COMMAND test_metal_archive_blocks)
    set_tests_properties(metal_archive_blocks PROPERTIES TIMEOUT 20)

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

    add_executable(test_metal_guest_shader test_metal_guest_shader.cpp)
    target_include_directories(test_metal_guest_shader PRIVATE "${PROJECT_SOURCE_DIR}/metal-backend/src")
    target_link_libraries(test_metal_guest_shader PRIVATE armgt_metal_backend armgt_direct)
    add_test(NAME metal_guest_shader COMMAND test_metal_guest_shader)
    add_test(NAME metal_direct_quad_selection COMMAND test_metal_guest_shader)
    set_tests_properties(metal_direct_quad_selection PROPERTIES
        ENVIRONMENT "ARMGT_DIRECT_QUAD=1;ARMGT_DIRECT_INDEXED_QUAD=1")
    add_test(NAME metal_direct_line_selection COMMAND test_metal_guest_shader)
    set_tests_properties(metal_direct_line_selection PROPERTIES ENVIRONMENT "ARMGT_DIRECT_LINES=1")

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
