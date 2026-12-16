# armGT Compare is built only when requested. Its offline Direct process has
# no link dependency on the reference recompiler, even in a mixed build.
if(TARGET armgt_metal_backend)
    target_compile_definitions(armgt_metal_backend PUBLIC ARMGT_BUILD_COMPARE=1)
    target_compile_definitions(armgt_metal_backend PRIVATE ARMGT_COMPARE_CAPTURE=1)
    target_sources(armgt_metal_backend PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/capture.cpp")
    target_include_directories(armgt_metal_backend PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/metal-backend/src")

    function(armgt_add_replay name)
        add_executable(${name} replay.mm)
        set_target_properties(${name} PROPERTIES
            OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON OBJCXX_EXTENSIONS OFF)
        target_compile_options(${name} PRIVATE -fobjc-arc)
        target_link_libraries(${name} PRIVATE armgt_metal_backend armgt_direct)
    endfunction()

    armgt_add_replay(armgt-compare-direct)
    target_compile_definitions(armgt-compare-direct PRIVATE ARMGT_COMPARE_DIRECT_ONLY=1)
    if(TARGET armgt_shadgt_metal_graphics AND TARGET armgt_recompiler_standalone_stubs)
        armgt_add_replay(armgt-compare-replay)
        target_link_libraries(armgt-compare-replay PRIVATE
            armgt_shadgt_metal_graphics armgt_recompiler_standalone_stubs)
    else()
        message(STATUS "armGT Compare: reference compiler unavailable, building Direct only")
    endif()
endif()

if(ARMGT_BUILD_TESTS)
    find_package(Python3 3.10 COMPONENTS Interpreter REQUIRED)
    foreach(test IN ITEMS armgt_compare armgt_compare_pixels armgt_compare_fixtures
            armgt_compare_lut armgt_compare_store armgt_compare_diagnose armgt_reference_join)
        add_test(NAME "${test}" COMMAND "${Python3_EXECUTABLE}" -B
                 "${PROJECT_SOURCE_DIR}/tests/test_${test}.py")
    endforeach()
    if(TARGET armgt-compare-replay)
        foreach(test IN ITEMS capture_test replay_validation_test telemetry_test)
            add_test(NAME "armgt_compare_${test}"
                     COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/${test}.py"
                        "$<TARGET_FILE_DIR:armgt-compare-direct>")
            set_tests_properties("armgt_compare_${test}" PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE
                SKIP_RETURN_CODE 77 ENVIRONMENT "MTL_DEBUG_LAYER=1")
        endforeach()
        add_test(NAME armgt_compare_metal
                 COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/test_armgt_compare_metal.py"
                    "$<TARGET_FILE_DIR:armgt-compare-direct>")
        set_tests_properties(armgt_compare_metal PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE
            SKIP_RETURN_CODE 77 ENVIRONMENT "MTL_DEBUG_LAYER=1")
    endif()
endif()
