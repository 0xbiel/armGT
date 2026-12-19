cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(armGTDirect LANGUAGES CXX)
    option(ARMGT_BUILD_TESTS "Build armGT Direct tests" ON)
    if(ARMGT_BUILD_TESTS)
        enable_testing()
    endif()
endif()

add_library(armgt_direct STATIC
    src/decode.cpp
    src/flow.cpp
    src/scalar.cpp
    src/emit.cpp
    src/vector.cpp
    src/resources.cpp
    src/buffer.cpp
    src/image.cpp
    src/io.cpp
    src/relative.cpp
    src/spills.cpp
    src/bind.cpp
    src/bindings.cpp
    src/compiler.cpp
    src/sky.cpp
    src/reflection.cpp
    src/air_buffer.cpp
    src/air_image.cpp
    src/air_scalar.cpp
    src/air_vector.cpp
    src/air_io.cpp
    src/air.cpp
    src/air_program.cpp
    src/air_vertex.cpp
    src/air_vertex_io.cpp
    src/air_vertex_fetch.cpp
    src/air_local.cpp
    src/quad.cpp
    src/tools.cpp
)
target_include_directories(armgt_direct PUBLIC include)
target_compile_features(armgt_direct PUBLIC cxx_std_20)
set_target_properties(armgt_direct PROPERTIES CXX_EXTENSIONS OFF)

if(ARMGT_BUILD_TESTS)
    foreach(component IN ITEMS decode flow vector resources lower buffer image sparse_status null_depth relative spills root_bound bind bind_pipeline build_cache
                               io integer triangle sky air_buffer air_image air_scalar air_vector air_io air_deferred
                               air_vertex air_vertex_io air_vertex_fetch patch quad)
        add_executable(test_direct_${component} tests/test_${component}.cpp)
        target_link_libraries(test_direct_${component} PRIVATE armgt_direct)
        target_compile_options(test_direct_${component} PRIVATE
            "$<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-UNDEBUG>"
            "$<$<CXX_COMPILER_ID:MSVC>:/UNDEBUG>")
        add_test(NAME direct_${component} COMMAND test_direct_${component})
    endforeach()
    add_executable(test_direct_vertex_interfaces tests/vertex_cases.cpp tests/test_vertex_interfaces.cpp)
    target_link_libraries(test_direct_vertex_interfaces PRIVATE armgt_direct)
    add_test(NAME direct_vertex_interfaces COMMAND test_direct_vertex_interfaces)
    if(APPLE)
        enable_language(OBJCXX)
        add_executable(test_direct_vertex_metal tests/vertex_cases.cpp tests/test_vertex_metal.mm)
        target_link_libraries(test_direct_vertex_metal PRIVATE armgt_direct
            "-framework Foundation" "-framework Metal")
        target_compile_options(test_direct_vertex_metal PRIVATE
            "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc;-fblocks>")
        set_target_properties(test_direct_vertex_metal PROPERTIES
            OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON OBJCXX_EXTENSIONS OFF)
        add_executable(test_direct_fragment_metal
            tests/fragment_cases.cpp tests/test_fragment_metal.mm)
        target_link_libraries(test_direct_fragment_metal PRIVATE armgt_direct
            "-framework Foundation" "-framework Metal")
        target_compile_options(test_direct_fragment_metal PRIVATE
            "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc;-fblocks>")
        set_target_properties(test_direct_fragment_metal PROPERTIES
            OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON OBJCXX_EXTENSIONS OFF)
        add_test(NAME direct_fragment_interfaces COMMAND test_direct_fragment_metal --check)
        option(ARMGT_DIRECT_ENABLE_GPU_TEST "Check Direct shader pixels on Metal" OFF)
        if(ARMGT_DIRECT_ENABLE_GPU_TEST)
            add_test(NAME direct_vertex_metal COMMAND test_direct_vertex_metal)
            add_test(NAME direct_fragment_metal COMMAND test_direct_fragment_metal)
            add_executable(test_direct_sparse_metal tests/gpu_sparse.mm)
            target_link_libraries(test_direct_sparse_metal PRIVATE armgt_direct
                "-framework Foundation" "-framework Metal")
            target_compile_options(test_direct_sparse_metal PRIVATE -fobjc-arc)
            set_target_properties(test_direct_sparse_metal PROPERTIES
                OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON OBJCXX_EXTENSIONS OFF)
            add_test(NAME direct_sparse_metal COMMAND /bin/sh
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sparse_metal.sh"
                "$<TARGET_FILE:test_direct_sparse_status>"
                "$<TARGET_FILE:test_direct_sparse_metal>"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu_sparse.metal")
            set_tests_properties(direct_vertex_metal direct_fragment_metal direct_sparse_metal PROPERTIES
                SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
        endif()
    endif()
endif()
