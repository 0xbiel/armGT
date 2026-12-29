cmake_minimum_required(VERSION 3.24)
project(armGT VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Release renderers can be tuned with a profile recorded during a race. See docs/RELEASING.md.
set(ARMGT_PGO_RECORD "" CACHE PATH "Build an instrumented renderer that writes raw profiles to this folder")
set(ARMGT_PGO_PROFILE "" CACHE FILEPATH "Optimize with this merged .profdata file and ThinLTO")
if(ARMGT_PGO_RECORD OR ARMGT_PGO_PROFILE)
    # Internal functions are recorded under their source path. Keep only the file name, or a
    # profile silently stops matching them when the checkout is in another folder.
    add_compile_options("SHELL:-mllvm -static-func-strip-dirname-prefix=99")
endif()
if(ARMGT_PGO_RECORD AND ARMGT_PGO_PROFILE)
    message(FATAL_ERROR "Set ARMGT_PGO_RECORD or ARMGT_PGO_PROFILE, not both")
elseif(ARMGT_PGO_RECORD)
    add_compile_options("-fprofile-generate=${ARMGT_PGO_RECORD}")
    add_link_options("-fprofile-generate=${ARMGT_PGO_RECORD}")
elseif(ARMGT_PGO_PROFILE)
    if(NOT EXISTS "${ARMGT_PGO_PROFILE}")
        message(FATAL_ERROR "ARMGT_PGO_PROFILE does not exist: ${ARMGT_PGO_PROFILE}")
    endif()
    add_compile_options("-fprofile-use=${ARMGT_PGO_PROFILE}" -flto=thin
        -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date -Wno-backend-plugin)
    add_link_options("-fprofile-use=${ARMGT_PGO_PROFILE}" -flto=thin)
endif()

option(ARMGT_BUILD_TESTS "Build armGT unit, integration, and native renderer tests" ON)
option(ARMGT_ENABLE_SHADGT_ARM64 "Build native arm64 shadGT GCN->SPIR-V recompiler bridge when shadGT sources exist" ON)
option(ARMGT_BUILD_SHADGT_RENDERER "Build the native arm64 shadGT Vulkan renderer for the optional MoltenVK backend" OFF)

set(ARMGT_SHADGT_DIR "$ENV{ARMGT_SHADGT_DIR}" CACHE PATH
    "Read-only path to pinned shadGT sources for native arm64 compilation")
set(ARMGT_VULKAN_SDK_MAC "$ENV{VULKAN_SDK}" CACHE PATH
    "Path to the macOS Vulkan SDK for the legacy renderer")
set(ARMGT_SPIRV_ROOT "${ARMGT_VULKAN_SDK_MAC}" CACHE PATH
    "Prefix containing SPIRV-Tools, SPIRV-Cross, and glslang")
set(ARMGT_VULKAN_HEADERS_DIR "${ARMGT_VULKAN_SDK_MAC}/include" CACHE PATH
    "Path to Vulkan headers (vulkan/vulkan.h)")

message(STATUS "armGT: host processor = ${CMAKE_SYSTEM_PROCESSOR}, system = ${CMAKE_SYSTEM_NAME}")
if(ARMGT_BUILD_SHADGT_RENDERER)
    if(NOT EXISTS "${ARMGT_VULKAN_HEADERS_DIR}/vulkan/vulkan.h")
        if(EXISTS "${ARMGT_SHADGT_DIR}/externals/vulkan-headers/include/vulkan/vulkan.h")
            set(ARMGT_VULKAN_HEADERS_DIR "${ARMGT_SHADGT_DIR}/externals/vulkan-headers/include")
        else()
            message(FATAL_ERROR "Could not locate vulkan/vulkan.h; set ARMGT_VULKAN_HEADERS_DIR")
        endif()
    endif()
    message(STATUS "armGT: Vulkan headers = ${ARMGT_VULKAN_HEADERS_DIR}")
endif()

option(ARMGT_BUILD_GUEST_CPU "Build the native macOS arm64 guest CPU recompiler" OFF)
option(ARMGT_CPU_ONLY "Configure only the CPU staging tools, without renderer dependencies" OFF)
if(ARMGT_BUILD_GUEST_CPU OR ARMGT_CPU_ONLY)
    add_subdirectory(cpu-arm64)
endif()
if(ARMGT_CPU_ONLY)
    return()
endif()

if(ARMGT_BUILD_TESTS)
    enable_testing()
endif()
add_subdirectory(protocol)
add_subdirectory(client)

if(APPLE OR UNIX)
    add_subdirectory(daemon)
endif()

set(ARMGT_HAVE_METAL_BACKEND OFF)
if(APPLE)
    enable_language(OBJCXX)
    add_subdirectory(metal-backend)
    set(ARMGT_HAVE_METAL_BACKEND ON)
endif()

set(ARMGT_HAVE_SHADGT_ARM64 OFF)
if(ARMGT_ENABLE_SHADGT_ARM64 AND APPLE AND EXISTS "${ARMGT_SHADGT_DIR}/src/shader_recompiler/recompiler.cpp")
    add_subdirectory(shadgt-arm64)
    set(ARMGT_HAVE_SHADGT_ARM64 ON)
endif()

if(APPLE AND NOT TARGET armgt_shadgt_metal_graphics)
    message(FATAL_ERROR "main requires shadGT. Set ARMGT_SHADGT_DIR to a compatible checkout including submodules.")
endif()

if(TARGET armgt-daemon)
    if(TARGET armgt_shadgt_renderer)
        target_compile_definitions(armgt-daemon PRIVATE ARMGT_HAS_SHADGT_RENDERER=1)
        target_link_libraries(armgt-daemon PRIVATE armgt_shadgt_renderer)
        set_target_properties(armgt-daemon PROPERTIES
            BUILD_RPATH "${ARMGT_VULKAN_SDK_MAC}/lib"
        )
    endif()
    if(TARGET armgt_metal_backend)
        target_compile_definitions(armgt-daemon PRIVATE ARMGT_HAS_METAL_BACKEND=1)
        if(TARGET armgt_shadgt_metal_graphics)
            target_compile_definitions(armgt-daemon PRIVATE ARMGT_HAS_SHADGT_RECOMPILER=1)
            target_link_libraries(armgt-daemon PRIVATE armgt_shadgt_metal_graphics armgt_live_pad)
            if(NOT TARGET armgt_shadgt_renderer)
                target_link_libraries(armgt-daemon PRIVATE armgt_recompiler_standalone_stubs)
            endif()
        else()
            target_link_libraries(armgt-daemon PRIVATE armgt_metal_backend)
        endif()
    endif()
endif()

if(ARMGT_BUILD_TESTS)
    add_subdirectory(tests)
endif()
