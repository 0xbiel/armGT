cmake_minimum_required(VERSION 3.24)
project(armGT VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(ARMGT_BUILD_TESTS "Build armGT unit, integration, and native renderer tests" ON)
option(ARMGT_BUILD_COMPARE "Build development-only armGT Compare capture and replay tools" OFF)
option(ARMGT_ENABLE_SHADGT_ARM64 "Build native arm64 shadGT GCN->SPIR-V recompiler bridge when shadGT sources exist" OFF)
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
    message(FATAL_ERROR "The Direct branch does not support the Vulkan renderer")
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
add_subdirectory(direct)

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

if(TARGET armgt-daemon)
    if(TARGET armgt_metal_backend)
        target_compile_definitions(armgt-daemon PRIVATE ARMGT_HAS_METAL_BACKEND=1)
        # Isolated diagnostic executable. Never link a guest shader
        # recompiler or the optional Vulkan renderer into this target.
        add_executable(armgt-direct-only EXCLUDE_FROM_ALL
            daemon/src/main.cpp daemon/src/self_profiler.cpp)
        target_compile_definitions(armgt-direct-only PRIVATE ARMGT_HAS_METAL_BACKEND=1 ARMGT_DIRECT_ONLY=1)
        target_link_libraries(armgt-direct-only PRIVATE armgt_daemon_core armgt_metal_backend)
        set_target_properties(armgt-direct-only PROPERTIES OUTPUT_NAME armgt-daemon
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/direct-only")
        if(ARMGT_DAEMON_INFO_PLIST)
            target_link_options(armgt-direct-only PRIVATE
                "LINKER:-sectcreate,__TEXT,__info_plist,${CMAKE_SOURCE_DIR}/daemon/Info.plist")
            set_property(TARGET armgt-direct-only APPEND PROPERTY LINK_DEPENDS "${CMAKE_SOURCE_DIR}/daemon/Info.plist")
        endif()
        # Gameplay always uses Direct. The optional Compare worker is separate.
        target_compile_definitions(armgt-daemon PRIVATE ARMGT_DIRECT_ONLY=1)
        target_link_libraries(armgt-daemon PRIVATE armgt_metal_backend)
    endif()
endif()

if(ARMGT_BUILD_COMPARE)
    add_subdirectory(compare)
endif()

if(ARMGT_BUILD_TESTS)
    add_subdirectory(tests)
endif()
