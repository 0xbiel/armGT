cmake_minimum_required(VERSION 3.24)
project(armgt_native_translator LANGUAGES C)

if(NOT APPLE OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
    message(FATAL_ERROR "The armGT CPU translator requires an arm64 macOS host")
endif()

include(FetchContent)
set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
set(UNICORN_ARCH x86 CACHE STRING "" FORCE)
set(UNICORN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(UNICORN_INSTALL OFF CACHE BOOL "" FORCE)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/unicorn-vex.patch" patch_hash)
FetchContent_Declare(guest_unicorn
    URL https://files.pythonhosted.org/packages/source/u/unicorn/unicorn-2.1.4.tar.gz
    URL_HASH SHA256=00567a70e323f749b419cd86bee4f9115beab7ebba32194581c090cbb7c59cff
    SOURCE_DIR "${CMAKE_BINARY_DIR}/unicorn-${patch_hash}"
    SOURCE_SUBDIR src
    PATCH_COMMAND /usr/bin/patch -p1 -i "${CMAKE_CURRENT_SOURCE_DIR}/unicorn-vex.patch"
)
FetchContent_MakeAvailable(guest_unicorn)

target_include_directories(x86_64-softmmu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
