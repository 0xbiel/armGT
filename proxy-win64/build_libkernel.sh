#!/usr/bin/env bash
set -euo pipefail

ARMGT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RYGT7_ROOT="${RYGT7_ROOT:-${HOME}/Developer/RyGT7}"
OUT_DIR="${ARMGT_ROOT}/build/proxy-win64"
PATCH_DIR="${OUT_DIR}/patched_libkernel"
CMAKE_DIR="${OUT_DIR}/libkernel-cmake"

MINGW_ROOT="${RYGT7_MINGW_ROOT:-${HOME}/Developer/rygt7-tools/gcc15-mingw}"
NID_PATCHER="${NID_PATCHER:-${HOME}/Developer/rygt7-tools/host/bin/nid_patcher}"
GCC15XX="${MINGW_ROOT}/bin/x86_64-w64-mingw32-g++"
OBJCOPY="${MINGW_ROOT}/bin/x86_64-w64-mingw32-objcopy"

mkdir -p "${PATCH_DIR}" "${CMAKE_DIR}"

echo "=== [1/4] Generating build-time patched DirectMemory copies ==="
python3 "${ARMGT_ROOT}/proxy-win64/patch_libkernel.py" "${RYGT7_ROOT}" "${PATCH_DIR}"

echo "=== [2/4] Configuring isolated libc + libkernel build (GCC 15 MinGW DWARF unwind) ==="
# Write a tiny wrapper CMakeLists that builds ONLY libc (for unpatched implib + preserve-exports)
# and libkernel (with our patched DirectMemory.cpp + WindowsPhysicalBacking.hpp) without touching RyGT7.
echo "int main() { return 0; }" > "${PATCH_DIR}/dummy.cpp"
cat > "${CMAKE_DIR}/CMakeLists.txt" << EOF
cmake_minimum_required(VERSION 3.25)
project(armgt_libkernel LANGUAGES C CXX ASM)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
add_compile_options(-fno-asynchronous-unwind-tables)
function(add_test_executable name)
    add_executable(\${name} EXCLUDE_FROM_ALL "${PATCH_DIR}/dummy.cpp")
endfunction()
function(configure_windows_unwind)
endfunction()
function(add_test)
endfunction()
function(set_tests_properties)
endfunction()

set(LIBS_ROOT "${RYGT7_ROOT}/core/libs")
set(LIBS_INCLUDE_DIR "\${LIBS_ROOT}")

# 1. Build unpatched libc.prx + liblibc.a (exact RyGT7 sources)
add_library(libc SHARED)
add_subdirectory("\${LIBS_ROOT}/prx/libc" "\${CMAKE_CURRENT_BINARY_DIR}/libc")
target_include_directories(libc PRIVATE "\${LIBS_ROOT}")
set_target_properties(libc PROPERTIES
    PREFIX ""
    SUFFIX .prx
    RUNTIME_OUTPUT_DIRECTORY "\${CMAKE_CURRENT_BINARY_DIR}/unpatched"
    LIBRARY_OUTPUT_DIRECTORY "\${CMAKE_CURRENT_BINARY_DIR}/unpatched"
    ARCHIVE_OUTPUT_DIRECTORY "\${CMAKE_CURRENT_BINARY_DIR}/implib"
)

# 2. Build armgt-patched libkernel.prx
set(LK "\${LIBS_ROOT}/prx/libkernel")
add_library(libkernel SHARED
    \${LK}/Unimplemented.cpp
    \${LK}/GeneratedImportTraps.cpp
    \${LK}/Apr/src/Apr.cpp
    \${LK}/Equeue/Equeue.cpp
    \${LK}/Equeue/src/EventAccessors.cpp
    \${LK}/Equeue/src/HostBridge.cpp
    \${LK}/File/src/DirectoryDescriptor.cpp
    \${LK}/File/src/NativeStat.cpp
    \${LK}/File/src/Open.cpp
    \${LK}/File/src/Stdio.cpp
    \${LK}/Semaphore/src/Semaphore.cpp
    \${LK}/DirectMemory/Export.cpp
    "${PATCH_DIR}/DirectMemory.cpp"
    \${LK}/DirectMemory/PosixMemory.cpp
    \${LK}/DirectMemory/MemoryPool.cpp
    \${LK}/DirectMemory/MemoryPoolExport.cpp
    \${LK}/Pthread/src/Mutex.cpp
    \${LK}/Pthread/src/Cond.cpp
    \${LK}/Pthread/src/Attr.cpp
    \${LK}/Pthread/src/Thread.cpp
    \${LK}/Pthread/src/Tsd.cpp
    \${LK}/Pthread/src/Rwlock.cpp
    \${LK}/Pthread/src/Sem.cpp
    \${LK}/Pthread/Posix/Attr.cpp
    \${LK}/Pthread/Posix/Barrier.cpp
    \${LK}/Pthread/Posix/Cond.cpp
    \${LK}/Pthread/Posix/Mutex.cpp
    \${LK}/Pthread/Posix/Rwlock.cpp
    \${LK}/Pthread/Posix/Thread.cpp
    \${LK}/Pthread/Posix/Once.cpp
    \${LK}/Pthread/Posix/Tsd.cpp
    \${LK}/Pthread/Posix/Sem.cpp
    \${LK}/Socket/src/Socket.cpp
    \${LK}/Socket/src/Udp.cpp
    \${LK}/Socket/src/AddressConversion.cpp
    \${LK}/EventFlag/src/EventFlag.cpp
    \${LK}/Module/src/Module.cpp
    \${LK}/Module/src/DynamicLoader.cpp
    \${LIBS_ROOT}/nid/src/NidCompute.cpp
    \${LIBS_ROOT}/nid/src/Sha1.cpp
    \${LK}/Aio/src/Aio.cpp
    \${LK}/System/src/Coredump.cpp
    \${LK}/System/src/Exception.cpp
    \${LK}/System/src/Sanitizer.cpp
    \${LK}/System/src/Rtld.cpp
    \${LK}/System/src/Process.cpp
    \${LK}/System/src/SystemConfiguration.cpp
    \${LK}/System/src/Signals.cpp
    \${LK}/System/src/Notification.cpp
    \${LK}/Time/Time.cpp
    \${LK}/Time/TimedWait.cpp
    \${LK}/AppMetadata/src/AppMetadata.cpp
    \${LK}/AppMetadata/src/ParamJsonParser.cpp
)
target_include_directories(libkernel PRIVATE "${PATCH_DIR}" "\${LIBS_ROOT}" "\${LIBS_ROOT}/nid/include")
target_link_libraries(libkernel PRIVATE libc ws2_32)
target_compile_definitions(libkernel PRIVATE _WIN32_WINNT=0x0602)
set_target_properties(libkernel PROPERTIES
    PREFIX ""
    SUFFIX .prx
    RUNTIME_OUTPUT_DIRECTORY "\${CMAKE_CURRENT_BINARY_DIR}/unpatched"
    LIBRARY_OUTPUT_DIRECTORY "\${CMAKE_CURRENT_BINARY_DIR}/unpatched"
    ARCHIVE_OUTPUT_DIRECTORY "\${CMAKE_CURRENT_BINARY_DIR}/implib"
)
EOF

RYGT7_MINGW_ROOT="${MINGW_ROOT}" cmake -S "${CMAKE_DIR}" -B "${CMAKE_DIR}/build" \
    -DCMAKE_TOOLCHAIN_FILE="${RYGT7_ROOT}/cmake/toolchains/mingw-x86_64-runtime.cmake" \
    -DCMAKE_BUILD_TYPE=Release

echo "=== [3/4] Compiling isolated libc + armGT libkernel.prx ==="
cmake --build "${CMAKE_DIR}/build" --target libkernel -j8

echo "=== [4/4] Renaming .eh_frame -> .ehfram and patching NIDs ==="
cp "${CMAKE_DIR}/build/unpatched/libkernel.prx" "${OUT_DIR}/libkernel.prx"
"${OBJCOPY}" --rename-section .eh_frame=.ehfram "${OUT_DIR}/libkernel.prx"
"${NID_PATCHER}" libkernel --preserve-exports "${CMAKE_DIR}/build/unpatched/libc.prx" "${OUT_DIR}/libkernel.prx"

ls -lh "${OUT_DIR}/libkernel.prx"
echo "=== Built isolated Win64 libkernel.prx successfully! ==="
