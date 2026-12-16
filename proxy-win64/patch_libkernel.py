#!/usr/bin/env python3
"""Creates build-time patched copies of RyGT7's WindowsPhysicalBacking.hpp and DirectMemory.cpp
inside armGT's build directory (leaving RyGT7 completely untouched) so DirectMemory and
FlexibleMemory file backings are reported 1:1 to armGT's Win64 libSceVideoOut.prx proxy."""

import pathlib
import sys


def patch_windows_physical_backing(src_text: str) -> str:
    # 1. Add PathUtf8() getter after Handle()
    old_handle = "    HANDLE Handle() const { return section.value; }\n"
    assert old_handle in src_text, "Handle() not found in WindowsPhysicalBacking.hpp"
    new_handle = (
        "    HANDLE Handle() const { return section.value; }\n"
        "    const std::string& PathUtf8() const { return pathUtf8; }\n"
    )
    src_text = src_text.replace(old_handle, new_handle, 1)

    # 2. Record UTF-8 path when CreateFileW succeeds
    old_ret = "            if (file.value != INVALID_HANDLE_VALUE) return;\n"
    assert old_ret in src_text, "CreateFileW return not found in WindowsPhysicalBacking.hpp"
    new_ret = (
        "            if (file.value != INVALID_HANDLE_VALUE) {\n"
        "                const int needed = WideCharToMultiByte(CP_UTF8, 0, path.c_str(),\n"
        "                    static_cast<int>(path.size()), nullptr, 0, nullptr, nullptr);\n"
        "                if (needed > 0) {\n"
        "                    pathUtf8.resize(static_cast<std::size_t>(needed));\n"
        "                    WideCharToMultiByte(CP_UTF8, 0, path.c_str(),\n"
        "                        static_cast<int>(path.size()), pathUtf8.data(), needed, nullptr, nullptr);\n"
        "                }\n"
        "                return;\n"
        "            }\n"
    )
    src_text = src_text.replace(old_ret, new_ret, 1)

    # 3. Add pathUtf8 member
    old_members = "    UniqueHandle file;\n    UniqueHandle section;\n"
    assert old_members in src_text, "members not found in WindowsPhysicalBacking.hpp"
    new_members = "    std::string pathUtf8;\n    UniqueHandle file;\n    UniqueHandle section;\n"
    src_text = src_text.replace(old_members, new_members, 1)
    return src_text


def patch_direct_memory(src_text: str) -> str:
    # 1. Declare NotifyRendererBacking right before PhysicalBacking
    anchor_pb = "class PhysicalBacking {\n"
    assert anchor_pb in src_text, "PhysicalBacking not found in DirectMemory.cpp"
    helper = """#ifdef _WIN32
static bool ArmGtAnonBackingEnabled() {
    static const bool enabled =
        std::getenv("ARMGT_SHM_PATH") != nullptr &&
        std::getenv("RYGT_DIRECT_MEMORY_BACKING_DIR") != nullptr;
    return enabled;
}

static void NotifyRendererBacking(std::uintptr_t address, std::size_t bytes,
                                  std::uint64_t fileOffset, int nativeProt,
                                  const std::string& winPathUtf8) {
    if (address == 0 || bytes == 0 || winPathUtf8.empty()) return;
    using MapBackingFn = void (*)(std::uint64_t, std::uint64_t, std::uint64_t, std::uint32_t, const char*);
    static HMODULE renderer = nullptr;
    if (renderer == nullptr) renderer = GetModuleHandleA("libSceVideoOut.prx");
    if (renderer == nullptr) return;
    if (const auto fn = reinterpret_cast<MapBackingFn>(
            reinterpret_cast<void*>(GetProcAddress(renderer, "RytyGpuMapBacking")))) {
        fn(static_cast<std::uint64_t>(address), static_cast<std::uint64_t>(bytes),
           fileOffset, static_cast<std::uint32_t>(nativeProt), winPathUtf8.c_str());
    }
}
#endif

"""
    src_text = src_text.replace(anchor_pb, helper + anchor_pb, 1)

    # 2. Add PathUtf8() to PhysicalBacking and call NotifyRendererBacking in PhysicalBacking::Map
    old_map = (
        "    void Map(std::uintptr_t address, std::size_t bytes, std::uint64_t offset, int protection) const {\n"
        "#ifdef _WIN32\n"
        "        GuestArena::GuestArenaMap_nid_postfix(reinterpret_cast<void*>(address), bytes, section.Handle(), offset, WinProtFromPosix(protection));\n"
        "#else\n"
    )
    assert old_map in src_text, "PhysicalBacking::Map not found in DirectMemory.cpp"
    new_map = (
        "#ifdef _WIN32\n"
        "    const std::string& PathUtf8() const { return section.PathUtf8(); }\n"
        "#endif\n"
        "    void Map(std::uintptr_t address, std::size_t bytes, std::uint64_t offset, int protection) const {\n"
        "#ifdef _WIN32\n"
        "        GuestArena::GuestArenaMap_nid_postfix(reinterpret_cast<void*>(address), bytes, section.Handle(), offset, WinProtFromPosix(protection));\n"
        "        NotifyRendererBacking(address, bytes, offset, protection, section.PathUtf8());\n"
        "#else\n"
    )
    src_text = src_text.replace(old_map, new_map, 1)

    # 3. Back DoMapAnon with PhysicalBacking when ARMGT_SHM_PATH is set
    old_anon = (
        "    void* mapped = MapAligned(*addr, len, LinuxProtFromSce(prot), flags, PS5_PAGE_SIZE);\n"
        "    try {\n"
        "        mutation.Add(mapped, len, (prot & 3) != 0, (prot & 2) != 0);\n"
        "    } catch (...) {\n"
        "        Unmap(mapped, len);\n"
        "        throw;\n"
        "    }\n"
    )
    assert old_anon in src_text, "DoMapAnon MapAligned block not found in DirectMemory.cpp"
    new_anon = """#ifdef _WIN32
    void* mapped = nullptr;
    const int nativeProt = LinuxProtFromSce(prot);
    if (ArmGtAnonBackingEnabled()) {
        mapped = MapAligned(*addr, len, PROT_NONE, flags, PS5_PAGE_SIZE);
        try {
            if (KernelArena::Get().Contains(mapped, len)) {
                auto backing = std::make_shared<PhysicalBacking>(len, 0);
                const auto mappedAddr = reinterpret_cast<std::uintptr_t>(mapped);
                backing->Map(mappedAddr, len, 0, nativeProt);
                {
                    std::lock_guard lock(g_directLock);
                    EraseMappings(mappedAddr, mappedAddr + len);
                    g_directMappings.emplace(mappedAddr, DirectMapping{mappedAddr + len, 0, 0, backing});
                }
            } else if (nativeProt != PROT_NONE) {
                DWORD oldProt = 0;
                VirtualProtect(mapped, len, WinProtFromPosix(nativeProt), &oldProt);
            }
            mutation.Add(mapped, len, (prot & 3) != 0, (prot & 2) != 0);
        } catch (...) {
            std::lock_guard lock(g_directLock);
            EraseMappings(reinterpret_cast<std::uintptr_t>(mapped), reinterpret_cast<std::uintptr_t>(mapped) + len);
            Unmap(mapped, len);
            throw;
        }
    } else {
        mapped = MapAligned(*addr, len, nativeProt, flags, PS5_PAGE_SIZE);
        try {
            mutation.Add(mapped, len, (prot & 3) != 0, (prot & 2) != 0);
        } catch (...) {
            Unmap(mapped, len);
            throw;
        }
    }
#else
    void* mapped = MapAligned(*addr, len, LinuxProtFromSce(prot), flags, PS5_PAGE_SIZE);
    try {
        mutation.Add(mapped, len, (prot & 3) != 0, (prot & 2) != 0);
    } catch (...) {
        Unmap(mapped, len);
        throw;
    }
#endif
"""
    src_text = src_text.replace(old_anon, new_anon, 1)

    # 4. Also back RemapFixedIntoRegistered anonymous remaps when ARMGT_SHM_PATH is set
    old_remap = (
        "#ifdef _WIN32\n"
        "            GuestArena::GuestArenaReset_nid_postfix(addr, len);\n"
        "            if (nativeProtection != PROT_NONE) CommitArenaRange(addr, len, WinProtFromPosix(nativeProtection));\n"
        "#else\n"
    )
    assert old_remap in src_text, "RemapFixedIntoRegistered _WIN32 block not found"
    new_remap = """#ifdef _WIN32
            GuestArena::GuestArenaReset_nid_postfix(addr, len);
            if (ArmGtAnonBackingEnabled() && KernelArena::Get().Contains(addr, len)) {
                auto backing = std::make_shared<PhysicalBacking>(len, 0);
                backing->Map(address, len, 0, nativeProtection);
                g_directMappings.emplace(address, DirectMapping{address + len, 0, 0, backing});
            } else if (nativeProtection != PROT_NONE) {
                CommitArenaRange(addr, len, WinProtFromPosix(nativeProtection));
            }
#else
"""
    src_text = src_text.replace(old_remap, new_remap, 1)

    # 5. Export ArmGtAllocSharedBacking_nid_no_patch for libSceVideoOut.prx scratch + VO-label page
    scratch_export = """
#ifdef _WIN32
namespace {
std::mutex g_armgtScratchLock;
std::vector<std::shared_ptr<PhysicalBacking>> g_armgtScratchBackings;
}

extern "C" int ArmGtAllocSharedBacking_nid_no_patch(
    std::size_t bytes, void** outVa, char* outWinPath, std::size_t pathCap) {
    if (!outVa || !outWinPath || pathCap == 0 || bytes == 0) return -1;
    try {
        const std::size_t alignedBytes = (bytes + PS5_PAGE_SIZE - 1) & ~(PS5_PAGE_SIZE - 1);
        auto backing = std::make_shared<PhysicalBacking>(alignedBytes, 0);
        void* ptr = KernelArena::Get().Allocate(alignedBytes, PS5_PAGE_SIZE);
        if (!ptr) return -2;
        GuestArena::GuestArenaMap_nid_postfix(ptr, alignedBytes, backing->Handle(), 0, PAGE_READWRITE);
        const auto& path = backing->PathUtf8();
        if (path.empty() || path.size() + 1 > pathCap) return -3;
        std::memcpy(outWinPath, path.c_str(), path.size() + 1);
        *outVa = ptr;
        {
            std::lock_guard lock(g_armgtScratchLock);
            g_armgtScratchBackings.push_back(std::move(backing));
        }
        return 0;
    } catch (...) {
        return -4;
    }
}
#endif
"""
    # Wait: PhysicalBacking doesn't expose Handle() directly yet; add Handle() getter to PhysicalBacking!
    old_path_getter = "    const std::string& PathUtf8() const { return section.PathUtf8(); }\n"
    new_path_getter = (
        "    const std::string& PathUtf8() const { return section.PathUtf8(); }\n"
        "    HANDLE Handle() const { return section.Handle(); }\n"
    )
    src_text = src_text.replace(old_path_getter, new_path_getter, 1)
    src_text += scratch_export
    return src_text


def main():
    rygt7_root = pathlib.Path(sys.argv[1])
    out_dir = pathlib.Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    dm_dir = rygt7_root / "core/libs/prx/libkernel/DirectMemory"
    wpb = (dm_dir / "WindowsPhysicalBacking.hpp").read_text(encoding="utf-8")
    dm = (dm_dir / "DirectMemory.cpp").read_text(encoding="utf-8")

    (out_dir / "WindowsPhysicalBacking.hpp").write_text(
        patch_windows_physical_backing(wpb), encoding="utf-8"
    )
    (out_dir / "DirectMemory.cpp").write_text(
        patch_direct_memory(dm), encoding="utf-8"
    )
    print(f"Patched WindowsPhysicalBacking.hpp and DirectMemory.cpp into {out_dir}")


if __name__ == "__main__":
    main()
