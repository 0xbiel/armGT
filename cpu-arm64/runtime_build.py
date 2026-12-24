"""Build the stage runtime or the game-independent launcher update archive."""
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RUNTIME_SOURCES = ("aot_startup.cpp", "native_direct_memory.cpp", "native_sync.cpp", "aot_threads.cpp",
                   "aot_semaphore.cpp", "aot_services.cpp", "aot_service_kernel.cpp",
                   "aot_service_equeue.cpp", "aot_service_system.cpp", "aot_service_io.cpp",
                   "aot_service_fiber.cpp", "aot_service_wheel.cpp", "aot_service_online_save.cpp")


def _dep_is_fresh(obj_path: Path, dep_path: Path, src_path: Path, flags_path: Path, flags_text: str) -> bool:
    if not obj_path.is_file() or not dep_path.is_file() or not flags_path.is_file():
        return False
    if flags_path.read_text() != flags_text:
        return False
    obj_mtime = obj_path.stat().st_mtime
    if src_path.stat().st_mtime > obj_mtime:
        return False
    # Parse Make-style .d depfile emitted by clang -MMD -MF.
    raw = dep_path.read_text().replace("\\\n", " ")
    _, _, rhs = raw.partition(":")
    for token in rhs.split():
        p = Path(token)
        if not p.is_file() or p.stat().st_mtime > obj_mtime:
            return False
    return True


def build_runtime_dylib(runtime_dir: Path, dylib_path: Path, jobs: int | None = None, *, archive_only=False):
    """Incrementally compile the native runtime sources in parallel and link libarmgt_runtime.dylib."""
    here = Path(__file__).resolve().parent
    repo_root = here.parent
    shadgt_root = Path(os.environ.get("ARMGT_SHADGT_DIR", "external/shadGT"))
    obj_dir = runtime_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    clang = subprocess.check_output(["xcrun", "--find", "clang++"], text=True).strip()
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    base_flags = [
        "-std=c++20", "-O2", "-arch", "arm64", "-fPIC",
        "-isysroot", sdk,
        "-I", str(here),
        "-I", str(repo_root / "protocol/include"),
        "-I", str(repo_root / "client/include"),
    ]
    if (shadgt_root / "externals/stb").is_dir():
        base_flags.extend(["-I", str(shadgt_root / "externals/stb")])
    shadgt_flags = [
        "-std=c++23", "-O2", "-arch", "arm64", "-fPIC",
        "-isysroot", sdk,
        "-DFMT_HEADER_ONLY=1", "-DRYTY_GPU=1",
        "-Wno-deprecated-declarations", "-Wno-unused-parameter",
        "-Wno-unused-variable", "-Wno-missing-field-initializers",
        "-Wno-ignored-attributes",
        "-I", str(here / "shadgt_compat"),
        "-I", str(repo_root / "proxy-win64/include_override"),
        "-I", str(here),
        "-I", str(repo_root / "protocol/include"),
        "-I", str(repo_root / "client/include"),
        "-I", str(shadgt_root / "src"),
        "-I", str(shadgt_root),
        "-I", str(shadgt_root / "externals/fmt/include"),
        "-I", str(shadgt_root / "externals/magic_enum/include"),
    ]

    compile_items: list[tuple[Path, list[str]]] = [
        (here / name, base_flags) for name in RUNTIME_SOURCES
    ]
    compile_items.append((repo_root / "client/src/client.cpp", base_flags))
    if (shadgt_root / "src/core/libraries/gnmdriver/gnmdriver.cpp").is_file():
        compile_items.append((here / "aot_service_graphics.cpp", shadgt_flags))
        compile_items.append((shadgt_root / "src/core/libraries/gnmdriver/gnmdriver.cpp", shadgt_flags))
        compile_items.append((shadgt_root / "src/core/libraries/videoout/video_out.cpp", shadgt_flags))

    ft_inc = Path("/opt/homebrew/include/freetype2")
    ft_lib = Path("/opt/homebrew/lib/libfreetype.dylib")
    extra_link_flags: list[str] = []
    if (
        ft_inc.is_dir()
        and ft_lib.is_file()
        and (shadgt_root / "src/core/libraries/font/font.cpp").is_file()
    ):
        font_flags = [*shadgt_flags, "-I", str(ft_inc)]
        compile_items.append((here / "aot_service_font.cpp", font_flags))
        compile_items.append((shadgt_root / "src/core/libraries/font/font.cpp", font_flags))
        compile_items.append((shadgt_root / "src/core/libraries/font/font_internal.cpp", font_flags))
        compile_items.append((shadgt_root / "src/core/libraries/font/fontft.cpp", font_flags))
        compile_items.append((shadgt_root / "src/core/libraries/font/fontft_internal.cpp", font_flags))
        gen_fonts_dir = repo_root / "local/generated_fonts"
        if not archive_only and (gen_fonts_dir / "imgui_fonts/notosans_regular.ttf.g.cpp").is_file():
            font_data_flags = ["-std=c++20", "-O2", "-arch", "arm64", "-fPIC", "-isysroot", sdk,
                               "-I", str(gen_fonts_dir),
                               "-I", str(shadgt_root / "src/imgui/renderer")]
            compile_items.append((shadgt_root / "src/imgui/renderer/font_data.cpp", font_data_flags))
        extra_link_flags.extend(["-L/opt/homebrew/lib", "-lfreetype", "-Wl,-rpath,/opt/homebrew/lib"])

    if archive_only:
        if not extra_link_flags or not any(src.name == "gnmdriver.cpp" for src, _ in compile_items):
            raise RuntimeError("Runtime updates require shadGT graphics, font sources and Homebrew FreeType")
        for flags in (base_flags, shadgt_flags):
            flags.extend(["-mmacosx-version-min=14.4", f"-ffile-prefix-map={repo_root}=.",
                          f"-ffile-prefix-map={shadgt_root}=shadGT"])

    def compile_one(item: tuple[Path, list[str]]):
        src, flags = item
        flags_text = "\n".join([clang, *flags]) + "\n"
        stem = src.stem
        obj = obj_dir / f"{stem}.o"
        dep = obj_dir / f"{stem}.d"
        flg = obj_dir / f"{stem}.flags"
        if _dep_is_fresh(obj, dep, src, flg, flags_text):
            return obj, False
        tmp_obj = obj.with_suffix(".o.tmp")
        subprocess.run(
            [clang, *flags, "-MMD", "-MF", str(dep), "-c", str(src), "-o", str(tmp_obj)],
            check=True,
        )
        os.replace(tmp_obj, obj)
        flg.write_text(flags_text)
        return obj, True

    max_workers = jobs or min(len(compile_items), os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(compile_one, compile_items))
    objs = [obj for obj, _ in results]
    rebuilt = sum(1 for _, did in results if did)
    if archive_only:
        # Never ship stage objects or font data. Only archive the explicit source list above.
        subprocess.run(["xcrun", "libtool", "-static", "-D", "-o", str(dylib_path), *map(str, objs)], check=True)
        return rebuilt
    if rebuilt == 0 and dylib_path.is_file():
        return rebuilt
    tmp_dylib = dylib_path.with_suffix(".dylib.tmp")
    subprocess.run(
        [clang, "-arch", "arm64", "-isysroot", sdk, "-dynamiclib",
         "-install_name", "@executable_path/runtime/libarmgt_runtime.dylib",
         *map(str, objs), "-lz", "-framework", "AudioToolbox", "-framework", "CoreAudio", "-framework", "IOKit", "-framework", "CoreFoundation",
         *extra_link_flags, "-o", str(tmp_dylib)],
        check=True,
    )
    os.replace(tmp_dylib, dylib_path)
    return rebuilt


if __name__ == "__main__":
    import sys
    build_runtime_dylib(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), archive_only=True)
