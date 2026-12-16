"""Local cache validation and copying. No application or release packaging."""
from __future__ import annotations
import hashlib, re, shutil, subprocess
from pathlib import Path

def run(*cmd: str, capture: bool = False, quiet: bool = False) -> str:
    result = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.DEVNULL if quiet else None)
    return result.stdout if capture else ""


def is_macho(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe")
    except OSError:
        return False


def copy_tree(src: Path, dst: Path) -> None:
    # Development stages often share image files via links. cp -cR would
    # otherwise embed those links and leave the app tied to the build volume.
    src = src.resolve(strict=True)
    # APFS clones when source and destination share a volume; a plain copy otherwise.
    dst.parent.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["/bin/cp", "-c", "-R", str(src), str(dst)], stderr=subprocess.DEVNULL).returncode != 0:
        shutil.copytree(src, dst, symlinks=True) if src.is_dir() else shutil.copy2(src, dst)


def package_shader_seed(cache: Path, dest: Path) -> int:
    """Include just known Metal inputs. Never walk or clone the full user cache."""
    records = {"armgt_msl_warm_v1.bin": b"M0WM", "armgt_spirv_msl_v1.bin": b"1LSM",
               "armgt_spirv_msl_v2.bin": b"2LSM"}
    sources = []
    for name, magic in records.items():
        path = cache / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size <= 4:
            continue
        with path.open("rb") as stream:
            if stream.read(4) != magic:
                raise ValueError(f"unrecognized shader seed format in {name}")
        sources.append(path)
    if not sources:
        raise ValueError("the shader seed needs a recorded warm list or a translated Metal stage cache")
    # Carry the ordered stage combinations only. Device-specific binary
    # archives and event profiles remain local to the machine that made them.
    catalog = cache / "armgt_raster_recipes_v1.bin"
    if not catalog.is_symlink() and catalog.is_file():
        length = catalog.stat().st_size - 40
        if not (0 < length <= 32768 * 192) or length % 192:
            raise ValueError("invalid shader pipeline catalog size")
        data = catalog.read_bytes()
        if (len(data) != length + 40 or data[:8] != b"AGTPSO01" or
                hashlib.sha256(data[40:]).digest() != data[8:40]):
            raise ValueError("invalid shader pipeline catalog checksum")
        sources.append(catalog)
    dest.mkdir(parents=True)
    for source in sources:
        copy_tree(source, dest / source.name)
    libraries = cache / "armgt_metallib_31_safe_v1"
    if libraries.is_symlink() or not libraries.is_dir():
        return 0
    files = [p for p in libraries.iterdir() if re.fullmatch(r"[a-f0-9]{64}\.metallib", p.name)
             and not p.is_symlink() and p.is_file() and 0 < p.stat().st_size <= 64 * 1024 * 1024]
    target = dest / libraries.name
    target.mkdir()
    # Clone in small batches to stay within ARG_MAX and avoid a process per shader.
    for start in range(0, len(files), 128):
        batch = files[start:start + 128]
        if subprocess.run(["/bin/cp", "-c", *batch, target], stderr=subprocess.DEVNULL).returncode:
            for path in batch:
                shutil.copyfile(path, target / path.name)
    return len(files)


def jit_files(stage: Path, override: Path | None) -> list[Path]:
    """Preflight read-only JIT libraries and their dispatch tables before replacing an app."""
    cache = override if override is not None else stage / "runtime/jit-cache"
    if override is None and not cache.exists() and not cache.is_symlink():
        return []
    if not cache.is_dir():
        raise ValueError(f"missing JIT cache directory: {cache}")
    stems = sorted({p.stem for p in cache.iterdir() if p.suffix in {".dylib", ".syms"}})
    if override is not None and not stems:
        raise ValueError(f"empty JIT cache: {cache}")
    files = []
    for stem in stems:
        lib, table = cache / f"{stem}.dylib", cache / f"{stem}.syms"
        if not lib.is_file() or not table.is_file():
            raise ValueError(f"incomplete JIT pair: {cache / stem}")
        if not is_macho(lib):
            raise ValueError(f"invalid JIT library: {lib}")
        entries = table.read_text(encoding="ascii").splitlines()
        if not entries or any(not re.fullmatch(r"_armgt_guest_[0-9a-f]{1,16}", s) for s in entries):
            raise ValueError(f"invalid JIT symbol table: {table}")
        exported = run("/usr/bin/nm", "-arch", "arm64", "-gjU", str(lib), capture=True)
        if sorted(entries) != sorted(s for s in exported.splitlines() if s.startswith("_armgt_guest_")):
            raise ValueError(f"JIT symbols do not match library: {lib}")
        files.extend((lib, table))
    return files


