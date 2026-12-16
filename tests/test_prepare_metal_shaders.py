"""Exercise the actual headless preparation executable and a fresh user cache."""

import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import signal
import struct
import subprocess
import sys
import tempfile

DAEMON = sys.argv[1]
WARM = "armgt_msl_warm_v1.bin"
FOLDER = "armgt_metallib_31_safe_v1"
SOURCE = b"#include <metal_stdlib>\nusing namespace metal;\nkernel void prep(device uint* a [[buffer(0)]]) { a[0]=1; }\n"


def fnv(first, second, value, prime):
    for byte in first + b"\xff" + second:
        value = ((value ^ byte) * prime) & ((1 << 64) - 1)
    return value


def warm(source=SOURCE, entry=b"prep"):
    h1 = fnv(entry, source, 14695981039346656037, 1099511628211)
    h2 = fnv(source, entry, 0x9E3779B97F4A7C15, 0x100000001B3 ^ 0x5BD1E995)
    return struct.pack("<QQII", h1, h2, len(entry), len(source)) + entry + source


def stage(source, kind=3, flags=0):
    return struct.pack("<QQIIIIIIB", 1, 2, 3, kind << 24, 4, len(source), 1, 0, flags) + b"prep" + source + bytes(28)


def run(cache, *args, status=0):
    p = subprocess.run([DAEMON, "--prepare-shaders", "--user-dir", cache, *args],
                       text=True, capture_output=True, timeout=30)
    assert p.returncode == status, (p.returncode, p.stdout, p.stderr[-300:])
    records = [json.loads(line) for line in p.stdout.splitlines()]
    assert records
    for entry in records:
        assert 0 <= entry["compiled"] <= entry["ready"] <= entry["total"]
        assert 0 <= entry["failed"] <= entry["total"] - entry["ready"]
        assert 0 <= entry["pipelines_ready"] <= entry["pipelines_total"]
        assert 0 <= entry["pipelines_skipped"] <= entry["pipelines_total"] - entry["pipelines_ready"]
        assert "message" in entry
    assert "kernel void" not in p.stdout + p.stderr
    return records[-1]


def path(cache, source=SOURCE):
    return cache / FOLDER / (hashlib.sha256(source).hexdigest() + ".metallib")


def test(root):
    cache = root / "shader cache"
    assert run(cache, status=2)["state"] == "error"
    assert not cache.exists()
    cache.mkdir()
    # Corrupted hash, malformed packed length, metadata and truncated final
    # records should not obscure valid records or cause unbounded allocations.
    bad = warm(SOURCE + b" ")[:-1] + b"!"
    (cache / WARM).write_bytes(b"M0WM" + bad)
    assert run(cache, status=2)["total"] == 0
    (cache / WARM).write_bytes(b"M0WM" + bad + warm() * 2 + b"truncated")
    src2 = SOURCE.replace(b"=1", b"=2")
    saved = (struct.pack("<I", 0x4D534C32) + stage(b"metadata", 9) +
             stage(b"obsolete domain with dynamic SIMD width", 7) + stage(SOURCE) + stage(src2))
    (cache / "armgt_spirv_msl_v2.bin").write_bytes(saved + stage(bytes(100), flags=4))
    if subprocess.run(["/usr/bin/xcode-select", "-p"], capture_output=True).returncode or \
       subprocess.run(["/usr/bin/xcrun", "--find", "metal"], capture_output=True).returncode:
        assert run(cache, status=3)["state"] == "limited"
        return
    result = run(cache)
    assert result["total"] == result["ready"] == result["compiled"] == 2, result
    assert result["state"] == "complete" and "Damaged" in result["message"]
    assert path(cache).stat().st_size and path(cache, src2).stat().st_size
    mtime = path(cache).stat().st_mtime_ns
    replay = run(cache)
    assert replay["compiled"] == 0 and replay["ready"] == 2
    assert path(cache).stat().st_mtime_ns == mtime
    fresh = root / "fresh"
    # No warm list at all, just stage records and the prebuilt seed.
    (cache / WARM).unlink()
    spec = importlib.util.spec_from_file_location("pkg", Path(__file__).resolve().parents[1] / "scripts/cache_files.py")
    pkg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pkg)
    (cache / "unrelated.bin").write_bytes(b"untouched")
    (cache / FOLDER / ("a" * 64 + ".metallib")).symlink_to(cache / "unrelated.bin")
    seed = root / "port/seed/shaders"
    assert pkg.package_shader_seed(cache, seed) == 2
    assert {p.name for p in seed.iterdir()} == {FOLDER, "armgt_spirv_msl_v2.bin"}
    assert len(list((seed / FOLDER).iterdir())) == 2
    installed = run(fresh, "--shader-seed", seed / WARM)
    assert installed["ready"] == 2 and installed["compiled"] == 0, installed
    assert path(fresh).read_bytes() == path(cache).read_bytes()
    assert not (fresh / WARM).exists()
    stages = "armgt_spirv_msl_v2.bin"
    assert not (fresh / stages).exists()  # The malformed packed record prevents seeding the stage store.
    (seed / stages).write_bytes(saved)
    installed = run(fresh, "--shader-seed", seed / WARM)
    assert (fresh / stages).read_bytes() == saved and not (fresh / stages).samefile(seed / stages)
    assert installed["ready"] == 2 and installed["compiled"] == 0
    (fresh / stages).write_bytes(saved + stage(SOURCE))
    run(fresh, "--shader-seed", seed / WARM)
    assert (fresh / stages).read_bytes() == saved + stage(SOURCE)
    # A recorded recipe without the corresponding stage should be imported
    # and skipped, without truncating the user's stage store or blocking play.
    catalog = "armgt_raster_recipes_v1.bin"
    payload = bytes(192)
    data = b"AGTPSO01" + hashlib.sha256(payload).digest() + payload
    (cache / catalog).write_bytes(data[:-1] + b"X")
    try:
        pkg.package_shader_seed(cache, root / "bad-seed")
        raise AssertionError("corrupt pipeline catalog was packaged")
    except ValueError as exc:
        assert "checksum" in str(exc)
    (cache / catalog).write_bytes(data)
    (cache / "armgt-race-v1.metalarc").write_bytes(b"device-specific")
    pack = root / "pipeline-seed"
    assert pkg.package_shader_seed(cache, pack) == 2
    assert (pack / catalog).read_bytes() == data and not (pack / "armgt-race-v1.metalarc").exists()
    (pack / stages).write_bytes(saved)
    (fresh / stages).write_bytes(saved + b"torn")
    for _ in range(2):
        state = run(fresh, "--shader-seed", pack / WARM)
        assert state["pipelines_total"] == state["pipelines_skipped"] == 1
        assert not state["pipelines_ready"] and (fresh / stages).read_bytes() == saved + b"torn"
        assert (fresh / catalog).read_bytes() == data
    (fresh / stages).unlink()
    (fresh / WARM).write_bytes(b"M0WM" + warm(SOURCE, b"wrong_entry"))
    wrong = run(fresh, status=3)
    assert wrong["failed"] == 1 and wrong["ready"] == 0
    path(fresh).unlink()
    marker = root / "untouched"
    marker.write_bytes(b"untouched")
    path(fresh).symlink_to(marker)
    (fresh / WARM).write_bytes(b"M0WM" + warm())
    assert run(fresh, status=3)["failed"] == 1
    assert marker.read_bytes() == b"untouched" and path(fresh).is_symlink()
    assert not list((fresh / FOLDER).glob(".prepare.*"))

    resume = root / "resume"
    resume.mkdir()
    (resume / WARM).write_bytes(b"M0WM" + b"".join(warm(SOURCE + b"//" + str(i).encode()) for i in range(50)))
    with subprocess.Popen([DAEMON, "--prepare-shaders", "--user-dir", resume],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        assert json.loads(process.stdout.readline())["state"] == "scanning"
        assert json.loads(process.stdout.readline())["state"] == "preparing"
        process.send_signal(signal.SIGTERM)
        out, _ = process.communicate(timeout=10)
        assert process.returncode == 130 and json.loads(out.splitlines()[-1])["state"] == "cancelled"
    assert not list((resume / FOLDER).glob(".prepare.*"))


if __name__ == "__main__":
    if int(platform.mac_ver()[0].split(".")[0]) < 15:
        sys.exit(77)
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(tmp))
