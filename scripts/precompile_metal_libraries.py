#!/usr/bin/env python3
"""Build local Metal 3.1 libraries from armGT's recorded shader sources."""

import argparse
import concurrent.futures
from collections import Counter, deque
import ctypes
import functools
import hashlib
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile


# Keep the layout in sync with MetalFunctionCache::AppendWarmList.
HEADER = struct.Struct("<QQII")
MAGIC = b"M0WM"
FOLDER = "armgt_metallib_31_safe_v1"
# V1 omits the trailing padding of StageRecordHeader in metal_tessellation_shader.cpp.
STAGE_HEADER = struct.Struct("<QQIIIIIIB")
STAGE_MAGIC = struct.pack("<I", 0x4D534C31)
PACKED_STAGE_MAGIC = struct.pack("<I", 0x4D534C32)
PACKED_SOURCE = 4
BLOCK_HEADER = struct.Struct("<I32s")
COMPRESSION_LZFSE = 0x801
STAGE_BINDING_BYTES = 28
COMPUTE_STAGE = 3  # kStageKindCompute in metal_tessellation_shader.cpp
TESS_METADATA = 9
LIBRARY_REQUEST = re.compile(
    r"^\[armgt-race-library\] start=(\d+) ns=(\d+) offline=([01]) sha256=([a-f0-9]{64})$"
)


def read_sources(stream):
    if stream.read(4) != MAGIC:
        raise ValueError("unrecognized armGT MSL warm list")
    while record := stream.read(HEADER.size):
        if len(record) != HEADER.size:
            raise ValueError("truncated MSL warm list header")
        _, _, entry_size, size = HEADER.unpack(record)
        if not (0 < entry_size <= 1024 and 0 < size <= 8 * 1024 * 1024):
            raise ValueError("invalid MSL warm list lengths")
        stream.read(entry_size)
        source = stream.read(size)
        if len(source) != size:
            raise ValueError("truncated MSL warm list source")
        yield source


@functools.lru_cache(maxsize=1)
def decode_buffer():
    decode = ctypes.CDLL("/usr/lib/libcompression.dylib").compression_decode_buffer
    decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                       ctypes.c_void_p, ctypes.c_int]
    decode.restype = ctypes.c_size_t
    return decode


def unpack_source(block):
    if len(block) <= BLOCK_HEADER.size:
        raise ValueError("truncated compressed stage source")
    size, digest = BLOCK_HEADER.unpack_from(block)
    if not len(block) < size <= 8 * 1024 * 1024:
        raise ValueError("invalid uncompressed stage length")
    output = ctypes.create_string_buffer(size + 1)
    data = block[BLOCK_HEADER.size:]
    decoded = decode_buffer()(output, len(output), data, len(data), None, COMPRESSION_LZFSE)
    source = output.raw[:size]
    if decoded != size or hashlib.sha256(source).digest() != digest:
        raise ValueError("damaged compressed stage source")
    return source


def stage_blocks(stream):
    magic = stream.read(4)
    if magic not in (STAGE_MAGIC, PACKED_STAGE_MAGIC):
        raise ValueError("unrecognized armGT SPIR-V to MSL cache")
    while record := stream.read(STAGE_HEADER.size):
        if len(record) != STAGE_HEADER.size:
            raise ValueError("truncated stage cache header")
        _, _, _, kind_extra, entry_size, size, bindings, _, flags = STAGE_HEADER.unpack(record)
        kind = kind_extra >> 24
        if not (1 <= kind <= TESS_METADATA and 0 < entry_size <= 1024 and
                0 < size <= 8 * 1024 * 1024 and bindings <= 512):
            raise ValueError("invalid stage cache record")
        stream.read(entry_size)
        offset = stream.tell()
        source = stream.read(size)
        binding_size = bindings * STAGE_BINDING_BYTES
        if len(source) != size or len(stream.read(binding_size)) != binding_size:
            raise ValueError("truncated stage cache record")
        if flags & PACKED_SOURCE and magic != PACKED_STAGE_MAGIC:
            raise ValueError("unexpected compression in V1 stage cache")
        if kind != TESS_METADATA:
            yield kind, offset, source, bool(flags & PACKED_SOURCE)


def read_stage_sources(stream, *, compute_only=False):
    for kind, _, block, packed in stage_blocks(stream):
        if not compute_only or kind == COMPUTE_STAGE:
            yield unpack_source(block) if packed else block


def cached_sources(cache, include_stages, *, compute_only=False):
    warm = cache / "armgt_msl_warm_v1.bin"
    # The recent list lacks stage tags. Only the stage cache distinguishes
    # guest compute shaders from geometry and tessellation kernels.
    if not compute_only and (warm.exists() or not include_stages):
        with warm.open("rb") as stream:
            yield from read_sources(stream)
    if include_stages or compute_only:
        stages = cache / "armgt_spirv_msl_v1.bin"
        if not stages.exists():
            stages = cache / "armgt_spirv_msl_v2.bin"
        with stages.open("rb") as stream:
            yield from read_stage_sources(stream, compute_only=compute_only)


def compile_one(source, output):
    # A running daemon must see a complete library or fall back to compiling from source.
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp)
        shader, library = path / "shader.metal", path / "shader.metallib"
        shader.write_bytes(source)
        result = subprocess.run(
            ["xcrun", "metal", "-w", "-std=metal3.1", "-fmetal-math-mode=safe",
             "-fmetal-math-fp32-functions=fast", "-mmacosx-version-min=14.0",
             "-o", library, shader],
            capture_output=True, check=False,
        )
        if result.returncode:
            # Compiler diagnostics can include game source. Identify the record by digest only.
            print(f"{output.name} failed with exit code {result.returncode}", file=sys.stderr)
            return False
        os.replace(library, output)
        return True


def build(sources, directory, jobs):
    pending, seen = set(), set()
    built = failed = reused = 0

    def collect(when):
        nonlocal pending, built, failed
        done, pending = concurrent.futures.wait(pending, return_when=when)
        for future in done:
            if future.result():
                built += 1
            else:
                failed += 1
            if (built + failed) % 100 == 0:
                print(f"Built {built}, failed {failed}, reused {reused}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for source in sources:
            output = directory / (hashlib.sha256(source).hexdigest() + ".metallib")
            if output in seen:
                continue
            seen.add(output)
            if output.is_file() and output.stat().st_size:
                reused += 1
                continue
            if len(pending) >= jobs * 2:
                collect(concurrent.futures.FIRST_COMPLETED)
            pending.add(pool.submit(compile_one, source, output))
        collect(concurrent.futures.ALL_COMPLETED)
    print(f"Built {built}, failed {failed}, reused {reused}. Libraries in {directory}")
    return int(bool(failed))


def race_weights(log):
    """Use one completed run. Library and phase timestamps share the renderer's steady clock."""
    phases, requests, finished = {}, [], False
    with log.open(errors="replace") as stream:
        for line in stream:
            if match := re.match(r"^\[armgt-race\] phase=(\w+) ns=(\d+)", line):
                phase, stamp = match.groups()
                if phase in phases:
                    raise ValueError(f"{log} includes more than one session")
                phases[phase] = int(stamp)
            elif match := LIBRARY_REQUEST.match(line):
                if len(requests) >= 8192:
                    raise ValueError(f"{log} exceeds the race trace limit")
                requests.append(match.groups())
            elif line.startswith("[armgt-race] complete "):
                finished = True
                break
    times = [phases.get(k, 0) for k in ("loading", "countdown", "racing", "complete")]
    load, countdown, go, end = times
    if not finished or not 0 < load < countdown < go < end or not requests:
        raise ValueError(f"{log} needs a completed run with --race-library-trace")
    weights = Counter()
    for start, ns, offline, digest in requests:
        at = int(start)
        if at >= end:
            continue
        # A previous success is still useful on another machine or a cold
        # driver. Do not rank it at a near-zero file-open time. Treat all
        # race sections equally, including those first reached on later laps.
        cost_ms = 35 if offline == "1" else max(35, int(ns) / 1e6)
        weights[digest] += cost_ms * (3 if at >= countdown else 2 if at >= load else 1)
    return weights


def session_weights(log):
    """Rank local library demand, independently of race profile boundaries."""
    weights = Counter()
    count = 0
    with log.open(errors="replace") as stream:
        for line in stream:
            if match := LIBRARY_REQUEST.match(line):
                count += 1
                if count > 8192:
                    raise ValueError(f"{log} exceeds the session trace limit")
                _, ns, offline, digest = match.groups()
                weights[digest] += 35 if offline == "1" else max(35, int(ns) / 1e6)
    if not weights:
        raise ValueError(f"{log} needs ARMGT_RACE_LIBRARY_TRACE=1")
    return weights


def ranked_stages(path, weights, *, warm_list=None):
    """Retain offsets only. A packed source's digest is rechecked on extraction."""
    index = {}
    compute = set()
    with path.open("rb") as stream:
        for kind, offset, block, packed in stage_blocks(stream):
            if packed:
                if len(block) <= BLOCK_HEADER.size:
                    raise ValueError("truncated compressed stage source")
                size, raw = BLOCK_HEADER.unpack_from(block)
                if not len(block) < size <= 8 * 1024 * 1024:
                    raise ValueError("invalid uncompressed stage length")
                digest = raw.hex()
            else:
                size, digest = len(block), hashlib.sha256(block).hexdigest()
            # WarmComputePipelinesAsync loads these libraries directly. A
            # successful warmup bypasses the normal library request trace.
            if kind == COMPUTE_STAGE:
                compute.add(digest)
            if digest in weights or digest in compute:
                index[digest] = (offset, len(block), packed, size, path)
    if warm_list and warm_list.is_file() and weights.keys() - index.keys():
        # A few generated functions are cached after final translation only.
        # Store file offsets, never keep the entire warm list resident.
        with warm_list.open("rb") as stream:
            for source in read_sources(stream):
                digest = hashlib.sha256(source).hexdigest()
                if digest in weights and digest not in index:
                    size = len(source)
                    index[digest] = (stream.tell() - size, size, False, size, warm_list)
    if not any(digest in weights for digest in index):
        return []
    # Compute misses block the dispatch thread. Fill that set first, then
    # rank asynchronous graphics by saved work and estimated storage.
    order = sorted(index, key=lambda k: (k not in compute,
                                         -weights.get(k, 0) / (65536 + index[k][3]) ** 0.5, k))
    return [(key, index[key]) for key in order]


def build_race(cache, output, logs, jobs, budget, *, extend_session=False):
    weights = Counter()
    for log in logs:
        weights.update(session_weights(log) if extend_session else race_weights(log))
    stages = cache / "armgt_spirv_msl_v2.bin"
    if not stages.exists():
        stages = cache / "armgt_spirv_msl_v1.bin"
    warm_list = cache / "armgt_msl_warm_v1.bin" if extend_session else None
    selection = ranked_stages(stages, weights, warm_list=warm_list)
    if not selection:
        raise ValueError("no traced digests matched the stage cache")
    unavailable = len(weights.keys() - {key for key, _ in selection})
    folder = output / FOLDER
    if folder.is_symlink() or (folder.exists() and not extend_session):
        raise ValueError(f"{folder} already exists. Select a fresh --output-cache")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    used = built = reused = failed = omitted = 0
    if extend_session:
        # Budget the entire persistent set. Repeated launches cannot keep
        # allocating another full budget. Never remove or replace a file.
        folder.mkdir(mode=0o700, exist_ok=True)
        present = set()
        for path in folder.glob("*.metallib"):
            stat = path.lstat()
            used += max(stat.st_size, stat.st_blocks * 512)
            present.add(path.stem)
        missing = [item for item in selection if item[0] not in present]
        reused = len(selection) - len(missing)
        selection = missing
    with tempfile.TemporaryDirectory(dir=output) as temp:
        dest = Path(temp) / FOLDER
        dest.mkdir(mode=0o700)

        def prepare(item):
            key, (offset, length, packed, size, source_path) = item
            with source_path.open("rb") as stream:
                stream.seek(offset)
                source = stream.read(length)
            if packed:
                source = unpack_source(source)
            if len(source) != size or hashlib.sha256(source).hexdigest() != key:
                raise ValueError("stage changed during offline compilation")
            path = Path(temp) / (key + ".metallib")
            old = cache / FOLDER / path.name
            if not extend_session and old.is_file() and not old.is_symlink() and 4 < old.stat().st_size <= budget:
                with old.open("rb") as stream:
                    if stream.read(4) == b"MTLB":
                        shutil.copyfile(old, path)
                        return path, True
            return (path, False) if compile_one(source, path) else (None, False)

        pending = deque()
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            # Commit in rank order, independent of which compiler finishes first.
            next_index = 0
            while pending or next_index < len(selection):
                while len(pending) < 2 * jobs and next_index < len(selection) and used + 4096 <= budget:
                    pending.append(pool.submit(prepare, selection[next_index]))
                    next_index += 1
                if not pending:
                    omitted += len(selection) - next_index
                    break
                path, copied = pending.popleft().result()
                if not path:
                    failed += 1
                    continue
                stat = path.stat()
                size = max(stat.st_size, stat.st_blocks * 512)
                with path.open("rb") as stream:
                    if stat.st_size <= 4 or stream.read(4) != b"MTLB":
                        failed += 1
                        path.unlink()
                        continue
                if used + size > budget:
                    path.unlink()
                    omitted += 1
                    continue
                if extend_session:
                    # Publish a fully compiled file without clobbering a
                    # concurrent insertion, even if the destination is a link.
                    try:
                        os.link(path, folder / path.name)
                    except FileExistsError:
                        reused += 1
                        continue
                else:
                    path.rename(dest / path.name)
                used += size
                reused += copied
                built += not copied
        if not extend_session:
            if not (built or reused):
                raise ValueError("no Metal libraries fit the selected budget")
            dest.rename(folder)
    print(f"Built {built}, reused {reused}, failed {failed}, omitted {omitted}, "
          f"unavailable {unavailable}, allocated {used}/{budget} bytes in {folder}")
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Local --user-dir containing a warm list or stage cache")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--include-stage-cache", action="store_true",
                       help="Also compile stages that have aged out of the recent warm list")
    scope.add_argument("--compute-only", action="store_true",
                       help="Compile only guest compute shaders from the stage cache")
    scope.add_argument("--race-log", type=Path, action="append",
                       help="Select by compilation cost from completed --race-library-trace daemon logs (repeatable)")
    scope.add_argument("--session-log", type=Path, action="append",
                       help="Add missing libraries used in interactive sessions, including menus (repeatable)")
    parser.add_argument("--budget-mib", type=int, help="Maximum total library set size in MiB")
    parser.add_argument("--output-cache", type=Path, help="Fresh user directory for the selected race libraries")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.race_log:
        if not args.output_cache or not args.budget_mib or args.budget_mib < 1 or args.jobs > 8:
            parser.error("--race-log requires --output-cache, positive --budget-mib and at most eight jobs")
    elif args.session_log:
        if args.output_cache or not args.budget_mib or args.budget_mib < 1 or args.jobs > 8:
            parser.error("--session-log requires positive --budget-mib, at most eight jobs and no --output-cache")
    elif args.output_cache or args.budget_mib is not None:
        parser.error("select --race-log or --session-log for a budgeted library set")
    try:
        # Keep xcrun as the driver so deployment and SDK selection match Xcode.
        subprocess.run(["xcrun", "--find", "metal"], stdout=subprocess.DEVNULL, check=True)
        if args.race_log:
            return build_race(args.cache, args.output_cache, args.race_log, args.jobs, args.budget_mib << 20)
        if args.session_log:
            return build_race(args.cache, args.cache, args.session_log, args.jobs,
                              args.budget_mib << 20, extend_session=True)
        directory = args.cache / FOLDER
        directory.mkdir(mode=0o700, exist_ok=True)
        sources = cached_sources(args.cache, args.include_stage_cache, compute_only=args.compute_only)
        return build(sources, directory, args.jobs)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
