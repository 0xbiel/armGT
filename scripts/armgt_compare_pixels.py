"""Bounded comparisons of private armGT Compare v1 output files."""

import hashlib
import math
import os
from pathlib import Path
import re
import stat
import struct


_LIMIT = 64 * 1024 * 1024
_BLOCK = 256 * 1024  # Multiple of all pixel sizes.
_KINDS = ("color", "depth", "compute", "buffer", "texture")
_FORMATS = {
    "bytes": "B", "rgba8": "4B", "bgra8": "4B", "rgba16f": "4e", "rgba32f": "4f",
    "r32f": "f", "r16f": "e", "r16u": "H", "r32u": "I",
}


def _positive(value, field):
    if type(value) is not int or not 1 <= value <= _LIMIT:
        raise ValueError(f"invalid {field}")
    return value


def _layout(spec, fmt):
    size = _positive(spec.get("size"), "size")
    pixel = struct.Struct("<" + _FORMATS[fmt])
    if fmt == "bytes":
        return pixel, size, 1, 1, size
    width = _positive(spec.get("width"), "width")
    height = _positive(spec.get("height"), "height")
    depth = _positive(spec.get("depth", 1), "depth")
    packed = width * pixel.size
    stride = _positive(spec.get("row_bytes", packed), "row_bytes")
    if stride < packed or stride * height * depth != size:
        raise ValueError("inconsistent image size or row stride")
    return pixel, width, height, depth, stride


def _open_output(path, label, size):
    # Validate the opened object. A bad output such as a FIFO must never hang a run.
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"{label} output is not a regular file")
            if info.st_size != size:
                raise ValueError(f"{label} output expected {size} bytes, got {info.st_size}")
            return os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
    except FileNotFoundError:
        raise ValueError(f"missing {label} output") from None
    except (OSError, TypeError):
        raise ValueError(f"cannot open {label} output") from None


def _blocks(reference, candidate, packed, stride, rows, report):
    """Hash the files including row padding, feeding only complete pixels to the scorer."""
    ref_hash, cand_hash = hashlib.sha256(), hashlib.sha256()
    padding_differs = False
    if packed == stride:
        packed = stride = packed * rows
        rows = 1
    for _ in range(rows):
        for padding, remaining in ((False, packed), (True, stride - packed)):
            while remaining:
                count = min(_BLOCK, remaining)
                a, b = reference.read(count), candidate.read(count)
                if len(a) != count or len(b) != count:
                    raise ValueError("output truncated during comparison")
                ref_hash.update(a)
                cand_hash.update(b)
                if padding:
                    padding_differs |= a != b
                else:
                    yield a, b
                remaining -= count
    if reference.read(1) or candidate.read(1):
        raise ValueError("output grew during comparison")
    report.update(reference_sha256=ref_hash.hexdigest(), candidate_sha256=cand_hash.hexdigest(),
                  padding_differs=padding_differs)


def _rank(bits, sign):
    # Signed integer encoding reflected around zero. Both signed zeros rank zero.
    return bits if bits >= 0 else -sign - bits


def _raw_difference(a, b):
    """Keep offsets in byte units. Avoid unpacking a tuple per byte in tiled buffers."""
    first = last = None
    failed = largest = total = squares = 0
    for offset, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        if first is None:
            first = offset
        last = offset
        failed += 1
        delta = abs(x - y)
        if delta > largest:
            largest = delta
        total += delta
        squares += delta * delta
    return first, last, failed, largest, total, squares


def _score(blocks, report, pixel, width, height, depth, atol, rtol, ulps):
    code = pixel.format[-1]
    floating = code in "ef"
    if floating:
        bits = struct.Struct("<h" if code == "e" else "<i")
        sign = 1 << (bits.size * 8 - 1)
    raw = report["format"] == "bytes"
    channels = 4 if pixel.format.startswith("<4") else 1
    visible = 3 if channels == 4 and report["kind"] == "color" else channels
    elements = width * height * depth
    finite_pairs = elements * channels
    index = exact = failed = ref_bad = cand_bad = ref_nonzero = cand_nonzero = 0
    max_error = max_ulps = total = squares = 0
    ref_flat = cand_flat = True
    first = lower = upper = None

    for a, b in blocks:
        if index == 0:
            ref_first, cand_first = pixel.unpack_from(a), pixel.unpack_from(b)
        if raw:
            ref_nonzero += len(a) - a.count(0)
            cand_nonzero += len(b) - b.count(0)
            ref_flat &= a.count(ref_first[0]) == len(a)
            cand_flat &= b.count(cand_first[0]) == len(b)
            if a != b:
                start, end, count, largest, delta, squared = _raw_difference(a, b)
                if first is None:
                    first = {"offset": index + start}
                    lower = first.copy()
                upper = {"offset": index + end}
                failed += count
                exact += count
                max_error = max(max_error, largest)
                total += delta
                squares += squared
            index += len(a)
            continue
        if a == b:
            # Fast path for cleared surfaces. Check the channels even on identical
            # files, since identical NaNs still fail and infinities affect counts.
            n = len(a) // pixel.size
            sample = pixel.unpack_from(a)
            if all(map(math.isfinite, sample)) and a.count(a[:pixel.size]) == n:
                ref_flat &= sample == ref_first
                cand_flat &= sample == cand_first
                nonzero = n if any(sample[:visible]) else 0
                ref_nonzero += nonzero
                cand_nonzero += nonzero
                index += n
                continue
            if not floating:
                # Integer outputs fit in one word. Color counts ignore the high alpha byte.
                mask = 0xffffff if visible == 3 else 0xffffffff
                words = struct.iter_unpack("<H" if pixel.size == 2 else "<I", a)
                nonzero = sum(1 for (word,) in words if word & mask)
                ref_nonzero += nonzero
                cand_nonzero += nonzero
                ref_flat = cand_flat = False
                index += n
                continue
        for offset, (left, right) in enumerate(zip(pixel.iter_unpack(a), pixel.iter_unpack(b))):
            ref_flat &= left == ref_first
            cand_flat &= right == cand_first
            ref_nonzero += any(left[:visible])
            cand_nonzero += any(right[:visible])
            if left == right and (not floating or all(map(math.isfinite, left))):
                continue
            unequal = False
            bad_channel = None
            for c, (x, y) in enumerate(zip(left, right)):
                if floating and (not math.isfinite(x) or not math.isfinite(y)):
                    finite_pairs -= 1
                    ref_bad += not math.isfinite(x)
                    cand_bad += not math.isfinite(y)
                    if x != y:
                        unequal = True
                        if bad_channel is None:
                            bad_channel = c
                    continue
                if x == y:
                    continue
                unequal = True
                delta = abs(x - y)
                max_error = max(max_error, delta)
                total += delta
                squares += delta * delta
                if floating:
                    start = offset * pixel.size + c * bits.size
                    distance = abs(_rank(bits.unpack_from(a, start)[0], sign)
                                   - _rank(bits.unpack_from(b, start)[0], sign))
                    max_ulps = max(max_ulps, distance)
                    if distance <= ulps:
                        continue
                if bad_channel is None and delta > atol + rtol * abs(x):
                    bad_channel = c
            exact += unequal
            if bad_channel is None:
                continue
            failed += 1
            row, x = divmod(index + offset, width)
            z, y = divmod(row, height)
            coords = {"x": x, "y": y, "z": z}
            if first is None:
                first = dict(coords, channel=bad_channel)
                lower, upper = coords.copy(), coords.copy()
            else:
                for axis, value in coords.items():
                    lower[axis] = min(lower[axis], value)
                    upper[axis] = max(upper[axis], value)
        index += len(a) // pixel.size

    report.update(
        status="mismatch" if failed else "within_tolerance" if exact else "match",
        elements=elements, mismatched=failed, exact_mismatches=exact, finite_pairs=finite_pairs,
        max_abs=max_error if finite_pairs else None,
        mean_abs=total / finite_pairs if finite_pairs else None,
        rmse=math.sqrt(squares / finite_pairs) if finite_pairs else None,
        max_ulp=max_ulps if floating and finite_pairs else None,
        reference_nonfinite=ref_bad, candidate_nonfinite=cand_bad,
        reference_nonzero=ref_nonzero, candidate_nonzero=cand_nonzero,
        reference_flat=ref_flat, candidate_flat=cand_flat,
        identical_blank=exact == ref_nonzero == cand_nonzero == 0,
        first_mismatch=first, mismatch_bounds={"min": lower, "max": upper} if first else None,
    )


def compare_output(spec: dict, reference: Path, candidate: Path, *,
                   atol: float = 0, rtol: float = 0, max_ulp: int = 0) -> dict:
    """Compare two .bin files. Only safe names, coordinates and aggregates enter the report.

    Raw bytes always require equality. Typed tolerances use native channel units
    and abs(candidate - reference) <= atol + rtol * abs(reference), or the float
    ULP limit. Same-sign infinities and signed zeros compare equal. NaNs always
    mismatch. Error metrics use finite channel pairs only. Counts and inclusive
    bounds use pixels/voxels (raw bytes for bytes). Coordinates and channels
    follow zero-based storage order. Only color nonzero counts ignore alpha.
    """
    if not isinstance(spec, dict):
        spec = {}
    name, kind, fmt = (spec.get(k) for k in ("name", "kind", "format"))
    report = dict(
        name=name if isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name) else None,
        kind=kind if isinstance(kind, str) and kind in _KINDS else None,
        format=fmt if isinstance(fmt, str) and fmt in _FORMATS else None,
        status="invalid", error=None,
    )
    try:
        if not (report["name"] and report["kind"] and report["format"]):
            raise ValueError("invalid output name, kind or format")
        if (any(type(t) not in (int, float) or t < 0 or not math.isfinite(t) for t in (atol, rtol))
                or type(max_ulp) is not int or not 0 <= max_ulp <= 0xffffffff):
            raise ValueError("invalid tolerance")
        pixel, width, height, depth, stride = _layout(spec, fmt)
        with _open_output(reference, "reference", spec["size"]) as a, \
                _open_output(candidate, "candidate", spec["size"]) as b:
            blocks = _blocks(a, b, width * pixel.size, stride, height * depth, report)
            _score(blocks, report, pixel, width, height, depth, atol, rtol, max_ulp)
    except ValueError as exc:
        report["error"] = str(exc)
    except OverflowError:
        report["error"] = "numeric value out of range"
    except OSError:
        report["error"] = "cannot read output"
    return report
