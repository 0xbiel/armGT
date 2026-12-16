#!/usr/bin/env python3
"""Join a local Direct pass probe to archived shadGT raster stages and pipelines.

The JSON lines contain digests and state, never shader bodies, user data or
guest addresses. A catalog match records an archived pipeline. It cannot
establish identical runtime descriptors, execution or pixel equivalence.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import struct
from typing import Iterable, Iterator, Mapping

# See DirectPassProbe::Capture in metal_direct_probe.h.
FIELDS = (
    "primitive", "count", "initiator", "indexed", "index_offset", "instances",
    "first_instance", "ps_input_ena", "ps_input_addr", "barycentric_control",
    "num_interp", "color_shader_mask", "color_target_mask", "color_export",
    "depth_shader_control", "z_export_format", "vs_rsrc1", "vs_rsrc2",
    "ps_rsrc1", "ps_rsrc2", "vs_output_control", "vertex_sgpr_offset",
    "instance_sgpr_offset", "color_info", "color_attrib", "color_view",
    "blend_control", "clipper_control", "aa_config",
)
MAX_WORDS = 65536
MAX_PROBE_WORDS = 0x4000
MAX_PASSES = 416


def _integer(value: str, *, base: int = 16, bits: int = 32) -> int:
    if not re.fullmatch(r"[a-fA-F0-9]{1,16}" if base == 16 else r"[0-9]{1,10}", value):
        raise ValueError("invalid numeric field")
    result = int(value, base)
    if result >= (1 << bits):
        raise ValueError("numeric field out of range")
    return result


def _stage(probe, pass_id, stage, words, probe_hash, state):
    count = _integer(words, base=10)
    path = probe / f"{pass_id}.{stage}"
    if not 0 < count <= MAX_PROBE_WORDS or path.is_symlink() or not path.is_file():
        raise ValueError(f"pass {pass_id} invalid or missing {stage}")
    with path.open("rb") as stream:
        data = stream.read(count * 4 + 1)
    if len(data) != count * 4:
        raise ValueError(f"pass {pass_id} {stage} size mismatch")
    return {
        "words": count, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        "probe_hash": format(_integer(probe_hash, bits=64), "x"),
        "rsrc1": state[f"{stage}_rsrc1"], "rsrc2": state[f"{stage}_rsrc2"],
    }


def _read_passes(probe: Path, selected):
    seen = set()
    table = probe / "passes.tsv"
    if not table.is_file():
        raise ValueError("missing probe passes.tsv")
    with table.open(encoding="ascii") as stream:
        for index, line in enumerate(iter(lambda: stream.readline(4097), ""), 1):
            if len(line) > 4096:
                raise ValueError("oversized probe row")
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 6 + len(FIELDS) + 32:
                raise ValueError(f"passes.tsv line {index} has an unexpected field count")
            number = _integer(parts[0], base=10)
            if not 1 <= number <= MAX_PASSES or number in seen:
                raise ValueError(f"invalid or duplicate pass ID {number}")
            seen.add(number)
            if selected is not None and number not in selected:
                continue
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", parts[1]):
                raise ValueError(f"pass {number} invalid phase")
            values = [_integer(field) for field in parts[6:]]
            state = dict(zip(FIELDS, values))
            state["ps_inputs"] = values[len(FIELDS):]
            yield {
                "schema_version": 1, "pass_id": number, "phase": parts[1],
                "state": state,
                "vs": _stage(probe, number, "vs", parts[3], parts[5], state),
                "ps": _stage(probe, number, "ps", parts[2], parts[4], state),
                "references": [], "status": "unmatched", "reason": "no reference archive supplied",
            }
    if selected and selected - seen:
        raise ValueError(f"pass IDs absent from probe: {sorted(selected - seen)}")


def join_passes(probe_dir: str | Path, archives: Mapping[str, str | Path], *,
                pass_ids: Iterable[int] | None = None) -> Iterator[dict]:
    """Yield one row per selected probe ID. Pass an empty mapping to read the probe alone."""
    rows = list(_read_passes(Path(probe_dir), None if pass_ids is None else set(pass_ids)))
    if not rows:
        return
    for label, archive in archives.items():
        _join_archive(rows, label, Path(archive))
    yield from rows


# Native arm64 GCN6 layout, SerializeGraphicsStageEntry in shadgt_metal_graphics.cpp.
# No user registers from the fixed runtime block are inspected or exported.
GCN_FILE = "armgt_gcn_stages_47434e36.bin"
HEADER = struct.Struct("<IQIII4x")
RUNTIME_BYTES = 582  # RuntimeInfo, LS stride, user_data and StageAttributes
MAX_RECORD = 16 << 20
MAX_VARIANTS = 262144
FAMILY = {"vs": 0x103, "ps": 0}
U32 = struct.Struct("<I")
STAGE_ID = struct.Struct("<QQII")
CATALOG = "armgt_raster_recipes_v1.bin"
SCORE = {"unmatched": 0, "partial": 1, "stages": 2, "shape_mismatch": 3,
         "pipeline": 4, "context": 5}


def _exact(stream, count):
    if not 0 <= count <= MAX_RECORD:
        raise ValueError("invalid read extent")
    data = stream.read(count)
    if len(data) != count:
        raise ValueError("truncated archive record")
    return data


def _stage_id(payload, kind, extra):
    # MakeStageDiskKey in metal_tessellation_shader.cpp, including VS flip.
    mask = (1 << 64) - 1
    h1 = 0xcbf29ce484222325 ^ (kind << 32) ^ extra
    h2 = 0x84222325cbf29ce4 ^ (extra << 32) ^ kind
    for (word,) in U32.iter_unpack(payload):
        h1 = ((h1 ^ word) * 0x100000001b3) & mask
        h2 ^= (word + 0x9e3779b97f4a7c15 + (h2 << 6) + (h2 >> 2)) & mask
        h2 = (h2 * 0xbf58476d1ce4e5b9) & mask
        h2 ^= h2 >> 31
    return h1, h2, len(payload) // 4, (kind << 24) | extra


def _recipes(root):
    # The catalog stores successful raster pipeline recipes. Older race plans
    # additionally carry the guest stage guards and recorded shader context.
    sources = []
    if (root / CATALOG).is_file():
        sources.append((root / CATALOG, b"AGTPSO01", 40, 192, 32768))
    for file in root.glob("armgt-race-*.bin"):
        if re.fullmatch(r"armgt-race-[0-9a-f]{64}\.bin", file.name):
            if len(sources) >= 257:
                raise ValueError("too many race plans in one archive")
            sources.append((file, b"AGTRPSO2", 104, 552, 256))
    recipes = {}
    for file, version, prefix, stride, limit in sorted(sources):
        length = file.stat().st_size - prefix
        if file.is_symlink() or not file.is_file() or not 0 < length <= stride * limit or length % stride:
            raise ValueError("invalid recipe archive length")
        with file.open("rb") as stream:
            header = _exact(stream, prefix)
            data = _exact(stream, length)
        if header[:8] != version or header[-32:] != hashlib.sha256(data).digest():
            raise ValueError("invalid recipe version or digest")
        if prefix == 104 and header[8:72] != file.stem[11:].encode("ascii"):
            raise ValueError("race plan key mismatch")
        for index in range(length // stride):
            item = data[index * stride:(index + 1) * stride]
            # Several plans may carry the same job. Demand is run-specific.
            recipes.setdefault(item[:544], ("catalog" if prefix == 40 else "race_plan", index))
    return recipes


def _translated(block, packed):
    if packed:
        if __package__:
            from .precompile_metal_libraries import BLOCK_HEADER, unpack_source
        else:
            from precompile_metal_libraries import BLOCK_HEADER, unpack_source
        if len(block) <= BLOCK_HEADER.size:
            raise ValueError("truncated compressed stage")
        words, digest = BLOCK_HEADER.unpack_from(block)
        if words > (1 << 20):
            raise ValueError("oversized compressed stage")
        block = unpack_source(BLOCK_HEADER.pack(words * 4, digest) + block[BLOCK_HEADER.size:])
    if len(block) < 20 or len(block) % 4 or block[:4] != b"\x03\x02\x23\x07":
        raise ValueError("invalid translated stage")
    return block


def _key(row, stage):
    data = row[stage]
    return int(data["probe_hash"], 16), data["rsrc1"], data["rsrc2"], FAMILY[stage]


def _profile(metadata):
    # Walk the bounded closure fields preceding fetch_programs. Only counts
    # and fetch digests leave this function, never descriptors or code.
    position = 9 + 8 * metadata[8]

    def read(count):
        nonlocal position
        if position + count > len(metadata):
            raise ValueError("truncated GCN specialization")
        start = position
        position += count
        return memoryview(metadata)[start:position]

    def count(limit):
        result, = U32.unpack(read(4))
        if result > limit:
            raise ValueError("invalid GCN specialization count")
        return result

    def optional_word():
        present = read(1)[0]
        if present > 1:
            raise ValueError("invalid GCN optional field")
        read(4 * present)

    read(12 * count(64))  # user registers
    flags = read(1)[0]
    if flags & 4:
        read(4)
        if flags & 8:
            read(8)
            optional_word()
    buffers = count(256)
    for _ in range(buffers):
        read(20)
        optional_word()
        read(2)
    images = count(256)
    for _ in range(images):
        read(20)
        flags = read(1)[0]
        if flags & 1:
            read(4)
        if flags & 16:
            read(4)
        if flags & 32:
            read(68)
    samplers = count(256)
    for _ in range(samplers):
        read(8)
        read(16 if read(1)[0] & 1 else 4)
    closure = read(1)[0]
    if closure & 1:  # SrtLayout::Serialize
        read(5)
        read(7 * count(65536))
    if closure & 2:
        optional_word()
        read(40)
    for stride, maximum in ((12, 4096), (12, 512), (8, 512), (8, 512)):
        read(stride * count(maximum))  # descriptor, sampler and image guards
    fetches = []
    for _ in range(count(64)):
        pointer, = U32.unpack(read(4))
        size = count(4096)
        fetches.append({"pointer_register": pointer, "bytes": size,
                        "sha256": hashlib.sha256(read(size)).hexdigest()})
    # The trailing variable-sized buffer specs are opaque to the join.
    specs = count(256)
    if (not specs and position != len(metadata)) or position + 5 * specs > len(metadata):
        raise ValueError("invalid GCN buffer specialization extent")
    return {"buffers": buffers, "images": images, "samplers": samplers, "fetches": fetches}


def _candidates(file, rows, requested):
    wanted = collections.defaultdict(dict)
    for row in rows:
        for stage in FAMILY:
            wanted[_key(row, stage)].setdefault(row[stage]["sha256"], [])
    ids = {}
    limit = file.stat().st_size
    with file.open("rb") as stream:
        if _exact(stream, 4) != b"6NCG":
            raise ValueError("expected an arm64 GCN6 stage archive")
        index = 0
        while stream.tell() < limit:
            offset = stream.tell()
            size, marker, r1, r2, family = HEADER.unpack(_exact(stream, HEADER.size))
            end = offset + 4 + size
            if (index >= MAX_VARIANTS or size < HEADER.size + RUNTIME_BYTES + 4
                    or size > MAX_RECORD or end > limit):
                raise ValueError(f"invalid GCN record extent at {offset}")
            index += 1
            targets = wanted.get((marker, r1, r2, family))
            if not targets:
                stream.seek(end)
                continue
            stream.seek(RUNTIME_BYTES, 1)
            words, = U32.unpack(_exact(stream, 4))
            if not 0 < words <= MAX_WORDS or stream.tell() + words * 4 + 4 > end:
                raise ValueError(f"invalid GCN stage size at {offset}")
            digest = hashlib.sha256(_exact(stream, words * 4)).hexdigest()
            if digest not in targets:
                stream.seek(end)
                continue
            field, = U32.unpack(_exact(stream, 4))
            packed = bool(field >> 31)
            stored = (field & 0x7fffffff) if packed else field * 4
            if not 0 < stored <= 4 << 20 or stream.tell() + stored + 9 > end:
                raise ValueError(f"invalid translated stage size at {offset}")
            payload = _translated(_exact(stream, stored), packed)
            meta = _exact(stream, end - stream.tell())
            if struct.unpack_from("<II", meta) != (r1, r2) or meta[8] > 1:
                raise ValueError(f"invalid specialization header at {offset}")
            if meta[8] and (len(meta) < 17 or struct.unpack_from("<Q", meta, 9)[0] != marker):
                raise ValueError(f"specialization hash mismatch at {offset}")
            sha = hashlib.sha256(payload).hexdigest()
            kind = 1 if family == FAMILY["vs"] else 2
            stage_ids = []
            for extra in range(2 if kind == 1 else 1):
                if (len(payload) // 4, (kind << 24) | extra) not in requested:
                    continue
                key = sha, kind, extra
                if key not in ids:
                    ids[key] = _stage_id(payload, kind, extra)
                stage_ids.append(ids[key])
            candidate = {
                "record_index": index - 1, "record_offset": offset, "record_bytes": size + 4,
                "translated_bytes": len(payload), "translated_sha256": sha,
                "metadata_sha256": hashlib.sha256(meta).hexdigest(), "profile": _profile(meta),
            }
            targets[digest].append((candidate, stage_ids))
    return wanted


def _recipe(row, data, source, index, vertices, fragments):
    state = row["state"]
    colors = struct.unpack_from("<32I", data, 48)
    depth, topology, stencil, samples = struct.unpack_from("<4I", data, 176)
    # Compare only the information shared by DirectPassProbe and MakeRecipe.
    # The Metal write mask can differ after guest swizzling or partial exports.
    prim = state["primitive"]
    expected = {"topology": 1 if prim == 1 else 2 if prim in (2, 3, 18) else 3}
    actual = {"topology": topology}
    active = sum(1 << slot for slot in range(8) if colors[4 * slot])
    exported = sum(1 << slot for slot in range(8) if
                   all((state[key] >> (4 * slot)) & 15 for key in
                       ("color_export", "color_shader_mask", "color_target_mask")))
    expected["color_slots"], actual["color_slots"] = exported, active
    if exported & 1:
        blend_info = (31 << 2) | (3 << 11) | (3 << 15)
        expected.update(blend_control=state["blend_control"], color_info=state["color_info"] & blend_info,
                        write_mask=state["color_target_mask"] & 15,
                        samples=1 << ((state["color_attrib"] >> 15) & 3))
        actual.update(blend_control=colors[1], color_info=colors[2], write_mask=colors[3], samples=samples)
    mismatches = [field for field in expected if expected[field] != actual[field]]
    # PlanEntry stores both original program keys and MetalGuestShaderContext.
    # A missing guard cannot count as a context match.
    guarded = source == "race_plan" and any(data[192:256])
    if guarded:
        for stage, offset in (("vs", 192), ("ps", 224)):
            if struct.unpack_from("<QII", data, offset) != _key(row, stage)[:3]:
                mismatches.append(stage + "_guard")
        fields = ("ps_input_ena", "ps_input_addr", "num_interp", "barycentric_control",
                  "z_export_format", "depth_shader_control", "clipper_control", "vs_output_control",
                  "vertex_sgpr_offset", "instance_sgpr_offset", "aa_config", "color_shader_mask",
                  "color_target_mask", "color_export")
        context = dict(zip(fields, struct.unpack_from("<8IHH8xI4xIII", data, 480)))
        context["ps_inputs"] = list(struct.unpack_from("<32I", data, 256))
        context["color_info"] = U32.unpack_from(data, 416)[0]
        context["blend_control"] = U32.unpack_from(data, 448)[0]
        mismatches += ["context." + key for key, value in context.items() if value != state[key]]
    return {
        "source": source, "index": index, "sha256": hashlib.sha256(data[:192]).hexdigest(),
        "guard_sha256": hashlib.sha256(data[192:]).hexdigest() if guarded else None,
        "status": "shape_mismatch" if mismatches else "context" if guarded else "pipeline",
        "mismatches": mismatches, "vs_records": vertices, "ps_records": fragments,
        "color_slots": active, "color_format": colors[0], "blend_control": colors[1],
        "color_info": colors[2], "write_mask": colors[3], "depth_format": depth,
        "topology": topology, "stencil": stencil, "samples": samples,
        "flip_vertex_y": bool(STAGE_ID.unpack_from(data)[3] & 1),
    }


REASONS = {
    "unmatched": "no stage matched the complete GCN digest, stage type, probe hash and resource registers",
    "partial": "only one stage matched in this archive",
    "stages": "both stages matched independently without an archived pipeline pair",
    "shape_mismatch": "archived pipeline pair found with different recorded state",
    "pipeline": "archived pair matches the projected color slots, primary attachment and topology",
    "context": "archived race plan also matches the recorded shader context",
}


def _join_archive(rows, label, file):
    if file.is_dir():
        file = file / GCN_FILE
    if not file.is_file():
        raise ValueError(f"{label} missing stage archive")
    by_vertex = collections.defaultdict(list)
    requested = set()
    for data, (source, index) in _recipes(file.parent).items():
        vs, ps = STAGE_ID.unpack_from(data), STAGE_ID.unpack_from(data, 24)
        if vs[3] not in (1 << 24, (1 << 24) | 1) or ps[3] != 2 << 24:
            continue
        requested.update((vs[2:], ps[2:]))
        by_vertex[vs].append((ps, data, source, index))
    wanted = _candidates(file, rows, requested)
    for row in rows:
        result = {"name": label, "recipes": []}
        records = {}
        for stage in FAMILY:
            variants = wanted[_key(row, stage)][row[stage]["sha256"]]
            result[stage] = [item for item, _ in variants]
            records[stage] = collections.defaultdict(list)
            for item, ids in variants:
                for key in ids:
                    records[stage][key].append(item["record_index"])
        for vs, vertices in records["vs"].items():
            for ps, data, source, index in by_vertex.get(vs, ()):
                if ps in records["ps"]:
                    result["recipes"].append(_recipe(row, data, source, index, vertices, records["ps"][ps]))
        found = sum(bool(result[stage]) for stage in FAMILY)
        status = max((item["status"] for item in result["recipes"]), key=SCORE.get,
                     default=("unmatched", "partial", "stages")[found])
        result.update(status=status, reason=REASONS[status])
        if not row["references"] or SCORE[status] > SCORE[row["status"]]:
            row.update(status=status, reason=REASONS[status])
        row["references"].append(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path, help="directory containing passes.tsv and stage files")
    parser.add_argument("--archive", action="append", default=[], metavar="NAME=PATH",
                        help="local GCN6 cache directory or file, repeat for more archives")
    parser.add_argument("--pass-id", action="append", type=int, help="restrict output to this ID, repeatable")
    args = parser.parse_args(argv)
    archives = {}
    for value in args.archive:
        name, sep, path = value.partition("=")
        if not sep or not name or not path or name in archives:
            parser.error("each --archive needs a unique NAME=PATH")
        archives[name] = Path(path)
    try:
        for row in join_passes(args.probe, archives, pass_ids=args.pass_id):
            print(json.dumps(row, separators=(",", ":"), sort_keys=True))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
