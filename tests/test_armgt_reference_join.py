#!/usr/bin/env python3
"""Synthetic Direct probes and arm64 reference archives. No device or game required."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import armgt_reference_join as join


def words(*values):
    return struct.pack(f"<{len(values)}I", *values)


STAGES = {
    # Probe hash, resources, family, body, translated kind
    "vs": (0x1234, 17, 18, 0x103, b"vertex01", 1),
    "ps": (0x5678, 19, 20, 0, b"fragment0001", 2),
}
FETCH = b"synthetic-fetch!"
STATE = [4, 3, 2, 0, 0, 1, 0, 2, 2, 0, 1, 15, 15, 4, 16, 0,
         17, 18, 19, 20, 0, 0, 0, 0x40718, 0x1ce, 0, 0x55, 0x80000, 0] + list(range(32))


def stage(name, *, body=None, family=None, rsrc=None, payload=None):
    marker, r1, r2, kind, source, tag = STAGES[name]
    if body is not None:
        source = body
    if rsrc is not None:
        r1 = rsrc
    if family is not None:
        kind = family
    header = struct.pack("<QIII4x", marker, r1, r2, kind) + bytes(582)
    if payload is None:
        payload = words(6, 0x07230203, 0x10000, 0, tag, 0, 0x10000)
    meta = struct.pack("<IIBQ", r1, r2, 1, marker) + words(0) + b"\0"
    meta += words(0, 0, 0) + b"\0" + words(0, 0, 0, 0)
    meta += words(1, 0, len(FETCH)) + FETCH if name == "vs" else words(0)
    record = header + words(len(source) // 4) + source + payload + meta + words(0)
    return words(len(record)) + record


def recipe(blend=0x55):
    # Fixed MakeStageDiskKey vectors for the two synthetic translated headers.
    vs = struct.pack("<QQII", 0x47e88f7cea9d8d04, 0x4c6944bfb86f5b7d, 6, 0x1000001)
    ps = struct.pack("<QQII", 0x529a7682fb29c820, 0xfe33d62996842d49, 6, 0x2000000)
    return vs + ps + words(92, blend, 0x18, 15) + bytes(112) + words(0, 3, 0, 1)


def catalog(root, records):
    (root / join.CATALOG).write_bytes(b"AGTPSO01" + hashlib.sha256(records).digest() + records)


def plan(root, *, mismatch=False):
    data = recipe()
    for name in ("vs", "ps"):
        marker, r1, r2 = STAGES[name][:3]
        data += struct.pack("<QIIQQ", marker, r1, r2, 1, 2)
    data += words(*range(32)) + bytes(32) + words(0x40718) + bytes(28) + words(0x55) + bytes(28)
    data += words(2, 2, 1, int(mismatch), 0, 16, 0x80000, 0, 0, 0, 0, 0, 0, 15, 15, 4, 1, 0)
    key = "a" * 64
    header = b"AGTRPSO2" + key.encode("ascii") + hashlib.sha256(data).digest()
    (root / f"armgt-race-{key}.bin").write_bytes(header + data)


class TestReferenceJoin(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tsv = self.root / "passes.tsv"
        self.row = "363\tlink\t3\t2\t5678\t1234\t" + "\t".join(f"{n:x}" for n in STATE) + "\n"
        self.tsv.write_text(self.row, encoding="ascii")
        for stage_name, fields in STAGES.items():
            (self.root / f"363.{stage_name}").write_bytes(fields[4])
        self.archive = self.root / join.GCN_FILE
        self.archive.write_bytes(b"6NCG" + stage("vs") + stage("ps"))

    def result(self):
        row, = join.join_passes(self.root, {"fixture": self.archive})
        return row

    def test_exact_pair_and_same_length_collision(self):
        self.archive.write_bytes(b"6NCG" + stage("vs", body=b"vertex02") + stage("vs") + stage("ps"))
        catalog(self.root, recipe(0x77) + recipe())
        row = self.result()
        self.assertEqual(row["status"], "pipeline")
        ref, = row["references"]
        self.assertEqual(ref["recipes"][0]["mismatches"], ["blend_control"])
        self.assertEqual(ref["recipes"][1]["vs_records"], [1])
        self.assertEqual(ref["recipes"][1]["ps_records"], [2])
        self.assertTrue(ref["recipes"][1]["flip_vertex_y"])
        fetch, = ref["vs"][0]["profile"]["fetches"]
        self.assertEqual(fetch["sha256"], hashlib.sha256(FETCH).hexdigest())
        self.assertNotIn("synthetic-fetch", json.dumps(row))
        self.assertNotIn("vertex01", json.dumps(row))
        self.assertEqual(row["vs"]["sha256"], hashlib.sha256(b"vertex01").hexdigest())

    def test_plan_guard_and_state(self):
        plan(self.root)
        self.assertEqual(self.result()["status"], "context")
        plan(self.root, mismatch=True)
        row = self.result()
        self.assertEqual(row["status"], "shape_mismatch")
        self.assertEqual(row["references"][0]["recipes"][0]["mismatches"], ["context.barycentric_control"])

    def test_distinct_stage_evidence(self):
        self.assertEqual(self.result()["status"], "stages")
        self.archive.write_bytes(b"6NCG" + stage("vs", family=0x102) + stage("ps", rsrc=77))
        self.assertEqual(self.result()["status"], "unmatched")
        self.archive.write_bytes(b"6NCG" + stage("vs"))
        other = self.root / "other.bin"
        other.write_bytes(b"6NCG" + stage("ps"))
        catalog(self.root, recipe())
        row, = join.join_passes(self.root, {"one": self.archive, "two": other})
        self.assertEqual(row["status"], "partial")
        self.assertFalse(any(ref["recipes"] for ref in row["references"]))

    def test_probe_only_and_cli(self):
        args = ["--probe", str(self.root), "--pass-id", "363"]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            join.main(args)
        row = json.loads(output.getvalue())
        self.assertEqual(row["pass_id"], 363)
        self.assertEqual(row["references"], [])
        self.assertEqual(row["state"]["ps_inputs"], list(range(32)))
        self.assertEqual((row["ps"]["words"], row["vs"]["bytes"]), (3, 8))
        with self.assertRaises(ValueError):
            list(join.join_passes(self.root, {}, pass_ids={12}))

    def test_bad_probe(self):
        for text in (self.row * 2, "short\n", "9" * 5000, self.row.replace("363", "../")):
            with self.subTest(length=len(text)), self.assertRaises(ValueError):
                self.tsv.write_text(text, encoding="ascii")
                self.result()
        self.tsv.write_text(self.row, encoding="ascii")
        (self.root / "363.ps").write_bytes(b"tiny")
        with self.assertRaisesRegex(ValueError, "363 ps size mismatch"):
            self.result()

    def test_corrupt_archives(self):
        for data in (b"bad!", b"6NCG" + words(1 << 30), b"6NCG" + stage("vs")[:-1],
                     b"6NCG" + stage("vs", payload=words(0xffffffff)),
                     b"6NCG" + stage("ps", payload=words(5, 1, 2, 3, 4, 5))):
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                self.archive.write_bytes(data)
                self.result()
        (self.root / join.CATALOG).write_bytes(b"AGTPSO01" + bytes(32) + recipe())
        with self.assertRaisesRegex(ValueError, "digest"):
            self.result()


if __name__ == "__main__":
    unittest.main()
