"""Native replay input, isolation and measurement tests using authored PM4 only."""

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from armgt_compare_fixtures import build, expected


class NativeReplay(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workload = self.root / "source"
        build("compute", self.workload)
        self.manifest = self.workload / "workload.json"
        self.case = json.loads(self.manifest.read_bytes())

    def invoke(self, output, *extra, code=0, mode="direct", env=None):
        proc = subprocess.run(
            [self.executable, "--workload", self.workload, "--output", output, "--mode", mode, *extra],
            capture_output=True, timeout=30, env=env)
        self.assertEqual(proc.returncode, code, proc.stderr[-2048:])

    def test_bad_manifest_fails_before_submitting(self):
        region, = self.case["regions"]
        output, = self.case["outputs"]
        rejected = [
            {"version": True}, {"name": "../wrong"}, {"complete": 1}, {"issues": [0]},
            {"regions": [region, region]}, {"regions": [dict(region, address=1 << 40)]},
            {"regions": [dict(region, size=8192)]}, {"regions": [dict(region, size=(512 << 20) + 16384)]},
        ]
        for q in (0, 57):
            rejected.append({"steps": [dict(op="asc", offset=0, size=4, queue=q)]})
        for step in (dict(op="unknown"), dict(op="gfx", offset=0, size=3),
                     dict(op="gfx", offset=0, size=4, ccb_offset=0),
                     dict(op="gfx", offset=0, size=4, ccb_offset=0, ccb_size=3),
                     dict(op="write", address=0, size=1, offset=0),
                     dict(op="write", address=region["address"], size=8, offset=(1 << 64) - 1)):
            rejected.append({"steps": [step]})
        for fields in (dict(name="../outside"), dict(name="x\0y"), dict(width=1.5),
                       dict(width=1 << 62), dict(depth=0), dict(row_bytes=1), dict(format="unknown")):
            rejected.append({"outputs": [dict(output, **fields)]})
        rejected.append({"outputs": [output, dict(output, name=output["name"].upper())]})
        for i, patch in enumerate(rejected):
            with self.subTest(patch=patch):
                self.manifest.write_text(json.dumps({**self.case, **patch}))
                folder = self.root / f"case{i}"
                self.invoke(folder, code=2)
                self.assertEqual([p.name for p in folder.iterdir()], ["result.json"])
                self.assertEqual(json.loads((folder / "result.json").read_bytes())["status"], "error")
        self.assertFalse((self.root / "outside.bin").exists())

    def test_no_overwrites_or_implicit_capture(self):
        folder = self.root / "existing"
        folder.mkdir()
        sentinel = folder / "result.json"
        sentinel.write_bytes(b"untouched")
        self.invoke(folder, code=2)
        self.assertEqual(sentinel.read_bytes(), b"untouched")
        new = self.root / "new"
        for args in (("--feature", "ARMGT_DIRECT_PASS_PROBE=1"),
                     ("--feature", "ARMGT_DIRECT_COMPUTE_SOURCE=true"),
                     ("--capture-output", self.root / "capture"),
                     ("--capture-draw", "0"), ("--iterations", "0"), ("--warmup", "-1")):
            with self.subTest(args=args):
                self.invoke(new, *args, code=2)
        self.invoke(new, mode="legacy", code=2)  # Strict binary refuses a legacy request.
        self.assertFalse(new.exists())
        blob = self.workload / "data.bin"
        blob.rename(self.root / "bytes")
        blob.symlink_to(self.root / "bytes")
        self.invoke(new, code=2)

    def test_explicit_features_and_repeatability(self):
        blob = self.workload / "data.bin"
        blob.write_bytes(b"\x00" + blob.read_bytes())
        for step in self.case["steps"]:
            if "offset" in step:
                step["offset"] += 1
            if step["op"] == "asc":
                step["queue"] = 56
        self.manifest.write_text(json.dumps(self.case))
        folder = self.root / "observation"
        inherited = dict(os.environ, ARMGT_DIRECT_COMPUTE_SOURCE="1", ARMGT_DIRECT_VERTEX="0",
                         ARMGT_COMPARE_CAPTURE_DIR=str(self.root / "unwanted"),
                         ARMGT_COMPARE_CAPTURE_FRAME="0")
        self.invoke(folder, "--feature", "ARMGT_DIRECT_COMPUTE_SOURCE=0",
                    "--feature", "ARMGT_DIRECT_VERTEX_MIP=1", "--warmup", "1", "--iterations", "2",
                    env=inherited)
        result = json.loads((folder / "result.json").read_bytes())
        self.assertFalse((self.root / "unwanted").exists())
        self.assertEqual(result["backend_flags"]["ARMGT_DIRECT_COMPUTE_SOURCE"], "0")
        self.assertEqual(result["backend_flags"]["ARMGT_DIRECT_VERTEX"], "1")
        self.assertEqual(result["backend_flags"]["ARMGT_DIRECT_VERTEX_MIP"], "1")
        self.assertEqual(result["metrics"]["compute_encoded"], 2)
        self.assertEqual(result["metrics"]["iterations"], 2)
        self.assertEqual(len(result["samples"]), 2)
        self.assertEqual(result["warmups"], [result["cold"]])
        for rows in (result["passes"], result["cold_passes"]):
            self.assertEqual([p["category"] for p in rows], ["gfx-fill", "ace-fill"])
        self.assertEqual((folder / "lanes.bin").read_bytes(), expected("compute")["lanes"])

    def test_incomplete_capture_cannot_pass_even_with_matching_output(self):
        self.case.update(complete=False, issues=["unresolved-resource"])
        self.manifest.write_text(json.dumps(self.case))
        folder = self.root / "result"
        self.invoke(folder, code=3)
        result = json.loads((folder / "result.json").read_bytes())
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("unresolved-resource", result["issues"])
        self.assertEqual((folder / "lanes.bin").read_bytes(), expected("compute")["lanes"])

    def test_adjacent_mappings_and_zero_filled_bytes(self):
        region, = self.case["regions"]
        end = region["address"] + region["size"]
        edge = region["address"] + 16384
        self.case["regions"] = [dict(address=edge, size=end - edge),
                                dict(address=region["address"], size=16384)]
        blob = self.workload / "data.bin"
        data = blob.read_bytes()
        blob.write_bytes(data + b"ABCD")
        self.case["steps"].insert(0, dict(op="write", address=edge - 2, offset=len(data), size=4))
        self.case["outputs"].append(dict(name="edge", kind="buffer", format="bytes", address=edge - 4, size=8))
        self.manifest.write_text(json.dumps(self.case))
        folder = self.root / "result"
        self.invoke(folder, "--iterations", "2")
        self.assertEqual((folder / "edge.bin").read_bytes(), b"\0\0ABCD\0\0")
        self.assertEqual((folder / "lanes.bin").read_bytes(), expected("compute")["lanes"])

    def test_ace_wait_resumes_only_after_cpu_publication(self):
        steps = self.case["steps"]
        dispatch = next(i for i, step in enumerate(steps) if step["op"] == "asc")
        region, = self.case["regions"]
        gate = region["address"] + region["size"] - 4
        # WAIT_REG_MEM before the second dispatch. The first dispatch has
        # written a different pattern, so skipping the wait cannot pass.
        wait = struct.pack("<7I", 0xC0053C02, 0x13, gate & 0xFFFFFFFF, gate >> 32, 1, 0xFFFFFFFF, 10)
        blob = self.workload / "data.bin"
        data = blob.read_bytes()
        start = steps[dispatch]["offset"]
        data = data[:start] + wait + data[start:]
        steps[dispatch]["size"] += len(wait)
        for step in steps[dispatch + 1:]:
            if "offset" in step:
                step["offset"] += len(wait)
        blob.write_bytes(data)
        self.manifest.write_text(json.dumps(self.case))
        blocked = self.root / "blocked"
        self.invoke(blocked, "--warmup", "1", "--iterations", "3", code=3)
        result = json.loads((blocked / "result.json").read_bytes())
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["cold"]["compute_encoded"], 1)
        self.assertEqual(result["samples"], [])

        steps.insert(dispatch + 1, dict(op="write", address=gate, size=4, offset=len(data)))
        blob.write_bytes(data + struct.pack("<I", 1))
        self.manifest.write_text(json.dumps(self.case))
        resumed = self.root / "resumed"
        self.invoke(resumed, "--warmup", "1", "--iterations", "3")
        result = json.loads((resumed / "result.json").read_bytes())
        self.assertEqual([s["compute_encoded"] for s in result["samples"]], [2, 2, 2])
        self.assertEqual((resumed / "lanes.bin").read_bytes(), expected("compute")["lanes"])


if __name__ == "__main__":
    NativeReplay.executable = Path(sys.argv.pop(1)) / "armgt-compare-direct"
    if shutil.disk_usage("/System/Volumes/Data").free <= 25_000_000_000:
        print("Skipping native replay at the startup disk reserve.")
        sys.exit(77)
    unittest.main()
