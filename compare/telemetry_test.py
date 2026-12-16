"""Verify Compare's pass attribution using small, authored PM4 workloads."""

import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from armgt_compare_fixtures import build, expected


class CompareTelemetry(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source"

    def replay(self, mode, fixture):
        exe = self.binaries / ("armgt-compare-direct" if mode == "direct" else "armgt-compare-replay")
        dest = self.root / mode
        proc = subprocess.run(
            [exe, "--mode", mode, "--workload", self.source, "--output", dest,
             "--warmup", "1", "--iterations", "1"],
            capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2048:])
        result = json.loads((dest / "result.json").read_bytes())
        self.assertEqual(result["status"], "ok", result["issues"])
        for name, reference in expected(fixture).items():
            self.assertEqual((dest / f"{name}.bin").read_bytes(), reference, name)
        return result

    def test_guest_shader_identities_and_warm_builds(self):
        build("mini-frame", self.source)
        data = (self.source / "data.bin").read_bytes()
        steps = json.loads((self.source / "workload.json").read_bytes())["steps"]
        hashes = set()
        for step in steps:
            if step["op"] != "write":
                continue
            start = step["offset"]
            payload = data[start:start + step["size"]]
            if payload[-28:-20] == b"OrbShdr\x01":
                hashes.add(hashlib.sha256(payload[:-28]).hexdigest())
        self.assertTrue(hashes)
        identities = []
        for mode in ("legacy", "direct"):
            result = self.replay(mode, "mini-frame")
            for prefix, total in (("cold_", "cold"), ("", "metrics")):
                passes = result[prefix + "passes"]
                self.assertEqual(sum(p.get("draws_encoded", 0) for p in passes), 6)
                self.assertEqual(sum(p.get("compute_encoded", 0) for p in passes), 2)
                keys = [(p["category"], p["vs"], p["ps"], p["cs"]) for p in passes]
                self.assertEqual({h for _, *stages in keys for h in stages if h}, hashes)
                identities.append(keys)
                elapsed = sum(p["metrics"]["compile_ms"] for p in passes)
                self.assertAlmostEqual(elapsed, result[total]["compile_ms"])
                self.assertTrue(all(p["route"] == mode for p in passes))
                self.assertGreater(result[prefix + "details"]["texture_ms"], 0)
            self.assertGreater(result["cold"]["compile_ms"], 0)
            self.assertEqual(result["metrics"]["compile_ms"], 0)
            self.assertTrue(all(p["metrics"]["compile_attempts"] == 0 for p in result["passes"]))
        self.assertTrue(all(keys == identities[0] for keys in identities))

    def test_shared_depth_pass_buffer_is_timed_once(self):
        build("depth-visibility", self.source)
        for mode in ("legacy", "direct"):
            result = self.replay(mode, "depth-visibility")
            for prefix in ("cold_", ""):
                first, second = result[prefix + "passes"]
                self.assertEqual([first["first_draw"], second["first_draw"]], [0, 1])
                self.assertEqual(first["command_buffers"], second["command_buffers"])
                self.assertEqual(len(result[prefix + "details"]["command_buffers"]), 1)
                for row in (first, second):
                    self.assertIsNone(row["metrics"]["gpu_ms"])
                    self.assertIsNone(row["metrics"]["selection_ms"])
                self.assertGreater(result[prefix + "details"]["depth_ms"], 0)

    def test_strict_declines_are_distinct_from_cold_compilation(self):
        build("compute", self.source)
        # A partial final workgroup currently fails Direct preflight on
        # both GFX and ACE, before either kernel reaches Metal.
        blob = self.source / "data.bin"
        data = blob.read_bytes()
        original = struct.pack("<4I", 0x207, 32, 1, 1)
        self.assertEqual(data.count(original), 2)
        blob.write_bytes(data.replace(original, struct.pack("<4I", 0x207, 32 | (16 << 16), 1, 1)))
        dest = self.root / "declined"
        proc = subprocess.run(
            [self.binaries / "armgt-compare-direct", "--mode", "direct", "--workload", self.source,
             "--output", dest, "--warmup", "1", "--iterations", "1"],
            capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 3, proc.stderr[-2048:])
        result = json.loads((dest / "result.json").read_bytes())
        self.assertEqual(result["status"], "unsupported")
        for prefix, total in (("cold_", "cold"), ("", "metrics")):
            self.assertEqual(result[total]["compute_skipped"], 2)
            self.assertEqual(result[total]["compute_encoded"], 0)
            self.assertIsNone(result[total]["gpu_ms"])
            rows = result[prefix + "passes"]
            self.assertEqual([r["category"] for r in rows], ["gfx-fill", "ace-fill"])
            for row in rows:
                self.assertEqual(row["stage"], "compute")
                self.assertIn("full workgroups", row["reason"])
                self.assertEqual(row["compute_skipped"], 1)
                self.assertEqual(row["metrics"]["compile_attempts"], 0)

    def test_rejected_shader_identity_drops_after_later_write(self):
        build("unsupported", self.source)
        manifest = self.source / "workload.json"
        case = json.loads(manifest.read_bytes())
        data = (self.source / "data.bin").read_bytes()
        shaders = []
        for step in case["steps"]:
            if step["op"] != "write":
                continue
            start = step["offset"]
            payload = data[start:start + step["size"]]
            if payload[-28:-20] == b"OrbShdr\x01":
                shaders.append((step, hashlib.sha256(payload[:-28]).hexdigest()))
        (_, vs), (fragment, ps) = shaders
        for rewrite in (False, True):
            if rewrite:
                # Any later write invalidates delayed sampling, even a write
                # of the same bytes. Only the fragment range is affected.
                case["steps"].append(fragment)
                manifest.write_text(json.dumps(case))
            dest = self.root / str(rewrite)
            proc = subprocess.run(
                [self.binaries / "armgt-compare-direct", "--mode", "direct", "--workload", self.source,
                 "--output", dest, "--warmup", "1", "--iterations", "1"],
                capture_output=True, timeout=30)
            self.assertEqual(proc.returncode, 3, proc.stderr[-2048:])
            result = json.loads((dest / "result.json").read_bytes())
            self.assertEqual(result["status"], "unsupported")
            for key in ("cold_passes", "passes"):
                row, = result[key]
                self.assertEqual(row["stage"], "topology")
                self.assertEqual(row["vs"], vs)
                self.assertEqual(row["ps"], None if rewrite else ps)

    def test_two_live_views_same_texture_slot_and_format(self):
        build("texture", self.source)
        manifest = self.source / "workload.json"
        case = json.loads(manifest.read_bytes())
        data = bytearray((self.source / "data.bin").read_bytes())
        # Duplicate the first draw with a distinct 64x64 image before the
        # same readback. Change only the last, unsampled texel of that copy.
        image, = [s for s in case["steps"] if s.get("size") == 64 * 64 * 4 and s["op"] == "write"]
        draw, = [s for s in case["steps"] if s.get("category") == "sample"]
        region, = case["regions"]
        address = region["address"] + region["size"]
        region["size"] += image["size"]
        copy = dict(image, address=address, offset=len(data))
        data.extend(data[image["offset"]:image["offset"] + image["size"]])
        data[-1] ^= 1
        command = data[draw["offset"]:draw["offset"] + draw["size"]]
        old = struct.pack("<I", image["address"] >> 8)
        self.assertEqual(command.count(old), 1)
        extra = dict(draw, category="second-view", offset=len(data))
        data.extend(command.replace(old, struct.pack("<I", address >> 8)))
        pos = case["steps"].index(draw)
        case["steps"][pos:pos + 1] = [copy, draw, extra]
        (self.source / "data.bin").write_bytes(data)
        manifest.write_text(json.dumps(case))
        for mode in ("legacy", "direct"):
            result = self.replay(mode, "texture")
            for prefix in ("cold_", ""):
                first, second, _ = result[prefix + "passes"]
                self.assertEqual(first["command_buffers"], second["command_buffers"])
                textures = []
                for row in (first, second):
                    view, = [b for b in row["bindings"] if b["kind"] == "texture"]
                    self.assertTrue(view["bound"])
                    self.assertEqual((view["width"], view["height"]), (64, 64))
                    textures.append(view)
                for key in ("stage", "slot", "metal_format"):
                    self.assertEqual(textures[0][key], textures[1][key])
                self.assertNotEqual(textures[0]["texture_view"], textures[1]["texture_view"])


if __name__ == "__main__":
    CompareTelemetry.binaries = Path(sys.argv.pop(1))
    if shutil.disk_usage("/System/Volumes/Data").free <= 25_000_000_000:
        print("Skipping native telemetry test at the startup disk reserve.")
        sys.exit(77)
    unittest.main()
