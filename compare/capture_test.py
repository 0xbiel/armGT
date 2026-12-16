"""Record private PM4 slices from authored submissions and replay on both compilers."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from armgt_compare_fixtures import build, expected


def manifest(path):
    return json.loads((path / "workload.json").read_bytes())


def save(path, obj):
    (path / "workload.json").write_text(json.dumps(obj), encoding="utf-8")


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="armgt-capture-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / "source"
        self.slice = self.root / "extracted"
        self.ignored = self.root / "must-not-record"

    def replay(self, mode, workload, label, *extra, code=0):
        binary = "armgt-compare-direct" if mode == "direct" else "armgt-compare-replay"
        out = self.root / label
        # The offline runners must ignore recorder settings inherited from a live session.
        env = dict(os.environ, ARMGT_COMPARE_CAPTURE_DIR=str(self.ignored),
                   ARMGT_COMPARE_CAPTURE_FRAME="0", MTL_DEBUG_LAYER="1")
        proc = subprocess.run([BIN / binary, "--mode", mode, "--workload", workload,
                               "--output", out, *extra], env=env, capture_output=True,
                              text=True, timeout=30)
        self.assertFalse(self.ignored.exists())
        self.assertEqual(proc.returncode, code, proc.stderr[-2500:])
        if code == 2:
            return
        result = json.loads((out / "result.json").read_bytes())
        self.assertEqual(result["status"], "ok" if not code else "incomplete", result["issues"])
        return result

    def capture(self, draw=0, count=1, stage="raster", **options):
        result = self.replay("legacy", self.source, "source-result",
                             "--capture-output", self.slice, "--capture-draw", str(draw),
                             "--capture-count", str(count), "--capture-stage", stage, **options)
        self.assertTrue(result["capture"]["saved"])
        self.assertEqual({f.name for f in self.slice.iterdir()}, {"workload.json", "data.bin"})
        for path in [self.slice, *self.slice.iterdir()]:
            self.assertFalse(path.stat().st_mode & 0o077)
        case = manifest(self.slice)
        origin = manifest(self.source)["origin"]
        self.assertEqual(case["origin"], origin)
        self.assertEqual(case["capture"]["source_origin"], origin)
        self.assertEqual(case["capture"]["frame"], 0)
        self.assertEqual(case["capture"]["stage"], stage)
        self.assertEqual(case["capture"]["backend"], "legacy")
        return case

    def assert_replays(self, name, key, *, draw=0, kind="color", count=1, prefix=0,
                       commands="original"):
        original = expected(name)
        case = self.capture(draw=draw, count=count)
        self.assertTrue(case["complete"], case["issues"])
        self.assertEqual(case["issues"], [])
        self.assertEqual(case["capture"]["commands"], commands)
        self.assertEqual(case["capture"]["draws"], prefix + count)
        self.assertEqual(case["capture"]["leading_draws"], prefix)
        # Ensure enabling capture did not change any original observable output.
        for output, value in original.items():
            self.assertEqual((self.root / "source-result" / f"{output}.bin").read_bytes(), value)
        output = next(o for o in case["outputs"] if o["kind"] == kind)
        if kind == "depth":
            self.assertEqual(output["format"], "bytes")
        else:
            self.assertEqual((output["format"], output["width"], output["height"]), ("bgra8", 32, 32))
        for mode in ("legacy", "direct"):
            result = self.replay(mode, self.slice, mode)
            self.assertEqual(result["metrics"]["draws_encoded"], prefix + count)
            self.assertEqual(result["metrics"]["draws_skipped"], 0)
            actual = self.root / mode / (output["name"] + ".bin")
            self.assertEqual(actual.read_bytes(), original[key])
        return case

    def test_exact_dcb_and_only_submitted_resources(self):
        build("triangle", self.source)
        obj = manifest(self.source)
        step = next(s for s in obj["steps"] if s.get("category") == "color")
        blob = (self.source / "data.bin").read_bytes()
        sentinel = bytes(range(256))
        obj["steps"].insert(0, dict(op="write", address=obj["regions"][0]["address"] + 0x2000,
                                    size=len(sentinel), offset=len(blob)))
        (self.source / "data.bin").write_bytes(blob + sentinel)
        save(self.source, obj)
        case = self.assert_replays("triangle", "color")
        data = (self.slice / "data.bin").read_bytes()
        self.assertNotIn(sentinel, data)
        cmd = next(s for s in case["steps"] if s["op"] == "gfx")
        self.assertEqual(data[cmd["offset"]:cmd["offset"] + cmd["size"]],
                         blob[step["offset"]:step["offset"] + step["size"]])
        # Exact GCN words and records, three uint16 indices, one color seed.
        self.assertEqual(len(data), step["size"] + 64 + 28 + 44 + 28 + 6 + 4096)
        self.assertEqual(sum(r["size"] for r in case["regions"]), 16384)

    def test_reconstruct_state_from_an_earlier_submission(self):
        build("triangle", self.source)
        obj = manifest(self.source)
        n = next(i for i, s in enumerate(obj["steps"]) if s["op"] == "gfx")
        step = obj["steps"][n]
        # Split DRAW_INDEX_OFFSET_2 from every register write, including the shaders.
        prefix = step["size"] - 20
        obj["steps"][n:n + 1] = [dict(step, size=prefix),
                                  dict(step, offset=step["offset"] + prefix, size=20)]
        save(self.source, obj)
        self.assert_replays("triangle", "color", commands="reconstructed")

    def test_prefix_required_before_selected_draw(self):
        build("depth-clip", self.source)
        self.assert_replays("depth-clip", "minus-w-to-w", draw=1, prefix=1, kind="depth")

    def test_texture_after_cpu_overwrite(self):
        build("texture", self.source)
        self.assert_replays("texture", "resample", draw=1)

    def test_buffer_after_ace_producer(self):
        build("mini-frame", self.source)
        self.assert_replays("mini-frame", "after-ace", draw=1)

    def assert_compute(self, queue):
        build("compute", self.source)
        case = self.capture(draw=queue, stage="compute")
        self.assertTrue(case["complete"], case["issues"])
        self.assertEqual(case["capture"]["queue"], queue)
        self.assertEqual(case["capture"]["dispatches"], 1)
        self.assertEqual(case["capture"]["draws"], 0)
        self.assertRegex(case["capture"]["cs_sha256"], r"^[a-f0-9]{64}$")
        steps = [s for s in case["steps"] if s["op"] in ("gfx", "asc")]
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["op"], "asc" if queue else "gfx")
        self.assertEqual(steps[0].get("queue", 0), queue)
        original = expected("compute")["lanes"]
        self.assertEqual((self.root / "source-result" / "lanes.bin").read_bytes(), original)
        # Only the 99 declared lanes belong to the shader. The last 29
        # words in the surrounding region are guard data, never an input.
        self.assertEqual(len(case["outputs"]), 1)
        output = case["outputs"][0]
        self.assertEqual((output["kind"], output["size"]), ("compute", 99 * 4))
        target = original[:99 * 4] if queue else struct.pack("<f", .25) * 99
        for mode in ("legacy", "direct"):
            result = self.replay(mode, self.slice, mode)
            self.assertEqual(result["metrics"]["compute_encoded"], 1)
            self.assertEqual(result["metrics"]["compute_skipped"], 0)
            actual = self.root / mode / (output["name"] + ".bin")
            self.assertEqual(actual.read_bytes(), target)

    def test_graphics_queue_compute(self):
        self.assert_compute(0)

    def test_ace_after_graphics_queue_compute(self):
        self.assert_compute(1)

    def test_count_crossing_boundary_is_incomplete(self):
        build("triangle", self.source)
        case = self.capture(count=2, code=3)
        self.assertFalse(case["complete"])
        self.assertIn("slice-crosses-submission-or-poll-boundary", case["issues"])
        self.replay("legacy", self.slice, "incomplete", code=3)

    def test_refuse_overwrite_and_implicit_capture(self):
        build("triangle", self.source)
        self.slice.mkdir()
        (self.slice / "preserve").write_bytes(b"untouched")
        self.replay("legacy", self.source, "existing", "--capture-output", self.slice, code=2)
        self.assertEqual([p.name for p in self.slice.iterdir()], ["preserve"])
        self.assertEqual((self.slice / "preserve").read_bytes(), b"untouched")
        self.replay("legacy", self.source, "plain")
        self.replay("direct", self.source, "strict", "--capture-output", self.root / "new", code=2)

    def test_preserve_derived_source(self):
        build("triangle", self.source)
        obj = manifest(self.source)
        save(self.source, dict(obj, origin="derived"))
        self.assert_replays("triangle", "color")

    def test_refuse_incomplete_source(self):
        build("triangle", self.source)
        obj = manifest(self.source)
        save(self.source, dict(obj, complete=False, issues=["missing-input"]))
        self.replay("legacy", self.source, "incomplete", "--capture-output", self.slice, code=2)
        self.assertFalse(self.slice.exists())


if __name__ == "__main__":
    BIN = Path(sys.argv.pop(1)).resolve()
    unittest.main()
