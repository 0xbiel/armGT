import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from armgt_compare_fixtures import build, expected, fixtures


class CompareFixtures(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def bundle(self, name):
        path = self.root / name
        build(name, path)
        self.assertEqual({p.name for p in path.iterdir()}, {"workload.json", "data.bin"})
        return json.loads((path / "workload.json").read_bytes()), (path / "data.bin").read_bytes()

    def test_self_contained_and_deterministic(self):
        for name in fixtures():
            with self.subTest(name=name):
                manifest, data = self.bundle(name)
                self.assertEqual(manifest["version"], 1)
                self.assertEqual(manifest["name"], name)
                self.assertEqual(manifest["origin"], "synthetic")
                self.assertIs(manifest["complete"], True)
                self.assertEqual(manifest["issues"], [])
                other = self.root / "repeat" / name
                build(name, other)
                for filename in ("workload.json", "data.bin"):
                    self.assertEqual((self.root / name / filename).read_bytes(), (other / filename).read_bytes())

                region, = manifest["regions"]
                start = region["address"]
                end = start + region["size"]
                self.assertEqual(start % 16384, 0)
                self.assertEqual(end % 16384, 0)
                self.assertLessEqual(end, 1 << 40)
                self.assertLessEqual(region["size"], 1 << 20)
                self.assertLessEqual(len(data), 1 << 20)
                cursor = 0
                for step in manifest["steps"]:
                    if step["op"] in ("done", "sync"):
                        continue
                    self.assertEqual(step["offset"], cursor)
                    self.assertGreater(step["size"], 0)
                    self.assertEqual(step["size"] % 4, 0)
                    cursor += step["size"]
                    if step["op"] == "write":
                        self.assertGreaterEqual(step["address"], start)
                        self.assertLessEqual(step["address"] + step["size"], end)
                        continue
                    self.assertIn(step["op"], ("gfx", "asc"))
                    # Traverse PM4 packets independently of the generator.
                    offset = step["offset"]
                    while offset < cursor:
                        header, = struct.unpack_from("<I", data, offset)
                        self.assertEqual(header >> 30, 3)
                        offset += 4 * (2 + ((header >> 16) & 0x3FFF))
                    self.assertEqual(offset, cursor)
                self.assertEqual(cursor, len(data))

                oracle = expected(name)
                self.assertCountEqual([o["name"] for o in manifest["outputs"]], oracle)
                for output in manifest["outputs"]:
                    self.assertGreaterEqual(output["address"], start)
                    self.assertLessEqual(output["address"] + output["size"], end)
                    self.assertEqual(len(oracle[output["name"]]), output["size"])
                    self.assertTrue(any(oracle[output["name"]]))

    def test_triangle_coverage_and_strip_control(self):
        oracle = expected("triangle")
        self.assertEqual(oracle, expected("unsupported"))
        pixels = struct.unpack("<1024I", oracle["color"])
        self.assertEqual(pixels.count(0xFF4000BF), 192)
        self.assertEqual(pixels.count(0xFF000000), 832)
        self.assertEqual(pixels[8 * 32 + 8], 0xFF4000BF)
        self.assertEqual(pixels[4 * 32 + 26:4 * 32 + 28], (0xFF4000BF, 0xFF000000))
        self.assertEqual(pixels[19 * 32 + 4:19 * 32 + 6], (0xFF4000BF, 0xFF000000))
        # The negative control changes one register. The vertex program,
        # fragment program, index data, target and DMA must remain identical.
        _, triangle = self.bundle("triangle")
        _, strip = self.bundle("unsupported")
        self.assertEqual(len(triangle), len(strip))
        self.assertEqual([(a, b) for a, b in zip(triangle, strip) if a != b], [(4, 5)])

    def test_depth_clip_changes_one_register_and_preserves_coverage(self):
        manifest, data = self.bundle("depth-clip")
        # The two draws use the same render target. Only PA_CL_CLIP_CNTL
        # bit 19 differs. Capture each result before the next clear.
        commands = [data[s["offset"]:s["offset"] + s["size"]] for s in manifest["steps"]
                    if s.get("category") in ("minus-w-to-w", "zero-to-w")]
        first, second = commands
        field = struct.pack("<II", 0xC0016900, 0x204)
        self.assertEqual(first.count(field), 1)
        self.assertEqual(first.replace(field + struct.pack("<I", 0), field + struct.pack("<I", 1 << 19)),
                         second)
        self.assertNotEqual(first, second)
        oracle = expected("depth-clip")
        gl = struct.unpack("<32768f", oracle["minus-w-to-w"])
        dx = struct.unpack("<32768f", oracle["zero-to-w"])
        self.assertEqual(gl.count(.625), 6112)
        self.assertEqual(dx.count(.25), 6112)
        self.assertEqual(gl.count(.5), 26656)
        self.assertEqual(dx.count(.5), 26656)
        self.assertEqual([x == .625 for x in gl], [x == .25 for x in dx])
        self.assertTrue(all(o["format"] == "bytes" for o in manifest["outputs"]))

    def test_depth_test_requires_visible_pixels(self):
        manifest, data = self.bundle("depth-visibility")
        output, = manifest["outputs"]
        self.assertEqual((output["width"], output["height"], output["format"]), (256, 128, "bgra8"))
        # Clear and raster to different color targets. A black render with
        # two submitted draws must fail comparison independently of counters.
        draw = next(s for s in manifest["steps"] if s.get("category") == "depth-visibility")
        commands = data[draw["offset"]:draw["offset"] + draw["size"]]
        self.assertIn(struct.pack("<3I", 0xC0016900, 0x204, 0), commands)
        self.assertIn(struct.pack("<3I", 0xC0016900, 0x200, 0x66), commands)
        self.assertEqual(commands.count(struct.pack("<5I", 0xC0033500, 3, 0, 3, 0)), 2)
        pixels = struct.unpack("<32768I", expected("depth-visibility")["visible"])
        self.assertEqual(pixels.count(0xFF4000BF), 6112)
        self.assertEqual(pixels.count(0xFF000000), 26656)
        self.assertEqual(pixels[16 * 256 + 221:16 * 256 + 223], (0xFF4000BF, 0xFF000000))
        self.assertEqual(pixels[79 * 256 + 32:79 * 256 + 34], (0xFF4000BF, 0xFF000000))

    def test_mini_frame_observes_distinct_producers(self):
        manifest, _ = self.bundle("mini-frame")
        steps = manifest["steps"]
        self.assertEqual([s["queue"] for s in steps if s["op"] == "asc"], [1])
        self.assertEqual([s["category"] for s in steps if s.get("category", "readback") != "readback"],
                         ["gfx-fill", "after-gfx", "ace-fill", "after-ace", "after-cpu",
                          "sample", "resample", "depth-clear"])
        self.assertEqual(len({o["address"] for o in manifest["outputs"]}), 7)
        oracle = expected("mini-frame")
        for name, red in (("after-gfx", 64), ("after-ace", 128), ("after-cpu", 255),
                          ("sample", 64), ("resample", 128)):
            self.assertEqual(oracle[name][4 * (8 * 32 + 8) + 2], red)
        self.assertEqual(oracle["sample"], expected("texture")["sample"])
        self.assertEqual(oracle["resample"], expected("texture")["resample"])
        self.assertEqual(oracle["after-gfx"], expected("buffer")["before"])
        self.assertEqual(oracle["after-ace"], expected("buffer")["after"])
        self.assertEqual(oracle["depth"], struct.pack("<f", .25) * (256 * 128))
        depth = next(o for o in manifest["outputs"] if o["name"] == "depth")
        self.assertEqual(depth["format"], "bytes")
        self.assertNotIn("width", depth)
        self.assertEqual(oracle["depth"], expected("depth")["depth"])

    def test_compute_predicate_descriptor_and_cpu_patch(self):
        lanes = struct.unpack("<128I", expected("compute")["lanes"])
        self.assertEqual(lanes[:47], (0x3F000000,) * 47)
        self.assertEqual(lanes[47:99], (0x3E800000,) * 52)
        self.assertEqual(lanes[99:], (0x33333333,) * 29)
        patched = struct.unpack("<128I", expected("mini-frame")["lanes"])
        self.assertEqual(patched, (0x3F800000,) + lanes[1:])

    def test_preserves_existing_files(self):
        with self.assertRaises(ValueError):
            build("missing", self.root / "missing")
        self.assertFalse((self.root / "missing").exists())
        path = self.root / "data.bin"
        path.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            build("triangle", self.root)
        self.assertEqual(path.read_bytes(), b"existing")
        self.assertFalse((self.root / "workload.json").exists())


if __name__ == "__main__":
    unittest.main()
