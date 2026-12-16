import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import armgt_compare_lut as lut


class LutBuilderTests(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name)
        self.shader = self.root / "cs-44.bin"
        self.destination = self.root / "case"
        self.manifest = self.root / "manifest.tsv"
        self.row = "44\t4\t4\t4\t2883780\t5016\t16\t16\t16\t0\tGFX\n"
        # Synthetic code with a gap at the declared metadata offset.
        self.code = struct.pack("<II", 0xBEEB03FF, 1237) + bytes(2469 * 4 - 8)
        self.shader.write_bytes(self.code)
        self.digest = hashlib.sha256(self.code).digest()
        key = patch.object(lut, "SHADER_SHA256", self.digest.hex())
        key.start()
        self.addCleanup(key.stop)

    def test_replayable_dispatch(self):
        self.manifest.write_text(self.row.replace("44\t", "14\t") + self.row)
        lut.build(self.shader, self.destination, mode=3.5)
        workload = json.loads((self.destination / "workload.json").read_text())
        data = (self.destination / "data.bin").read_bytes()
        self.assertEqual((workload["version"], workload["origin"], workload["complete"],
                          workload["issues"]), (1, "derived", True, []))
        self.assertEqual([step["op"] for step in workload["steps"]], ["write", "write", "gfx", "sync"])
        code, table, pm4, _ = workload["steps"]
        output, = workload["outputs"]
        self.assertEqual((output["kind"], output["format"], output["size"]),
                         ("compute", "bytes", 64**3 * 8))
        self.assertEqual(len(workload["regions"]), 3)
        previous = 0
        for region, item in zip(workload["regions"], [code, table, output]):
            self.assertEqual(region["address"], item["address"])
            self.assertGreaterEqual(region["address"], previous)
            self.assertEqual((region["address"] | region["size"]) % 16384, 0)
            self.assertGreaterEqual(region["size"], item["size"])
            previous = region["address"] + region["size"]
            self.assertLessEqual(previous, 1 << 40)
        self.assertEqual(data[:len(self.code)], self.code)
        record = struct.unpack_from("<8sI4x8s4x", data, 9904)
        self.assertEqual(record, (b"OrbShdr\0", len(self.code) << 8, self.digest[:8]))
        self.assertEqual(table["size"], 176)
        self.assertEqual(struct.unpack_from("<3I", data, table["offset"] + 16), (64, 64, 64))
        values = struct.unpack_from("<44f", data, table["offset"])
        self.assertEqual(values[8:12], (1, 3.5, 0, 1))
        self.assertEqual(values[32:], (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0))

        # Parse packet counts and SH indices independently of builder offsets.
        self.assertEqual(pm4["offset"] + pm4["size"], len(data))
        words = struct.unpack_from(f"<{pm4['size'] // 4}I", data, pm4["offset"])
        regs = {}
        while words[0] != 0xC0031502:
            self.assertEqual(words[0] & 0xC000FFFF, 0xC0007602)
            count = (words[0] >> 16) & 0x3FFF
            regs.update(enumerate(words[2:2 + count], start=words[1]))
            words = words[2 + count:]
        self.assertEqual(words[1:], (16, 16, 16, 1))
        self.assertEqual(regs[0x20C] << 8 | regs[0x20D] << 40, code["address"])
        self.assertEqual([regs[i] for i in range(0x204, 0x20A)], [0, 0, 0, 4, 4, 4])
        self.assertEqual((regs[0x212], regs[0x213]), (2883780, 5016))
        self.assertEqual([regs[i] for i in range(0x240, 0x248)],
                         [output["address"] >> 8, 0x1CC00000, 0xFC03F, 0xA1300977, 0x7E03F, 0, 0, 0])
        self.assertEqual([regs[i] for i in range(0x248, 0x24C)], [table["address"], 0, 176, 0x24FAC])

    def test_standalone_mode_and_no_clobber(self):
        lut.build(self.shader, self.destination)
        existing = (self.destination / "data.bin").read_bytes()
        with self.assertRaises(ValueError):
            lut.build(self.shader, self.destination, mode=-1)
        self.assertEqual((self.destination / "data.bin").read_bytes(), existing)

    def test_reject_stale_or_ambiguous_dispatch(self):
        for row in ("", self.row * 2, self.row.replace("5016", "0"),
                    self.row.replace("GFX", "ACE"), self.row.replace("16", "2")):
            self.manifest.write_text(row)
            with self.subTest(row=row), self.assertRaises(ValueError):
                lut.build(self.shader, self.destination)
        self.assertFalse(self.destination.exists())

    def test_reject_unverified_code_and_nonfinite_constants(self):
        for mode in (float("nan"), float("inf"), -1e39):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                lut.build(self.shader, self.destination, mode=mode)
        for data in (self.code[:-4], self.code + bytes(4), self.code[:-1] + b"\x01"):
            self.shader.write_bytes(data)
            with self.assertRaises(ValueError):
                lut.build(self.shader, self.destination)
        self.assertFalse(self.destination.exists())

    def test_lossless_thick1d_coordinates_and_channel_order(self):
        # Each storage bit independently selects one x, y or z coordinate.
        linear_bits = (0, 6, 12, 1, 7, 13, 2, 8, 3, 4, 5, 9, 10, 11, 14, 15, 16, 17)
        packed = bytearray(lut.SIZE)
        expected = bytearray(lut.SIZE)
        for i, bit in enumerate(linear_bits):
            channels = (i + 1, 0x8000, 0x7E01, 0xFC00)
            struct.pack_into("<4H", packed, 8 << i, *channels[::-1])
            struct.pack_into("<4H", expected, 8 << bit, *channels)
        self.assertEqual(lut.detile(packed), expected)
        with self.assertRaises(ValueError):
            lut.detile(packed[:-1])


if __name__ == "__main__":
    unittest.main()
