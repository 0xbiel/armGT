import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from armgt_compare_pixels import compare_output


def image(fmt, width, size, kind="color", height=1, **layout):
    return dict(name="target-1", kind=kind, format=fmt, size=size, width=width,
                height=height, **layout)


class ComparePixelsTest(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.reference = Path(private.name) / "reference.bin"
        self.candidate = Path(private.name) / "candidate.bin"

    def compare(self, spec, a, b, **kwargs):
        self.reference.write_bytes(a)
        self.candidate.write_bytes(b)
        result = compare_output(spec, self.reference, self.candidate, **kwargs)
        self.assertNotIn(str(self.reference.parent), json.dumps(result, allow_nan=False))
        return result

    def test_black_including_opaque_alpha(self):
        for fmt, pixel in (("rgba8", bytes([0, 0, 0, 255])),
                           ("bgra8", bytes([0, 0, 0, 0])),
                           ("rgba16f", struct.pack("<4e", 0, 0, 0, 1)),
                           ("rgba32f", struct.pack("<4f", 0, 0, 0, 1))):
            with self.subTest(fmt=fmt):
                data = pixel * 8
                result = self.compare(image(fmt, 4, len(data), height=2), data, data)
                self.assertEqual(result["status"], "match")
                self.assertEqual(result["elements"], 8)
                self.assertEqual(result["reference_nonzero"], 0)
                self.assertTrue(result["reference_flat"])
                self.assertTrue(result["identical_blank"])
                self.assertEqual(result["max_abs"], 0)
                self.assertIsNone(result["first_mismatch"])
                self.assertIsNone(result["mismatch_bounds"])

    def test_alpha_is_compared_and_compute_counts_all_channels(self):
        opaque = bytes([0, 0, 0, 255])
        diff = self.compare(image("bgra8", 1, 4), opaque, bytes(4))
        self.assertEqual(diff["first_mismatch"], dict(x=0, y=0, z=0, channel=3))
        self.assertFalse(diff["identical_blank"])
        compute = self.compare(image("rgba8", 1, 4, "compute"), opaque, opaque)
        self.assertEqual(compute["candidate_nonzero"], 1)
        self.assertFalse(compute["identical_blank"])

    def test_padded_3d_pixel_counts_bounds_and_statistics(self):
        spec = image("rgba8", 3, 60, height=2, depth=2, row_bytes=15)
        ref = bytes(60)
        candidate = bytearray(ref)
        for row in range(4):
            candidate[row * 15 + 12:row * 15 + 15] = b"pad"
        same = self.compare(spec, ref, candidate)
        self.assertEqual(same["status"], "match")
        self.assertTrue(same["padding_differs"])
        self.assertTrue(same["identical_blank"])
        self.assertEqual(same["reference_sha256"], hashlib.sha256(ref).hexdigest())
        self.assertEqual(same["candidate_sha256"], hashlib.sha256(candidate).hexdigest())
        candidate[15 + 8 + 1:15 + 8 + 3] = bytes([3, 4])
        candidate[30] = 12
        diff = self.compare(spec, ref, candidate)
        self.assertEqual(diff["status"], "mismatch")
        self.assertEqual(diff["elements"], 12)
        self.assertEqual(diff["mismatched"], 2)
        self.assertEqual(diff["exact_mismatches"], 2)
        self.assertEqual(diff["candidate_nonzero"], 2)
        self.assertFalse(diff["candidate_flat"])
        self.assertEqual(diff["first_mismatch"], dict(x=2, y=1, z=0, channel=1))
        self.assertEqual(diff["mismatch_bounds"],
                         dict(min=dict(x=0, y=0, z=0), max=dict(x=2, y=1, z=1)))
        self.assertEqual(diff["max_abs"], 12)
        self.assertAlmostEqual(diff["mean_abs"], 19 / 48)
        self.assertAlmostEqual(diff["rmse"], 13 / math.sqrt(48))
        self.assertIsNone(diff["max_ulp"])

    def test_raw_tiled_buffers_always_exact_across_blocks(self):
        n = 1024 * 1024 + 31
        spec = dict(name="tiled", kind="texture", size=n, format="bytes")
        ref = bytes(n)
        cand = bytearray(ref)
        cand[-31], cand[-1] = 1, 9
        diff = self.compare(spec, ref, cand, atol=255, max_ulp=128)
        self.assertEqual(diff["status"], "mismatch")
        self.assertEqual(diff["elements"], n)
        self.assertEqual(diff["mismatched"], 2)
        self.assertEqual(diff["reference_nonzero"], 0)
        self.assertEqual(diff["candidate_nonzero"], 2)
        self.assertTrue(diff["reference_flat"])
        self.assertFalse(diff["candidate_flat"])
        self.assertEqual(diff["first_mismatch"], {"offset": n - 31})
        self.assertEqual(diff["mismatch_bounds"],
                         dict(min={"offset": n - 31}, max={"offset": n - 1}))
        self.assertAlmostEqual(diff["mean_abs"], 10 / n)
        self.assertEqual(self.compare(spec, ref, ref)["status"], "match")
        cand[0] = 3
        diff = self.compare(spec, ref, cand)
        self.assertEqual(diff["mismatch_bounds"], dict(min={"offset": 0}, max={"offset": n - 1}))
        self.assertEqual(diff["exact_mismatches"], 3)
        self.assertEqual(diff["max_abs"], 9)

    def test_exact_nonuniform_integer_words(self):
        for fmt, data in (("rgba8", bytes([0, 0, 0, 255, 0, 0, 1, 0])),
                          ("r16u", struct.pack("<2H", 0x8000, 0)),
                          ("r32u", struct.pack("<2I", 0, 0x80000000))):
            with self.subTest(fmt=fmt):
                result = self.compare(image(fmt, 2, len(data)), data, data)
                self.assertEqual(result["status"], "match")
                self.assertFalse(result["reference_flat"])
                self.assertFalse(result["candidate_flat"])
                self.assertEqual(result["reference_nonzero"], 1)
                self.assertEqual(result["candidate_nonzero"], 1)

    def test_float_row_and_padding_cross_block_boundaries(self):
        width = 131073
        stride = width * 2 + 262145
        spec = image("r16f", width, 2 * stride, "depth", height=2, row_bytes=stride)
        data = bytearray(2 * stride)
        data[stride:stride + 2 * width] = struct.pack("<e", 1) * width
        candidate = bytearray(data)
        candidate[stride - 1] = 255
        struct.pack_into("<H", candidate, stride + (width - 1) * 2, 0x3c01)
        result = self.compare(spec, data, candidate)
        self.assertEqual(result["mismatched"], 1)
        self.assertEqual(result["max_ulp"], 1)
        self.assertEqual(result["first_mismatch"], dict(x=width - 1, y=1, z=0, channel=0))
        self.assertTrue(result["padding_differs"])
        self.assertFalse(result["reference_flat"])
        self.assertEqual(result["reference_nonzero"], width)

    def test_unsigned_components_and_reference_relative_tolerance(self):
        for fmt, code, limit in (("r16u", "H", 65535), ("r32u", "I", 4294967295)):
            with self.subTest(fmt=fmt):
                ref = struct.pack("<2" + code, 0, limit)
                cand = struct.pack("<2" + code, limit, 0)
                spec = image(fmt, 2, len(ref), "buffer")
                diff = self.compare(spec, ref, cand, rtol=1, max_ulp=0xffffffff)
                self.assertEqual(diff["status"], "mismatch")
                self.assertEqual(diff["exact_mismatches"], 2)
                self.assertEqual(diff["mismatched"], 1)
                self.assertEqual(diff["max_abs"], limit)
                self.assertEqual(diff["rmse"], limit)
                tol = self.compare(spec, ref, cand, atol=limit)
                self.assertEqual(tol["status"], "within_tolerance")
                self.assertEqual(tol["mismatched"], 0)
                self.assertIsNone(tol["first_mismatch"])

    def test_half_and_float_ulp_near_negative_one_and_zero(self):
        for fmt, code, sign, one in (("r16f", "H", 0x8000, 0x3c00),
                                     ("r32f", "I", 0x80000000, 0x3f800000)):
            with self.subTest(fmt=fmt):
                ref = struct.pack("<4" + code, sign + one, sign, sign + 1, one)
                cand = struct.pack("<4" + code, sign + one + 1, 0, 1, one - 1)
                spec = image(fmt, 4, len(ref), "depth")
                diff = self.compare(spec, ref, cand, max_ulp=1)
                self.assertEqual(diff["max_ulp"], 2)
                self.assertEqual(diff["exact_mismatches"], 3)
                self.assertEqual(diff["mismatched"], 1)
                self.assertEqual(diff["first_mismatch"], dict(x=2, y=0, z=0, channel=0))
                tol = self.compare(spec, ref, cand, max_ulp=2)
                self.assertEqual(tol["status"], "within_tolerance")

    def test_hdr_finite_pairs_and_tolerance_per_channel(self):
        spec = image("rgba32f", 1, 16)
        ref = struct.pack("<4f", -1000, 0.25, 0, 1)
        cand = struct.pack("<4f", -1002, 0.5, 0.125, 1)
        diff = self.compare(spec, ref, cand, rtol=.002, atol=.125)
        self.assertEqual(diff["mismatched"], 1)
        self.assertEqual(diff["first_mismatch"]["channel"], 1)
        self.assertEqual(diff["finite_pairs"], 4)
        self.assertEqual(diff["max_abs"], 2)
        self.assertEqual(diff["mean_abs"], 2.375 / 4)
        self.assertEqual(self.compare(spec, ref, cand, rtol=.002, atol=.25)["status"],
                         "within_tolerance")

    def test_nan_always_fails_signed_infinities_and_finite_pairs(self):
        spec = image("rgba16f", 1, 8)
        ref = struct.pack("<4e", math.nan, math.inf, -math.inf, 2)
        cand = struct.pack("<4e", math.nan, -math.inf, 3, 1)
        diff = self.compare(spec, ref, cand, max_ulp=0xffffffff, atol=1e12)
        self.assertEqual(diff["status"], "mismatch")
        self.assertEqual(diff["reference_nonfinite"], 3)
        self.assertEqual(diff["candidate_nonfinite"], 2)
        self.assertEqual(diff["finite_pairs"], 1)
        self.assertEqual(diff["mean_abs"], 1)
        self.assertEqual(diff["mismatched"], 1)
        self.assertEqual(diff["first_mismatch"]["channel"], 0)
        self.assertEqual(self.compare(spec, ref, ref)["status"], "mismatch")
        spec = image("r32f", 1, 4, "depth")
        inf = struct.pack("<f", math.inf)
        same = self.compare(spec, inf, inf)
        self.assertEqual(same["status"], "match")
        for key in ("mean_abs", "max_abs", "rmse", "max_ulp"):
            self.assertIsNone(same[key])
        for other in (-math.inf, math.nan, 0):
            other_result = self.compare(spec, inf, struct.pack("<f", other))
            self.assertEqual(other_result["status"], "mismatch")

    def test_invalid_inputs_are_bounded_and_do_not_leak_paths(self):
        valid = image("rgba8", 1, 4)
        invalid = [None, [], {}, dict(valid, name="../private.bin"), dict(valid, name="a" * 65),
                   dict(valid, kind={}), dict(valid, format=[]), dict(valid, size=2**26+1),
                   dict(valid, width=0), dict(valid, width=2**80), dict(valid, depth=-1),
                   dict(valid, height=True), dict(valid, row_bytes=3), dict(valid, row_bytes=5),
                   dict(valid, size=4.0), dict(valid, height=2)]
        for spec in invalid:
            with self.subTest(spec=spec):
                result = self.compare(spec, bytes(4), bytes(4))
                self.assertEqual(result["status"], "invalid")
                self.assertNotIn("private.bin", json.dumps(result))
        for kwargs in (dict(atol=math.inf), dict(atol=True), dict(rtol=-1),
                       dict(rtol=math.nan), dict(rtol="5"), dict(atol=10**400),
                       dict(max_ulp=False), dict(max_ulp=-1), dict(max_ulp=2**32)):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self.compare(valid, bytes(4), bytes(4), **kwargs)["status"],
                                 "invalid")

    def test_unavailable_or_malformed_files_never_pass(self):
        valid = image("rgba8", 1, 4)
        self.reference.write_bytes(bytes(4))
        for kind in ("missing", "short", "long", "directory", "symlink", "fifo"):
            with self.subTest(kind=kind):
                path = self.reference.parent / kind
                if kind == "short":
                    path.write_bytes(bytes(3))
                elif kind == "long":
                    path.write_bytes(bytes(5))
                elif kind == "directory":
                    path.mkdir()
                elif kind == "symlink":
                    path.symlink_to(self.reference)
                elif kind == "fifo":
                    os.mkfifo(path)
                result = compare_output(valid, self.reference, path)
                self.assertEqual(result["status"], "invalid")
                self.assertIn("candidate", result["error"])
                self.assertNotIn(str(path.parent), json.dumps(result, allow_nan=False))
        self.assertIn("reference", compare_output(valid, self.candidate, self.reference)["error"])


if __name__ == "__main__":
    unittest.main()
