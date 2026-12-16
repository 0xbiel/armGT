#!/usr/bin/env python3
"""Offline selection needs no SDK or game installation."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import precompile_metal_libraries as libs


def key(data):
    return hashlib.sha256(data).hexdigest()


def request(data, start, cost, offline=0):
    return (f"[armgt-race-library] start={start} ns={cost} offline={offline} "
            f"sha256={key(data)}\n")


def block(data, kind=1):
    return libs.STAGE_HEADER.pack(1, 2, 0, kind << 24, 1, len(data), 0, 0, 0) + b"x" + data


class RaceLibraries(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "next"
        self.log = self.root / "daemon.log"
        self.stages = self.root / "armgt_spirv_msl_v2.bin"
        self.stages.write_bytes(libs.PACKED_STAGE_MAGIC + block(b"unused") + block(b"fast") +
                                block(b"late", libs.COMPUTE_STAGE) + block(b"fast") + block(b"grid"))
        self.trace = (request(b"fast", 10, 5000, 1) +
                      "[armgt-race] phase=loading ns=20\n" + request(b"grid", 25, 10000000) +
                      "[armgt-race] phase=countdown ns=30\n"
                      "[armgt-race] phase=racing ns=40\n" +
                      request(b"late", 95, 250000000) + request(b"missing", 98, 900000000) +
                      "[armgt-race] phase=complete ns=100\n" +
                      request(b"unused", 101, 999999999) + "[armgt-race] complete plan=3\n")
        self.log.write_text(self.trace)

    def test_select_whole_race_including_compute(self):
        weights = libs.race_weights(self.log)
        self.assertIn(key(b"missing"), weights)
        self.assertNotIn(key(b"unused"), weights)
        candidates = libs.ranked_stages(self.stages, weights)
        self.assertEqual([digest for digest, _ in candidates], list(map(key, (b"late", b"grid", b"fast"))))
        with self.stages.open("rb") as stream:
            self.assertEqual(list(libs.read_stage_sources(stream, compute_only=True)), [b"late"])

    def test_preserve_offline_compute_missing_from_trace(self):
        # A previous warmup hit never went through the demand-load path.
        with self.stages.open("ab") as stream:
            stream.write(block(b"warm", libs.COMPUTE_STAGE) * 2)
        old = self.root / libs.FOLDER
        old.mkdir()
        warm = old / (key(b"warm") + ".metallib")
        warm.write_bytes(b"MTLBcached")
        unit = max(warm.stat().st_size, warm.stat().st_blocks * 512, 4096)

        def fake(source, output):
            self.assertNotEqual(source, b"warm")
            output.write_bytes(b"MTLBcached")
            return True

        with patch.object(libs, "compile_one", fake):
            self.assertEqual(libs.build_race(self.root, self.out, [self.log], 2, 2 * unit), 0)
        saved = self.out / libs.FOLDER
        self.assertEqual({p.stem for p in saved.iterdir()}, {key(b"late"), key(b"warm")})
        self.assertEqual((saved / warm.name).read_bytes(), warm.read_bytes())

    def test_compute_alone_cannot_validate_an_unrelated_trace(self):
        self.assertEqual(libs.ranked_stages(self.stages, {key(b"unknown"): 10000}), [])

    def test_ignore_incomplete_and_mixed_runs(self):
        for text in (self.trace.split("[armgt-race] complete")[0],
                     self.trace.replace("phase=racing", "phase=grid"),
                     self.trace.replace("phase=loading ns=20", "phase=loading ns=50"),
                     "[armgt-race] phase=loading ns=1\n" + self.trace):
            self.log.write_text(text)
            with self.assertRaises(ValueError):
                libs.race_weights(self.log)

    def test_commit_in_priority_order_with_bounded_storage(self):
        def fake(source, output):
            output.write_bytes(b"MTLB" + source + bytes(5000))
            return True

        # Use the local filesystem's allocation granularity.
        sample = self.root / "size"
        fake(b"late", sample)
        budget = max(sample.stat().st_size, sample.stat().st_blocks * 512)
        with patch.object(libs, "compile_one", fake):
            self.assertEqual(libs.build_race(self.root, self.out, [self.log], 3, budget), 0)
            with self.assertRaises(ValueError):
                libs.build_race(self.root, self.out, [self.log], 1, budget)
        self.assertEqual([p.stem for p in (self.out / libs.FOLDER).iterdir()], [key(b"late")])
        self.assertFalse((self.root / libs.FOLDER).exists())

    def test_full_selection_reuses_known_libraries_and_drains_workers(self):
        old = self.root / libs.FOLDER
        old.mkdir()
        known = old / (key(b"fast") + ".metallib")
        known.write_bytes(b"MTLBcached")

        def fake(source, output):
            self.assertNotEqual(source, b"fast")
            output.write_bytes(b"MTLB" + source)
            return True

        with patch.object(libs, "compile_one", fake):
            self.assertEqual(libs.build_race(self.root, self.out, [self.log], 4, 1048576), 0)
        files = list((self.out / libs.FOLDER).iterdir())
        self.assertEqual(len(files), 3)
        self.assertEqual((self.out / libs.FOLDER / known.name).read_bytes(), known.read_bytes())
        self.assertEqual(known.read_bytes(), b"MTLBcached")

    def test_invalid_stage_never_publishes(self):
        self.stages.write_bytes(self.stages.read_bytes()[:-2])
        with self.assertRaises(ValueError):
            libs.build_race(self.root, self.out, [self.log], 1, 1048576)
        self.assertFalse((self.out / libs.FOLDER).exists())

    def test_interactive_menu_and_track_share_a_bounded_cache(self):
        # A manual session has no race markers. It cannot certify a race.
        self.log.write_text(request(b"grid", 1, 1500000000) +
                            request(b"fast", 2, 2000000) + request(b"fast", 3, 1000000))
        with self.assertRaises(ValueError):
            libs.race_weights(self.log)
        weights = libs.session_weights(self.log)
        self.assertGreater(weights[key(b"grid")], weights[key(b"fast")])
        folder = self.root / libs.FOLDER
        folder.mkdir()
        compute = folder / (key(b"late") + ".metallib")
        compute.write_bytes(b"MTLB" + bytes(5000))
        unit = max(compute.stat().st_size, compute.stat().st_blocks * 512)
        original = compute.stat().st_ino

        def fake(source, output):
            self.assertIn(source, (b"grid", b"fast"))
            output.write_bytes(b"MTLB" + bytes(5000))
            return True

        def extend():
            return libs.build_race(self.root, self.root, [self.log], 2, unit * 2, extend_session=True)

        with patch.object(libs, "compile_one", fake):
            self.assertEqual(extend(), 0)
        with patch.object(libs, "compile_one", side_effect=AssertionError("budget already full")):
            self.assertEqual(extend(), 0)
        self.assertEqual(compute.stat().st_ino, original)
        self.assertEqual({p.stem for p in folder.iterdir()}, {key(b"late"), key(b"grid")})

    def test_interactive_never_replaces_files_or_publishes_invalid_output(self):
        folder = self.root / libs.FOLDER
        folder.mkdir()
        self.log.write_text(request(b"grid", 1, 15000000) + request(b"fast", 2, 1000))
        race = folder / (key(b"grid") + ".metallib")
        existing = folder / (key(b"late") + ".metallib")
        existing.symlink_to(self.stages)

        def fake(source, output):
            if source == b"grid":
                race.write_bytes(b"MTLBwinner")
                output.write_bytes(b"MTLBother")
            else:
                self.assertEqual(source, b"fast")
                output.write_bytes(b"truncated")
            return True

        with patch.object(libs, "compile_one", fake):
            result = libs.build_race(self.root, self.root, [self.log], 1, 1048576, extend_session=True)
        self.assertEqual(result, 1)
        self.assertEqual(race.read_bytes(), b"MTLBwinner")
        self.assertTrue(existing.is_symlink())
        self.assertEqual(len(list(folder.iterdir())), 2)

    def test_reject_empty_or_oversized_session(self):
        for data in ("", request(b"grid", 1, 1000) * 8193):
            self.log.write_text(data)
            with self.assertRaises(ValueError):
                libs.session_weights(self.log)

    def test_interactive_final_translation_only_in_warm_list(self):
        source = b"final variant"
        self.log.write_text(request(source, 1, 15000000))
        warm = self.root / "armgt_msl_warm_v1.bin"
        warm.write_bytes(libs.MAGIC + libs.HEADER.pack(0, 0, 3, len(source)) + b"foo" + source)
        folder = self.root / libs.FOLDER
        folder.mkdir()
        (folder / (key(b"late") + ".metallib")).write_bytes(b"MTLBcached")

        def fake(data, output):
            self.assertEqual(source, data)
            output.write_bytes(b"MTLB" + data)
            return True

        with patch.object(libs, "compile_one", fake):
            self.assertEqual(libs.build_race(self.root, self.root, [self.log], 1, 1048576,
                                             extend_session=True), 0)
        self.assertEqual((folder / (key(source) + ".metallib")).read_bytes(), b"MTLB" + source)


if __name__ == "__main__":
    unittest.main()
