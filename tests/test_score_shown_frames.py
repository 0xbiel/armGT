import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCORER = Path(__file__).resolve().parents[1] / "scripts" / "score_shown_frames.py"
NATIVE_TRACE = """\
schema=native_metal_present_v1
header clock=mach_absolute_time_ns arm_ns=1 close_ns=9000000000
scanout seq=1 submit_ns=500000000 present_ns=1000000000
scanout seq=2 submit_ns=1200000000 present_ns=7000000000
scanout seq=3 submit_ns=1300000000 present_ns=2000000000
scanout seq=4 submit_ns=3000000000 present_ns=0
scanout seq=5 submit_ns=8000000000 present_ns=unresolved
end rows=5 first_untracked_submit_ns=0
"""


class NativeMetalScoreTest(unittest.TestCase):
    def score(self, trace=NATIVE_TRACE, end_ns=7000000000, resolution=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.txt"
            path.write_text(trace, encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(SCORER), str(path), "--start-ns", "1000000000",
                 "--end-ns", str(end_ns),
                 *(["--require-resolution", resolution] if resolution else [])],
                capture_output=True, text=True,
            )

    def test_uses_presentation_order_and_full_requested_interval(self):
        result = self.score()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["duration_s"], 6)
        self.assertEqual(report["unique_game_flips"], 2)
        self.assertEqual(report["fps"], 2 / 6)
        self.assertEqual(report["frame_p95_ms"], 5000)
        self.assertEqual(report["frame_max_ms"], 5000)
        self.assertEqual(report["frame_gaps_over_25ms"], 1)
        self.assertEqual(report["frame_gaps_over_1s"], 1)
        self.assertEqual(report["frame_gaps_over_100ms_total_s"], 5)
        self.assertEqual(report["frame_gaps_over_50ms_excess_s"], 4.95)
        self.assertEqual(report["submit_to_present_p50_ms"], 700)
        self.assertEqual(report["submit_to_present_p99_ms"], 5800)
        self.assertEqual(report["min_unique_flips_per_full_second"], 0)
        self.assertEqual(report["full_seconds_below_30"], 6)
        self.assertEqual(report["full_seconds_below_60"], 6)
        self.assertEqual(report["skipped_drawables_submitted"], 1)

    def test_stall_counts_use_strict_thresholds_and_whole_intervals(self):
        stamps = [1_100_000_000, 1_150_000_000, 1_250_000_000, 1_500_000_000, 2_500_000_000]
        trace = NATIVE_TRACE.split("scanout ", 1)[0] + "".join(
            f"scanout seq={i} submit_ns={t - 1} present_ns={t}\n"
            for i, t in enumerate(stamps, 1)
        ) + "end rows=5 first_untracked_submit_ns=0\n"
        result = self.score(trace)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["frame_gaps_over_50ms"], 3)
        self.assertEqual(report["frame_gaps_over_100ms"], 2)
        self.assertEqual(report["frame_gaps_over_250ms"], 1)
        self.assertEqual(report["frame_gaps_over_1s"], 0)
        self.assertEqual(report["frame_gaps_over_100ms_total_s"], 1.25)
        self.assertEqual(report["frame_gaps_over_50ms_excess_s"], 1.2)

    def test_native_race_thresholds_are_strict_and_count_distinct_presentations(self):
        t = 1_100_000_000
        rows = [NATIVE_TRACE.split("scanout ", 1)[0]]
        for i, gap in enumerate((0, 16_660_000, 16_660_001, 16_670_000, 16_670_001, 33_330_000, 33_330_001, 0), 1):
            t += gap
            rows.append(f"scanout seq={i} submit_ns={t-1} present_ns={t}\n")
        result = self.score("".join(rows) + "end rows=8 first_untracked_submit_ns=0\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["frame_gap_samples"], 6)
        self.assertEqual(report["frame_gaps_at_most_16_66ms"], 1)
        self.assertAlmostEqual(report["frame_percent_at_most_16_66ms"], 100 / 6)
        self.assertEqual(report["frame_gaps_over_16_67ms"], 3)
        self.assertEqual(report["frame_gaps_over_33_33ms"], 1)

    def test_native_counts_each_display_time_once(self):
        trace = NATIVE_TRACE.replace("present_ns=7000000000", "present_ns=2000000000")
        result = self.score(trace)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["unique_game_flips"], 1)
        self.assertEqual(report["frame_gap_samples"], 0)
        self.assertIsNone(report["frame_percent_at_most_16_66ms"])
        self.assertEqual(report["same_timestamp_drawables"], 1)
        self.assertEqual(report["skipped_drawables_submitted"], 1)
        self.assertAlmostEqual(report["fps"], 1 / 6)
        self.assertEqual(report["submit_to_present_p99_ms"], 800.0)
        self.assertEqual(report["source_sizes"], {"unknown": 2})

    def test_native_size_checks_both_textures_within_interval(self):
        sizes = "source=1920x1080 drawable=1920x1080"
        trace = NATIVE_TRACE.replace("scanout ", f"scanout {sizes} ")
        # A menu frame on the exclusive boundary must not count.
        trace = trace.replace(sizes, "source=1280x720 drawable=1920x1080", 1)
        result = self.score(trace, resolution="1920x1080")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["source_sizes"], {"1920x1080": 2})
        self.assertEqual(report["drawable_sizes"], {"1920x1080": 2})
        for field in ("source", "drawable"):
            changed = trace.replace(f"{sizes} seq=3", sizes.replace(
                f"{field}=1920x1080", f"{field}=1280x720") + " seq=3")
            result = self.score(changed, resolution="1920x1080")
            self.assertEqual(result.returncode, 2)
            self.assertIn("resolution", result.stderr)

    def test_rejects_unverified_and_invalid_sizes(self):
        result = self.score(resolution="1920x1080")
        self.assertEqual(result.returncode, 2)
        self.assertIn("resolution", result.stderr)
        for sizes in ("source=1920x1080", "source=1x1 drawable=0x1080"):
            result = self.score(NATIVE_TRACE.replace("scanout ", f"scanout {sizes} "))
            self.assertEqual(result.returncode, 2)
            self.assertIn("resolution", result.stderr)

    def test_second_boundary_and_partial_second(self):
        rows = []
        for i in range(1, 122):
            t = 1_000_000_000 + i * 1_000_000_000 // 60
            rows.append(f"scanout seq={i} submit_ns={t-1} present_ns={t}")
        trace = "\n".join([*NATIVE_TRACE.splitlines()[:2], *rows, "end rows=121 first_untracked_submit_ns=0"])
        report = json.loads(self.score(trace, end_ns=3_020_000_000).stdout)
        self.assertEqual(report["full_seconds"], 2)
        self.assertEqual(report["unique_game_flips"], 121)
        self.assertEqual(report["min_unique_flips_per_full_second"], 60)
        self.assertEqual(report["full_seconds_below_60"], 0)
        self.assertEqual(report["frame_gaps_over_25ms"], 0)
        self.assertEqual(report["frame_p99_ms"], 16.666667)

    def test_short_window_without_a_full_second(self):
        report = json.loads(self.score(end_ns=1_900_000_000).stdout)
        self.assertEqual(report["full_seconds"], 0)
        self.assertEqual(report["full_seconds_below_30"], 0)
        self.assertIsNone(report["min_unique_flips_per_full_second"])
        self.assertIsNone(report["frame_p99_ms"])
        self.assertIsNone(report["submit_to_present_p99_ms"])
        self.assertEqual(report["frame_gaps_over_50ms_excess_s"], 0)

    def test_thirty_fps_average_can_hide_a_slow_second(self):
        rows = []
        for second, count in enumerate([29, 30, 31], start=1):
            for frame in range(1, count + 1):
                t = second * 1_000_000_000 + frame * 1_000_000_000 // count
                rows.append(f"scanout seq={len(rows)+1} submit_ns={t-1} present_ns={t}")
        trace = "\n".join([*NATIVE_TRACE.splitlines()[:2], *rows, "end rows=90 first_untracked_submit_ns=0"])
        report = json.loads(self.score(trace, end_ns=4_000_000_000).stdout)
        self.assertEqual(report["fps"], 30)
        self.assertEqual(report["min_unique_flips_per_full_second"], 29)
        self.assertEqual(report["full_seconds_below_30"], 1)
        self.assertEqual(report["full_seconds_below_60"], 3)

    def test_submit_time_can_precede_the_presentation_window(self):
        trace = NATIVE_TRACE.replace("submit_ns=1200000000", "submit_ns=900000000")
        report = json.loads(self.score(trace).stdout)
        self.assertEqual(report["submit_to_present_p99_ms"], 6100)
        self.assertEqual(report["unique_game_flips"], 2)

    def test_rejects_unresolved_drawable_that_could_affect_interval(self):
        result = self.score(end_ns=8000000000)
        self.assertEqual(result.returncode, 2)
        self.assertIn("unresolved native drawables", result.stderr)

    def test_rejects_duplicate_scanout_identity(self):
        result = self.score(NATIVE_TRACE.replace("seq=3", "seq=2"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid scanout sequence", result.stderr)


if __name__ == "__main__":
    unittest.main()
