import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_renderer_cpu import TAG, summarize


def frame(begin, end, cpu, process=30_000_000):
    return f"{TAG}{begin} {end} {cpu} {process} 1000000 6000000 500000 10000 20000 100 8\n"


class RendererCpuTests(unittest.TestCase):
    def test_only_complete_intervals_and_independent_cpu_clocks(self):
        rows = [frame(0, 1_000_000, 20), "other diagnostics\n",
                frame(1_000_000, 11_000_000, 2_000_000),
                frame(11_000_000, 31_000_000, 16_670_000),
                frame(31_000_000, 51_000_000, 19_000_000)]
        result = summarize(rows, 5, 31_000_000)
        self.assertEqual(result["renderer_intervals"], 2)
        self.assertEqual(result["thread_cpu_over_2ms"], 1)
        self.assertEqual(result["thread_cpu_over_16_67ms"], 0)
        self.assertEqual(result["ms"]["thread_cpu"]["p50"], 2)
        self.assertEqual(result["ms"]["thread_cpu"]["p99"], 16.67)
        self.assertEqual(result["ms"]["off_cpu"]["max"], 8)
        self.assertEqual(result["ms"]["process_cpu"]["mean"], 30)
        self.assertEqual(result["ms"]["raster"]["p95"], 6)
        self.assertEqual(result["compute_batches_per_frame"], 8)
        self.assertEqual(result["draws_per_frame"], 100)

    def test_gaps_and_clock_rounding(self):
        result = summarize([frame(0, 100, 101), frame(103, 200, 97)])
        self.assertEqual(result["unsampled_ns_between_frames"], 3)
        self.assertEqual(result["ms"]["off_cpu"]["max"], 0)

    def test_strict_renderer_budget_uses_thread_time_only(self):
        cpu = [14_999_999, 15_000_000, 15_000_001, 14_000_000]
        rows = [frame(i * 25_000_000, (i + 1) * 25_000_000, v) for i, v in enumerate(cpu)]
        result = summarize(rows, 1, 100_000_000)
        self.assertEqual(result["thread_cpu_under_15ms"], 1)
        self.assertAlmostEqual(result["thread_cpu_percent_under_15ms"], 100 / 3)

    def test_bad_trace(self):
        for rows in ([], [TAG + "123"], [frame(0, 100, -1)], [frame(1, 1, 1)],
                     [frame(0, 100, 50), frame(99, 200, 99)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(rows)
        with self.assertRaises(ValueError):
            summarize([frame(0, 100, 10)], 50, 49)


if __name__ == "__main__":
    unittest.main()
