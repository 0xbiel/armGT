"""Synthetic telemetry for armGT Compare. No guest shader bytes or captures."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from armgt_compare_diagnose import diagnose, markdown


START = "[armgt-direct-only] vertex=AIR fragment=AIR legacy_compiler=absent legacy_cache=off unsupported=skip"
WINDOW = ("[armgt-direct-only] encoded=12 blocked=8 missing=3 depth_unavailable=6 compute_missing=10 "
          "cs_encoded=11 spirv_compiles=2")
BASE = ("[armgt-direct-composite-signal] ps_words=71 seq=2 slot=0 "
        "samples=9216 nonblack=9000 lit=6000 nonfinite=0 varied=5000")
LUT = ("[armgt-direct-composite-signal] ps_words=71 seq=2 slot=3 "
       "samples=4096 nonblack=0 lit=0 nonfinite=0 varied=0")
END = ("[armgt-direct-composite-end] ps_words=71 seq=2 phase=pass-end "
       "samples=9216 nonblack=0 lit=0 nonfinite=0 varied=0 overlay=zero fade=zero gain=one")
ROOT = ("[armgt-direct-composite-producer] ps_words=71 seq=2 slot=0 pass_id=5 result=blocked "
        "phase=accepted pair=verified target=0 input=32 reject=archive-base layout=exact")
HOP = ("[armgt-direct-upstream] ps_words=71 seq=2 root=5 hop=1 from=32 slot=1 match=level "
       "pass_id=7 result=blocked input=15 target=0 reject=incomplete")
PRIOR = ("[armgt-direct-upstream] ps_words=71 seq=2 root=5 hop=2 from=15 slot=3 match=chain "
         "pass_id=0 result=encoded input=0 target=1 reject=-")


class DirectDiagnosis(unittest.TestCase):
    def trace(self, *rows):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "daemon.log"
            log.write_text("\n".join(rows) + "\n", encoding="utf-8")
            result = diagnose(log)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertTrue(markdown(result).startswith("# armGT Compare"))
        return result

    def test_completed_windows_and_cumulative_counter_are_distinct(self):
        r = self.trace(START, WINDOW, WINDOW,
                       "[armgt-direct] draws=999 fallback=888",
                       "[armgt-direct-target] result=blocked count=52 size=100x10 site=12",
                       "[armgt-direct-target] overflow=9")
        self.assertTrue(r["direct_only_start"])
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["windows"], 2)
        self.assertEqual(r["totals"]["blocked"], 16)
        self.assertEqual(r["totals"]["depth_unavailable"], 12)
        self.assertIsNone(r["totals"]["patch"])
        self.assertEqual(r["spirv_compiles_peak"], 2)
        self.assertEqual(r["raster"]["targets"][0]["count"], 52)
        self.assertEqual(r["raster"]["overflow"], {"state": 9})

    def test_compute_ranking_uses_only_top_counts_and_first_seen_reason(self):
        r = self.trace(WINDOW, "[armgt-direct-cs-top] rank=1 hash=ace count=8",
                       "[armgt-direct-cs-miss] hash=ace words=13 wg=8x8x1 "
                       "reason=Direct compute declined instruction at dword 6",
                       "[armgt-direct-cs-miss] hash=fad words=17 wg=2x2x1 reason=unknown",
                       WINDOW, "[armgt-direct-cs-top] rank=1 hash=aaa count=9",
                       "[armgt-direct-cs-top] rank=2 hash=ace count=1")
        self.assertEqual(r["compute"]["ranked_count"], 18)
        self.assertEqual(r["compute"]["unranked_count"], 2)
        rows = r["compute"]["kernels"]
        self.assertEqual([k["hash"] for k in rows], ["aaa", "ace", "fad"])
        self.assertIsNone(rows[0]["reason"])
        self.assertEqual(rows[1]["ranked_count"], 9)
        self.assertEqual(rows[1]["workgroup"], [8, 8, 1])
        self.assertEqual(rows[1]["ranked_windows"], 2)
        self.assertEqual(rows[1]["first_window"], 1)
        self.assertEqual(rows[1]["last_window"], 2)
        self.assertEqual(rows[1]["peak_window"], 1)
        self.assertEqual(rows[1]["peak_count"], 8)
        self.assertEqual(rows[1]["reason"], "Direct compute declined instruction")
        self.assertIsNone(rows[2]["ranked_count"])
        self.assertIsNone(rows[2]["ranked_windows"])

    def test_depth_shape_never_inherits_window_count(self):
        r = self.trace("[armgt-direct-depth-unavailable] ps_words=45 resource=3 tile=6 size=128x64 "
                       "fmt=2.0 pitch=128 comparison=1 tfe=1 lwe=1 sparse=1",
                       WINDOW, WINDOW.replace("depth_unavailable=6", "depth_unavailable=0"))
        self.assertEqual(r["totals"]["depth_unavailable"], 6)
        self.assertEqual(r["windows_nonzero"]["depth_unavailable"], 1)
        self.assertEqual(r["windows_per_counter"]["depth_unavailable"], 2)
        self.assertEqual(r["raster"]["depth_shapes"][0]["resource"], 3)
        self.assertNotIn("count", r["raster"]["depth_shapes"][0])

    def test_duplicate_rows_do_not_inflate_window_counts(self):
        row = "[armgt-direct-cs-top] rank=1 hash=ace count=8"
        r = self.trace(WINDOW, row, row)
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(r["compute"]["ranked_count"], 8)
        self.assertEqual(r["compute"]["kernels"][0]["ranked_windows"], 1)

    def test_raster_compiler_decisions_not_index_counts(self):
        decline = ("[armgt-direct-decline] stage=ps words=30 count=12345 "
                   "reason=Unsupported Direct fragment program failure=8 pc=4")
        r = self.trace(WINDOW, decline, decline,
                       "[armgt-direct-screen-work] ps_words=30 attempts=6 vertex_miss=1 image_miss=2 encoded=3",
                       "[armgt-direct-source] count=7 ps_words=30 size=8x9 format=2 reject=cube-queue",
                       "[armgt-direct-image-miss] reason=hazard count=7",
                       "[armgt-direct-screen-source] count=3 ps_words=20 slot=0 size=80x8 format=2 reject=region")
        raster = r["raster"]
        self.assertEqual(raster["declines"], [dict(ps_words=30, stage="ps", reason="fragment buffer", count=2)])
        self.assertEqual(raster["image_misses"], [dict(reason="hazard", count=7)])
        self.assertEqual(raster["sources"][0]["count"], 7)
        self.assertEqual(raster["screen_sources"][0]["count"], 3)
        self.assertEqual(raster["screen_work"][0]["image_miss"], 2)

    def test_color_table_candidate_depends_on_descriptor_and_matching_signals(self):
        # Only partial, synthetic resource words. Identical lengths do not prove a match.
        hi = (7 << 10) | (12 << 4)
        shape = (63 << 14) | 63
        fake = (f"[armgt-direct-cs-miss] hash=aaa words=100 wg=2x4x2 d0=0/0/0 "
                f"d1={hi:x}/{shape:x}/a0000000 reason=Direct compute requires a bounded guest kernel")
        r = self.trace(WINDOW, fake, fake.replace("aaa", "bbb").replace("a0000000", "90000000"),
                       END, LUT, BASE, "[armgt-direct-cs-top] rank=1 hash=bbb count=8")
        self.assertEqual(r["compute"]["kernels"][0]["table_slots"], [])
        self.assertEqual(r["compute"]["kernels"][1]["table_slots"], [1])
        self.assertEqual(r["signals"]["table_suspects"], [dict(ps_words=71, seq=2)])
        self.assertIn("aaa | d1", markdown(r))

    def test_missing_ambiguous_or_nonfinite_probes_do_not_flag_a_table(self):
        for rows in [(BASE, END), (BASE, LUT, END.replace("seq=2", "seq=3")),
                     (BASE, LUT, END.replace("ps_words=71", "ps_words=72")),
                     (BASE, LUT, END.replace("gain=one", "gain=zero")),
                     (BASE, LUT.replace("4096", "9216"), END),
                     (BASE, LUT.replace("nonfinite=0", "nonfinite=1"), END),
                     (BASE, LUT.replace("nonblack=0", "nonblack=1"), END),
                     (BASE.replace("varied=5000", "varied=0"), LUT, END),
                     (BASE, LUT, END, BASE)]:
            with self.subTest(rows=rows):
                self.assertEqual(self.trace(WINDOW, *rows)["signals"]["table_suspects"], [])

    def test_legacy_probes_remain_unknown(self):
        r = self.trace(WINDOW, "[armgt-direct-composite-signal] seq=1 slot=0 samples=64 nonblack=2 lit=1",
                       "[armgt-direct-composite-signal] seq=2 skipped=active",
                       "[armgt-direct-signal] seq=2 samples=10 nonblack=0 lit=0")
        self.assertEqual(r["status"], "ok")
        self.assertIsNone(r["signals"]["composites"][0]["ps_words"])
        self.assertEqual(r["signals"]["unavailable"], 1)
        self.assertEqual(r["signals"]["native"], {"observations": 1, "no_positive_rgb": 1})
        self.assertFalse(r["signals"]["table_suspects"])

    def test_chains_require_matching_observation_and_stage(self):
        r = self.trace(WINDOW, ROOT, HOP, PRIOR, ROOT, HOP, ROOT.replace("seq=2", "seq=3"))
        self.assertEqual(r["producers"]["roots"][0]["count"], 2)
        self.assertEqual(len(r["producers"]["chains"]), 3)
        path = r["producers"]["chains"][0]["path"]
        self.assertEqual([p["pass_id"] for p in path], [5, 7, None])
        self.assertEqual(path[1]["slot"], 1)
        self.assertEqual(path[2]["match"], "chain")
        for field in ("root=5", "seq=2", "hop=1", "from=32", "ps_words=71"):
            with self.subTest(field=field):
                r = self.trace(WINDOW, ROOT, HOP.replace(field, field.partition("=")[0] + "=9"))
                self.assertEqual(r["status"], "incomplete")
                self.assertEqual(len(r["producers"]["chains"][0]["path"]), 1)

    def test_no_private_strings_addresses_or_untrusted_labels(self):
        private = "/Users/someone/secret.bin"
        r = self.trace(WINDOW, f"[unrelated] {private}", ROOT.replace("archive-base", "private-label"),
                       f"[armgt-direct-decline] stage={private} words=50 reason=0x1100000000 {private}",
                       f"[armgt-direct-cs-miss] hash=efe words=15 wg=1x1x4 d0=0/1234/5678 reason={private}",
                       "[armgt-direct-image-miss] reason=private-label count=5")
        text = json.dumps(r) + markdown(r)
        for token in (private, "private-label", "0x1100000000", "0/1234/5678"):
            self.assertNotIn(token, text)

    def test_unavailable_counters_do_not_masquerade_as_replay(self):
        r = self.trace("[armgt-native-shown] frame=1", "[armgt-direct-only] encoded=1 blocked=8")
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(r["windows"], 0)
        self.assertIsNone(r["totals"]["blocked"])
        self.assertIsNone(r["compute"]["unranked_count"])
        self.assertIsNone(r["spirv_compiles_peak"])

    def test_malformed_events_are_bounded_and_keep_other_windows(self):
        r = self.trace(WINDOW, "x" * 32768, "[armgt-direct-cs-top] hash=abc count=-1",
                       BASE.replace("lit=6000", "lit=9999"), WINDOW)
        self.assertEqual(r["windows"], 2)
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(r["issues"], {"oversize lines": 1, "invalid or over-budget rows": 2})

    def test_concatenated_runs_must_not_share_probes(self):
        with self.assertRaisesRegex(ValueError, "separate logs"):
            self.trace(START, WINDOW, LUT, START, WINDOW, BASE, END)


if __name__ == "__main__":
    unittest.main()
