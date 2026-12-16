"""Portable orchestration and reporting tests for armGT Compare (no GPU required)."""

import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import armgt_compare
import armgt_compare_report as report_mod


STUB_WORKER_CODE = r"""
import base64
import json
import os
from pathlib import Path
import signal
import sys

def parse_args(argv):
    opts = {"features": []}
    i = 0
    while i < len(argv):
        flag = argv[i]
        if flag == "--feature":
            opts["features"].append(argv[i + 1])
            i += 2
        elif flag.startswith("--"):
            opts[flag[2:]] = argv[i + 1]
            i += 2
        else:
            i += 1
    return opts

def main():
    scenario_path = Path(sys.argv[1])
    opts = parse_args(sys.argv[2:])
    mode = opts["mode"]
    out_dir = Path(opts["output"])
    record_path = scenario_path.parent / f"invoked-{mode}.json"
    record_path.write_text(json.dumps(opts, sort_keys=True), encoding="utf-8")

    scenarios = json.loads(scenario_path.read_text(encoding="utf-8"))
    cfg = scenarios.get(mode, {})

    if cfg.get("stdout"):
        sys.stdout.write(cfg["stdout"])
        sys.stdout.flush()
    if cfg.get("stderr"):
        sys.stderr.write(cfg["stderr"])
        sys.stderr.flush()

    for name, b64 in cfg.get("outputs", {}).items():
        (out_dir / f"{name}.bin").write_bytes(base64.b64decode(b64))

    if "raw_result" in cfg:
        (out_dir / "result.json").write_text(cfg["raw_result"], encoding="utf-8")
    elif "result" in cfg:
        (out_dir / "result.json").write_text(json.dumps(cfg["result"]), encoding="utf-8")

    if cfg.get("kill_signal"):
        os.kill(os.getpid(), getattr(signal, cfg["kill_signal"]))

    return int(cfg.get("exit_code", 0))

if __name__ == "__main__":
    sys.exit(main())
"""


def _metrics(draws_submitted=1, draws_encoded=1, draws_skipped=0,
             compute_encoded=0, compute_skipped=0, iterations=1,
             compile_ms=1.5, cpu_submit_ms=0.5, gpu_ms=2.0, wall_ms=4.0, peak_bytes=4096):
    return dict(
        draws_submitted=draws_submitted,
        draws_encoded=draws_encoded,
        draws_skipped=draws_skipped,
        compute_encoded=compute_encoded,
        compute_skipped=compute_skipped,
        iterations=iterations,
        compile_ms=compile_ms,
        cpu_submit_ms=cpu_submit_ms,
        gpu_ms=gpu_ms,
        wall_ms=wall_ms,
        peak_bytes=peak_bytes,
    )


def _pass_row(kind="draw", ordinal=0, route="legacy", category="main",
              vs="aa" * 32, ps="bb" * 32, cs=None,
              draws_submitted=1, draws_encoded=1, draws_skipped=0,
              compute_encoded=0, compute_skipped=0,
              stage="raster", reason="ok", bindings=None, metrics=None):
    row = dict(
        route=route,
        category=category,
        stage=stage,
        reason=reason,
        bindings=bindings if bindings is not None else [],
        metrics=metrics if metrics is not None else {"cpu_pass_ms": 0.4, "gpu_ms": 1.0},
    )
    if kind == "draw":
        row["first_draw"] = ordinal
        row["draws_submitted"] = draws_submitted
        row["draws_encoded"] = draws_encoded
        if draws_skipped:
            row["draws_skipped"] = draws_skipped
        if vs is not None:
            row["vs"] = vs
        if ps is not None:
            row["ps"] = ps
    else:
        row["dispatch"] = ordinal
        row["compute_encoded"] = compute_encoded
        if compute_skipped:
            row["compute_skipped"] = compute_skipped
        if cs is not None:
            row["cs"] = cs
    return row


def _run_result(mode, status="ok", issues=None, metrics=None, passes=None,
                cold=None, samples=None, warmups=None):
    m = metrics if metrics is not None else _metrics()
    return dict(
        version=1,
        mode=mode,
        status=status,
        issues=list(issues or []),
        metrics=m,
        cold=cold if cold is not None else dict(m),
        samples=list(samples) if samples is not None else [dict(m) for _ in range(m.get("iterations", 1))],
        warmups=list(warmups or []),
        passes=list(passes) if passes is not None else [_pass_row(route=mode)],
    )


def _b64(raw: bytes) -> str:
    import base64
    return base64.b64encode(raw).decode("ascii")


class CompareOrchestrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.build = self.root / "build"
        self.bin_dir = self.build / "compare"
        self.bin_dir.mkdir(parents=True)
        self.scenario_path = self.build / "scenario.json"
        self.worker_script = self.build / "stub_worker.py"
        self.worker_script.write_text(STUB_WORKER_CODE, encoding="utf-8")
        self.replay_exe = self._install_stub("armgt-compare-replay")
        self.direct_exe = self._install_stub("armgt-compare-direct")
        self._case_counter = 0

    def _install_stub(self, name):
        exe = self.bin_dir / name
        exe.write_text(
            f"#!/bin/sh\n# stub {name}\n"
            f"exec {shlex.quote(sys.executable)} -B {shlex.quote(str(self.worker_script))} "
            f"{shlex.quote(str(self.scenario_path))} \"$@\"\n",
            encoding="utf-8",
        )
        exe.chmod(0o700)
        return exe

    def make_workload(self, name="case", origin="captured", complete=True, issues=None,
                      outputs=None, capture=None, data=b"workload-bytes"):
        self._case_counter += 1
        folder = self.root / f"workload-{self._case_counter}"
        folder.mkdir()
        if outputs is None:
            outputs = [dict(name="color", kind="color", format="rgba8",
                            width=2, height=2, depth=1, row_bytes=8, size=16)]
        manifest = dict(
            version=1,
            name=name,
            origin=origin,
            complete=complete,
            issues=list(issues or []),
            regions=[],
            steps=[],
            outputs=outputs,
        )
        if capture is not None:
            manifest["capture"] = capture
        (folder / "workload.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (folder / "data.bin").write_bytes(data)
        return folder

    def set_scenario(self, scenario):
        self.scenario_path.write_text(json.dumps(scenario), encoding="utf-8")

    def invoke(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(armgt_compare, "_reserve", return_value=None):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = armgt_compare.main(argv)
        out_text = stdout.getvalue()
        payload = json.loads(out_text) if out_text.strip() else None
        return code, payload, stderr.getvalue()

    def test_compare_match_provenance_and_feature_flags(self):
        src = self.make_workload(
            name="scene-pass",
            origin="captured",
            capture=dict(frame=42, stage="raster", backend="legacy", commands="original",
                         cs_sha256="cc" * 32, private_ignored="do-not-copy"),
        )
        pixels = bytes([20, 40, 60, 255]) * 4
        self.set_scenario({
            "legacy": {
                "result": _run_result("legacy", metrics=_metrics(iterations=2, wall_ms=5.0, gpu_ms=2.5),
                                      passes=[_pass_row(route="legacy", metrics={"cpu_pass_ms": 1.2, "gpu_ms": 2.5})]),
                "outputs": {"color": _b64(pixels)},
                "stdout": "legacy ok\n",
            },
            "direct": {
                "result": _run_result("direct", metrics=_metrics(iterations=2, wall_ms=3.5, gpu_ms=1.5),
                                      passes=[_pass_row(route="direct", metrics={"cpu_pass_ms": 0.7, "gpu_ms": 1.5})]),
                "outputs": {"color": _b64(pixels)},
                "stdout": "direct ok\n",
            },
        })
        out = self.root / "out-match"
        code, overview, err = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out),
            "--mode", "compare", "--warmup", "1", "--iterations", "2",
            "--feature", "ARMGT_DIRECT_FOO=1", "--feature", "ARMGT_DIRECT_BAR=0",
        ])
        self.assertEqual(code, 0, err)
        self.assertEqual(overview["status"], "match")
        expected_fp = armgt_compare.fingerprint(src)
        self.assertEqual(overview["workload_sha256"], expected_fp)

        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        md = (out / "report.md").read_text(encoding="utf-8")

        self.assertEqual(report["workload_sha256"], expected_fp)
        self.assertEqual(report["mode"], "compare")
        self.assertEqual(report["parameters"]["features"], ["ARMGT_DIRECT_FOO=1", "ARMGT_DIRECT_BAR=0"])
        self.assertEqual(report["parameters"]["warmup"], 1)
        self.assertEqual(report["parameters"]["iterations"], 2)
        self.assertEqual(report["capture"], dict(frame=42, stage="raster", backend="legacy",
                                                 commands="original", cs_sha256="cc" * 32))
        self.assertNotIn("private_ignored", report["capture"])
        self.assertEqual(report["reference"]["executable_sha256"],
                         hashlib.sha256(self.replay_exe.read_bytes()).hexdigest())
        self.assertEqual(report["candidate"]["executable_sha256"],
                         hashlib.sha256(self.direct_exe.read_bytes()).hexdigest())
        self.assertNotEqual(report["reference"]["executable_sha256"],
                            report["candidate"]["executable_sha256"])

        legacy_invoked = json.loads((self.build / "invoked-legacy.json").read_text(encoding="utf-8"))
        direct_invoked = json.loads((self.build / "invoked-direct.json").read_text(encoding="utf-8"))
        self.assertEqual(legacy_invoked["features"], [])
        self.assertEqual(direct_invoked["features"], ["ARMGT_DIRECT_FOO=1", "ARMGT_DIRECT_BAR=0"])
        self.assertEqual(legacy_invoked["warmup"], "1")
        self.assertEqual(direct_invoked["iterations"], "2")

        self.assertAlmostEqual(report["metrics"]["wall_ms"]["delta"], -1.5)
        self.assertAlmostEqual(report["metrics"]["gpu_ms"]["delta"], -1.0)
        self.assertIn(f"Workload SHA-256 `{expected_fp}`", md)
        self.assertIn("shadGT is a development reference. Agreement cannot establish console accuracy.", md)
        self.assertIn("## Matched passes", md)
        self.assertEqual((out / "legacy.log").read_text(encoding="utf-8"), "legacy ok\n")
        self.assertEqual((out / "direct.log").read_text(encoding="utf-8"), "direct ok\n")

        # Legacy mode rejects Direct feature flags.
        bad_code, _, bad_err = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(self.root / "bad-legacy"),
            "--mode", "legacy", "--feature", "ARMGT_DIRECT_FOO=1",
        ])
        self.assertEqual(bad_code, 2)
        self.assertIn("Direct features require a Direct or hybrid worker", bad_err)

        # Hybrid mode runs on armgt-compare-replay and receives --feature flags.
        self.set_scenario({
            "hybrid": {
                "result": _run_result("hybrid", metrics=_metrics(), passes=[_pass_row(route="hybrid")]),
                "outputs": {"color": _b64(pixels)},
            }
        })
        hyb_out = self.root / "out-hybrid"
        hyb_code, hyb_overview, hyb_err = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(hyb_out),
            "--mode", "hybrid", "--feature", "ARMGT_DIRECT_FOO=1",
        ])
        self.assertEqual(hyb_code, 0, hyb_err)
        self.assertEqual(hyb_overview["status"], "ok")
        hybrid_invoked = json.loads((self.build / "invoked-hybrid.json").read_text(encoding="utf-8"))
        self.assertEqual(hybrid_invoked["features"], ["ARMGT_DIRECT_FOO=1"])
        hyb_md = (hyb_out / "report.md").read_text(encoding="utf-8")
        self.assertIn("Single-renderer inspection. No cross-renderer comparison was performed.", hyb_md)

    def test_skipped_draws_and_compute_skips_fail_and_suppress_cost_delta(self):
        src = self.make_workload(name="skip-test")
        pixels = bytes([10, 20, 30, 255]) * 4

        # 1. Skipped draw with exit code 3 and status=unsupported.
        self.set_scenario({
            "legacy": {
                "result": _run_result("legacy", metrics=_metrics(draws_submitted=2, draws_encoded=2)),
                "outputs": {"color": _b64(pixels)},
            },
            "direct": {
                "exit_code": 3,
                "result": _run_result(
                    "direct",
                    status="unsupported",
                    metrics=_metrics(draws_submitted=2, draws_encoded=1, draws_skipped=1, wall_ms=1.0),
                    passes=[
                        _pass_row(ordinal=0, route="direct", draws_submitted=1, draws_encoded=1),
                        _pass_row(ordinal=1, route="direct", draws_submitted=1, draws_encoded=0,
                                  draws_skipped=1, stage="topology", reason="unsupported primitive"),
                    ],
                ),
                "outputs": {"color": _b64(pixels)},
            },
        })
        out_draw = self.root / "out-skip-draw"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out_draw),
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "unsupported")
        report = json.loads((out_draw / "report.json").read_text(encoding="utf-8"))
        md = (out_draw / "report.md").read_text(encoding="utf-8")
        self.assertIn("direct skipped work", report["reasons"])
        self.assertEqual(len(report["rejections"]["direct"]), 1)
        self.assertEqual(report["rejections"]["direct"][0]["reason"], "unsupported primitive")
        self.assertEqual(report["rejections"]["direct"][0]["work"], 1)
        for measure in report_mod.MEASURES:
            self.assertIsNone(report["metrics"][measure]["delta"])
        self.assertIn("## direct rejections", md)
        self.assertIn("| wall_ms | 4 | 1 | — |", md)

        # 2. Skipped compute even when worker reports status=ok and exit 0.
        self.set_scenario({
            "legacy": {
                "result": _run_result(
                    "legacy",
                    metrics=_metrics(draws_submitted=0, draws_encoded=0, compute_encoded=1),
                    passes=[_pass_row(kind="dispatch", ordinal=0, route="legacy", cs="dd" * 32, compute_encoded=1)],
                ),
                "outputs": {"color": _b64(pixels)},
            },
            "direct": {
                "result": _run_result(
                    "direct",
                    status="ok",
                    metrics=_metrics(draws_submitted=0, draws_encoded=0, compute_encoded=0, compute_skipped=1),
                    passes=[_pass_row(kind="dispatch", ordinal=0, route="direct", cs="dd" * 32,
                                      compute_encoded=0, compute_skipped=1, stage="compute",
                                      reason="partial workgroup")],
                ),
                "outputs": {"color": _b64(pixels)},
            },
        })
        out_cs = self.root / "out-skip-compute"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out_cs),
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "unsupported")
        cs_report = json.loads((out_cs / "report.json").read_text(encoding="utf-8"))
        self.assertIn("direct skipped work", cs_report["reasons"])
        self.assertIsNone(cs_report["metrics"]["gpu_ms"]["delta"])

        # 3. Unaccounted draws, zero work, and legacy-route leak in direct mode.
        self.set_scenario({
            "direct": {
                "result": _run_result(
                    "direct",
                    metrics=_metrics(draws_submitted=3, draws_encoded=1, draws_skipped=0),
                    passes=[_pass_row(route="legacy")],
                ),
                "outputs": {"color": _b64(pixels)},
            }
        })
        out_leak = self.root / "out-leak"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src),
            "--output", str(out_leak), "--mode", "direct",
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "error")
        leak_report = json.loads((out_leak / "report.json").read_text(encoding="utf-8"))
        self.assertIn("direct has unaccounted draws", leak_report["reasons"])
        self.assertIn("Legacy routing detected in the isolated Direct run", leak_report["reasons"])

    def test_black_image_detection_and_reporting(self):
        src = self.make_workload(name="black-frame")
        opaque_black = bytes([0, 0, 0, 255]) * 4
        self.set_scenario({
            "legacy": {
                "result": _run_result("legacy"),
                "outputs": {"color": _b64(opaque_black)},
            },
            "direct": {
                "result": _run_result("direct"),
                "outputs": {"color": _b64(opaque_black)},
            },
        })
        out = self.root / "out-black"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out),
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "suspect")
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        md = (out / "report.md").read_text(encoding="utf-8")
        self.assertEqual(report["outputs"][0]["status"], "match")
        self.assertTrue(report["outputs"][0]["identical_blank"])
        self.assertIn("color is blank in every observed output", report["reasons"])
        self.assertIsNone(report["metrics"]["wall_ms"]["delta"])
        self.assertIn("**suspect**", md)
        self.assertIn("color is blank in every observed output", md)

        # Single-renderer inspection also catches blank output without claiming agreement.
        out_single = self.root / "out-black-direct"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src),
            "--output", str(out_single), "--mode", "direct",
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "suspect")
        single_report = json.loads((out_single / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(single_report["outputs"][0]["status"], "inspected")
        self.assertTrue(single_report["outputs"][0]["identical_blank"])
        self.assertNotIn("mismatched", single_report["outputs"][0])

    def test_failed_worker_exit_codes_invalid_json_crash_and_timeout(self):
        src = self.make_workload(name="worker-errors")
        pixels = bytes([9, 8, 7, 255]) * 4

        # 1. Non-zero exit code overrides result.json status="ok".
        self.set_scenario({
            "legacy": {"result": _run_result("legacy"), "outputs": {"color": _b64(pixels)}},
            "direct": {
                "exit_code": 1,
                "result": _run_result("direct", status="ok"),
                "outputs": {"color": _b64(pixels)},
                "stderr": "fatal backend error\n",
            },
        })
        out_exit1 = self.root / "out-exit1"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out_exit1),
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "error")
        rep = json.loads((out_exit1 / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["candidate"]["status"], "error")
        self.assertEqual(rep["candidate"]["exit_code"], 1)
        self.assertIn("process exited with 1", rep["candidate"]["issues"])
        self.assertIn("fatal backend error", (out_exit1 / "direct.log").read_text(encoding="utf-8"))

        # 2. Exit code 3 preserves status="incomplete", but exit 3 with status="ok" becomes error.
        self.set_scenario({
            "direct": {
                "exit_code": 3,
                "result": _run_result("direct", status="incomplete", issues=["queue stalled"]),
                "outputs": {"color": _b64(pixels)},
            }
        })
        out_inc = self.root / "out-exit3-inc"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out_inc), "--mode", "direct",
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "incomplete")
        inc_rep = json.loads((out_inc / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(inc_rep["candidate"]["exit_code"], 3)
        self.assertNotIn("process exited with 3", inc_rep["candidate"]["issues"])

        self.set_scenario({
            "direct": {
                "exit_code": 3,
                "result": _run_result("direct", status="ok"),
                "outputs": {"color": _b64(pixels)},
            }
        })
        out_exit3_ok = self.root / "out-exit3-ok"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src),
            "--output", str(out_exit3_ok), "--mode", "direct",
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "error")

        # 3. Crash via SIGKILL leaves no result.json and negative exit code.
        self.set_scenario({
            "legacy": {"result": _run_result("legacy"), "outputs": {"color": _b64(pixels)}},
            "direct": {"kill_signal": "SIGKILL"},
        })
        out_crash = self.root / "out-crash"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out_crash),
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "error")
        crash_rep = json.loads((out_crash / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(crash_rep["candidate"]["status"], "error")
        self.assertLess(crash_rep["candidate"]["exit_code"], 0)
        self.assertEqual(crash_rep["outputs"][0]["status"], "invalid")

        # 4. Invalid JSON variants (syntax error, duplicate key, NaN, bad version, missing file).
        for label, cfg in (
            ("syntax", {"raw_result": "{not-json"}),
            ("duplicate-key", {"raw_result": '{"version":1,"version":1,"mode":"direct","status":"ok","issues":[],"metrics":{}}'}),
            ("nan", {"raw_result": '{"version":1,"mode":"direct","status":"ok","issues":[],"metrics":{"wall_ms":NaN}}'}),
            ("bad-version", {"result": {"version": 2, "mode": "direct", "status": "ok", "issues": [], "metrics": {}}}),
            ("missing-result", {"outputs": {"color": _b64(pixels)}}),
        ):
            with self.subTest(case=label):
                self.set_scenario({"direct": cfg})
                out_bad = self.root / f"out-{label}"
                code, overview, _ = self.invoke([
                    "run", "--build", str(self.build), "--workload", str(src),
                    "--output", str(out_bad), "--mode", "direct",
                ])
                self.assertEqual(code, 1)
                self.assertEqual(overview["status"], "error")
                bad_rep = json.loads((out_bad / "report.json").read_text(encoding="utf-8"))
                self.assertEqual(bad_rep["candidate"]["status"], "error")
                self.assertTrue(bad_rep["candidate"]["issues"])

        # 5. Timeout handling.
        out_to = self.root / "out-timeout"
        with mock.patch.object(armgt_compare, "_run_logged",
                               side_effect=subprocess.TimeoutExpired(["stub"], 1)):
            code, overview, _ = self.invoke([
                "run", "--build", str(self.build), "--workload", str(src),
                "--output", str(out_to), "--mode", "direct", "--timeout", "1",
            ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "error")
        to_rep = json.loads((out_to / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(to_rep["candidate"]["issues"], ["timeout"])
        self.assertIsNone(to_rep["candidate"]["exit_code"])

    def test_output_comparison_voxel_ulp_mismatch_tolerance_and_missing(self):
        # 2x2x2 r32f volume = 8 voxels = 32 bytes.
        vol_spec = dict(name="vol", kind="texture", format="r32f",
                        width=2, height=2, depth=2, row_bytes=8, size=32)
        src = self.make_workload(name="volume-ulp", outputs=[vol_spec])
        ref_vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        cand_vals = list(ref_vals)
        # Bump voxel (x=1, y=0, z=1) -> index 5 by 1 float32 ULP.
        ref_bytes = struct.pack("<8f", *ref_vals)
        cand_bits = list(struct.unpack("<8I", ref_bytes))
        cand_bits[5] += 1
        cand_bytes = struct.pack("<8I", *cand_bits)

        self.set_scenario({
            "legacy": {"result": _run_result("legacy"), "outputs": {"vol": _b64(ref_bytes)}},
            "direct": {"result": _run_result("direct"), "outputs": {"vol": _b64(cand_bytes)}},
        })

        # Strict ULP=0 -> mismatch with exact first_mismatch coordinates and ULP=1.
        out_strict = self.root / "out-ulp-strict"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out_strict),
            "--max-ulp", "0",
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "mismatch")
        rep = json.loads((out_strict / "report.json").read_text(encoding="utf-8"))
        md = (out_strict / "report.md").read_text(encoding="utf-8")
        out_entry = rep["outputs"][0]
        self.assertEqual(out_entry["status"], "mismatch")
        self.assertEqual(out_entry["elements"], 8)
        self.assertEqual(out_entry["mismatched"], 1)
        self.assertEqual(out_entry["max_ulp"], 1)
        self.assertEqual(out_entry["first_mismatch"], dict(x=1, y=0, z=1, channel=0))
        self.assertIn("- vol first differed at x=1, y=0, z=1, channel=0", md)
        self.assertIsNone(rep["metrics"]["wall_ms"]["delta"])

        # Permissive ULP=1 -> within_tolerance, exits 0, cost deltas preserved.
        out_tol = self.root / "out-ulp-tol"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out_tol),
            "--max-ulp", "1",
        ])
        self.assertEqual(code, 0)
        self.assertEqual(overview["status"], "within_tolerance")
        tol_rep = json.loads((out_tol / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(tol_rep["outputs"][0]["status"], "within_tolerance")
        self.assertEqual(tol_rep["outputs"][0]["max_ulp"], 1)
        self.assertEqual(tol_rep["metrics"]["wall_ms"]["delta"], 0.0)

        # Missing output on candidate -> invalid output and status="error".
        self.set_scenario({
            "legacy": {"result": _run_result("legacy"), "outputs": {"vol": _b64(ref_bytes)}},
            "direct": {"result": _run_result("direct"), "outputs": {}},
        })
        out_missing = self.root / "out-missing-file"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out_missing),
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "error")
        miss_rep = json.loads((out_missing / "report.json").read_text(encoding="utf-8"))
        miss_md = (out_missing / "report.md").read_text(encoding="utf-8")
        self.assertEqual(miss_rep["outputs"][0]["status"], "invalid")
        self.assertIn("vol has missing or invalid output", miss_rep["reasons"])
        self.assertIn("| vol | r32f | invalid |", miss_md)

        # Wrong output size on candidate -> invalid output.
        self.set_scenario({
            "legacy": {"result": _run_result("legacy"), "outputs": {"vol": _b64(ref_bytes)}},
            "direct": {"result": _run_result("direct"), "outputs": {"vol": _b64(ref_bytes[:-4])}},
        })
        out_short = self.root / "out-short-file"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out_short),
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "error")
        short_rep = json.loads((out_short / "report.json").read_text(encoding="utf-8"))
        self.assertIn("wrong output size", short_rep["outputs"][0]["error"])

        # Non-finite NaN in output -> flagged in reasons.
        nan_bytes = struct.pack("<8f", math.nan, *ref_vals[1:])
        self.set_scenario({
            "legacy": {"result": _run_result("legacy"), "outputs": {"vol": _b64(nan_bytes)}},
            "direct": {"result": _run_result("direct"), "outputs": {"vol": _b64(nan_bytes)}},
        })
        out_nan = self.root / "out-nan"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out_nan),
        ])
        self.assertEqual(code, 1)
        nan_rep = json.loads((out_nan / "report.json").read_text(encoding="utf-8"))
        self.assertIn("vol contains non-finite values", nan_rep["reasons"])

    def test_unequal_work_renders_dash_in_cost_delta_table(self):
        src = self.make_workload(name="unequal-draws")
        pixels = bytes([100, 150, 200, 255]) * 4
        # Legacy runs 2 draws; direct only runs 1 draw with faster wall_ms.
        self.set_scenario({
            "legacy": {
                "result": _run_result(
                    "legacy",
                    metrics=_metrics(draws_submitted=2, draws_encoded=2,
                                     compile_ms=4.0, cpu_submit_ms=1.0, gpu_ms=3.0, wall_ms=8.0, peak_bytes=8192),
                    passes=[
                        _pass_row(ordinal=0, route="legacy", metrics={"cpu_pass_ms": 0.6, "gpu_ms": 1.5}),
                        _pass_row(ordinal=1, route="legacy", metrics={"cpu_pass_ms": 0.4, "gpu_ms": 1.5}),
                    ],
                ),
                "outputs": {"color": _b64(pixels)},
            },
            "direct": {
                "result": _run_result(
                    "direct",
                    metrics=_metrics(draws_submitted=1, draws_encoded=1,
                                     compile_ms=1.0, cpu_submit_ms=0.5, gpu_ms=1.0, wall_ms=2.0, peak_bytes=4096),
                    passes=[
                        _pass_row(ordinal=0, route="direct", metrics={"cpu_pass_ms": 0.3, "gpu_ms": 1.0}),
                    ],
                ),
                "outputs": {"color": _b64(pixels)},
            },
        })
        out = self.root / "out-unequal-draws"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out),
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "mismatch")
        rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
        md = (out / "report.md").read_text(encoding="utf-8")

        self.assertIn("Different draws_submitted", rep["reasons"])
        self.assertIn("Different draws_encoded", rep["reasons"])
        self.assertEqual(rep["metrics"]["draws_submitted"]["delta"], -1)
        self.assertEqual(rep["metrics"]["draws_encoded"]["delta"], -1)
        for measure in report_mod.MEASURES:
            self.assertIsNone(rep["metrics"][measure]["delta"], measure)
            self.assertRegex(md, rf"\| {measure} \| [^|]+ \| [^|]+ \| — \|")
        # Matched pass delta_ms must be stripped when overall comparison is not comparable.
        self.assertTrue(all("delta_ms" not in row for row in rep["pass_comparison"]))
        self.assertNotIn("## Matched passes", md)

        # Unequal compute_encoded also suppresses cost deltas.
        self.set_scenario({
            "legacy": {
                "result": _run_result(
                    "legacy",
                    metrics=_metrics(draws_submitted=0, draws_encoded=0, compute_encoded=2, wall_ms=6.0),
                    passes=[
                        _pass_row(kind="dispatch", ordinal=0, route="legacy", cs="ee" * 32, compute_encoded=1),
                        _pass_row(kind="dispatch", ordinal=1, route="legacy", cs="ee" * 32, compute_encoded=1),
                    ],
                ),
                "outputs": {"color": _b64(pixels)},
            },
            "direct": {
                "result": _run_result(
                    "direct",
                    metrics=_metrics(draws_submitted=0, draws_encoded=0, compute_encoded=1, wall_ms=2.0),
                    passes=[
                        _pass_row(kind="dispatch", ordinal=0, route="direct", cs="ee" * 32, compute_encoded=1),
                    ],
                ),
                "outputs": {"color": _b64(pixels)},
            },
        })
        out_cs = self.root / "out-unequal-compute"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(src), "--output", str(out_cs),
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "mismatch")
        cs_rep = json.loads((out_cs / "report.json").read_text(encoding="utf-8"))
        self.assertIn("Different compute_encoded", cs_rep["reasons"])
        self.assertEqual(cs_rep["metrics"]["compute_encoded"]["delta"], -1)
        for measure in report_mod.MEASURES:
            self.assertIsNone(cs_rep["metrics"][measure]["delta"], measure)

    def test_incomplete_derived_store_retest_and_guards(self):
        pixels = bytes([5, 10, 15, 255]) * 4

        # Incomplete derived workload never passes even with matching outputs.
        incomplete_src = self.make_workload(
            name="derived-partial", origin="derived", complete=False, issues=["missing lut input"]
        )
        self.set_scenario({
            "legacy": {"result": _run_result("legacy"), "outputs": {"color": _b64(pixels)}},
            "direct": {"result": _run_result("direct"), "outputs": {"color": _b64(pixels)}},
        })
        out_inc = self.root / "out-incomplete"
        code, overview, _ = self.invoke([
            "run", "--build", str(self.build), "--workload", str(incomplete_src), "--output", str(out_inc),
        ])
        self.assertEqual(code, 1)
        self.assertEqual(overview["status"], "incomplete")
        md = (out_inc / "report.md").read_text(encoding="utf-8")
        self.assertIn("This case uses substitute inputs. It cannot certify the original scene.", md)

        # Complete workload stored, queried, restored, and retested via CLI.
        good_src = self.make_workload(name="stored-case")
        store = self.root / "store"
        out_run = self.root / "out-stored"
        code, run_out, err = self.invoke([
            "run", "--build", str(self.build), "--workload", str(good_src),
            "--output", str(out_run), "--store", str(store),
        ])
        self.assertEqual(code, 0, err)
        case_id = run_out["case_id"]
        run_id = run_out["run_id"]

        code, summary, _ = self.invoke(["summary", "--store", str(store)])
        self.assertEqual(code, 0)
        self.assertEqual(summary["runs"], 1)

        code, cases, _ = self.invoke(["cases", "--store", str(store)])
        self.assertEqual(code, 0)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["case_id"], case_id)

        code, stored_report, _ = self.invoke(["report", "--store", str(store), "--run", run_id])
        self.assertEqual(code, 0)
        self.assertEqual(stored_report["workload_sha256"], case_id)

        restored = self.root / "restored-case"
        code, restore_out, _ = self.invoke([
            "restore", "--store", str(store), "--case", case_id, "--output", str(restored),
        ])
        self.assertEqual(code, 0)
        self.assertEqual(armgt_compare.fingerprint(restored), case_id)

        retest_out = self.root / "out-retest"
        code, retest_summary, err = self.invoke([
            "retest", "--store", str(store), "--build", str(self.build), "--output", str(retest_out),
        ])
        self.assertEqual(code, 0, err)
        self.assertEqual(retest_summary["failures"], 0)
        self.assertEqual(retest_summary["results"][0]["previous"], "match")

        # Disk reserve guard raises when free space would breach 25 GB.
        low = shutil._ntuple_diskusage(100_000_000_000, 90_000_000_000, 10_000_000_000)
        with mock.patch("shutil.disk_usage", return_value=low):
            with self.assertRaisesRegex(RuntimeError, "25 GB reserve"):
                armgt_compare._reserve(self.root, 1024)

        # Private destination guard rejects symlinks and Git checkouts.
        link = self.root / "dest-link"
        link.symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "symlink"):
            armgt_compare._private(link)
        fake_git = self.root / "repo"
        (fake_git / ".git").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "outside Git"):
            armgt_compare._private(fake_git / "report")


class CompareReportPassIndexingTests(unittest.TestCase):
    def _base_report(self, ref_passes, cand_passes, ref_metrics=None, cand_metrics=None, outputs=None):
        ref_run = _run_result("legacy", metrics=ref_metrics or _metrics(), passes=ref_passes)
        cand_run = _run_result("direct", metrics=cand_metrics or _metrics(), passes=cand_passes)
        if outputs is None:
            outputs = [dict(name="color", kind="color", format="rgba8", status="match",
                            elements=4, mismatched=0, max_abs=0, max_ulp=None, identical_blank=False)]
        return dict(
            version=1,
            name="pass-index-test",
            origin="captured",
            complete=True,
            issues=[],
            workload_sha256="ab" * 32,
            capture={},
            mode="compare",
            reference=ref_run,
            candidate=cand_run,
            outputs=outputs,
            parameters=dict(atol=0, rtol=0, max_ulp=0, warmup=0, iterations=1, features=[]),
        )

    def test_pass_diffs_normal_match_bindings_and_shader_mismatch(self):
        ref_b = [dict(stage="ps", slot=0, kind="texture", texture_view=1, width=64)]
        cand_b_same = [dict(stage="ps", slot=0, kind="texture", texture_view=99, width=64)]
        cand_b_diff = [dict(stage="ps", slot=1, kind="texture", texture_view=99, width=64)]

        ref = dict(passes=[
            _pass_row(ordinal=0, route="legacy", bindings=ref_b, metrics={"cpu_pass_ms": 2.0, "gpu_ms": 1.0}),
            _pass_row(ordinal=1, route="legacy", bindings=ref_b, metrics={"cpu_pass_ms": 1.0}),
            _pass_row(ordinal=2, route="legacy", ps="11" * 32, metrics={"cpu_pass_ms": 1.0}),
            _pass_row(ordinal=3, route="legacy", ps="22" * 32, metrics={"cpu_pass_ms": 1.0}),
        ])
        cand = dict(passes=[
            _pass_row(ordinal=0, route="direct", bindings=cand_b_same, metrics={"cpu_pass_ms": 1.5, "gpu_ms": 0.75}),
            _pass_row(ordinal=1, route="direct", bindings=cand_b_diff, metrics={"cpu_pass_ms": 0.5}),
            _pass_row(ordinal=2, route="direct", ps="33" * 32, metrics={"cpu_pass_ms": 0.5}),
            _pass_row(ordinal=3, route="direct", ps=None, metrics={"cpu_pass_ms": 0.5}),
        ])
        diffs = report_mod._pass_diffs(ref, cand)
        by_ord = {row["ordinal"]: row for row in diffs}

        # Ordinal 0: exact match (texture_view ignored) -> delta_ms computed.
        self.assertEqual(by_ord[0]["differences"], [])
        self.assertAlmostEqual(by_ord[0]["delta_ms"]["cpu_pass_ms"], -0.5)
        self.assertAlmostEqual(by_ord[0]["delta_ms"]["gpu_ms"], -0.25)

        # Ordinal 1: bindings differ (slot changed), still has delta_ms before score() strips if non-comparable.
        self.assertEqual(by_ord[1]["differences"], ["bindings"])

        # Ordinal 2: disagreeing ps -> no delta_ms.
        self.assertEqual(by_ord[2]["differences"], ["ps"])
        self.assertNotIn("delta_ms", by_ord[2])

        # Ordinal 3: candidate missing ps fingerprint -> ps in differences, no delta_ms.
        self.assertEqual(by_ord[3]["differences"], ["ps"])
        self.assertNotIn("delta_ms", by_ord[3])

        # One-sided missing shader fingerprint must NOT fail score() as disagreeing guest stages.
        one_sided = report_mod.score(self._base_report(
            [_pass_row(ordinal=0, route="legacy", ps="22" * 32)],
            [_pass_row(ordinal=0, route="direct", ps=None)],
        ))
        self.assertEqual(one_sided["status"], "match")
        self.assertNotIn("Different guest stages for the same work", one_sided["reasons"])

        # Two present disagreeing shader fingerprints MUST fail score() as mismatch.
        disagree = report_mod.score(self._base_report(
            [_pass_row(ordinal=0, route="legacy", ps="11" * 32)],
            [_pass_row(ordinal=0, route="direct", ps="33" * 32)],
        ))
        self.assertEqual(disagree["status"], "mismatch")
        self.assertIn("Different guest stages for the same work", disagree["reasons"])

    def test_pass_diffs_repeated_and_absent_matrix(self):
        ref = dict(passes=[
            # draw 0: repeated on reference (2x), absent on candidate
            _pass_row(kind="draw", ordinal=0, route="legacy"),
            _pass_row(kind="draw", ordinal=0, route="legacy"),
            # draw 1: unique on reference, absent on candidate
            _pass_row(kind="draw", ordinal=1, route="legacy"),
            # draw 2: repeated on both sides (3x on ref, 2x on cand)
            _pass_row(kind="draw", ordinal=2, route="legacy"),
            _pass_row(kind="draw", ordinal=2, route="legacy"),
            _pass_row(kind="draw", ordinal=2, route="legacy"),
            # draw 3: repeated on reference, unique on candidate
            _pass_row(kind="draw", ordinal=3, route="legacy"),
            _pass_row(kind="draw", ordinal=3, route="legacy"),
            # draw 4: unique on reference, repeated on candidate
            _pass_row(kind="draw", ordinal=4, route="legacy"),
            # dispatch 0: repeated on reference, absent on candidate
            _pass_row(kind="dispatch", ordinal=0, route="legacy", cs="aa" * 32, compute_encoded=1),
            _pass_row(kind="dispatch", ordinal=0, route="legacy", cs="aa" * 32, compute_encoded=1),
        ])
        cand = dict(passes=[
            # draw 2: repeated on candidate
            _pass_row(kind="draw", ordinal=2, route="direct"),
            _pass_row(kind="draw", ordinal=2, route="direct"),
            # draw 3: unique on candidate
            _pass_row(kind="draw", ordinal=3, route="direct"),
            # draw 4: repeated on candidate (3x)
            _pass_row(kind="draw", ordinal=4, route="direct"),
            _pass_row(kind="draw", ordinal=4, route="direct"),
            _pass_row(kind="draw", ordinal=4, route="direct"),
            # draw 5: absent on reference, unique on candidate
            _pass_row(kind="draw", ordinal=5, route="direct"),
            # draw 6: absent on reference, repeated on candidate (2x)
            _pass_row(kind="draw", ordinal=6, route="direct"),
            _pass_row(kind="draw", ordinal=6, route="direct"),
            # dispatch 2: absent on reference, repeated on candidate (2x)
            _pass_row(kind="dispatch", ordinal=2, route="direct", cs="bb" * 32, compute_encoded=1),
            _pass_row(kind="dispatch", ordinal=2, route="direct", cs="bb" * 32, compute_encoded=1),
        ])

        diffs = report_mod._pass_diffs(ref, cand)
        got = {(row["kind"], row["ordinal"]): row["differences"] for row in diffs}

        # Bug fix 1: repeated on reference + absent on candidate must NOT report absent_reference.
        self.assertEqual(got[("draw", 0)], ["ambiguous_reference", "absent_candidate"])
        self.assertEqual(got[("dispatch", 0)], ["ambiguous_reference", "absent_candidate"])

        # Bug fix 2: absent on reference + repeated on candidate must report candidate ambiguity too.
        self.assertEqual(got[("draw", 6)], ["absent_reference", "ambiguous_candidate"])
        self.assertEqual(got[("dispatch", 2)], ["absent_reference", "ambiguous_candidate"])

        # Non-buggy cases retain exact existing labels.
        self.assertEqual(got[("draw", 1)], ["absent_candidate"])
        self.assertEqual(got[("draw", 5)], ["absent_reference"])
        self.assertEqual(got[("draw", 2)], ["ambiguous"])
        self.assertEqual(got[("draw", 3)], ["ambiguous"])
        self.assertEqual(got[("draw", 4)], ["ambiguous"])

        for row in diffs:
            self.assertNotIn("delta_ms", row)

        # Verify markdown renders the pass differences clearly.
        scored = report_mod.score(self._base_report(ref["passes"], cand["passes"]))
        md = report_mod.markdown(scored)
        self.assertIn("- draw 0 · ambiguous_reference, absent_candidate", md)
        self.assertIn("- dispatch 0 · ambiguous_reference, absent_candidate", md)
        self.assertIn("- draw 6 · absent_reference, ambiguous_candidate", md)
        self.assertIn("- dispatch 2 · absent_reference, ambiguous_candidate", md)
        self.assertIn("- draw 1 · absent_candidate", md)
        self.assertIn("- draw 5 · absent_reference", md)
        self.assertIn("- draw 2 · ambiguous", md)

    def test_score_indexes_passes_once_per_side_with_repeated_and_mismatched_keys(self):
        ref_passes = [
            _pass_row(kind="draw", ordinal=0, route="legacy"),
            _pass_row(kind="draw", ordinal=0, route="legacy"),
            _pass_row(kind="draw", ordinal=1, route="legacy", ps="11" * 32),
            _pass_row(kind="draw", ordinal=2, route="legacy", ps="22" * 32),
            _pass_row(kind="draw", ordinal=3, route="legacy", ps="33" * 32),
        ]
        cand_passes = [
            _pass_row(kind="draw", ordinal=1, route="direct", ps=None),
            _pass_row(kind="draw", ordinal=2, route="direct", ps="44" * 32),
            _pass_row(kind="draw", ordinal=3, route="direct", ps="55" * 32),
            _pass_row(kind="draw", ordinal=4, route="direct"),
            _pass_row(kind="draw", ordinal=4, route="direct"),
        ]
        raw_report = self._base_report(ref_passes, cand_passes)
        with mock.patch.object(report_mod, "_pass_index", wraps=report_mod._pass_index) as spy:
            scored = report_mod.score(raw_report)
        self.assertEqual(spy.call_count, 2)
        self.assertEqual(scored["status"], "mismatch")
        self.assertIn("Different guest stages for the same work", scored["reasons"])
        got = {(r["kind"], r["ordinal"]): r["differences"] for r in scored["pass_comparison"]}
        self.assertEqual(got[("draw", 0)], ["ambiguous_reference", "absent_candidate"])
        self.assertEqual(got[("draw", 4)], ["absent_reference", "ambiguous_candidate"])
        self.assertEqual(got[("draw", 2)], ["ps"])

    def test_oracle_blank_allowed_and_wrong_expected_fails(self):
        blank_oracle = [dict(name="color", kind="color", format="rgba8", status="match",
                             elements=4, mismatched=0, max_abs=0, max_ulp=None,
                             identical_blank=True, expected_sha256="00" * 32, wrong_expected=[])]
        ok_rep = report_mod.score(self._base_report(
            [_pass_row(route="legacy")], [_pass_row(route="direct")], outputs=blank_oracle
        ))
        self.assertEqual(ok_rep["status"], "match")

        bad_oracle = [dict(blank_oracle[0], wrong_expected=["direct"])]
        bad_rep = report_mod.score(self._base_report(
            [_pass_row(route="legacy")], [_pass_row(route="direct")], outputs=bad_oracle
        ))
        self.assertEqual(bad_rep["status"], "mismatch")
        self.assertIn("color differs from the synthetic oracle on direct", bad_rep["reasons"])


if __name__ == "__main__":
    unittest.main()
