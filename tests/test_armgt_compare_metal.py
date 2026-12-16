"""Exercise the full CLI, database, strict worker and mixed worker on Metal."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

BUILD = Path(sys.argv.pop(1)).resolve()
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import armgt_compare_fixtures as workloads


class RendererCompareTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def invoke(self, *args, status=0):
        job = subprocess.run([sys.executable, "-B", SCRIPTS / "armgt_compare.py", *args],
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(job.returncode, status, job.stdout + job.stderr)
        return json.loads(job.stdout)

    def test_comparison(self):
        for name in workloads.fixtures():
            with self.subTest(name=name):
                root = self.root / name
                workloads.build(name, root)
                out = self.root / ("compare-" + name)
                declined = name == "unsupported"
                result = self.invoke("run", "--build", BUILD, "--workload", root, "--output", out,
                                     "--warmup", "1", "--iterations", "2", status=int(declined))
                report = json.loads((out / "report.json").read_text())
                self.assertEqual(result["status"], "unsupported" if declined else "match")
                self.assertEqual(report["reference"]["mode"], "legacy")
                self.assertEqual(report["candidate"]["mode"], "direct")
                self.assertEqual(report["candidate"]["metrics"]["draws_skipped"], int(declined))
                self.assertEqual(len(report["outputs"]), len(workloads.expected(name)))
                self.assertTrue(all(o.get("expected_sha256") for o in report["outputs"]))
                if declined:
                    self.assertTrue(report["rejections"]["direct"])
                    self.assertIsNone(report["metrics"]["wall_ms"]["delta"])
                else:
                    self.assertTrue(all(o["status"] == "match" for o in report["outputs"]))
                    self.assertIsNotNone(report["metrics"]["wall_ms"]["delta"])
                self.assertTrue((out / "report.md").is_file())

    def test_single_backends_and_restore(self):
        root = self.root / "source"
        store = self.root / "database"
        workloads.build("unsupported", root)
        for mode, status in (("legacy", "ok"), ("hybrid", "ok"), ("direct", "unsupported")):
            out = self.root / mode
            result = self.invoke("run", "--build", BUILD, "--workload", root,
                                 "--output", out, "--mode", mode, "--store", store,
                                 status=int(status != "ok"))
            self.assertEqual(result["status"], status)
            self.assertFalse((out / "direct").exists() and (out / "legacy").exists())
        cases = self.invoke("cases", "--store", store)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["runs"], 3)
        summary = self.invoke("retest", "--store", store, "--build", BUILD,
                              "--output", self.root / "rerun", status=1)
        self.assertEqual(summary["failures"], 1)
        self.assertEqual(summary["results"][0]["case_id"], cases[0]["case_id"])


if __name__ == "__main__":
    if min(shutil.disk_usage(p).free for p in ("/", tempfile.gettempdir())) <= 25_600_000_000:
        sys.exit(77)
    unittest.main()
