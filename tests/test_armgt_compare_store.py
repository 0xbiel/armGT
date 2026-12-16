"""Exercise armGT Compare persistence using synthetic private files only."""

import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from armgt_compare_store import CompareStore
from armgt_reference_join import join_passes


def _digest(data: bytes):
    return hashlib.sha256(data).hexdigest()


class CompareStoreTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name).resolve()
        self.root = self.work / "private"
        self.probe = self.work / "probe"
        self.probe.mkdir()

    def make_probe(self):
        records = []
        for number in (1, 401):
            values = [str(number), "ps", "1", "2", "123", "abc", "f"] + ["0"] * 60
            records.append("\t".join(values))
            (self.probe / f"{number}.vs").write_bytes(b"abcdefgh")
            (self.probe / f"{number}.ps").write_bytes(b"1234")
        (self.probe / "passes.tsv").write_text("\n".join(records) + "\n")
        (self.probe / "manifest.tsv").write_text("1\t8\t4\t2\t19\t20\t1\t1\t2\t0\tASC\n")
        (self.probe / "cs-1.bin").write_bytes(b"1234")
        geom = ["1"] + ["1", "10", "20"] * 4 + ["f"] * 58
        (self.probe / "geometry.tsv").write_text("\t".join(geom) + "\n")
        for stage in ("es", "gs", "vs", "ps"):
            (self.probe / f"g1.{stage}").write_bytes(b"1234")

    def make_workload(self, complete=True):
        bundle = self.work / "source"
        bundle.mkdir()
        spec = dict(version=1, name="dispatch", origin="synthetic", complete=complete,
                    issues=[] if complete else ["missing resource"], regions=[], steps=[], outputs=[])
        manifest = (json.dumps(spec, indent=2) + "\n").encode()
        data = b"input bytes"
        (bundle / "workload.json").write_bytes(manifest)
        (bundle / "data.bin").write_bytes(data)
        (bundle / "other.bin").write_bytes(b"never archive this")
        case = _digest(b"armGT Compare v1\0" + hashlib.sha256(manifest).digest()
                       + hashlib.sha256(data).digest())
        return bundle, case

    def test_ingest_and_stage_queries(self):
        self.make_probe()
        joined = next(join_passes(self.probe, {}, pass_ids=[401]))
        joined.update(status="unsupported", reason="fixture reason",
                      references=[dict(name="fixture", status="unsupported")])
        with CompareStore(self.root) as db:
            stats = db.ingest(self.probe, label="sample", joins=[joined])
            self.assertTrue(stats["inserted"])
            self.assertEqual(stats["graphics_passes"], 2)
            self.assertEqual(stats["compute_passes"], 1)
            self.assertEqual(stats["geometry_passes"], 1)
            self.assertEqual(stats["shaders"], 6)
            self.assertEqual(db.summary()["objects"], 2)
            self.assertEqual(db.shaders(stage="ps")[0]["appearances"], 3)
            self.assertEqual(len(db.passes(sha256=_digest(b"1234"))), 4)
            only = db.passes(label="sample", status="unsupported")
            self.assertEqual(len(only), 1)
            self.assertEqual(len(db.passes(capture_id=stats["capture_id"], phase="ps")), 2)
            self.assertEqual(only[0]["state"]["primitive"], 15)
            self.assertEqual(only[0]["phase"], "ps")
            self.assertEqual(only[0]["reason"], "fixture reason")
            self.assertEqual(only[0]["references"], joined["references"])
            self.assertEqual(db.passes(kind="geometry")[0]["gs"]["rsrc1"], 16)
            compute = db.passes(kind="compute")[0]
            self.assertEqual(compute["state"]["workgroup_size"], [8, 4, 2])
            self.assertEqual(compute["cs"]["rsrc2"], 20)
            self.assertEqual(compute["status"], "unknown")
            result = db.extract_shader(_digest(b"1234"), self.work / "code")
            self.assertEqual(result.read_bytes(), b"1234")
            before = db.summary()
        with CompareStore(self.root) as db:
            self.assertFalse(db.ingest(self.probe, label="sample", joins=[joined])["inserted"])
            self.assertEqual(db.summary(), before)

    def test_corrupt_probe_and_stale_joins_roll_back(self):
        self.make_probe()
        joined = next(join_passes(self.probe, {}, pass_ids=[401]))
        with CompareStore(self.root) as db:
            joined["vs"]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "stale"):
                db.ingest(self.probe, label="stale", joins=[joined])
            (self.probe / "cs-1.bin").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "shader length"):
                db.ingest(self.probe, label="invalid")
            self.assertEqual(db.summary()["objects"], 0)
            self.assertEqual(db.passes(), [])

    def test_replay_dedup_roles_and_reports(self):
        bundle, case = self.make_workload()
        output = self.work / "image"
        content = b"x" * ((1 << 20) + 35)
        output.write_bytes(content)
        artifacts = {"legacy.color": output, "direct.color": output}
        report = dict(status="match", workload_sha256=case, metrics={"gpu_ms": None},
                      outputs=[dict(name="color", reference_sha256=_digest(content))])
        with CompareStore(self.root) as db:
            result = db.record(report, workload=bundle, artifacts=artifacts)
            self.assertEqual(result["case_id"], case)
            self.assertEqual(db.summary()["objects"], 3)
            self.assertEqual(db.artifacts(result["run_id"])["direct.color"], _digest(content))
            self.assertFalse(db.record(report, workload=bundle, artifacts=artifacts)["inserted"])
            db.record(dict(report, status="unsupported"), workload=bundle)
            self.assertEqual(len(db.runs(case)), 2)
        with CompareStore(self.root) as db:
            self.assertEqual(db.run(result["run_id"]), report)
            self.assertEqual(db.cases()[0]["latest_status"], "unsupported")
            replay = db.materialize(case, self.work / "replay")
            self.assertEqual({p.name for p in replay.iterdir()}, {"workload.json", "data.bin"})
            for file in replay.iterdir():
                self.assertEqual(file.read_bytes(), (bundle / file.name).read_bytes())
            restored = db.extract(result["run_id"], "legacy.color", self.work / "restored")
            self.assertEqual(restored.read_bytes(), content)
            for path in (db.path, self.root, replay, *replay.iterdir(), restored):
                self.assertEqual(path.stat().st_mode & 0o077, 0)
            with self.assertRaises(FileExistsError):
                db.materialize(case, replay)
            with self.assertRaises(FileExistsError):
                db.extract(result["run_id"], "direct.color", restored)

    def test_budget_rolls_back_metadata_and_objects(self):
        limit = 160 << 10
        with CompareStore(self.root, max_bytes=limit) as db:
            db.record({"status": "unsupported"})
            before = db.summary()
            huge = self.work / "big.bin"
            huge.write_bytes(b"A" * (limit - 1))
            with self.assertRaisesRegex(ValueError, "size limit"):
                db.record({"status": "error"}, artifacts={"candidate.air": huge})
            self.assertEqual(db.summary(), before)
            self.assertLessEqual(db.path.stat().st_size, limit)
            self.assertTrue(db.record({"status": "error"})["inserted"])
        with self.assertRaises(ValueError):
            CompareStore(self.root, max_bytes=4096)

    def test_artifacts_match_raw_storage_before_detiling(self):
        linear = self.work / "linear.rgba16f"
        linear.write_bytes(b"abcd")
        raw = {}
        artifacts = {}
        for mode, packed in (("legacy", b"cdab"), ("direct", b"dcba"), ("hybrid", b"badc")):
            path = self.work / (mode + ".bin")
            path.write_bytes(packed)
            artifacts[mode + ".lut"] = path
            raw[mode] = _digest(packed)
        output = dict(name="lut", raw_sha256=raw, reference_sha256=_digest(b"abcd"),
                      candidate_sha256=_digest(b"abcd"))
        with CompareStore(self.root) as db:
            report = dict(outputs=[output])
            run = db.record(report, artifacts=artifacts)
            for role, original in artifacts.items():
                restored = db.extract(run["run_id"], role, self.work / role)
                self.assertEqual(restored.read_bytes(), original.read_bytes())
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    db.record(report, artifacts={role: linear})
            del raw["hybrid"]
            with self.assertRaisesRegex(ValueError, "missing raw"):
                db.record(report, artifacts={"hybrid.lut": linear})
            del output["raw_sha256"]
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                db.record(report, artifacts={"hybrid.lut": artifacts["hybrid.lut"]})
            db.record(report, artifacts={"hybrid.lut": linear})
            self.assertEqual(db.summary()["runs"], 2)

    def test_incomplete_and_stale_evidence(self):
        workload, case = self.make_workload(complete=False)
        with CompareStore(self.root) as db:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                db.record({"status": "match"}, workload=workload)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                db.record({"workload_sha256": "wrong"}, workload=workload)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                db.record({"outputs": [dict(name="color", candidate_sha256="wrong")]},
                          artifacts={"direct.color": workload / "data.bin"})
            self.assertEqual(db.summary()["objects"], 0)
            self.assertEqual(db.record({"status": "incomplete"}, workload=workload)["case_id"], case)
            self.assertFalse(db.cases()[0]["complete"])
            self.assertEqual(db.cases()[0]["issues"], ["missing resource"])

    def test_corrupt_archive_has_no_partial_replay(self):
        workload, case = self.make_workload()
        with CompareStore(self.root) as db:
            db.record({"status": "error"}, workload=workload)
            with sqlite3.connect(db.path) as connection:
                connection.execute("UPDATE chunks SET data=x'FF' WHERE object_id IN "
                                   "(SELECT id FROM objects WHERE sha256=(SELECT data FROM cases))")
            connection.close()
            with self.assertRaisesRegex(ValueError, "corrupt"):
                db.materialize(case, self.work / "broken")
            self.assertFalse((self.work / "broken").exists())

    def test_no_public_or_link_destinations(self):
        checkout = self.work / "checkout"
        checkout.mkdir()
        (checkout / ".git").mkdir()
        with self.assertRaises(ValueError):
            CompareStore(checkout / "private")
        visible = self.work / "visible"
        visible.mkdir()
        visible.chmod(0o755)
        with self.assertRaises(ValueError):
            CompareStore(visible)
        workload, case = self.make_workload()
        with CompareStore(self.root) as db:
            db.record({}, workload=workload)
            link = self.work / "link"
            link.symlink_to(workload)
            with self.assertRaises(ValueError):
                db.materialize(case, link)
            with self.assertRaises(ValueError):
                db.record({}, artifacts={"../bad": workload / "data.bin"})
            with self.assertRaises(ValueError):
                db.materialize(case, checkout / "archive")
            self.assertEqual(db.summary()["run_statuses"], {"unknown": 1})


if __name__ == "__main__":
    unittest.main()

