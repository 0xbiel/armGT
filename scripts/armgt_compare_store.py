"""Private, size-bounded evidence and regression cases for armGT Compare.

Keep the metadata and the SHA-256 object store in one transaction. Chunked
BLOBs work with Python 3.10 and avoid loading large captures into memory.
Only explicit artifacts and the two workload files are ever archived.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat


_SCHEMA = (
    """CREATE TABLE objects(
        id INTEGER PRIMARY KEY, sha256 TEXT UNIQUE NOT NULL, bytes INTEGER NOT NULL)""",
    """CREATE TABLE chunks(
        object_id INTEGER REFERENCES objects(id), seq INTEGER, data BLOB NOT NULL,
        PRIMARY KEY(object_id,seq)) WITHOUT ROWID""",
    """CREATE TABLE captures(capture_id TEXT PRIMARY KEY, label TEXT NOT NULL)""",
    """CREATE TABLE passes(
        capture_id TEXT REFERENCES captures, kind TEXT, pass_id INTEGER,
        phase TEXT, status TEXT, description TEXT NOT NULL,
        PRIMARY KEY(capture_id,kind,pass_id)) WITHOUT ROWID""",
    """CREATE TABLE stages(
        capture_id TEXT, kind TEXT, pass_id INTEGER, stage TEXT,
        sha256 TEXT NOT NULL REFERENCES objects(sha256),
        PRIMARY KEY(capture_id,kind,pass_id,stage),
        FOREIGN KEY(capture_id,kind,pass_id) REFERENCES passes) WITHOUT ROWID""",
    "CREATE INDEX shader_index ON stages(stage,sha256)",
    """CREATE TABLE cases(
        case_id TEXT PRIMARY KEY, name TEXT, origin TEXT, complete INTEGER, issues TEXT,
        manifest TEXT REFERENCES objects(sha256), data TEXT REFERENCES objects(sha256))""",
    """CREATE TABLE runs(
        run_id TEXT PRIMARY KEY, case_id TEXT REFERENCES cases,
        status TEXT NOT NULL, report TEXT NOT NULL)""",
    "CREATE INDEX case_runs ON runs(case_id)",
    """CREATE TABLE artifacts(
        run_id TEXT REFERENCES runs, role TEXT, sha256 TEXT REFERENCES objects(sha256),
        PRIMARY KEY(run_id,role)) WITHOUT ROWID""",
)

_CHUNK = 1 << 20
_GEOMETRY_FIELDS = """
count initiator indexed instances primitive_restart mode output_primitive input_stride
output_stride max_output_vertices instance_count streamout_config ps_input_ena ps_input_addr
barycentric_control num_interp color_shader_mask color_target_mask color_export
depth_shader_control z_export_format vs_output_control color_info blend_control clipper_control aa_config
""".split()


def _json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fingerprint(obj) -> str:
    return hashlib.sha256(_json(obj).encode()).hexdigest()


def _case_id(manifest: str, data: str) -> str:
    return hashlib.sha256(b"armGT Compare v1\0" + bytes.fromhex(manifest)
                          + bytes.fromhex(data)).hexdigest()


def _private_target(path: Path) -> Path:
    """Require a private destination outside source, or inside ignored armGT/local."""
    if path.is_symlink():
        raise ValueError("private destination must not be a symlink")
    path = path.resolve()
    repo = Path(__file__).resolve().parents[1]
    for parent in (path, *path.parents):
        if (parent / ".git").exists():
            if parent == repo and repo / "local" in path.parents:
                break  # armGT/local is ignored by the repository.
            raise ValueError("keep private Compare data outside Git working trees")
    return path


def _check_file(path: Path, limit: int) -> int:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{path.name} must be a regular file")
    if info.st_size > limit:
        raise ValueError(f"{path.name} exceeds size limit")
    return info.st_size


def _tsv(path: Path, fields: int, maximum: int):
    if not path.exists():
        return
    _check_file(path, 1 << 20)
    seen = set()
    for line in path.read_text(encoding="ascii").splitlines():
        parts = line.split("\t")
        if len(parts) != fields or not parts[0].isdecimal():
            raise ValueError(f"invalid {path.name} row")
        number = int(parts[0])
        if not 1 <= number <= maximum or number in seen:
            raise ValueError(f"invalid or duplicate {path.name} ID {number}")
        seen.add(number)
        yield number, parts[1:]


def _uint(text: str, base: int = 10) -> int:
    if not re.fullmatch(r"[a-fA-F0-9]{1,8}" if base == 16 else r"[0-9]{1,10}", text):
        raise ValueError("invalid probe integer")
    value = int(text, base)
    if value >= 1 << 32:
        raise ValueError("probe integer out of range")
    return value


def _other_passes(probe: Path):
    # Direct compute and geometry captures contain no reference result.
    unknown = dict(phase="unknown", status="unknown", reason="no comparison supplied")
    for number, row in _tsv(probe / "manifest.tsv", 11, 192):
        values = [_uint(v) for v in row[:-1]]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", row[-1]):
            raise ValueError("invalid compute queue label")
        state = dict(workgroup_size=values[:3], group_count=values[5:8],
                     indirect=values[8], queue=row[-1], pgm_rsrc1=values[3], pgm_rsrc2=values[4])
        yield "compute", dict(**unknown, pass_id=number, state=state,
                              cs=dict(rsrc1=values[3], rsrc2=values[4]))

    # See DirectGeometryProbe::Capture for the four stage descriptions.
    for number, row in _tsv(probe / "geometry.tsv", 13 + len(_GEOMETRY_FIELDS) + 32, 4):
        values = [_uint(v, 16) for v in row[12:]]
        state = dict(zip(_GEOMETRY_FIELDS, values))
        state["ps_inputs"] = values[-32:]
        result = dict(**unknown, pass_id=number, state=state)
        for i, stage in enumerate(("es", "gs", "vs", "ps")):
            words, first, second = row[3 * i:3 * i + 3]
            result[stage] = dict(words=_uint(words), rsrc1=_uint(first, 16), rsrc2=_uint(second, 16))
        yield "geometry", result


def _probe_rows(probe: Path, joins):
    by_id = {}
    for joined in joins:
        if (not isinstance(joined, dict) or type(joined.get("pass_id")) is not int
                or not 1 <= joined["pass_id"] <= 416
                or not isinstance(joined.get("references"), list)
                or not isinstance(joined.get("reason"), str)
                or not isinstance(joined.get("status"), str)):
            raise ValueError("invalid reference join")
        number = joined["pass_id"]
        if number in by_id:
            raise ValueError(f"duplicate join for pass {number}")
        by_id[number] = joined
    if (probe / "passes.tsv").exists():
        if __package__:
            from .armgt_reference_join import join_passes
        else:
            from armgt_reference_join import join_passes

        _check_file(probe / "passes.tsv", 1 << 20)
        for row in join_passes(probe, {}):
            number = row["pass_id"]
            joined = by_id.pop(number, None)
            if joined is not None:
                # A pass number is only local to its capture. Never accept a
                # reference for another capture with coincidentally equal IDs.
                for field in ("schema_version", "phase", "vs", "ps", "state"):
                    if joined.get(field) != row[field]:
                        raise ValueError(f"stale {field} join for pass {number}")
                for field in ("references", "status", "reason"):
                    row[field] = joined[field]
            yield "graphics", row
    if by_id:
        raise ValueError("join IDs absent from capture")
    yield from _other_passes(probe)


class CompareStore:
    """Open one local catalog. Use as a context manager to release SQLite."""

    def __init__(self, root: Path, *, max_bytes: int = 1 << 30):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        self.max_bytes = max_bytes
        self.root = _private_target(Path(root))
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.root.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("use a dedicated user-owned directory with permissions 0700")
        self.path = self.root / "compare.sqlite3"
        if not self.path.exists():
            self.path.touch(mode=0o600, exist_ok=False)
        size = _check_file(self.path, max_bytes)
        info = self.path.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_nlink != 1:
            raise ValueError("Compare database must be a private user-owned file")
        self._db = sqlite3.connect(self.path, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.execute("PRAGMA trusted_schema=OFF")
            self._db.execute("PRAGMA temp_store=MEMORY")
            self._db.execute("PRAGMA journal_mode=DELETE")
            page_size = self._db.execute("PRAGMA page_size").fetchone()[0]
            pages = max_bytes // page_size
            if pages < 1 or self._db.execute(f"PRAGMA max_page_count={pages}").fetchone()[0] > pages:
                raise ValueError("Compare store exceeds size limit")
            with self._write():
                version = self._db.execute("PRAGMA user_version").fetchone()[0]
                if not version and not size:
                    for command in _SCHEMA:
                        self._db.execute(command)
                    self._db.execute("PRAGMA application_id=0x41475443")
                    self._db.execute("PRAGMA user_version=1")
                elif version != 1 or self._db.execute("PRAGMA application_id").fetchone()[0] != 0x41475443:
                    raise ValueError("unrecognized Compare database")
        except BaseException:
            self._db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._db.close()

    @contextmanager
    def _write(self):
        try:
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                yield
        except sqlite3.OperationalError as error:
            if "database or disk is full" in str(error):
                raise ValueError("Compare store size limit or disk capacity reached") from error
            raise

    def _put(self, path: Path, *, limit: int | None = None, expected: str | None = None):
        size = _check_file(path, min(limit or self.max_bytes, self.max_bytes))
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(_CHUNK), b""):
                digest.update(chunk)
                if stream.tell() > size:
                    raise ValueError(f"{path.name} grew while archiving")
            if stream.tell() != size:
                raise ValueError(f"{path.name} changed while archiving")
            key = digest.hexdigest()
            if expected is not None and key != expected:
                raise ValueError(f"{path.name} SHA-256 mismatch")
            cursor = self._db.execute("INSERT OR IGNORE INTO objects(sha256,bytes) VALUES(?,?)",
                                      (key, size))
            if cursor.rowcount:
                # Deduplicate before allocating chunks, even near the size cap.
                stream.seek(0)
                check = hashlib.sha256()
                count = 0
                for index, chunk in enumerate(iter(lambda: stream.read(_CHUNK), b"")):
                    count += len(chunk)
                    if count > size:
                        raise ValueError(f"{path.name} grew while archiving")
                    check.update(chunk)
                    self._db.execute("INSERT INTO chunks VALUES(?,?,?)",
                                     (cursor.lastrowid, index, chunk))
                if count != size or check.hexdigest() != key:
                    raise ValueError(f"{path.name} changed while archiving")
        return key, size

    def ingest(self, probe: Path, *, label: str, joins=()) -> dict:
        """Archive an immutable snapshot, optionally annotated by join_passes().

        A different label or reference result makes a distinct snapshot. Identical
        GCN words share one object, even across snapshots or shader stages.
        """
        if not isinstance(label, str) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,128}", label):
            raise ValueError("invalid capture label")
        probe = Path(probe)
        rows = []
        stages = []
        with self._write():
            for kind, row in _probe_rows(probe, joins):
                number = row["pass_id"]
                for stage in ("es", "gs", "vs", "ps", "cs"):
                    if stage not in row:
                        continue
                    meta = row[stage]
                    prefix = "g" if kind == "geometry" else ""
                    name = f"cs-{number}.bin" if stage == "cs" else f"{prefix}{number}.{stage}"
                    key, size = self._put(probe / name, limit=2 << 20, expected=meta.get("sha256"))
                    if not size or size % 4 or size // 4 != meta.get("words", size // 4):
                        raise ValueError(f"invalid shader length for {name}")
                    meta.update(sha256=key, bytes=size, words=size // 4)
                    stages.append((kind, number, stage, key))
                rows.append((kind, number, row["phase"], row["status"], _json(row)))
            if not rows:
                raise ValueError("no recognized probe records")
            capture_id = _fingerprint([label, rows])
            inserted = self._db.execute("INSERT OR IGNORE INTO captures VALUES(?,?)",
                                        (capture_id, label)).rowcount
            if inserted:
                self._db.executemany("INSERT INTO passes VALUES(?,?,?,?,?,?)",
                                     ((capture_id, *p) for p in rows))
                self._db.executemany("INSERT INTO stages VALUES(?,?,?,?,?)",
                                     ((capture_id, *s) for s in stages))
        counts = Counter(r[0] for r in rows)
        return dict(capture_id=capture_id, label=label, inserted=bool(inserted),
                    graphics_passes=counts["graphics"], compute_passes=counts["compute"],
                    geometry_passes=counts["geometry"], shaders=len({s[2:] for s in stages}),
                    statuses=dict(Counter(r[3] for r in rows)))

    def shaders(self, stage: str | None = None, sha256: str | None = None) -> list[dict]:
        """One record per shader stage and exact GCN byte digest."""
        rows = self._db.execute("""
            SELECT stage,sha256,bytes,count(*) AS appearances,count(DISTINCT capture_id) AS captures
            FROM stages JOIN objects USING(sha256)
            WHERE (? IS NULL OR stage=?) AND (? IS NULL OR sha256=?)
            GROUP BY stage,sha256 ORDER BY stage,sha256""", (stage, stage, sha256, sha256))
        return [dict(row) for row in rows]

    def passes(self, label: str | None = None, status: str | None = None, *,
               kind: str | None = None, sha256: str | None = None,
               phase: str | None = None, capture_id: str | None = None) -> list[dict]:
        """Status is archive evidence. Phase is the observed Direct probe phase."""
        rows = self._db.execute("""
            SELECT label,capture_id,kind,description FROM passes JOIN captures USING(capture_id)
            WHERE (? IS NULL OR label=?) AND (? IS NULL OR status=?) AND (? IS NULL OR kind=?)
              AND (? IS NULL OR phase=?) AND (? IS NULL OR capture_id=?)
              AND (? IS NULL OR EXISTS (SELECT 1 FROM stages s WHERE s.capture_id=passes.capture_id
                   AND s.kind=passes.kind AND s.pass_id=passes.pass_id AND s.sha256=?))
            ORDER BY label,capture_id,kind,pass_id""",
            (label, label, status, status, kind, kind, phase, phase, capture_id, capture_id,
             sha256, sha256))
        return [dict(label=r[0], capture_id=r[1], kind=r[2], **json.loads(r[3])) for r in rows]

    def _case(self, workload: Path, report: dict, status: str) -> str:
        manifest = workload / "workload.json"
        _check_file(manifest, 16 << 20)
        raw = manifest.read_bytes()
        spec = json.loads(raw)
        if (not isinstance(spec, dict) or type(spec.get("version")) is not int or spec["version"] != 1
                or spec.get("origin") not in ("synthetic", "captured", "derived")
                or not isinstance(spec.get("complete"), bool)
                or not isinstance(spec.get("name"), str)
                or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", spec["name"])
                or not isinstance(spec.get("issues"), list)
                or not all(isinstance(issue, str) for issue in spec["issues"])):
            raise ValueError("invalid Compare workload metadata")
        if not spec["complete"] and status in ("match", "within_tolerance", "ok"):
            raise ValueError("incomplete workload cannot pass")
        manifest_key, _ = self._put(manifest, expected=hashlib.sha256(raw).hexdigest())
        data_key, _ = self._put(workload / "data.bin", limit=512 << 20)
        case_id = _case_id(manifest_key, data_key)
        if report.get("workload_sha256", case_id) != case_id:
            raise ValueError("report and workload fingerprints differ")
        self._db.execute("INSERT OR IGNORE INTO cases VALUES(?,?,?,?,?,?,?)",
                         (case_id, spec["name"], spec["origin"], spec["complete"],
                          _json(spec["issues"]), manifest_key, data_key))
        return case_id

    def record(self, report: dict, *, workload: Path | None = None,
               artifacts: dict[str, Path] | None = None) -> dict:
        """Store the complete report, including null metrics and unsupported results.

        Artifacts are opt-in. The role is a query key and is never a filename.
        """
        status = report.get("status", "unknown")
        if not isinstance(status, str) or not 1 <= len(status) <= 64:
            raise ValueError("invalid report status")
        description = _json(report)
        outputs = {item["name"]: item for item in report.get("outputs", [])
                   if isinstance(item, dict) and "name" in item}
        keys = {}
        with self._write():
            case_id = self._case(Path(workload), report, status) if workload is not None else None
            for role, source in (artifacts or {}).items():
                if not isinstance(role, str) or not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,127}", role):
                    raise ValueError("invalid artifact role")
                mode, _, name = role.partition(".")
                expected = None
                if mode in ("legacy", "direct", "hybrid") and name in outputs:
                    field = "reference_sha256" if mode == "legacy" else "candidate_sha256"
                    output = outputs[name]
                    expected = output.get(field)
                    # The pixel comparison may use a detiled view. Archive and
                    # validate the original bytes emitted by this renderer.
                    if "raw_sha256" in output:
                        raw = output["raw_sha256"]
                        if not isinstance(raw, dict) or not isinstance(raw.get(mode), str):
                            raise ValueError(f"missing raw SHA-256 for {role}")
                        expected = raw[mode]
                keys[role], _ = self._put(Path(source), expected=expected)
            run_id = _fingerprint([case_id, report, keys])
            inserted = self._db.execute("INSERT OR IGNORE INTO runs VALUES(?,?,?,?)",
                                        (run_id, case_id, status, description)).rowcount
            if inserted:
                self._db.executemany("INSERT INTO artifacts VALUES(?,?,?)",
                                     ((run_id, role, key) for role, key in keys.items()))
        return dict(run_id=run_id, case_id=case_id, status=status, artifacts=keys,
                    inserted=bool(inserted))

    def cases(self) -> list[dict]:
        rows = self._db.execute("""
            SELECT case_id,name,origin,complete,issues,count(*) AS runs,
              (SELECT status FROM runs WHERE case_id=c.case_id ORDER BY rowid DESC LIMIT 1)
              AS latest_status
            FROM cases c JOIN runs USING(case_id) GROUP BY case_id ORDER BY name,case_id""")
        return [dict(dict(row), complete=bool(row["complete"]), issues=json.loads(row["issues"]))
                for row in rows]

    def runs(self, case_id: str | None = None) -> list[dict]:
        rows = self._db.execute("""
            SELECT run_id,case_id,status FROM runs WHERE ? IS NULL OR case_id=? ORDER BY rowid""",
            (case_id, case_id))
        return [dict(row) for row in rows]

    def run(self, run_id: str) -> dict:
        row = self._db.execute("SELECT report FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if not row:
            raise ValueError("unknown run")
        return json.loads(row[0])

    def artifacts(self, run_id: str) -> dict[str, str]:
        return dict(self._db.execute("SELECT role,sha256 FROM artifacts WHERE run_id=?", (run_id,)))

    def _dump(self, key: str, dest: Path):
        """Create a private file exclusively and remove partial or corrupted output."""
        target = _private_target(dest)
        fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            digest = hashlib.sha256()
            with os.fdopen(fd, "wb") as stream:
                row = self._db.execute("SELECT id,bytes FROM objects WHERE sha256=?", (key,)).fetchone()
                if not row:
                    raise ValueError("missing object")
                chunks = self._db.execute("SELECT data FROM chunks WHERE object_id=? ORDER BY seq",
                                          (row[0],))
                for (chunk,) in chunks:
                    stream.write(chunk)
                    digest.update(chunk)
                if digest.hexdigest() != key or stream.tell() != row[1]:
                    raise ValueError("corrupt Compare object")
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return target

    def extract(self, run_id: str, role: str, destination: Path) -> Path:
        key = self.artifacts(run_id).get(role)
        if key is None:
            raise ValueError("unknown run or artifact")
        return self._dump(key, Path(destination))

    def extract_shader(self, sha256: str, destination: Path) -> Path:
        if not self.shaders(sha256=sha256):
            raise ValueError("unknown shader")
        return self._dump(sha256, Path(destination))

    def materialize(self, case_id: str, destination: Path) -> Path:
        """Restore exactly the two workload files into a new private directory."""
        row = self._db.execute("SELECT manifest,data FROM cases WHERE case_id=?", (case_id,)).fetchone()
        if not row:
            raise ValueError("unknown case")
        if _case_id(*row) != case_id:
            raise ValueError("corrupt workload fingerprint")
        target = _private_target(Path(destination))
        target.mkdir(mode=0o700)
        files = []
        try:
            for key, name in zip(row, ("workload.json", "data.bin")):
                files.append(self._dump(key, target / name))
        except BaseException:
            for path in files:
                path.unlink(missing_ok=True)
            target.rmdir()
            raise
        return target

    def summary(self) -> dict:
        def count(table):
            return self._db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]

        def groups(table, column):
            return dict(self._db.execute(
                f"SELECT {column},count(*) FROM {table} GROUP BY {column} ORDER BY {column}"))

        kinds = groups("passes", "kind")
        return dict(max_bytes=self.max_bytes, bytes=self.path.stat().st_size,
                    objects=count("objects"),
                    object_bytes=self._db.execute("SELECT coalesce(sum(bytes),0) FROM objects").fetchone()[0],
                    captures=count("captures"), graphics_passes=kinds.get("graphics", 0),
                    compute_passes=kinds.get("compute", 0), geometry_passes=kinds.get("geometry", 0),
                    shaders=count("(SELECT DISTINCT stage,sha256 FROM stages)"),
                    runs=count("runs"), cases=count("cases"), statuses=groups("passes", "status"),
                    phases=groups("passes", "phase"), run_statuses=groups("runs", "status"))

