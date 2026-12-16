#!/usr/bin/env python3
"""armGT Compare. Replay one private workload on isolated development backends."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading

from armgt_compare_pixels import compare_output
from armgt_compare_report import SUCCESS, markdown, score

MIB = 1024 * 1024
NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}\Z")
MODES = ("legacy", "direct", "hybrid", "compare")
LIMIT = 25_000_000_000
RUNNERS = {"legacy": "armgt-compare-replay", "hybrid": "armgt-compare-replay",
           "direct": "armgt-compare-direct"}


def _regular(path, limit):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise ValueError(f"{path.name} must be a regular file no larger than {limit} bytes")
    return info.st_size


def _digest(path, limit):
    size = _regular(path, limit)
    result = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(MIB):
            size -= len(chunk)
            if size < 0:
                raise ValueError(f"{path.name} grew while hashing")
            result.update(chunk)
    if size:
        raise ValueError(f"{path.name} changed while hashing")
    return result.digest()


def fingerprint(root):
    return sha256(b"armGT Compare v1\0" + _digest(root / "workload.json", 16 * MIB)
                  + _digest(root / "data.bin", 512 * MIB)).hexdigest()


def _pairs(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def _reject(value):
    raise ValueError(f"invalid numeric value {value}")


def _json(path, limit=16 * MIB):
    _regular(path, limit)
    obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject,
                     parse_float=lambda s: float(s) if math.isfinite(float(s)) else _reject(s),
                     object_pairs_hook=_pairs)
    if not isinstance(obj, dict) or type(obj.get("version")) is not int or obj["version"] != 1:
        raise ValueError(f"unsupported {path.name} version")
    return obj


def _strings(array):
    return isinstance(array, list) and all(isinstance(s, str) for s in array)


def workload(root):
    case = _json(root / "workload.json")
    if (case.get("origin") not in ("synthetic", "captured", "derived")
            or not isinstance(case.get("name"), str) or not NAME.fullmatch(case["name"])
            or type(case.get("complete")) is not bool or not _strings(case.get("issues"))):
        raise ValueError("invalid workload identity or provenance")
    outputs = case.get("outputs")
    if not isinstance(outputs, list) or not 1 <= len(outputs) <= 64:
        raise ValueError("each workload must declare 1 to 64 outputs")
    names = set()
    total = 0
    for item in outputs:
        if (not isinstance(item, dict) or not isinstance(item.get("name"), str)
                or not NAME.fullmatch(item["name"]) or item["name"].lower() in names
                or type(item.get("size")) is not int or item["size"] < 1):
            raise ValueError("invalid or duplicate output")
        names.add(item["name"].lower())
        total += item["size"]
    if total > 64 * MIB:
        raise ValueError("aggregate output exceeds 64 MiB")
    return case


def _private(path):
    if path.is_symlink():
        raise ValueError("the destination must not be a symlink")
    path = path.resolve()
    for parent in (path, *path.parents):
        if (parent / ".git").exists() and not (
                parent == Path(__file__).resolve().parents[1] and path.is_relative_to(parent / "local")):
            raise ValueError("keep workloads and reports outside Git or in armGT/local")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"destination must be empty: {path}")
    if path.stat().st_uid != os.getuid():
        raise ValueError("the destination must belong to this user")
    path.chmod(0o700)
    return path


def _reserve(path, needed):
    size = shutil.disk_usage(path).free
    if size - needed < LIMIT or shutil.disk_usage("/").free < LIMIT:
        raise RuntimeError("replay would breach the 25 GB reserve")


def _save(path, value):
    with path.open("x", encoding="utf-8") as f:
        if isinstance(value, str):
            f.write(value)
        else:
            json.dump(value, f, allow_nan=False, sort_keys=True, indent=2)
            f.write("\n")


def _run_logged(command, log, timeout):
    # Keep compiler diagnostics local, draining the pipe even past the log budget.
    def drain(stream):
        remaining = MIB
        while chunk := stream.read(65536):
            if remaining > 0:
                log.write(chunk[:remaining])
                remaining -= len(chunk)

    with subprocess.Popen(command, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL) as process:
        reader = threading.Thread(target=drain, args=(process.stdout,), daemon=True)
        reader.start()
        try:
            return process.wait(timeout=timeout)
        except BaseException:
            process.kill()
            process.wait()
            raise
        finally:
            reader.join()
            process.stdout.close()


def _executable(build, mode):
    name = RUNNERS[mode]
    for folder in (build / "compare", build):
        path = folder / name
        if path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
    raise FileNotFoundError(f"missing {name} in {build}. Build with ARMGT_BUILD_COMPARE=ON")


def _replay(args, exe, source, out, mode):
    folder = out / mode
    folder.mkdir(mode=0o700)
    command = [exe, "--workload", source, "--output", folder, "--mode", mode,
               "--warmup", str(args.warmup), "--iterations", str(args.iterations)]
    if mode != "legacy":
        for feature in args.feature:
            command.extend(["--feature", feature])
    code = None
    try:
        with (out / f"{mode}.log").open("xb") as log:
            code = _run_logged(command, log, args.timeout)
        result = _json(folder / "result.json", limit=64 * MIB)
        if (result.get("mode") != mode or result.get("status") not in
                ("ok", "unsupported", "incomplete", "error") or not _strings(result.get("issues"))
                or not isinstance(result.get("metrics"), dict)):
            raise ValueError("invalid renderer result")
        for group in ("passes", "samples", "warmups"):
            rows = result.get(group, [])
            if not isinstance(rows, list) or any(not isinstance(x, dict) for x in rows):
                raise ValueError(f"invalid {group} in renderer result")
        if code != 0 and not (code == 3 and result["status"] in ("unsupported", "incomplete")):
            result["status"] = "error"
            result["issues"].append(f"process exited with {code}")
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        error = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
        result = dict(version=1, mode=mode, status="error", issues=[error], metrics={})
    result["exit_code"] = code
    result["executable_sha256"] = _digest(exe, 1024 * MIB).hex()
    return result


def _oracle(case, key, out):
    if case["origin"] != "synthetic":
        return {}
    import armgt_compare_fixtures as fixtures
    if case["name"] not in fixtures.fixtures():
        return {}
    with tempfile.TemporaryDirectory(dir=out) as d:
        fixtures.build(case["name"], Path(d))
        if fingerprint(Path(d)) != key:
            return {}
    return {name: sha256(value).hexdigest() for name, value in fixtures.expected(case["name"]).items()}


def _output(spec, modes, out, oracle, options, artifacts, lut):
    name = spec["name"]
    inputs, wrong, raw = [], [], {}
    descriptor = dict(spec)
    try:
        for mode in modes:
            path = out / mode / (name + ".bin")
            if _regular(path, 64 * MIB) != spec["size"]:
                raise ValueError("renderer returned wrong output size")
            artifacts[mode + "." + name] = path
            if name in oracle or lut:
                raw[mode] = _digest(path, 64 * MIB).hex()
                if name in oracle and oracle[name] != raw[mode]:
                    wrong.append(mode)
            if lut:
                import armgt_compare_lut
                pixels = armgt_compare_lut.detile(path.read_bytes())
                descriptor.update(width=64, height=64, depth=64, row_bytes=512, format="rgba16f")
                path = out / mode / (name + ".rgba16f")
                with path.open("xb") as f:
                    f.write(pixels)
            inputs.append(path)
        # For a single renderer this is a scan for blank, nonfinite or invalid
        # output. The report never counts self-comparison as agreement.
        result = compare_output(descriptor, inputs[0], inputs[-1], **options)
        if name in oracle:
            result.update(expected_sha256=oracle[name], wrong_expected=wrong)
        if raw:
            result["raw_sha256"] = raw
        if len(modes) == 1 and result["status"] != "invalid":
            result["status"] = "inspected"
            for key in ("mismatched", "exact_mismatches", "max_abs", "mean_abs", "max_ulp",
                        "rmse", "first_mismatch", "mismatch_bounds", "padding_differs"):
                result.pop(key, None)
            unused = "candidate_" if modes[0] == "legacy" else "reference_"
            for key in list(result):
                if key.startswith(unused):
                    result.pop(key)
        return result
    except (ValueError, OSError) as exc:
        return dict(name=name, kind=spec["kind"], format=spec["format"], status="invalid",
                    error=str(exc))


def _run(args, source, out, store=None):
    case = workload(source)
    key = fingerprint(source)
    modes = ("legacy", "direct") if args.mode == "compare" else (args.mode,)
    executables = {m: _executable(args.build, m) for m in modes}
    out = _private(out)
    _reserve(out, 8 * MIB + len(modes) * sum(spec["size"] for spec in case["outputs"]) * 2)
    oracle = _oracle(case, key, out)
    # Only the authored transform and its digest-checked native capture
    # have a known 64-cube Thick1D storage layout.
    from armgt_compare_lut import SHADER_SHA256
    capture = case.get("capture") or {}
    is_transform = (case["name"] == "color-lut-64" and case["origin"] == "derived"
                    and case["outputs"][0]["name"] == "lut")
    is_recording = (capture.get("stage") == "compute" and capture.get("cs_sha256") == SHADER_SHA256
                    and case["outputs"][0]["name"] == "lut0")
    lut = ((is_transform or is_recording) and len(case["outputs"]) == 1
           and case["outputs"][0]["format"] == "bytes" and case["outputs"][0]["size"] == 2 * MIB)
    runs = {}
    parameters = dict(atol=args.atol, rtol=args.rtol, max_ulp=args.max_ulp)
    for mode in modes:
        runs[mode] = _replay(args, executables[mode], source, out, mode)
        if fingerprint(source) != key:
            raise RuntimeError("workload changed during replay")
    artifacts = {}
    outputs = [_output(spec, modes, out, oracle, parameters, artifacts, lut)
               for spec in case["outputs"]]
    report = score(dict(version=1, name=case["name"], origin=case["origin"],
                        complete=case["complete"], issues=case["issues"], workload_sha256=key,
                        capture={k: capture[k] for k in ("frame", "stage", "backend", "commands", "cs_sha256")
                                 if k in capture},
                        mode=args.mode, reference=runs.get("legacy"),
                        candidate=runs.get("direct") or runs.get("hybrid"),
                        outputs=outputs, parameters=dict(**parameters, warmup=args.warmup,
                                                       iterations=args.iterations, features=args.feature)))
    _save(out / "report.json", report)
    _save(out / "report.md", markdown(report))
    overview = dict(name=case["name"], mode=args.mode, status=report["status"],
                    workload_sha256=key, reasons=report["reasons"], report=str(out / "report.md"))
    if store:
        archive = store.record(report, workload=source, artifacts=artifacts)
        _save(out / "archive.json", archive)
        overview.update(archive)
    return overview


def _retest(args, store):
    rows = store.cases()
    wanted = set(args.case or ())
    if wanted:
        rows = [r for r in rows if r["case_id"] in wanted]
        if len(rows) != len(wanted):
            raise ValueError("unknown case ID")
    if not rows:
        raise ValueError("there are no replayable workloads in this store")
    out = _private(args.output)
    results = []
    for row in rows:
        key = row["case_id"]
        _reserve(out, 530 * MIB)
        with tempfile.TemporaryDirectory(dir=out) as d:
            source = store.materialize(key, Path(d) / "workload")
            if fingerprint(source) != key:
                raise RuntimeError("restored workload digest mismatch")
            result = _run(args, source, out / key, store)
            result["previous"] = row["latest_status"]
            results.append(result)
            _save(out / f"case-{len(results)}.json", result)
    summary = dict(version=1, results=results, failures=sum(r["status"] not in SUCCESS for r in results))
    _save(out / "summary.json", summary)
    return summary


def _open(args):
    from armgt_compare_store import CompareStore
    return CompareStore(args.store, max_bytes=args.max_mib * MIB)


def _mapping(pairs):
    values = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not value or not NAME.fullmatch(key) or key in values:
            raise ValueError("expected unique NAME=PATH pairs")
        values[key] = Path(value)
    return values


def _execute(args):
    op = args.command
    if op == "run":
        if args.store:
            with _open(args) as store:
                result = _run(args, args.workload, args.output, store)
        else:
            result = _run(args, args.workload, args.output)
        return result, result["status"] in SUCCESS
    if op == "diagnose":
        import armgt_compare_diagnose as diag
        report = diag.diagnose(args.log)
        out = _private(args.output)
        _save(out / "diagnosis.json", report)
        _save(out / "diagnosis.md", diag.markdown(report))
        return dict(status=report["status"], windows=report["windows"],
                    report=str(out / "diagnosis.md")), report["status"] == "ok"
    if op in ("fixture", "lut"):
        out = _private(args.output)
        if op == "lut":
            import armgt_compare_lut as lut
            lut.build(args.shader, out, mode=args.value)
        else:
            import armgt_compare_fixtures as fixtures
            fixtures.build(args.name, out)
        return dict(name=workload(out)["name"], workload_sha256=fingerprint(out), path=str(out)), True
    with _open(args) as store:
        if op == "ingest":
            from armgt_reference_join import join_passes
            archives = _mapping(args.archive)
            joins = join_passes(args.probe, archives) if archives else ()
            return store.ingest(args.probe, label=args.label, joins=joins), True
        if op == "retest":
            result = _retest(args, store)
            return result, not result["failures"]
        if op == "summary":
            return store.summary(), True
        if op == "cases":
            return store.cases(), True
        if op == "passes":
            return store.passes(label=args.label, kind=args.kind, phase=args.phase,
                                status=args.status, sha256=args.sha256), True
        if op == "shaders":
            return store.shaders(stage=args.stage, sha256=args.sha256), True
        if op == "restore":
            dest = store.materialize(args.case, args.output)
            if fingerprint(dest) != args.case:
                raise RuntimeError("restored digest mismatch")
            return dict(case_id=args.case, path=str(dest)), True
        if op == "report":
            return store.run(args.run), True
        if op == "runs":
            return store.runs(args.case), True
    raise ValueError(f"unknown command {op}")


def parser():
    main = argparse.ArgumentParser(description=__doc__)
    subs = main.add_subparsers(dest="command", required=True)
    from armgt_compare_fixtures import fixtures

    def add(name, help, *, out=False, store=False):
        sub = subs.add_parser(name, help=help, description=help)
        if out:
            sub.add_argument("--output", type=Path, required=True, help="new private directory")
        if store:
            sub.add_argument("--store", type=Path, required=name != "run",
                             help="private local database directory")
            sub.add_argument("--max-mib", type=int, default=1024, help="database quota in MiB")
        return sub

    add("fixture", "Generate a synthetic workload", out=True).add_argument("name", choices=fixtures())
    lut = add("lut", "Derive a color-table dispatch with synthetic parameters", out=True)
    lut.add_argument("--shader", type=Path, required=True)
    lut.add_argument("--value", type=float, default=0.0, help="color-table mode")
    diag = add("diagnose", "Rank failures in a sampled renderer log", out=True)
    diag.add_argument("--log", type=Path, required=True)
    ingest = add("ingest", "Catalog captured stages and optional archived recipes", store=True)
    ingest.add_argument("--probe", type=Path, required=True)
    ingest.add_argument("--label", required=True)
    ingest.add_argument("--archive", metavar="NAME=DIR", action="append", default=[])
    run = add("run", "Replay a case, compare outputs and optionally record the run", out=True, store=True)
    run.add_argument("--workload", type=Path, required=True)
    retest = add("retest", "Restore and replay stored cases", out=True, store=True)
    retest.add_argument("--case", action="append", help="case ID, repeatable. Default is all cases")
    for action in (run, retest):
        action.add_argument("--build", type=Path, required=True, help="CMake build directory")
        action.add_argument("--mode", choices=MODES, default="compare")
        action.add_argument("--warmup", type=int, default=0)
        action.add_argument("--iterations", type=int, default=1)
        action.add_argument("--timeout", type=int, default=120, help="seconds per worker")
        action.add_argument("--feature", action="append", default=[], metavar="ARMGT_DIRECT_FLAG=0|1")
        action.add_argument("--atol", type=float, default=0)
        action.add_argument("--rtol", type=float, default=0)
        action.add_argument("--max-ulp", type=int, default=0)
    add("summary", "Show shader and run totals", store=True)
    add("cases", "List replayable cases", store=True)
    add("restore", "Restore an exact stored workload", store=True, out=True).add_argument("--case", required=True)
    add("runs", "List stored runs", store=True).add_argument("--case")
    add("report", "Read a stored run report", store=True).add_argument("--run", required=True)
    shaders = add("shaders", "List shader fingerprints", store=True)
    shaders.add_argument("--stage")
    shaders.add_argument("--sha256")
    passes = add("passes", "Query the captured pass index", store=True)
    for key in ("label", "kind", "phase", "status", "sha256"):
        passes.add_argument("--" + key)
    return main


def main(argv=None):
    args = parser().parse_args(argv)
    os.umask(0o077)
    try:
        if args.command in ("run", "retest"):
            if (not 0 <= args.warmup <= 1000 or not 1 <= args.iterations <= 1000 or args.timeout <= 0
                    or any(not math.isfinite(x) or x < 0 for x in (args.atol, args.rtol))
                    or not 0 <= args.max_ulp < 2**32):
                raise ValueError("invalid warmup, sample count, timeout or tolerance")
            if args.feature and args.mode == "legacy":
                raise ValueError("Direct features require a Direct or hybrid worker")
        result, passed = _execute(args)
        print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))
        return 0 if passed else 1
    except (OSError, RuntimeError, ValueError, KeyError, sqlite3.Error) as error:
        print(f"armGT Compare failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
