"""Score armGT Compare runs without treating missing work as a performance win."""

from collections import Counter
import math
from statistics import median


COUNTS = ("draws_submitted", "draws_encoded", "draws_skipped", "compute_encoded", "compute_skipped")
MEASURES = ("compile_ms", "cpu_submit_ms", "gpu_ms", "wall_ms", "peak_bytes")
SUCCESS = {"match", "within_tolerance", "ok"}
# This order determines the top-level result. Keep every failure in the report.
SEVERITY = ("ok", "match", "within_tolerance", "suspect", "mismatch", "unsupported",
            "incomplete", "error")


def _number(value):
    return type(value) in (int, float) and value >= 0 and math.isfinite(value)


def distribution(values):
    values = sorted(x for x in values if _number(x))
    if not values:
        return None
    return {"samples": len(values), "min": values[0], "p50": median(values),
            "p95": values[math.ceil(0.95 * len(values)) - 1],
            "p99": values[math.ceil(0.99 * len(values)) - 1], "max": values[-1]}


def _metric(row, name):
    return row.get("metrics", row).get(name)


def _metric_summary(run, name):
    if not run:
        return None
    value = run.get("metrics", {}).get(name)
    cold = _metric(run.get("cold") or {}, name)
    samples = [_metric(sample, name) for sample in run.get("samples", [])]
    return {"value": value if _number(value) else None,
            "cold": cold if _number(cold) else None, "distribution": distribution(samples)}


def _measurements(reference, candidate, comparable):
    result = {}
    for key in (*COUNTS, *MEASURES):
        left = _metric_summary(reference, key)
        right = _metric_summary(candidate, key)
        x = left and left["value"]
        y = right and right["value"]
        delta = y - x if (key in COUNTS or comparable) and _number(x) and _number(y) else None
        result[key] = {"reference": left, "candidate": right, "delta": delta}
    return result


def _pass_key(row):
    """Match original submission ordinals, never the positions of encoded work."""
    if type(row.get("first_draw")) is int:
        return ("draw", row["first_draw"])
    if type(row.get("dispatch")) is int:
        return ("dispatch", row["dispatch"])
    return None


def _pass_index(run):
    result = {}
    for row in (run or {}).get("passes") or []:
        key = _pass_key(row)
        if key and type(key[1]) is int:
            # One ordinal can have several attempts. Avoid arbitrarily picking one.
            result[key] = None if key in result else row
    return result


def _layout(row):
    # Metal resource ordinals are local to an iteration, not cross-process IDs.
    return [{k: v for k, v in binding.items() if k != "texture_view"}
            for binding in row.get("bindings", [])]


def _diff_pass_indices(left, right):
    """Keep ambiguous groupings visible. Only compare timings for a matched span."""
    result = []
    for key in sorted(left.keys() | right.keys()):
        in_left, in_right = key in left, key in right
        x, y = left.get(key), right.get(key)
        row = dict(kind=key[0], ordinal=key[1], differences=[])
        if not in_left:
            row["differences"].append("absent_reference")
            if y is None:
                row["differences"].append("ambiguous_candidate")
        elif not in_right:
            if x is None:
                row["differences"].append("ambiguous_reference")
            row["differences"].append("absent_candidate")
        elif x is None or y is None:
            row["differences"].append("ambiguous")
        else:
            for field in ("vs", "ps", "cs", "draws_submitted", "draws_encoded", "stage",
                          "compute_encoded", "reason", "primitive", "color_mask", "z_info"):
                if x.get(field) != y.get(field):
                    row["differences"].append(field)
            row["routes"] = [x.get("route"), y.get("route")]
            row["category"] = x.get("category") or "unclassified"
            row["shaders"] = {s: x[s] for s in ("vs", "ps", "cs") if x.get(s)}
            if not row["differences"] and row["shaders"]:
                a, b = x.get("metrics") or {}, y.get("metrics") or {}
                row["delta_ms"] = {k: b[k] - a[k] for k in sorted(a.keys() & b.keys())
                                   if k.endswith("_ms") and _number(a[k]) and _number(b[k])}
            if _layout(x) != _layout(y):
                row["differences"].append("bindings")
        result.append(row)
    return result


def _pass_diffs(reference, candidate):
    """Keep ambiguous groupings visible. Only compare timings for a matched span."""
    return _diff_pass_indices(_pass_index(reference), _pass_index(candidate))


def _rejects(run):
    counts = Counter()
    for row in (run or {}).get("passes", []):
        reason = row.get("reason")
        if reason and reason not in ("ok", "none", "accepted", "encoded", "-"):
            label = (row.get("category") or "unclassified", row.get("stage") or "unknown",
                     reason, row.get("vs"), row.get("ps"), row.get("cs"))
            weight = row.get("draws_skipped", row.get("draws_submitted", 1))
            counts[label] += weight if type(weight) is int and weight > 0 else 1
    return [dict(category=cat, stage=stage, reason=reason, vs=vs, ps=ps, cs=cs, work=count)
            for (cat, stage, reason, vs, ps, cs), count in counts.most_common()]


def score(report):
    """Assign one conservative verdict and retain all supporting evidence."""
    left, right = report["reference"], report["candidate"]
    paired = report["mode"] == "compare"
    statuses = ["match" if paired else "ok"]
    reasons = []

    def fail(status, why):
        statuses.append(status)
        reasons.append(why)

    if not report["complete"] or report["issues"]:
        fail("incomplete", "The workload has missing input state or unresolved dependencies")
    if paired and (not left or not right):
        fail("error", "Missing renderer result")
    for run in (left, right):
        if not run:
            continue
        mode = run["mode"]
        if run["status"] != "ok":
            fail(run["status"], f"{mode} reported {run['status']}")
        for issue in run.get("issues", []):
            reasons.append(f"{mode} reported {issue}")
        if run["status"] == "error":
            continue
        metrics = run.get("metrics", {})
        if any(type(metrics.get(k)) is not int or metrics[k] < 0 for k in COUNTS):
            fail("incomplete", f"{mode} did not provide all work counts")
            continue
        if metrics["draws_encoded"] + metrics["draws_skipped"] != metrics["draws_submitted"]:
            fail("incomplete", f"{mode} has unaccounted draws")
        if metrics["draws_skipped"] or metrics["compute_skipped"]:
            fail("unsupported", f"{mode} skipped work")
        if not any(metrics[k] for k in COUNTS):
            fail("suspect", f"{mode} observed no draw or dispatch")
        if run["status"] == "ok" and run.get("issues"):
            fail("suspect", f"{mode} reported issues")
        if metrics.get("iterations") != report["parameters"]["iterations"]:
            fail("incomplete", f"{mode} did not complete the requested samples")
        for sample in run.get("warmups", []) + run.get("samples", []):
            if any(_metric(sample, k) != metrics[k] for k in COUNTS):
                fail("incomplete", f"{mode} changed work between iterations")
                break
        if mode == "direct" and any(p.get("route") == "legacy" for p in run.get("passes", [])):
            fail("error", "Legacy routing detected in the isolated Direct run")

    if left and right and all(run["status"] == "ok" for run in (left, right)):
        for k in COUNTS:
            if left["metrics"].get(k) != right["metrics"].get(k):
                fail("mismatch", f"Different {k}")
    if not report["outputs"]:
        fail("incomplete", "No observable output")
    for out in report["outputs"]:
        name = out["name"]
        if out["status"] == "invalid":
            if all(run["status"] == "ok" for run in (left, right) if run):
                fail("error", f"{name} has missing or invalid output")
            else:
                reasons.append(f"{name} could not be compared")
        elif out["status"] == "mismatch":
            fail("mismatch", f"{name} differs")
        elif out["status"] == "within_tolerance" and paired:
            statuses.append("within_tolerance")
        if any(out.get(key) for key in ("reference_nonfinite", "candidate_nonfinite")):
            fail("suspect", f"{name} contains non-finite values")
        if out.get("identical_blank") and not out.get("expected_sha256"):
            fail("suspect", f"{name} is blank in every observed output")
        for backend in out.get("wrong_expected", []):
            fail("mismatch", f"{name} differs from the synthetic oracle on {backend}")

    if paired:
        left_passes, right_passes = _pass_index(left), _pass_index(right)
        report["pass_comparison"] = _diff_pass_indices(left_passes, right_passes)
        for row in report["pass_comparison"]:
            if set(row["differences"]) & {"vs", "ps", "cs"}:
                # Only fail on two present, disagreeing stage fingerprints.
                a = left_passes.get((row["kind"], row["ordinal"])) or {}
                b = right_passes.get((row["kind"], row["ordinal"])) or {}
                if any(a.get(k) and b.get(k) and a[k] != b[k] for k in ("vs", "ps", "cs")):
                    fail("mismatch", "Different guest stages for the same work")
                    break
    report["status"] = max(statuses, key=SEVERITY.index)
    report["reasons"] = list(dict.fromkeys(reasons))
    comparable = paired and report["status"] in SUCCESS
    report["metrics"] = _measurements(left, right, comparable)
    report["rejections"] = {run["mode"]: _rejects(run) for run in (left, right) if run}
    if paired:
        if not comparable:
            for row in report["pass_comparison"]:
                row.pop("delta_ms", None)
    return report


def _display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value).replace("|", r"\|").replace("\n", " ")


def markdown(report):
    name, mode = report["name"], report["mode"]
    lines = [f"# armGT Compare · {name}", "",
             f"**{report['status']}** · {report['origin']} · {mode}", "",
             f"Workload SHA-256 `{report['workload_sha256']}`", ""]
    lines += [f"- {_display(reason)}" for reason in report["reasons"]]
    if report["reasons"]:
        lines += [""]
    paired = mode == "compare"
    if paired:
        lines += ["shadGT is a development reference. Agreement cannot establish console accuracy.", ""]
    else:
        lines += ["Single-renderer inspection. No cross-renderer comparison was performed.", ""]
    if report["origin"] == "derived":
        lines += ["This case uses substitute inputs. It cannot certify the original scene.", ""]
    lines += ["## Outputs", "", "| Output | Format | Result | Compared | Different | Max error | Max ULP |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for row in report["outputs"]:
        cells = (row["name"], row.get("format"), row["status"] if paired else
                 ("failed" if row.get("wrong_expected") else
                  "expected" if row.get("expected_sha256") else "inspected")
                 if row["status"] != "invalid" else "invalid", row.get("elements"),
                 row.get("mismatched") if paired else None,
                 row.get("max_abs") if paired else None, row.get("max_ulp") if paired else None)
        lines.append("| " + " | ".join(map(_display, cells)) + " |")
    lines += ["", "Typed counts are pixels or voxels. Raw counts are bytes.", ""]
    for row in report["outputs"]:
        if row.get("first_mismatch") and paired:
            fields = ", ".join(f"{key}={value}" for key, value in row["first_mismatch"].items())
            lines.append(f"- {row['name']} first differed at {fields}")
        if row.get("error"):
            lines.append(f"- {row['name']} · {_display(row['error'])}")
    parameters = report["parameters"]
    lines += ["", "## Work and cost", "",
              f"{parameters['warmup']} warm-up iterations and {parameters['iterations']} measured iterations per renderer.",
              "The first invocation can include shader and pipeline creation. Metal may reuse system caches.",
              "A dash indicates missing data or a comparison with unequal work.", ""]
    keys = [k for k in ("reference", "candidate") if report[k]]
    labels = [report[k]["mode"] for k in keys]
    lines += ["| Per iteration | " + " | ".join(labels + (["Direct − legacy"] if paired else [])) + " |",
              "| --- |" + " ---: |" * (len(keys) + int(paired))]
    for metric, pair in report["metrics"].items():
        values = [(pair[k] or {}).get("value") for k in keys]
        if paired:
            values.append(pair["delta"])
        lines.append(f"| {metric} | " + " | ".join(map(_display, values)) + " |")
    lines += ["", "| Renderer | Metric | First | Median | p95 | p99 |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for label, key in zip(labels, keys):
        for metric in MEASURES:
            measure = report["metrics"][metric][key] or {}
            dist = measure.get("distribution") or {}
            vals = (label, metric, measure.get("cold"), dist.get("p50"), dist.get("p95"), dist.get("p99"))
            lines.append("| " + " | ".join(map(_display, vals)) + " |")
    lines += ["", "GPU intervals can overlap CPU work. Replay times do not predict race FPS.", ""]
    for label, rows in report["rejections"].items():
        if rows:
            lines += [f"## {label} rejections", "",
                      "| Work | Category | Stage | Reason | VS | PS | CS |",
                      "| ---: | --- | --- | --- | --- | --- | --- |"]
            for row in rows[:40]:
                lines.append("| " + " | ".join(_display(row[k]) for k in
                             ("work", "category", "stage", "reason", "vs", "ps", "cs")) + " |")
            lines.append("")
    deltas = [row for row in report.get("pass_comparison", []) if row.get("delta_ms")]
    if deltas:
        lines += ["## Matched passes", "",
                  "Direct minus legacy in milliseconds for the last measured iteration.",
                  "A shared command buffer has no individual GPU time. Positive values mean more time in Direct.", "",
                  "| Work | Category | Guest stage | CPU | GPU | Selection | Textures | Depth | Bindings | Encoding |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in sorted(deltas, key=lambda x: -abs(x["delta_ms"].get("cpu_pass_ms", 0)))[:40]:
            label = f"{row['kind']} {row['ordinal']}"
            shader = " ".join(f"{k} {v[:10]}" for k,v in row["shaders"].items())
            times = [row["delta_ms"].get(k + "_ms") for k in
                     ("cpu_pass","gpu","selection","texture","depth","bindings","raster_encode")]
            lines.append("| " + " | ".join(map(_display, [label, row["category"], shader, *times])) + " |")
        lines.append("")
    diffs = [row for row in report.get("pass_comparison", []) if row["differences"]]
    if diffs:
        lines += ["## Pass differences", "",
                  "Binding layouts can differ when a backend remaps resource slots or uses extra arguments.", ""]
        for row in diffs[:40]:
            lines.append(f"- {row['kind']} {row['ordinal']} · " + ", ".join(row["differences"]))
        lines.append("")
    lines.append("The JSON report includes renderer settings, sample details and output digests.")
    return "\n".join(lines) + "\n"
