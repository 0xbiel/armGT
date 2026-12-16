"""Read bounded armGT Direct telemetry without copying guest data into the report.

Window counters, top-N lists, and probe observations have different populations.
Keep the three separate even when their labels describe the same work.
"""

from collections import Counter, defaultdict
from pathlib import Path
import re
import stat


_WINDOW = """encoded blocked missing depth geometry patch compute_missing compute_empty
cs_encoded cs_built scanout_missing scanout_blocked screen_draws copies_exhausted
bytes_exhausted offscreen_limited depth_unavailable layer_rejected""".split()
_STAGE = set("""accepted build colors depth-layer depth-samples emit eqaa-depth extent fragment
image line link pair pipeline-capacity ps stages swap target-layers topology upload vs""".split())
_REASON = set("""archive-base archive-coverage archive-offset-partial archive-order array-no-local
color-offset color-short compute compute-attachment compute-current compute-extent compute-layout
compute-mip cube-multiple cube-order-dep cube-order-event cube-order-failed cube-order-frame
cube-order-inline cube-order-nocmd cube-order-queue cube-order-retired cube-order-status cube-queue
cube-shape cube-view cube-writeback depth float-array-access float-array-target float-depth-hazard
float-depth-htile-pending float-depth-owner gpu gpu-view
hazard htile incomplete kind layout mip-no-gpu multiple no-local not-published not-written pending
pending-ace pending-compute pending-cs-fence pending-deferred-fence pending-gfx-fence pending-inline
pending-uma-done pending-uma-gfx pending-uma-other pending-writeback pixel-clamp pixel-view prt-shape
rebound region sampler-shape texture-kind view-shape volume-conflict volume-ownership""".split())
# armgt::direct::Failure in direct/compiler.hpp.
_FRAGMENT = ("none state control exports resource interface limits image buffer "
             "scalar vector lane register unsupported").split()
_CONTROLS = {"zero", "one", "fraction", "outside", "nonfinite"}
_TAG = re.compile(rb"^\[armgt-direct-([a-z-]+)\] ")
_LIMIT = 4096
_LINE_BYTES = 16 * 1024


def _integer(value, limit=(1 << 64) - 1):
    if not re.fullmatch(r"[0-9]{1,20}", value) or int(value) > limit:
        raise ValueError
    return int(value)


def _choice(value, choices):
    return value if value in choices else "unknown"


def _reason(text):
    """Classify known codes and phrases. Do not copy arbitrary diagnostic strings."""
    for phrase in ("Direct triangle gather unavailable", "Unproved Direct triangle dataflow",
                   "Unverified Direct fetch shader", "Unsupported Direct fragment interface",
                   "unsupported vertex resource", "unsupported explicit vertex format or address",
                   "Unresolved vertex descriptor format", "unproven quad broadcast",
                   "unproven sparse depth feedback", "live raw barycentric input",
                   "Direct compute requires a bounded guest kernel",
                   "Direct compute cannot prove the guest control flow",
                   "Direct compute declined instruction", "Direct compute unsupported filtered image view",
                   "Direct compute requires disjoint filtered cube views",
                   "Direct compute requires disjoint cube views",
                   "Direct compute invalid, short or overlapping resource range"):
        if phrase in text:
            return phrase
    match = re.match(r"Unsupported Direct fragment program failure=([0-9]{1,3})\b", text)
    if match and int(match[1]) < len(_FRAGMENT):
        return "fragment " + _FRAGMENT[int(match[1])]
    return "unclassified"


def _possible_table(descriptor):
    # cs-miss prints the top 16 bits of word 1 and words 2 and 3. Decode
    # only the shape fields also used by DecodeMetalGuestTextureUncached.
    if not re.fullmatch(r"[0-9a-f]{1,4}/[0-9a-f]{1,8}/[0-9a-f]{1,8}", descriptor):
        return False
    hi, shape, info = (int(v, 16) for v in descriptor.split("/"))
    return (hi >> 4 & 63, hi >> 10 & 15, shape & 0x3fff,
            shape >> 14 & 0x3fff, info >> 28) == (12, 7, 63, 63, 10)


def _count(counter, key, amount=1):
    if len(counter) >= _LIMIT and key not in counter:
        raise ValueError
    counter[key] += amount


def _rank(counter, fields):
    return [dict(zip(fields.split(), key), count=n) for key, n in counter.most_common()]


def _signal(d):
    samples, nonblack, lit = (_integer(d[k], 9216) for k in ("samples", "nonblack", "lit"))
    if not samples or not lit <= nonblack <= samples:
        raise ValueError
    return dict(samples=samples, nonblack=nonblack, lit=lit,
                nonfinite=_integer(d["nonfinite"], samples) if "nonfinite" in d else None,
                varied=_integer(d["varied"], samples) if "varied" in d else None)


class _Probes:
    def __init__(self):
        self.series = {}
        self.chains = []
        self.native = Counter()
        self.current = None
        self.unavailable = 0

    def add(self, tag, d):
        if tag == "composite-producer":
            self.current = None
        if tag == "signal":
            if "samples" in d:
                sample = _signal(d)
                self.native["observations"] += 1
                self.native["no_positive_rgb"] += int(sample["nonblack"] == 0)
            else:
                self.native["unavailable"] += 1
            return
        words = _integer(d.get("ps_words", "0"), 1 << 20) or None
        seq = _integer(d["seq"])
        if tag in {"composite-signal", "composite-end"}:
            if "skipped" in d or "failed" in d:
                self.unavailable += 1
                return
            if len(self.series) >= _LIMIT and (words, seq) not in self.series:
                raise ValueError
            sample = _signal(d)
            row = self.series.setdefault((words, seq), dict(ps_words=words, seq=seq, inputs={}))
            if tag == "composite-end":
                if d.get("phase") != "pass-end" or "end" in row:
                    row["ambiguous"] = True
                    raise ValueError
                row["end"] = sample
                row["controls"] = [_choice(d.get(k), _CONTROLS) for k in ("overlay", "fade", "gain")]
            else:
                slot = str(_integer(d["slot"], 255))
                if slot in row["inputs"] or len(row["inputs"]) >= 4:
                    row["ambiguous"] = True
                    raise ValueError
                row["inputs"][slot] = sample
            return

        outcome = d["result"]
        if outcome not in {"missing", "blocked", "encoded"}:
            raise ValueError
        slot, pid = _integer(d["slot"], 255), _integer(d["pass_id"], 65535) or None
        node = dict(slot=slot, pass_id=pid, result=outcome, target=_integer(d["target"], 7),
                    input_ps_words=_integer(d.get("input", "0"), 1 << 20) or None,
                    reject=None if d.get("reject") == "-" else _choice(d.get("reject"), _REASON))
        if tag == "composite-producer":
            if outcome == "encoded":
                return
            if len(self.chains) >= _LIMIT:
                raise ValueError
            node.update(pair=_choice(d.get("pair"), {"verified", "snapshot"}),
                        phase=_choice(d.get("phase"), _STAGE),
                        match=_choice(d.get("layout"), {"exact", "region", "different"}))
            self.current = dict(ps_words=words, seq=seq, path=[node])
            self.chains.append(self.current)
        else:
            # Only join a contiguous chain to its own root. Pass 0 means no
            # recorded shader pair. A hop still needs the preceding input.
            cur = self.current
            if (not cur or (cur["ps_words"], cur["seq"]) != (words, seq)
                    or _integer(d["root"]) != (cur["path"][0]["pass_id"] or 0)
                    or _integer(d["hop"], 5) != len(cur["path"])
                    or _integer(d["from"]) != (cur["path"][-1]["input_ps_words"] or 0)):
                self.current = None
                raise ValueError
            node["match"] = _choice(d.get("match"), {"level", "chain"})
            cur["path"].append(node)

    def report(self):
        slots, roots = Counter(), Counter()
        flagged, sampled = [], []
        for row in self.series.values():
            if row.get("ambiguous"):
                continue
            sampled.append(row)
            inputs = row["inputs"]
            for slot, sample in inputs.items():
                slots[row["ps_words"], slot, sample["nonblack"] == 0] += 1
            base, lut, end = inputs.get("0"), inputs.get("3"), row.get("end")
            # DirectCompositeSignal accepts a 64^3 RGBA16F volume at slot 3.
            # Large 2D views produce 9216 observations, not the 16^3 grid.
            if (base and lut and end and row["ps_words"] and lut["samples"] == 16**3
                    and row["controls"] == ["zero", "zero", "one"]
                    and base["lit"] and base["varied"] and not lut["nonblack"] and not end["nonblack"]
                    and all(x["nonfinite"] == 0 for x in (base, lut, end))):
                flagged.append(dict(ps_words=row["ps_words"], seq=row["seq"]))
        # Repeated draws at the same target may share one probe. Count each
        # root and outcome once within a probe, retaining all paths below.
        seen = set()
        for row in self.chains:
            first = row["path"][0]
            key = (row["ps_words"], first["slot"], first["pass_id"], first["result"],
                   first["phase"], first["pair"])
            if (key, row["seq"]) not in seen:
                roots[key] += 1
                seen.add((key, row["seq"]))
        return (dict(native=dict(self.native), composites=sampled, unavailable=self.unavailable,
                     table_suspects=flagged,
                     samples_by_slot=_rank(slots, "ps_words slot no_positive_rgb")),
                dict(roots=_rank(roots, "ps_words slot pass_id result phase pair"), chains=self.chains))


class _MultipleSessions(Exception):
    pass


class _Trace:
    def __init__(self):
        self.windows = 0
        self.totals = Counter()
        self.coverage = Counter()
        self.active = Counter()
        self.depth_shapes = []
        self.spirv = None
        self.direct_start = False
        self.issues = Counter()
        self.compute = {}
        self.declines = Counter()
        self.sources = Counter()
        self.screen_sources = Counter()
        self.overflow = Counter()
        self.images = Counter()
        self.targets = Counter()
        self.display = defaultdict(Counter)
        self.probes = _Probes()

    def parse(self, tag, body):
        fields, _, reason = body.partition(" reason=")
        if tag == "image-miss":
            fields = body
        d = dict(re.findall(r"(?:^| )([a-z0-9_]+)=([^ \t\r\n]+)", fields))
        if tag == "only":
            if "vertex" in d:
                if self.direct_start or self.windows:
                    raise _MultipleSessions
                self.direct_start = (d.get("vertex") == d.get("fragment") == "AIR"
                                     and d.get("legacy_compiler") == "absent"
                                     and d.get("legacy_cache") == "off")
                return
            values = {k: _integer(d[k]) for k in _WINDOW if k in d}
            if not all(k in values for k in ("encoded", "blocked", "missing", "compute_missing")):
                raise ValueError
            if "spirv_compiles" in d:
                # The renderer reports a process lifetime counter in each window.
                self.spirv = max(self.spirv or 0, _integer(d["spirv_compiles"]))
            self.windows += 1
            self.totals.update(values)
            self.coverage.update(values.keys())
            self.active.update(k for k, n in values.items() if n)
        elif tag in {"cs-miss", "cs-top"}:
            shader = d["hash"]
            if not re.fullmatch(r"[a-f0-9]{1,16}", shader):
                raise ValueError
            if len(self.compute) >= _LIMIT and shader not in self.compute:
                raise ValueError
            row = self.compute.get(shader, dict(hash=shader, ranked_count=None, words=None,
                                                workgroup=None, reason=None, table_slots=[],
                                                ranked_windows=None, first_window=None, last_window=None,
                                                peak_count=None, peak_window=None))
            if tag == "cs-top":
                count = _integer(d["count"])
                # The renderer emits a single top-list entry per hash after
                # its window counter block. Never infer windows from line times.
                if self.windows:
                    if row["last_window"] == self.windows:
                        raise ValueError
                    row["ranked_windows"] = (row["ranked_windows"] or 0) + 1
                    row["first_window"] = row["first_window"] or self.windows
                    row["last_window"] = self.windows
                    if count > (row["peak_count"] or 0):
                        row.update(peak_count=count, peak_window=self.windows)
                row["ranked_count"] = (row["ranked_count"] or 0) + count
            else:
                workgroup = [_integer(n, 65535) for n in d["wg"].split("x")]
                if len(workgroup) != 3 or row["words"] is not None:
                    raise ValueError
                row.update(words=_integer(d["words"], 1 << 20), workgroup=workgroup,
                           reason=_reason(reason), table_slots=[
                               i for i in (0, 1) if _possible_table(d.get(f"d{i}", ""))])
            self.compute[shader] = row
        elif tag == "decline":
            # 'count' in these lines describes geometry, not repeated decisions.
            _count(self.declines, (_choice(d["stage"], _STAGE), _reason(reason),
                                  _integer(d["words"], 1 << 20)))
        elif tag == "image-miss":
            _count(self.images, (_choice(d["reason"], _REASON),), _integer(d["count"]))
        elif tag == "depth-unavailable":
            # Only the first shader and resource per shape are logged. This
            # identifies a replay candidate, not the frequency of one shader.
            if (len(self.depth_shapes) >= 16 or not re.fullmatch(r"[0-9]{1,5}x[0-9]{1,5}", d["size"])
                    or not re.fullmatch(r"[0-9]{1,2}\.[0-9]{1,2}", d["fmt"])):
                raise ValueError
            shape = {k: _integer(d[k], 1 << 20) for k in ("resource", "ps_words", "tile", "pitch")}
            shape.update({k: _integer(d[k], 1) for k in ("comparison", "tfe", "lwe", "sparse")})
            self.depth_shapes.append(dict(size=d["size"], format=d["fmt"], **shape))
        elif tag == "screen-work":
            words = _integer(d["ps_words"], 1 << 20)
            if len(self.display) >= _LIMIT and words not in self.display:
                raise ValueError
            self.display[words].update({k: _integer(d[k]) for k in
                                        ("attempts", "encoded", "vertex_miss", "image_miss")})
        elif tag in {"source", "target", "screen-source"}:
            if "overflow" in d:
                self.overflow["screen" if tag == "screen-source" else "state"] += _integer(d["overflow"])
                return
            size = d["size"]
            if not re.fullmatch(r"[0-9]{1,5}x[0-9]{1,5}", size):
                raise ValueError
            if tag == "source":
                _count(self.sources, (_choice(d["reject"], _REASON), _integer(d["ps_words"], 1 << 20),
                                      size, _integer(d["format"], 65535)), _integer(d["count"]))
            elif tag == "screen-source":
                _count(self.screen_sources, (_choice(d["reject"], _REASON),
                                             _integer(d["ps_words"], 1 << 20), _integer(d["slot"], 255),
                                             size, _integer(d["format"], 65535)), _integer(d["count"]))
            elif d["result"] in {"missing", "blocked"}:
                _count(self.targets, (d["result"], size, _integer(d.get("site", "0"), 1 << 20) or None),
                       _integer(d["count"]))
        elif tag in {"signal", "composite-signal", "composite-end", "composite-producer", "upstream"}:
            self.probes.add(tag, d)

    def report(self):
        if not self.windows:
            self.issues["no completed Direct windows"] += 1
        elif any(n < self.windows for n in self.coverage.values()):
            self.issues["some counters cover only part of the trace"] += 1
        ranked = sorted(self.compute.values(), key=lambda row: (-(row["ranked_count"] or 0), row["hash"]))
        covered = sum(c["ranked_count"] or 0 for c in ranked)
        remainder = self.totals["compute_missing"] - covered if self.windows else None
        if remainder is not None and remainder < 0:
            self.issues["ranked compute totals exceed completed windows"] += 1
            remainder = None
        signals, producers = self.probes.report()
        return dict(
            version=1, kind="direct_trace", status="incomplete" if self.issues else "ok",
            issues=dict(self.issues), windows=self.windows,
            direct_only_start=self.direct_start, spirv_compiles_peak=self.spirv,
            totals={k: self.totals.get(k) for k in _WINDOW},
            windows_per_counter=dict(self.coverage),
            windows_nonzero={k: self.active[k] for k in self.coverage},
            raster=dict(declines=_rank(self.declines, "stage reason ps_words"),
                        image_misses=_rank(self.images, "reason"),
                        depth_shapes=self.depth_shapes,
                        sources=_rank(self.sources, "reason ps_words size format"),
                        screen_sources=_rank(self.screen_sources, "reason ps_words slot size format"),
                        overflow=dict(self.overflow),
                        targets=_rank(self.targets, "result size site"),
                        screen_work=[dict(ps_words=k, **v) for k, v in self.display.items()]),
            compute=dict(ranked_count=covered if ranked else None, unranked_count=remainder,
                         kernels=ranked), signals=signals, producers=producers,
            limitations=[
                "Counters cover completed telemetry windows. A final partial window may be absent.",
                "Missing includes pending work. Depth and screen counters can overlap blocked draws.",
                "Per-window top lists give lower bounds. A first rejection reason can change on later calls.",
                "Declines are sampled compiler decisions. Program lengths can group unrelated shaders.",
                "Pass-end may include other draws. Sparse RGB samples cannot establish pixel correctness.",
                "Earlier targets suggest dependencies. Aliasing and copies can change ownership.",
                "This trace contains no paired replay or proof of displayed frame rate.",
            ],
        )


def diagnose(log: Path) -> dict:
    """Summarize one Direct daemon session, including older partial diagnostics."""
    info = log.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular Direct log")
    trace = _Trace()
    with log.open("rb") as stream:
        # A daemon may still be appending. Stop at the initial file length.
        remaining = info.st_size
        while remaining:
            line = stream.readline(min(remaining, _LINE_BYTES + 1))
            if not line:
                trace.issues["log truncated during read"] += 1
                break
            remaining -= len(line)
            if len(line) > _LINE_BYTES:
                trace.issues["oversize lines"] += 1
                while remaining and line and not line.endswith(b"\n"):
                    line = stream.readline(min(remaining, _LINE_BYTES))
                    remaining -= len(line)
                continue
            match = _TAG.match(line)
            if not match:
                continue
            tag = match[1].decode("ascii")
            try:
                trace.parse(tag, line[match.end():].decode("ascii", "replace").strip())
            except _MultipleSessions:
                raise ValueError("Multiple renderer sessions require separate logs") from None
            except (KeyError, ValueError):
                trace.issues["invalid or over-budget rows"] += 1
    return trace.report()


def _label(value):
    return "—" if value is None else f"{value:,}" if isinstance(value, int) else str(value)


def _path(chain):
    parts = []
    for node in chain["path"]:
        ref = f"#{node['pass_id']}" if node["pass_id"] else "unidentified pass"
        why = node["reject"] or (f"phase {node['phase']}" if "phase" in node else "unknown")
        note = f" ({why})" if node["result"] != "encoded" and why != "unknown" else ""
        parts.append(f"slot {node['slot']} ← {ref} {node['result']}{note}")
    return " ← ".join(parts)


def markdown(result: dict) -> str:
    """Render a concise offline triage report from a JSON-compatible diagnosis."""
    out = ["# armGT Compare · Direct trace", "",
           f"**{result['windows']:,} completed reporting windows.** "
           "This report separates counters, ranked subsets and sampled observations.", ""]
    if result["issues"]:
        out.append("**Partial evidence**")
        out.extend(f"- {k} ({v:,})" for k, v in result["issues"].items())
        out.append("")

    def table(headers, rows):
        out.extend(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
        out.extend("| " + " | ".join(map(_label, row)) + " |" for row in rows)
        out.append("")

    signals = result["signals"]
    kernels = result["compute"]["kernels"]
    out += ["## Display signals", ""]
    suspects = signals["table_suspects"]
    observations = signals["composites"]
    tables = [t for row in observations if (t := row["inputs"].get("3")) and t["samples"] == 16**3]
    if tables:
        zeros = sum(t["nonblack"] == 0 and t["nonfinite"] == 0 for t in tables)
        out += [f"In **{zeros:,} of {len(tables):,}** slot 3 probes, all 4,096 sampled points in the "
                "64³ color table had finite RGB and no positive channel.", ""]
    if suspects:
        out += [f"**{len(suspects):,} suspicious composites** had a lit, varied slot 0 input and "
                "no positive RGB in either the table or the pass output. Overlay and fade were zero "
                "and gain was one. The probe treats a peak channel of at least 1/32 as lit and "
                "a difference from the center above 1/1024 as varied.", ""]
        counts = Counter(item["ps_words"] for item in suspects)
        table(["Fragment words", "Observations", "First sequence"],
              ((w, count, min(s["seq"] for s in suspects if s["ps_words"] == w))
               for w, count in counts.most_common()))
        candidates = [k for k in kernels if k["table_slots"]]
        if candidates:
            out += ["Replay these rejected kernels first. Their descriptor prefixes fit 64×64 "
                    "RGBA16F 3D textures. Depth, write direction and ownership are unconfirmed.", ""]
            table(["Shader hash", "Descriptor", "Ranked misses", "First rejection"],
                  ((k["hash"], ", ".join(f"d{i}" for i in k["table_slots"]),
                    k["ranked_count"], k["reason"]) for k in candidates[:8]))
    elif not tables:
        out += ["No matching 3D table probes. Missing samples remain unknown.", ""]
    else:
        out += ["No probe met all conditions for a suspected color-table failure.", ""]
    if signals["unavailable"]:
        out += [f"{signals['unavailable']:,} composite records were skipped or failed.", ""]
    native = signals["native"]
    if native.get("observations"):
        out += [f"At the display output, {native['no_positive_rgb']:,} of "
                f"{native['observations']:,} sparse probes had no positive RGB. "
                "Visible UI alone can make a probe nonblack.", ""]
    roots = result["producers"]["roots"]
    if roots:
        out += ["### Earlier raster targets", "",
                "Counts represent distinct probe sequences. Each row shows one observed path. "
                "Pass numbers are local to the capture.", ""]

        def examples():
            for root in roots[:8]:
                paths = Counter()
                for chain in result["producers"]["chains"]:
                    first = chain["path"][0]
                    if (chain["ps_words"] == root["ps_words"] and
                            all(first[k] == root[k] for k in ("pass_id", "slot", "result", "phase", "pair"))):
                        paths[_path(chain)] += 1
                yield root["ps_words"], root["count"], root["pair"], paths.most_common(1)[0][0]

        table(["Fragment words", "Probes", "Pair", "Example path"], examples())

    totals = result["totals"]
    out += ["## Completed windows", ""]
    table(["Work", "Encoded", "Blocked", "Missing"],
          [("Raster", totals["encoded"], totals["blocked"], totals["missing"]),
           ("Compute", totals["cs_encoded"], None, totals["compute_missing"])])
    if totals["depth_unavailable"] is not None:
        active = result["windows_nonzero"]["depth_unavailable"]
        available = result["windows_per_counter"]["depth_unavailable"]
        out += [f"Depth was unavailable on **{totals['depth_unavailable']:,}** validation attempts "
                f"across **{active:,} of {available:,}** reporting windows.", ""]
    if result["spirv_compiles_peak"] is not None:
        out += [f"The peak cumulative SPIR-V compile counter was **{result['spirv_compiles_peak']:,}**.", ""]
    raster = result["raster"]
    if raster["overflow"]:
        out += [f"The bounded {k} table omitted {n:,} events." for k, n in raster["overflow"].items()]
        out.append("")
    if raster["targets"]:
        out += ["### Offscreen targets by logged frequency", "",
                "The site identifies a location in the instrumented build and can change between builds.", ""]
        rows = []
        for outcome in ("blocked", "missing"):
            rows.extend([t for t in raster["targets"] if t["result"] == outcome][:4])
        table(["Outcome", "Target", "Site", "Ranked count"],
              ((t["result"], t["size"], str(t["site"]) if t["site"] else None, t["count"]) for t in rows))
    if raster["depth_shapes"]:
        out += ["### Missing depth shapes", "",
                "Only the first shader and slot for each shape are logged. No frequency is known per shape.", ""]
        table(["Size", "Format", "Fragment words", "Resource", "Comparison", "Sparse"],
              ((s["size"], s["format"], s["ps_words"], s["resource"], s["comparison"], s["sparse"])
               for s in raster["depth_shapes"]))
    if kernels:
        compute = result["compute"]
        out += ["### Compute omissions by logged frequency", "",
                f"The per-window rankings cover {_label(compute['ranked_count'])} omissions. "
                f"Unattributed omissions total {_label(compute['unranked_count'])}.", ""]
        table(["Shader hash", "Ranked misses", "Windows ranked", "Peak per window", "Words", "First rejection"],
              ((k["hash"], k["ranked_count"], k["ranked_windows"], k["peak_count"], k["words"], k["reason"])
               for k in kernels[:8]))
    for key, title in (("sources", "Rejected inputs"), ("screen_sources", "Rejected display inputs")):
        if raster[key]:
            out += [f"### {title}", ""]
            table(["Reason", "Fragment words", "Size", "Format", "Ranked count"],
                  ((s["reason"], s["ps_words"], s["size"], s["format"], s["count"])
                   for s in raster[key][:8]))
    if raster["declines"]:
        out += ["### Sampled raster compiler decisions", ""]
        grouped = Counter()
        for row in raster["declines"]:
            grouped[row["stage"], row["reason"]] += row["count"]
        table(["Stage", "Reason", "Logged decisions"],
              ((stage, reason, n) for (stage, reason), n in grouped.most_common(10)))
    out += ["## Scope", "", *(f"- {s}" for s in result["limitations"])]
    return "\n".join(out) + "\n"
