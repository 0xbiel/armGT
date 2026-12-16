#!/usr/bin/env python3
"""Score unique GT7 game flips from shadGT or native Metal presentation traces."""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


NS_PER_SECOND = 1_000_000_000
SCHEDULERS = ("draw", "present", "flip", "none")
SHOWN_GAME = 0x01
SHOWN_REUSED = 0x02
SHOWN_BLANK = 0x04
NATIVE_SCHEMA = "schema=native_metal_present_v1"


@dataclass(frozen=True)
class ShownFrame:
    shown_seq: int
    t_ns: int
    flip_seq: int
    ready_tick: int
    kind: str
    scheduler: str


@dataclass(frozen=True)
class NativeScanout:
    sequence: int
    submit_ns: int
    present_ns: Optional[int]
    source: Optional[str] = None
    drawable: Optional[str] = None


def valid_resolution(value: str) -> bool:
    return bool(re.fullmatch(r"[1-9][0-9]*x[1-9][0-9]*", value))


def uint(fields: dict[str, str], name: str) -> int:
    value = fields.get(name, "")
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"missing or invalid {name}")
    return int(value)


def record(text: str) -> tuple[str, dict[str, str]]:
    tag, *tokens = text.split()
    fields: dict[str, str] = {}
    for token in tokens:
        key, _, value = token.partition("=")
        if not key or not value or "=" in value or key in fields:
            raise ValueError(f"malformed or duplicate field {token!r}")
        fields[key] = value
    return tag, fields


def shown_frame(fields: dict[str, str], *, event: bool = False) -> ShownFrame:
    if event:
        flags = int(fields.get("flags", ""), 16)
        if flags & ~0x37:
            raise ValueError("invalid shown event flags")
        if flags & SHOWN_REUSED:
            kind = "reused"
        elif flags & SHOWN_BLANK or not flags & SHOWN_GAME:
            kind = "blank"
        else:
            kind = "game"
        scheduler = SCHEDULERS[flags >> 4]
        timestamp_ns = uint(fields, "t1")
        if uint(fields, "t0") > timestamp_ns:
            raise ValueError("shown event starts after it ends")
    else:
        kind, suffix, partial = fields.get("flags", "").partition(",")
        if kind not in ("game", "reused", "blank") or (suffix and partial != "partial"):
            raise ValueError("invalid frame flags")
        if bool(suffix) != (uint(fields, "row") == 0):
            raise ValueError("only the first frame row must carry the partial flag")
        scheduler = fields.get("sched", "")
        if scheduler not in SCHEDULERS:
            raise ValueError("invalid frame scheduler")
        timestamp_ns = uint(fields, "t_ns")

    flip_seq = uint(fields, "flip_seq")
    if kind == "game" and flip_seq == 0:
        raise ValueError("game frame has no flip sequence")
    return ShownFrame(uint(fields, "shown_seq"), timestamp_ns, flip_seq,
                      uint(fields, "ready_tick"), kind, scheduler)


def read_trace(lines: Iterable[str]) -> tuple[dict[str, str], list[ShownFrame]]:
    lines = iter(lines)
    if next(lines, "").strip() != "schema=perframe_trace_v1":
        raise ValueError("expected perframe_trace_v1 schema")

    header: dict[str, str] = {}
    frames: list[ShownFrame] = []
    shown_events: list[ShownFrame] = []
    event_count = 0
    footer = None
    for line_number, line in enumerate(lines, 2):
        if not line.strip():
            continue
        try:
            if footer is not None:
                raise ValueError("data after trace footer")
            tag, fields = record(line)
            if tag == "header":
                if header.keys() & fields.keys():
                    raise ValueError("duplicate trace header")
                header.update(fields)
            elif tag == "frame":
                if uint(fields, "row") != len(frames):
                    raise ValueError("nonconsecutive frame row index")
                frames.append(shown_frame(fields))
            elif tag == "ev":
                if uint(fields, "i") != event_count:
                    raise ValueError("nonconsecutive event index")
                event_count += 1
                if fields["k"] == "shown":
                    shown_events.append(shown_frame(fields, event=True))
            elif tag == "end":
                footer = fields
            elif tag not in ("kind", "reason", "counter"):
                raise ValueError(f"unknown record {tag!r}")
        except KeyError as error:
            raise ValueError(f"line {line_number}: missing {error.args[0]}") from error
        except ValueError as error:
            raise ValueError(f"line {line_number}: {error}") from error

    if footer is None:
        raise ValueError("missing terminal trace footer")
    if (footer.get("state"), footer.get("trace_complete"), footer.get("incomplete_reasons")) != (
        "closed", "1", "none"
    ):
        raise ValueError(f"trace is incomplete ({footer.get('incomplete_reasons', 'unknown')})")
    if header.get("clock") != "steady_clock_ns" or header.get("drain") != "ok":
        raise ValueError("expected a drained steady_clock_ns trace")

    arm_ns, close_ns = uint(header, "arm_ns"), uint(header, "close_ns")
    max_frames = uint(header, "max_frames")
    close_reason = header.get("close_reason")
    if not frames or not 0 < len(frames) <= max_frames or arm_ns >= close_ns:
        raise ValueError("invalid trace window or frame capacity")
    if close_reason == "secs":
        secs_limit = uint(header, "secs_limit")
        if len(frames) == max_frames or not 0 < secs_limit * NS_PER_SECOND <= close_ns - arm_ns:
            raise ValueError("invalid time-limited trace window")
    elif close_reason != "frames" or len(frames) != max_frames:
        raise ValueError("trace did not close at its declared frame or time limit")
    if event_count > uint(header, "event_cap"):
        raise ValueError("event count exceeds event capacity")

    nonzero_flips = [frame.flip_seq for frame in frames if frame.flip_seq]
    expected_headers = {
        "wall_span_ns": close_ns - arm_ns,
        "rows": len(frames),
        "rows_dropped": 0,
        "first_shown_seq": 1,
        "last_shown_seq": len(frames),
        "first_flip_seq": nonzero_flips[0] if nonzero_flips else 0,
        "last_flip_seq": nonzero_flips[-1] if nonzero_flips else 0,
        "events_used": event_count,
        "events_attempted": event_count,
        "events_unpublished": 0,
        "dropped_total": 0,
        "dropped_shown": 0,
        "reason_overflow_count": 0,
    }
    for name, expected in expected_headers.items():
        observed = uint(header, name)
        if observed != expected:
            raise ValueError(f"header {name} is {observed}, expected {expected}")

    previous_ns = arm_ns
    for index, frame in enumerate(frames, 1):
        if frame.shown_seq != index or not previous_ns <= frame.t_ns <= close_ns:
            raise ValueError(f"invalid sequence or timestamp on frame row {index - 1}")
        previous_ns = frame.t_ns
    if previous_ns != close_ns:
        raise ValueError("last frame timestamp differs from close_ns")
    if shown_events != frames:
        raise ValueError("shown events do not match the frame rows")

    return header, frames


def read_native_trace(lines: Iterable[str]) -> tuple[dict[str, str], list[NativeScanout]]:
    lines = iter(lines)
    if next(lines, "").strip() != NATIVE_SCHEMA:
        raise ValueError("expected native_metal_present_v1 schema")
    tag, header = record(next(lines, "missing"))
    if tag != "header" or header.get("clock") != "mach_absolute_time_ns":
        raise ValueError("expected a native trace with a mach_absolute_time_ns clock")
    arm_ns, close_ns = uint(header, "arm_ns"), uint(header, "close_ns")
    if arm_ns >= close_ns:
        raise ValueError("invalid native trace window")

    scanouts: list[NativeScanout] = []
    previous_ns = arm_ns
    footer = None
    for line_number, line in enumerate(lines, 3):
        if not line.strip():
            continue
        try:
            if footer is not None:
                raise ValueError("data after trace footer")
            tag, fields = record(line)
            if tag == "end":
                footer = fields
                continue
            if tag != "scanout":
                raise ValueError(f"unknown record {tag!r}")
            sequence, submit_ns = uint(fields, "seq"), uint(fields, "submit_ns")
            present_ns = (None if fields.get("present_ns") == "unresolved"
                          else uint(fields, "present_ns"))
            if sequence != len(scanouts) + 1 or not previous_ns <= submit_ns <= close_ns:
                raise ValueError("invalid scanout sequence or submit timestamp")
            if present_ns and present_ns < submit_ns:
                raise ValueError("drawable was presented before submission")
            source, drawable = fields.get("source"), fields.get("drawable")
            # Older V1 traces have no size evidence. A partially recorded
            # size is malformed even when a resolution was not requested.
            if source is not None or drawable is not None:
                if not valid_resolution(source or "") or not valid_resolution(drawable or ""):
                    raise ValueError("invalid native scanout resolution")
            scanouts.append(NativeScanout(sequence, submit_ns, present_ns, source, drawable))
            previous_ns = submit_ns
        except ValueError as error:
            raise ValueError(f"line {line_number}: {error}") from error

    if footer is None or uint(footer, "rows") != len(scanouts):
        raise ValueError("missing or inconsistent terminal trace footer")
    overflow_ns = uint(footer, "first_untracked_submit_ns")
    if overflow_ns and not previous_ns <= overflow_ns <= close_ns:
        raise ValueError("invalid trace capacity timestamp")
    return {**header, "first_untracked_submit_ns": str(overflow_ns)}, scanouts


def percentile_ms(sorted_ns: list[int], percent: int) -> Optional[float]:
    rank = (percent * len(sorted_ns) + 99) // 100
    return sorted_ns[rank - 1] / 1_000_000 if sorted_ns else None


def score_frames(frames: Iterable[ShownFrame], start_ns: int, end_ns: int) -> dict:
    seen_flips: set[int] = set()
    counts: Counter[str] = Counter()
    times: list[int] = []
    for frame in frames:
        if frame.t_ns > end_ns:
            break
        kind = frame.kind
        if kind == "game":
            if frame.flip_seq in seen_flips:
                kind = "duplicate"
            seen_flips.add(frame.flip_seq)
        if frame.t_ns <= start_ns:
            continue
        counts[kind] += 1
        if kind == "game":
            times.append(frame.t_ns)

    gaps = sorted(end - start for start, end in zip(times, times[1:]))
    within_target = sum(gap <= 16_660_000 for gap in gaps)
    duration_ns = end_ns - start_ns

    # One-second buckets use the same (start, end] convention as the window.
    # Count empty seconds but exclude the trailing partial second from the minimum.
    seconds = duration_ns // NS_PER_SECOND
    boundary = start_ns + seconds * NS_PER_SECOND
    buckets = Counter((t - start_ns - 1) // NS_PER_SECOND for t in times if t <= boundary)
    least = None
    if seconds:
        least = min(buckets.values()) if len(buckets) == seconds else 0
    return {
        "start_ns_exclusive": start_ns,
        "end_ns_inclusive": end_ns,
        "duration_s": duration_ns / NS_PER_SECOND,
        "shown_rows": sum(counts.values()),
        "unique_game_flips": counts["game"],
        "duplicate_game_flips": counts["duplicate"],
        "reused_rows": counts["reused"],
        "blank_rows": counts["blank"],
        "fps": counts["game"] * NS_PER_SECOND / duration_ns,
        "frame_gap_samples": len(gaps),
        "frame_gaps_at_most_16_66ms": within_target,
        "frame_percent_at_most_16_66ms": 100 * within_target / len(gaps) if gaps else None,
        "frame_p50_ms": percentile_ms(gaps, 50),
        "frame_p95_ms": percentile_ms(gaps, 95),
        "frame_p99_ms": percentile_ms(gaps, 99),
        "frame_max_ms": percentile_ms(gaps, 100),
        "frame_gaps_over_16_67ms": sum(gap > 16_670_000 for gap in gaps),
        "frame_gaps_over_33_33ms": sum(gap > 33_330_000 for gap in gaps),
        "frame_gaps_over_25ms": sum(gap > 25_000_000 for gap in gaps),
        "frame_gaps_over_50ms": sum(gap > 50_000_000 for gap in gaps),
        "frame_gaps_over_100ms": sum(gap > 100_000_000 for gap in gaps),
        "frame_gaps_over_250ms": sum(gap > 250_000_000 for gap in gaps),
        "frame_gaps_over_1s": sum(gap > NS_PER_SECOND for gap in gaps),
        "frame_gaps_over_50ms_excess_s": sum(gap - 50_000_000 for gap in gaps if gap > 50_000_000) / NS_PER_SECOND,
        "frame_gaps_over_100ms_total_s": sum(gap for gap in gaps if gap > 100_000_000) / NS_PER_SECOND,
        "full_seconds": seconds,
        "min_unique_flips_per_full_second": least,
        "full_seconds_below_30": seconds - sum(count >= 30 for count in buckets.values()),
        "full_seconds_below_60": seconds - sum(count >= 60 for count in buckets.values()),
    }


def score_native_trace(header: dict[str, str], scanouts: list[NativeScanout],
                       start_ns: int, end_ns: int, require_resolution: Optional[str] = None) -> dict:
    if not uint(header, "arm_ns") <= start_ns < end_ns <= uint(header, "close_ns"):
        raise ValueError("interval must have positive duration within the captured window")
    overflow_ns = uint(header, "first_untracked_submit_ns")
    if overflow_ns and overflow_ns <= end_ns:
        raise ValueError("native trace filled before the requested interval ended")
    if any(scanout.present_ns is None and scanout.submit_ns <= end_ns for scanout in scanouts):
        raise ValueError("unresolved native drawables could affect the requested interval")

    visible = [s for s in scanouts if s.present_ns and start_ns < s.present_ns <= end_ns]
    if require_resolution:
        if not visible:
            raise ValueError("cannot verify resolution without presented frames")
        for s in visible:
            if s.source != require_resolution or s.drawable != require_resolution:
                raise ValueError(f"scanout {s.sequence} requires resolution {require_resolution}, "
                                 f"source={s.source or 'unknown'} drawable={s.drawable or 'unknown'}")
    # Measure each visible drawable from its own submission, even when the
    # compositor shows them out of order or a submission predates the window.
    latency = sorted(s.present_ns - s.submit_ns for s in visible)
    # Metal can report the same presentedTime on several drawable callbacks.
    # Only one display update can be observed at that instant. Keep the
    # per-drawable data above for latency and resolution checks.
    shown = sorted({s.present_ns for s in visible})
    frames = (ShownFrame(index, timestamp_ns, index, 0, "game", "none")
              for index, timestamp_ns in enumerate(shown, 1))
    return {
        "clock": header["clock"],
        "same_timestamp_drawables": len(visible) - len(shown),
        "source_sizes": dict(Counter(s.source or "unknown" for s in visible)),
        "drawable_sizes": dict(Counter(s.drawable or "unknown" for s in visible)),
        "submit_to_present_p50_ms": percentile_ms(latency, 50),
        "submit_to_present_p99_ms": percentile_ms(latency, 99),
        "skipped_drawables_submitted": sum(scanout.present_ns == 0 and
                                          start_ns < scanout.submit_ns <= end_ns
                                          for scanout in scanouts),
        **score_frames(frames, start_ns, end_ns),
    }


def seconds_as_ns(text: str) -> int:
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]{1,9})?|\.[0-9]{1,9}", text):
        raise argparse.ArgumentTypeError("use nonnegative seconds with up to nine decimal places")
    whole, _, fraction = text.partition(".")
    return int(whole or "0") * NS_PER_SECOND + int(fraction.ljust(9, "0"))


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="FPS uses the full (start, end] window. Nearest-rank frame percentiles use "
               "gaps between consecutive unique game flips inside the window. One-second "
               "counts begin at the requested start and exclude a final partial second. "
               "Native raster scanout timestamps come from Metal's drawable presentedTime. "
               "shadGT timestamps mark completed presenter calls.",
    )
    parser.add_argument("trace", type=Path, help="closed shadGT or native Metal trace file")
    parser.add_argument("--start-secs", type=seconds_as_ns,
                        help="shadGT exclusive start in seconds after trace arm (default: 0)")
    parser.add_argument("--end-secs", type=seconds_as_ns,
                        help="shadGT inclusive end in seconds after trace arm (default: trace close)")
    parser.add_argument("--start-ns", type=int,
                        help="native Metal exclusive start from macOS time.monotonic_ns()")
    parser.add_argument("--end-ns", type=int,
                        help="native Metal inclusive end from macOS time.monotonic_ns()")
    parser.add_argument("--require-resolution", metavar="WIDTHxHEIGHT",
                        help="require both the native source and Metal drawable to have this "
                             "resolution for every presented frame in the interval")
    args = parser.parse_args(argv)
    if args.require_resolution is not None and not valid_resolution(args.require_resolution):
        parser.error("use a resolution such as 1920x1080")
    try:
        with args.trace.open(encoding="utf-8") as trace_file:
            schema = trace_file.readline().strip()
            trace_file.seek(0)
            if schema == NATIVE_SCHEMA:
                if args.start_ns is None or args.end_ns is None:
                    raise ValueError("native Metal scoring requires --start-ns and --end-ns")
                if args.start_secs is not None or args.end_secs is not None:
                    raise ValueError("native Metal scoring requires absolute interval timestamps")
                header, scanouts = read_native_trace(trace_file)
                report = score_native_trace(header, scanouts, args.start_ns, args.end_ns,
                                            args.require_resolution)
                print(json.dumps({"trace_complete": True, "schema": schema.removeprefix("schema="),
                                  **report}, indent=2))
                return
            if args.require_resolution:
                raise ValueError("--require-resolution needs a native Metal trace")
            if args.start_ns is not None or args.end_ns is not None:
                raise ValueError("shadGT scoring uses --start-secs and --end-secs")
            header, frames = read_trace(trace_file)
        arm_ns, close_ns = uint(header, "arm_ns"), uint(header, "close_ns")
        start_ns = arm_ns + (args.start_secs or 0)
        end_ns = close_ns if args.end_secs is None else arm_ns + args.end_secs
        if not arm_ns <= start_ns < end_ns <= close_ns:
            raise ValueError("interval must have positive duration within the captured window")
        report = score_frames(frames, start_ns, end_ns)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(json.dumps({"trace_complete": True, "build_rev": header.get("build_rev"), **report},
                     indent=2))


if __name__ == "__main__":
    main()
