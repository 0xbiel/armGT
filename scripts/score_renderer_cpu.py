#!/usr/bin/env python3
"""Summarize renderer frame intervals in an ARMGT_TRACE_FRAME_CPU daemon log."""

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Iterable, Optional

from score_shown_frames import percentile_ms


TAG = "[armgt-frame-cpu] "
TIMERS = ("interval", "thread_cpu", "process_cpu", "off_cpu",
          "selection", "raster", "compute", "compile", "present")


def summarize(lines: Iterable[str], start_ns: int = 0, end_ns: Optional[int] = None) -> dict:
    if start_ns < 0 or (end_ns is not None and end_ns <= start_ns):
        raise ValueError("invalid CPU trace interval")
    values = {name: [] for name in TIMERS}
    draws = batches = missing_ns = 0
    first = last = None
    for line_no, line in enumerate(lines, 1):
        if not line.startswith(TAG):
            continue
        fields = line[len(TAG):].split()
        if len(fields) != 11 or not all(v.isascii() and v.isdigit() for v in fields):
            raise ValueError(f"malformed CPU trace at line {line_no}")
        begin, end, cpu, process, *sections, draw_count, batch_count = map(int, fields)
        if begin >= end or (last is not None and begin < last):
            raise ValueError(f"overlapping or reversed frame at line {line_no}")
        # A partial frame could include menu or loading work.
        if begin < start_ns or (end_ns is not None and end > end_ns):
            continue
        if first is None:
            first = begin
        if last is not None:
            missing_ns += begin - last
        last = end
        elapsed = end - begin
        # Clocks are sampled sequentially and may differ by a few ticks.
        sample = (elapsed, cpu, process, max(0, elapsed - cpu), *sections)
        for name, value in zip(TIMERS, sample):
            values[name].append(value)
        draws += draw_count
        batches += batch_count
    count = len(values["interval"])
    if not count:
        raise ValueError("no complete frames in interval (enable ARMGT_TRACE_FRAME_CPU=1)")

    def summary(samples):
        samples.sort()
        return {"mean": mean(samples) / 1e6, "max": samples[-1] / 1e6,
                **{f"p{p}": percentile_ms(samples, p) for p in (50, 95, 99)}}

    under_15 = sum(v < 15_000_000 for v in values["thread_cpu"])
    return {
        "first_ns": first, "last_ns": last, "unsampled_ns_between_frames": missing_ns,
        "renderer_intervals": count, "draws_per_frame": draws / count,
        "compute_batches_per_frame": batches / count,
        "thread_cpu_over_2ms": sum(v > 2_000_000 for v in values["thread_cpu"]),
        "thread_cpu_under_15ms": under_15,
        "thread_cpu_percent_under_15ms": 100 * under_15 / count,
        "thread_cpu_over_16_67ms": sum(v > 16_670_000 for v in values["thread_cpu"]),
        "ms": {name: summary(samples) for name, samples in values.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--start-ns", type=int, default=0)
    parser.add_argument("--end-ns", type=int)
    args = parser.parse_args()
    try:
        with args.log.open(errors="replace") as log:
            print(json.dumps(summarize(log, args.start_ns, args.end_ns), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))
