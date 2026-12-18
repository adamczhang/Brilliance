"""Compare host-side rank arrivals from one Windows TP run with BRILLIANCE_RANK_TIMING=1."""
import argparse
from collections import defaultdict, namedtuple
from pathlib import Path
import re
import statistics

ROW = re.compile(
    r"rank-arrival run=([\w.-]+) rank=(\d+) world=(\d+) serial=(\d+) step=(-?\d+) draft=(-?\d+) "
    r"phase=(prefill|decode|mixed) tokens=(\d+) host_ns=(\d+)"
)
Spread = namedtuple("Spread", "us serial step first last")


def compare(lines):
    """Omit partial passes and refuse ambiguous or inconsistent rank identities."""
    groups = defaultdict(dict)
    world = None
    run = None
    for line in lines:
        match = ROW.search(line)
        if not match:
            continue
        job, rank, size, serial, step, draft, phase, tokens, ns = match.groups()
        if run not in (None, job):
            raise ValueError("mixed launches. Supply one run at a time.")
        run = job
        rank, size, serial = int(rank), int(size), int(serial)
        if size < 2 or rank >= size or world not in (None, size):
            raise ValueError("invalid rank or mixed world sizes")
        world = size
        group = groups[serial]
        if rank in group:
            raise ValueError(f"duplicate rank {rank} at pass {serial}. Supply one run once.")
        group[rank] = ((step, draft, phase, tokens), int(ns))

    gaps = defaultdict(list)
    partial = 0
    for serial, group in groups.items():
        if len({sample[0] for sample in group.values()}) != 1:
            raise ValueError(f"ranks disagree on pass {serial}")
        if len(group) != world:
            partial += 1
            continue
        times = {rank: sample[1] for rank, sample in group.items()}
        low, high = min(times.values()), max(times.values())
        first = sorted(rank for rank, ns in times.items() if ns == low)
        last = sorted(rank for rank, ns in times.items() if ns == high)
        step, _, phase, _ = group[0][0]
        gaps[phase].append(Spread((high - low) / 1000, serial, int(step), first, last))
    if not gaps:
        raise ValueError("no complete passes. Include all rank logs from one launch.")
    return gaps, partial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()

    def lines():
        for path in args.logs:
            with path.open(encoding="utf-8", errors="replace") as stream:
                yield from stream

    try:
        gaps, partial = compare(lines())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Host arrival spread in microseconds. Skipped {partial} incomplete passes.")
    for phase, samples in sorted(gaps.items()):
        peak = max(samples, key=lambda sample: sample.us)
        median = statistics.median(sample.us for sample in samples)
        print(f"{phase}  passes={len(samples)}  median={median:.2f}  max={peak.us:.2f}  "
              f"peak_pass={peak.serial}  step={peak.step}  first={peak.first}  last={peak.last}")


if __name__ == "__main__":
    main()
