"""Simulated host arrival timestamps, including partial and mismatched logs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rank_timing import Spread, compare


def row(rank, ns, serial=1, phase="decode"):
    return (f"[test] rank-arrival run=j123-456 rank={rank} world=2 serial={serial} step=6 draft=-1 "
            f"phase={phase} tokens=1 host_ns={ns}")


class ArrivalTest(unittest.TestCase):
    def test_split_by_phase_and_skip_partial(self):
        gaps, partial = compare(["header", row(1, 3050), row(0, 1100, 2, "prefill"),
                                 row(0, 50), row(1, 600, 2, "prefill"), row(1, 222, 3)])
        self.assertEqual(gaps, {"decode": [Spread(3, 1, 6, [0], [1])],
                                "prefill": [Spread(0.5, 2, 6, [1], [0])]})
        self.assertEqual(partial, 1)

    def test_ties_do_not_single_out_one_worker(self):
        gaps, _ = compare([row(1, 100), row(0, 100)])
        self.assertEqual(gaps["decode"], [Spread(0, 1, 6, [0, 1], [0, 1])])

    def test_refuse_ambiguous_results(self):
        for rows in ([], [row(0, 3)], [row(2, 10)], [row(0, 1), row(0, 2)],
                     [row(0, 1), row(1, 2).replace("j123", "j321")],
                     [row(0, 1), row(1, 2, phase="mixed")]):
            with self.assertRaises(ValueError):
                compare(rows)


if __name__ == "__main__":
    unittest.main()
