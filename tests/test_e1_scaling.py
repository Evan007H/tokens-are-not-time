"""Regression checks for the E1 analysis using CPU-only inputs."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_e1_scaling as e1


class ScalingTest(unittest.TestCase):
    def test_mean_of_paired_ratios(self):
        rows = []
        for seed, (sequential, dag) in enumerate([(3, 1), (8, 4), (9, 9)]):
            for policy, value in [("dag", dag), ("sequential", sequential)]:
                rows.append(dict(topology="dense_mad", N=4, R=3, dispatch=policy, seed=seed,
                                 jct_s=value, accuracy_pct=90, prefill_pct=10, decode_pct=90,
                                 idle_pct=0, overlap_s=0))
        with tempfile.TemporaryDirectory() as out:
            ratios, _ = e1.summarize(pd.DataFrame(rows[::-1]), Path(out))
            row = ratios.loc[("dense_mad", 4, 3)]
            self.assertAlmostEqual(row["mean"], 2)
            self.assertAlmostEqual(row["std"], 1)

    def test_overlap_and_phase_accounting(self):
        jobs = [dict(job_id=i, qid=i, gold="0", jct=5, t_start=0, t_end=5,
                     n_calls=4, n_errors=0, correct=True) for i in range(30)]
        calls = [dict(job_id=i, qid=i, round=t, agent=a, seed=a, t_submit=start,
                      t_first=start + .1, t_end=end, error=None, finish_reason="stop")
                 for i in range(30)
                 for t, a, start, end in [(0, 0, 0, 2), (0, 1, 0, 4), (1, 0, 3, 4), (1, 1, 4, 5)]]
        summary = dict(n_jobs=30, n_calls=120, n_errors=0, accuracy=1, jct_mean_s=5,
                       phase_prefill_s=1, phase_decode_s=4, phase_idle_s=0)
        with patch.object(e1, "read_rows", side_effect=[jobs, calls] * 3):
            _, _, metrics = e1.check_traces(Path("sample"), 2, 2, summary)
            self.assertEqual(metrics["overlap_s"], 1)
            self.assertEqual(metrics["prefill_pct"], 20)
            with self.assertRaisesRegex(ValueError, "Summary mismatch"):
                e1.check_traces(Path("sample"), 2, 2, dict(summary, phase_decode_s=3))
            calls[-1]["agent"] = 0
            with self.assertRaisesRegex(ValueError, "Bad job"):
                e1.check_traces(Path("sample"), 2, 2, summary)


if __name__ == "__main__":
    unittest.main()
