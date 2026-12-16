"""Check the E1 and E2 report archives against local records without contacting W&B."""
import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from wandb_from_records import run_identity  # noqa: E402

RUNS = ROOT / "results" / "runs"
PROJECT = "https://wandb.ai/forrest-zhu-columbia-university/tokens-are-not-time/runs"


class ArchivedRunLinksTest(unittest.TestCase):
    def check_archive(self, filename, suite, expected):
        with (ROOT / "docs" / filename).open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            self.assertEqual(next(reader), ["run", "wandb_url"])
            rows = list(reader)
        self.assertCountEqual([name for name, url in rows], expected)
        for name, url in rows:
            with self.subTest(run=name):
                directory = RUNS / suite / "apc_on_flashinfer_bf16" / name
                self.assertTrue((directory / "summary.json").is_file(), directory)
                run_id = run_identity(str(directory), str(RUNS))["id"]
                self.assertEqual(url, f"{PROJECT}/{run_id}")

    # Freeze the published conditions so additional runs can coexist in results/runs.
    def test_e1_scaling(self):
        expected = {
            f"gsm8k-{topology}-N{n}R{r}-{dispatch}-baseline-C1-q30-s{seed}"
            for topology in ("dense_mad", "sparse_mad")
            for n, r in ((4, 3), (6, 3), (8, 3), (6, 2), (6, 4))
            for dispatch in ("sequential", "dag")
            for seed in range(3)
        }
        self.check_archive("e1_wandb_runs.csv", "final_t1_scaling", expected)

    def test_e2_quorum(self):
        expected = {
            f"gsm8k-moa-N6R2-{dispatch}-baseline-C{c}-q{questions}-s{seed}{suffix}"
            for c, questions in ((1, 30), (32, 300))
            for dispatch, suffix in (("dag", ""), ("quorum", "-k4"), ("quorum", "-k5"))
            for seed in range(3)
        }
        self.check_archive("e2_wandb_runs.csv", "final_e2_quorum", expected)


if __name__ == "__main__":
    unittest.main()
