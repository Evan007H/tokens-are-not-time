"""Check provenance in the E2 formal matrix without GPU runs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_e2_quorum as e2


class AnalysisProvenanceTest(unittest.TestCase):
    def test_savings_match_seed_and_load_before_averaging(self):
        runs = pd.DataFrame({
            "concurrency": [1, 32, 1, 1, 1, 32],
            "k": [4, 6, 6, 4, 6, 4],
            "seed": [0, 0, 1, 1, 0, 0],
            "jct_mean_s": [3, 24, 10, 5, 4, 20],
            "gpu_s_per_q": [3, 1, 10, 5, 4, .875],
        })
        self.assertEqual(e2.paired_savings(runs).tolist(), [25, 0, 0, 50, 0, 12.5])

    def test_proposal_evidence_uses_actual_first_finishers(self):
        jobs = pd.DataFrame([dict(job_id=0, qid=5, n_calls=7, n_errors=0, correct=True,
                                  t_start=0, t_end=8, jct=8)])
        calls = pd.DataFrame([
            dict(job_id=0, qid=5, agent=i, role="proposer", t_end=6-i, error=None,
                 finish_reason="stop", completion_tokens=10*i) for i in range(6)
        ] + [dict(job_id=0, qid=5, agent=0, role="aggregator", t_submit=4, t_end=8, error=None,
                  finish_reason="length", prompt_tokens=120, quorum_sources=[2, 3, 4, 5])])
        calls.at[0, "t_end"] = 9  # Unused proposer ends after the answer.
        summary = dict(n_calls=7, n_jobs=1, n_errors=0, accuracy=1, jct_mean_s=8, gpu_s_per_q=9)
        with patch.object(e2, "load_jobs", return_value=jobs), patch.object(e2, "load_calls", return_value=calls):
            result = e2.validate_records("sample", summary, 1, 4)
            self.assertEqual(result["aggregator_prompt_tokens"], 120)
            self.assertEqual(result["kept_proposal_tokens"], 35)
            self.assertEqual(result["omitted_proposal_tokens"], 5)
            self.assertAlmostEqual(result["length_limited_calls_pct"], 100 / 7)
            self.assertEqual(result["length_limited_aggregators_pct"], 100)
            with self.assertRaisesRegex(ValueError, "GPU cost"):
                e2.validate_records("sample", dict(summary, gpu_s_per_q=8), 1, 4)
            calls.at[6, "quorum_sources"] = [0, 1, 2, 3]
            with self.assertRaisesRegex(ValueError, "first 4"):
                e2.validate_records("sample", summary, 1, 4)

    def test_one_commit_required_across_all_formal_runs(self):
        spec = yaml.safe_load((e2.ROOT / "configs/final_e2_quorum.yaml").read_text())
        engine = {**spec["engine"], **spec["engines"][0]}
        commit = "a" * 40
        with tempfile.TemporaryDirectory() as tmp, patch.object(e2, "validate_records", return_value={}):
            runs = Path(tmp)
            for workload in spec["workloads"]:
                for seed in e2.SEEDS:
                    cfg = {**spec["defaults"], **workload, "suite": e2.SUITE, "n_gpus": 1,
                           "seed": seed, "engine": engine, "sampling": spec["sampling"],
                           "env": {"gpu_name": "test GPU", "vllm": "test", "git": {"commit": commit}}}
                    name = (f"gsm8k-moa-N6R2-{cfg['dispatch']}-baseline-C{cfg['concurrency']}"
                            f"-q{cfg['n_questions']}-s{seed}")
                    if "quorum_k" in workload:
                        name += f"-k{cfg['quorum_k']}"
                    run = runs / e2.SUITE / engine["tag"] / name
                    run.mkdir(parents=True)
                    (run / "config.json").write_text(json.dumps(cfg))
                    (run / "summary.json").write_text('{"accuracy": 1, "gpu_s_per_q": 1, "jct_mean_s": 1}')

            frame, _ = e2.read_runs(runs)
            self.assertEqual(frame["git_commit"].tolist(), [commit] * 18)
            cfg["env"]["git"] = {"commit": commit, "dirty": True}
            (run / "config.json").write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "dirty source"):
                e2.read_runs(runs)
            for git_info in ({}, {"commit": None}, {"commit": "  "}, {"commit": "b" * 40}):
                with self.subTest(git_info=git_info):
                    cfg["env"]["git"] = git_info
                    (run / "config.json").write_text(json.dumps(cfg))
                    with self.assertRaisesRegex(ValueError, r"env\.git\.commit"):
                        e2.read_runs(runs)
