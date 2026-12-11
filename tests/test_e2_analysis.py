"""Check provenance in the E2 formal matrix without GPU runs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_e2_quorum as e2


class AnalysisProvenanceTest(unittest.TestCase):
    def test_one_commit_required_across_all_formal_runs(self):
        spec = yaml.safe_load((e2.ROOT / "configs/final_e2_quorum.yaml").read_text())
        engine = {**spec["engine"], **spec["engines"][0]}
        commit = "a" * 40
        with tempfile.TemporaryDirectory() as tmp, patch.object(e2, "validate_records"):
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
            for git_info in ({}, {"commit": None}, {"commit": "  "}, {"commit": "b" * 40}):
                with self.subTest(git_info=git_info):
                    cfg["env"]["git"] = git_info
                    (run / "config.json").write_text(json.dumps(cfg))
                    with self.assertRaisesRegex(ValueError, r"env\.git\.commit"):
                        e2.read_runs(runs)
