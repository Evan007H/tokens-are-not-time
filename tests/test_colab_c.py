"""CPU checks for the Colab handoff. No GPU or credentials required."""
import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import colab_c as c


class ColabTests(unittest.TestCase):
    def test_notebook(self):
        nb = json.loads((ROOT / "notebooks/module_c_colab.ipynb").read_text(encoding="utf8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                self.assertFalse(cell["outputs"])
                compile("".join(cell["source"]), cell["id"], "exec")

    def test_schedule(self):
        formal = [item for suite in c.SUITES for item in c.plan(suite)]
        smoke = [item for suite in c.SUITES for item in c.plan(suite, True)]
        self.assertEqual(len(set(c.members())), 30 * len(c.FILES))
        self.assertEqual(len(smoke), 10)
        self.assertTrue(all(w["n_questions"] == 3 for _, w in smoke))
        self.assertEqual(sum(w["n_questions"] for _, w in formal), 6000)
        for seed in range(3):
            for suite in c.SUITES:
                for concurrency in (1, 32):
                    group = [w.copy() for _, w in formal if w["suite"] == suite
                             and w["seed"] == seed and w["concurrency"] == concurrency]
                    if not group:
                        continue
                    variable = "layout" if suite == c.SUITES[0] else "routing"
                    self.assertEqual(len({w.pop(variable) for w in group}), len(group))
                    self.assertTrue(all(w == group[0] for w in group))

    def test_record_checks(self):
        # Use a real saved run in a temporary folder to exercise transport only.
        source = ROOT / "results/runs/midterm_fp8kv/apc_on_flashinfer_bf16"
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "fixture"
            shutil.copytree(next(source.glob("*dense_mad*shared*C32-q300-s0")), folder)
            cfg = json.loads((folder / "config.json").read_text())
            cfg["env"].update(source_commit="test", gpu_uuid="fixture")
            (folder / "config.json").write_text(json.dumps(cfg))
            cohort = c.signature(cfg["env"])
            questions = {}
            c.validate(folder, cfg, cohort, questions)
            with self.assertRaisesRegex(ValueError, "Hardware"):
                c.validate(folder, cfg, cohort | {"driver_version": "other"}, questions)
            cfg["env"]["gpu_uuid"] = "other"
            (folder / "config.json").write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "Physical GPU"):
                c.validate(folder, cfg, cohort, questions)
            (folder / "calls.jsonl.gz").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Empty"):
                c.validate(folder, cfg, cohort, {})

    def test_transport_round_trip(self):
        source = ROOT / "results/runs/midterm_fp8kv/apc_on_flashinfer_bf16"
        original = next(source.glob("*dense_mad*shared*C32-q300-s0"))
        relative = original.relative_to(ROOT / "results/runs")
        with tempfile.TemporaryDirectory() as temp, patch.object(c, "ROOT", Path(temp)):
            folder = c.ROOT / "runs" / relative
            shutil.copytree(original, folder)
            cfg = json.loads((folder / "config.json").read_text())
            cfg["env"].update(source_commit="fixture", gpu_uuid="fixture")
            (folder / "config.json").write_text(json.dumps(cfg))
            target = c.ROOT / "results/runs"
            target.mkdir(parents=True)
            with patch.object(c, "SUITES", (relative.parts[0],)), patch.object(
                    c, "plan", return_value=[(relative, cfg)]):
                c.pack(c.ROOT, "fixture")
                archive = c.ROOT / "module_c_results.zip"
                c.restore(archive, "fixture")
                for name in c.FILES:
                    self.assertEqual((folder / name).read_bytes(), (target / relative / name).read_bytes())
                with self.assertRaisesRegex(ValueError, "overwrite"):
                    c.restore(archive, "fixture")

    def test_reject_unexpected_archive(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(c, "ROOT", Path(temp)):
            (c.ROOT / "results/runs").mkdir(parents=True)
            shutil.copytree(ROOT / "configs", c.ROOT / "configs")
            archive = c.ROOT / "bad.zip"
            with zipfile.ZipFile(archive, "w") as f:
                f.writestr("../unexpected", "x")
            with self.assertRaisesRegex(ValueError, "Unexpected archive"):
                c.restore(archive, "test")
            self.assertFalse((c.ROOT / "results/runs/unexpected").exists())
