"""Check that the stats tool compares the attention backend and KV dtype vLLM used."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
A100 = {"gpu_name": "NVIDIA A100-SXM4-80GB", "vllm": "0.32.0"}
FP8_RUN = "results/runs/midterm_fp8kv/{}/gsm8k-sc-N6R3-dag-baseline-C32-q300-s0/config.json"


class EffectiveEngineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_explicit_backend_is_kept_and_missing_kv_dtype_is_auto(self):
        engine = stats.effective_engine({"attention_backend": "FLASHINFER", "seed": 0}, A100, self.dir)
        self.assertEqual(engine, {"attention_backend": "FLASHINFER", "kv_cache_dtype": "auto"})

    def test_server_log_decides_an_unset_backend(self):
        (self.dir / "server.log").write_text("INFO Using TRITON_ATTN attention backend out of ...\n")
        engine = stats.effective_engine({"kv_cache_dtype": "fp8"}, A100, self.dir)
        self.assertEqual(engine["attention_backend"], "TRITON_ATTN")

    def test_conflicting_server_log_is_rejected(self):
        (self.dir / "server.log").write_text("Using FLASH_ATTN attention backend\n"
                                             "Using FLASHINFER attention backend\n")
        with self.assertRaisesRegex(ValueError, "several attention backends"):
            stats.effective_engine({}, A100, self.dir)

    def test_a100_defaults_without_a_server_log(self):
        self.assertEqual(stats.effective_engine({}, A100, self.dir)["attention_backend"], "FLASH_ATTN")
        fp8 = stats.effective_engine({"kv_cache_dtype": "fp8"}, A100, self.dir)
        self.assertEqual(fp8["attention_backend"], "FLASHINFER")
        other = stats.effective_engine({}, {"gpu_name": "NVIDIA L4", "vllm": "0.32.0"}, self.dir)
        self.assertEqual(other["attention_backend"], "auto")

    def test_fp8_runs_differ_from_their_bf16_control_only_in_kv_dtype(self):
        engines = []
        for tag in ("apc_on_flashinfer_bf16", "apc_on_fp8kv"):
            path = ROOT / FP8_RUN.format(tag)
            if not path.exists():
                self.skipTest("midpoint FP8 records are not in this checkout")
            config = json.loads(path.read_text())
            engine = stats.effective_engine(config["engine"], config["env"], self.dir)
            engines.append({k: v for k, v in engine.items() if k != "tag"})
        changed = {k for k in engines[0].keys() | engines[1].keys() if engines[0].get(k) != engines[1].get(k)}
        self.assertEqual(changed, {"kv_cache_dtype"})


if __name__ == "__main__":
    unittest.main()
