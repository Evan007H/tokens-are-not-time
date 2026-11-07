"""Run metadata, local result files, and Weights & Biases logging.

Every run writes a self-contained directory (config, per-call spans, per-job
results, NVML and vLLM samples, summary). W&B runs in offline mode unless an
API key is configured; `wandb sync results/wandb/wandb/offline-run-*` uploads them later.
"""
from __future__ import annotations

import csv
import gzip
import importlib.metadata as md
import json
import os
import platform
import socket
import subprocess


def _version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def git_state(repo: str) -> dict:
    def run(*a):
        return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain"))}


def env_metadata(gpu_index: int, repo: str) -> dict:
    import pynvml

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
    name = pynvml.nvmlDeviceGetName(h)
    meta = {
        "hostname": socket.gethostname(),
        "gpu_index": gpu_index,
        "gpu_name": name.decode() if isinstance(name, bytes) else name,
        "gpu_memory_gb": pynvml.nvmlDeviceGetMemoryInfo(h).total / 2**30,
        "gpu_power_limit_w": pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000.0,
        "driver_version": pynvml.nvmlSystemGetDriverVersion(),
        "cuda_driver_version": pynvml.nvmlSystemGetCudaDriverVersion_v2(),
        "python": platform.python_version(),
        "vllm": _version("vllm"),
        "torch": _version("torch"),
        "transformers": _version("transformers"),
        "flashinfer": _version("flashinfer-python"),
        "cpu": platform.processor() or platform.machine(),
        "git": git_state(repo),
    }
    try:
        import torch  # noqa: WPS433 (only for the CUDA runtime version)
        meta["cuda_runtime"] = torch.version.cuda
    except Exception:
        meta["cuda_runtime"] = None
    return meta


def write_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def write_jsonl_gz(path: str, rows) -> None:
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def write_csv_gz(path: str, cols, rows) -> None:
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


class WandbRun:
    """Thin wrapper so that experiments still run if wandb is missing or disabled."""

    def __init__(self, enabled: bool, project: str, group: str, name: str, config: dict, root: str, tags=None):
        self.run = None
        if not enabled:
            return
        try:
            import wandb

            os.makedirs(root, exist_ok=True)
            mode = os.environ.get("WANDB_MODE")
            if mode is None:
                mode = "online" if (os.environ.get("WANDB_API_KEY") or _netrc_has_wandb()) else "offline"
            self.run = wandb.init(project=project, group=group, name=name, config=config, dir=root,
                                  mode=mode, tags=tags or [], job_type="benchmark")
        except Exception as e:  # pragma: no cover
            print(f"[wandb disabled: {e}]")
            self.run = None

    def log_series(self, prefix: str, cols, rows, every: int = 1) -> None:
        if self.run is None or not rows:
            return
        try:
            t0 = rows[0][0]
            for k, r in enumerate(rows):
                if k % every:
                    continue
                self.run.log({f"{prefix}/{c}": v for c, v in zip(cols, r)} | {f"{prefix}/elapsed_s": r[0] - t0})
        except Exception as e:  # pragma: no cover
            print(f"[wandb series skipped: {type(e).__name__}: {e}]")

    def log_table(self, key: str, rows: list[dict]) -> None:
        """Log a table; lists/None become strings so column types stay consistent.
        W&B problems never abort a run: the local run directory is the record."""
        if self.run is None or not rows:
            return
        try:
            import wandb

            cols = list(rows[0].keys())
            def cell(v):
                return json.dumps(v) if isinstance(v, (list, dict)) or v is None else v
            self.run.log({key: wandb.Table(columns=cols, data=[[cell(r.get(c)) for c in cols] for r in rows])})
        except Exception as e:  # pragma: no cover
            print(f"[wandb table skipped: {type(e).__name__}: {e}]")

    def finish(self, summary: dict) -> None:
        if self.run is None:
            return
        try:
            self.run.summary.update({k: v for k, v in summary.items() if isinstance(v, (int, float, str, bool))})
            self.run.finish()
        except Exception as e:  # pragma: no cover
            print(f"[wandb finish failed: {type(e).__name__}: {e}]")


def _netrc_has_wandb() -> bool:
    p = os.path.expanduser("~/.netrc")
    return os.path.exists(p) and "api.wandb.ai" in open(p).read()
