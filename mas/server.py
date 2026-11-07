"""Launch and stop a vLLM OpenAI-compatible server on one GPU."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

from .monitor import fetch

BOOL_FLAGS_WITH_NEGATION = {"enable_prefix_caching", "enable_chunked_prefill", "async_scheduling"}


def engine_cli_args(engine: dict) -> list[str]:
    args: list[str] = []
    for k, v in engine.items():
        if k in ("model", "tag") or v is None:
            continue
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                args.append(flag)
            elif k in BOOL_FLAGS_WITH_NEGATION:
                args.append("--no-" + k.replace("_", "-"))
        elif isinstance(v, dict):
            args += [flag, json.dumps(v)]
        else:
            args += [flag, str(v)]
    return args


class VLLMServer:
    def __init__(self, engine: dict, gpu: int, port: int, log_path: str, nsys: dict | None = None):
        self.engine = engine
        self.gpu = gpu
        self.port = port
        self.log_path = log_path
        self.nsys = nsys
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen | None = None

    def command(self) -> list[str]:
        vllm_bin = shutil.which("vllm") or os.path.join(os.path.dirname(sys.executable), "vllm")
        # MAS_MODEL_DIR points at a local copy of the pinned snapshot (avoids slow network filesystems).
        local = os.environ.get("MAS_MODEL_DIR")
        engine = {k: v for k, v in self.engine.items() if not (local and k == "revision")}
        cmd = [vllm_bin, "serve", local or self.engine["model"], "--host", "127.0.0.1", "--port", str(self.port)]
        cmd += engine_cli_args(engine)
        if self.nsys:
            nsys_bin = self.nsys.get("bin", "nsys")
            cmd = [nsys_bin, "profile", "-o", self.nsys["output"], "--force-overwrite=true",
                   "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                   "--trace-fork-before-exec=true", "--cuda-graph-trace=node",
                   "--capture-range=cudaProfilerApi", "--capture-range-end=stop"] + cmd
        return cmd

    def start(self, timeout_s: float = 1200) -> None:
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": str(self.gpu),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "VLLM_SERVER_DEV_MODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        })
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        self._log = open(self.log_path, "a")
        self._log.write("$ " + " ".join(self.command()) + "\n")
        self._log.flush()
        self.proc = subprocess.Popen(self.command(), stdout=self._log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with code {self.proc.returncode}; see {self.log_path}")
            try:
                if urllib.request.urlopen(self.base_url + "/health", timeout=5).status == 200:
                    self.startup_s = time.time() - t0
                    return
            except Exception:
                pass
            time.sleep(2)
        self.stop()
        raise TimeoutError(f"vLLM did not become healthy in {timeout_s}s; see {self.log_path}")

    def post(self, path: str, timeout: float = 600) -> int:
        req = urllib.request.Request(self.base_url + path, data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status

    def reset_prefix_cache(self) -> None:
        self.post("/reset_prefix_cache")

    def metrics(self) -> str:
        return fetch(self.base_url + "/metrics")

    def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGINT)
            self.proc.wait(timeout=120 if self.nsys else 60)
        except Exception:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(timeout=30)
        self._log.close()
