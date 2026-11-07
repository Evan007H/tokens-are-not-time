"""Background samplers: NVML (power, utilization, energy) and vLLM /metrics gauges."""
from __future__ import annotations

import re
import threading
import time
import urllib.request


class NvmlSampler(threading.Thread):
    """Samples power, utilization, memory, SM clock and the energy counter of one GPU."""

    COLS = ("t", "power_w", "util_gpu", "util_mem", "mem_used_gb", "energy_j", "sm_clock_mhz")

    def __init__(self, gpu_index: int, hz: float = 20.0):
        super().__init__(daemon=True)
        import pynvml

        self.nv = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        self.period = 1.0 / hz
        self.samples: list[tuple] = []
        self._stop_evt = threading.Event()

    def read(self) -> tuple:
        nv, h = self.nv, self.h
        u = nv.nvmlDeviceGetUtilizationRates(h)
        return (time.time(), nv.nvmlDeviceGetPowerUsage(h) / 1000.0, u.gpu, u.memory,
                nv.nvmlDeviceGetMemoryInfo(h).used / 2**30,
                nv.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0,
                nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM))

    def run(self):
        while not self._stop_evt.is_set():
            self.samples.append(self.read())
            self._stop_evt.wait(self.period)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=5)
        self.samples.append(self.read())


_GAUGES = {
    "running": re.compile(r"^vllm:num_requests_running(?:\{[^}]*\})? (\S+)$", re.M),
    "waiting": re.compile(r"^vllm:num_requests_waiting(?:\{[^}]*\})? (\S+)$", re.M),
    "kv_usage": re.compile(r"^vllm:kv_cache_usage_perc(?:\{[^}]*\})? (\S+)$", re.M),
    "preemptions": re.compile(r"^vllm:num_preemptions_total(?:\{[^}]*\})? (\S+)$", re.M),
    "prompt_tokens": re.compile(r"^vllm:prompt_tokens_total(?:\{[^}]*\})? (\S+)$", re.M),
    "generation_tokens": re.compile(r"^vllm:generation_tokens_total(?:\{[^}]*\})? (\S+)$", re.M),
}


def fetch(url: str, timeout: float = 10.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


class GaugeSampler(threading.Thread):
    """Polls vLLM /metrics for batch size, queue length, and KV-cache usage."""

    COLS = ("t",) + tuple(_GAUGES)

    def __init__(self, metrics_url: str, hz: float = 4.0):
        super().__init__(daemon=True)
        self.url = metrics_url
        self.period = 1.0 / hz
        self.samples: list[tuple] = []
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            try:
                txt = fetch(self.url)
                row = [time.time()]
                for pat in _GAUGES.values():
                    vals = [float(v) for v in pat.findall(txt)]
                    row.append(sum(vals) if vals else float("nan"))
                self.samples.append(tuple(row))
            except Exception:
                pass
            self._stop_evt.wait(self.period)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=5)


def parse_prometheus(text: str) -> dict[str, float]:
    """Flatten Prometheus text into {sample_name{labels}: value}, summed over engines."""
    from prometheus_client.parser import text_string_to_metric_families

    out: dict[str, float] = {}
    for fam in text_string_to_metric_families(text):
        for s in fam.samples:
            if s.name.endswith("_created"):
                continue
            labels = {k: v for k, v in s.labels.items() if k not in ("model_name", "engine")}
            key = s.name + ("{" + ",".join(f"{k}={v}" for k, v in sorted(labels.items())) + "}" if labels else "")
            out[key] = out.get(key, 0.0) + float(s.value)
    return out


def metric_delta(before: dict, after: dict, name: str) -> float:
    return after.get(name, 0.0) - before.get(name, 0.0)
