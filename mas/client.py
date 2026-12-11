"""Async streaming client for vLLM's OpenAI-compatible chat endpoint.

Every call records a client-side span: submit, first token, last token, plus the
server-reported usage (prompt, completion, and cached prompt tokens).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

import aiohttp


@dataclass
class CallRecord:
    job_id: str
    qid: str
    round: int
    agent: int
    role: str
    seed: int
    t_submit: float
    t_first: float
    t_end: float
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    finish_reason: str | None
    n_chunks: int
    text: str
    error: str | None = None
    quorum_sources: list[int] | None = None

    @property
    def ttft(self) -> float:
        return self.t_first - self.t_submit

    @property
    def decode_time(self) -> float:
        return self.t_end - self.t_first

    def row(self, with_text: bool = False) -> dict:
        d = asdict(self)
        if self.quorum_sources is None:
            d.pop("quorum_sources")
        if not with_text:
            d.pop("text")
        return d


class ChatClient:
    def __init__(self, base_url: str, model: str, sampling: dict, timeout_s: float = 1800):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.sampling = dict(sampling)
        self.timeout = aiohttp.ClientTimeout(total=timeout_s)
        self.session: aiohttp.ClientSession | None = None

    async def __aenter__(self):
        conn = aiohttp.TCPConnector(limit=0, ttl_dns_cache=300)
        self.session = aiohttp.ClientSession(connector=conn, timeout=self.timeout)
        return self

    async def __aexit__(self, *exc):
        if self.session is not None:
            await self.session.close()

    async def chat(self, messages: list[dict], seed: int, meta: dict) -> CallRecord:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "seed": seed,
            **self.sampling,
        }
        t_submit = time.time()
        t_first = None
        parts: list[str] = []
        usage = None
        finish = None
        n_chunks = 0
        error = None
        try:
            async with self.session.post(self.url, json=payload) as resp:
                if resp.status != 200:
                    error = f"HTTP {resp.status}: {(await resp.text())[:500]}"
                else:
                    async for raw in resp.content:
                        line = raw.strip()
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            break
                        obj = json.loads(data)
                        if obj.get("usage"):
                            usage = obj["usage"]
                        for ch in obj.get("choices") or []:
                            delta = (ch.get("delta") or {}).get("content")
                            if delta:
                                if t_first is None:
                                    t_first = time.time()
                                parts.append(delta)
                                n_chunks += 1
                            if ch.get("finish_reason"):
                                finish = ch["finish_reason"]
        except Exception as e:  # keep the run going; the record carries the error
            error = f"{type(e).__name__}: {e}"
        t_end = time.time()
        usage = usage or {}
        details = usage.get("prompt_tokens_details") or {}
        return CallRecord(
            job_id=meta["job_id"], qid=meta["qid"], round=meta["round"], agent=meta["agent"],
            role=meta["role"], seed=seed, t_submit=t_submit, t_first=t_first or t_end, t_end=t_end,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=int(details.get("cached_tokens") or 0),
            finish_reason=finish, n_chunks=n_chunks, text="".join(parts), error=error,
        )
