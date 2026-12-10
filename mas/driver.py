"""Execute jobs with sequential, round, DAG, or MoA quorum dispatch under closed or open load."""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import asdict, dataclass

from .client import CallRecord, ChatClient
from .data import Question, is_correct, parse_answer
from .quorum import run_moa_quorum, validate_quorum
from .topologies import Key, Topology, call_seed

DISPATCH = ("sequential", "round", "dag", "quorum")


@dataclass
class JobResult:
    job_id: str
    qid: str
    t_start: float
    t_end: float
    pred: str | None
    gold: str
    correct: bool
    agent_preds: list
    n_calls: int
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    n_errors: int
    n_truncated: int

    @property
    def jct(self) -> float:
        return self.t_end - self.t_start

    def row(self) -> dict:
        d = asdict(self)
        d["jct"] = self.jct
        return d


async def run_job(client: ChatClient, topo: Topology, q: Question, job_id: str, dispatch: str,
                  base_seed: int, sink: list[CallRecord], quorum_k: int | None = None) -> JobResult:
    validate_quorum(topo.name, topo.n, topo.rounds, dispatch, quorum_k)
    nodes = topo.nodes(q)
    out: dict[Key, str] = {}
    recs: list[CallRecord] = []

    async def call(node):
        msgs = topo.messages(q, node, out)
        seed = call_seed(base_seed, q.qid, node.key)
        meta = {"job_id": job_id, "qid": q.qid, "round": node.round, "agent": node.agent, "role": node.role}
        rec = await client.chat(msgs, seed, meta)
        out[node.key] = rec.text
        recs.append(rec)
        return rec

    t0 = time.time()
    answer_end = None
    if dispatch == "sequential":
        # Baseline: one call at a time in canonical order, as in the original MAD driver.
        for node in nodes:
            await call(node)
    elif dispatch == "round":
        # All calls of a round at once, then a barrier.
        for r in sorted({n.round for n in nodes}):
            await asyncio.gather(*(call(n) for n in nodes if n.round == r))
    elif dispatch == "dag":
        # T1: a call starts as soon as the calls it reads have finished.
        done = {n.key: asyncio.Event() for n in nodes}

        async def run_node(n):
            for d in n.deps:
                await done[d].wait()
            await call(n)
            done[n.key].set()

        await asyncio.gather(*(run_node(n) for n in nodes))
    elif dispatch == "quorum":
        answer_end = await run_moa_quorum(nodes, quorum_k, call)
    else:
        raise ValueError(f"unknown dispatch {dispatch}")
    t1 = time.time() if answer_end is None else answer_end

    sink.extend(recs)
    pred = topo.predict(q, out)
    finals = topo.final_outputs(q, out)
    return JobResult(
        job_id=job_id, qid=q.qid, t_start=t0, t_end=t1, pred=pred, gold=q.gold,
        correct=is_correct(q.dataset, pred, q.gold),
        agent_preds=[parse_answer(q.dataset, t) for t in finals],
        n_calls=len(recs),
        prompt_tokens=sum(r.prompt_tokens for r in recs),
        completion_tokens=sum(r.completion_tokens for r in recs),
        cached_tokens=sum(r.cached_tokens for r in recs),
        n_errors=sum(1 for r in recs if r.error),
        n_truncated=sum(1 for r in recs if r.finish_reason == "length"),
    )


async def run_workload(client: ChatClient, topo: Topology, questions: list[Question], dispatch: str,
                       base_seed: int, concurrency: int | None = 1, arrival_rate: float | None = None,
                       tag: str = "job", progress=None,
                       quorum_k: int | None = None) -> tuple[list[JobResult], list[CallRecord]]:
    """Closed loop with `concurrency` jobs in flight, or open loop with Poisson arrivals."""
    calls: list[CallRecord] = []
    jobs: list[JobResult] = []

    async def one(k, q):
        res = await run_job(client, topo, q, f"{tag}-{k:04d}", dispatch, base_seed, calls, quorum_k)
        jobs.append(res)
        if progress:
            progress(res)
        return res

    tasks = []
    try:
        if arrival_rate:
            rng = random.Random(base_seed)
            for k, q in enumerate(questions):
                tasks.append(asyncio.create_task(one(k, q)))
                await asyncio.sleep(rng.expovariate(arrival_rate))
        else:
            sem = asyncio.Semaphore(max(1, concurrency or 1))

            async def guarded(k, q):
                async with sem:
                    return await one(k, q)

            tasks = [asyncio.create_task(guarded(k, q)) for k, q in enumerate(questions)]
        await asyncio.gather(*tasks)
    except BaseException:
        # A failed quorum must not leave other jobs issuing calls into the next run.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    jobs.sort(key=lambda j: j.job_id)
    return jobs, calls
