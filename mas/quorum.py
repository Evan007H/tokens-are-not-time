"""First-k-completed proposal selection for two-layer mixture of agents."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace

from .client import CallRecord
from .topologies import Node


def validate_quorum(topology: str, n_agents: int, rounds: int, dispatch: str,
                    quorum_k: int | None) -> None:
    if dispatch != "quorum":
        if quorum_k is not None:
            raise ValueError("quorum_k requires dispatch=quorum")
        return
    if topology != "moa" or rounds != 2:
        raise ValueError("quorum dispatch requires two-layer MoA (proposers and one aggregator)")
    if type(quorum_k) is not int or not 1 <= quorum_k <= n_agents:
        raise ValueError("quorum_k must be an integer between 1 and n_agents")


async def run_moa_quorum(nodes: Sequence[Node], k: int,
                         call: Callable[[Node], Awaitable[CallRecord]]) -> float:
    """Return the answer timestamp; drain all submitted proposals before releasing the job slot."""
    *proposers, aggregator = nodes
    pending = [asyncio.create_task(call(node)) for node in proposers]
    selected = []
    try:
        for completed in asyncio.as_completed(pending):
            record = await completed
            if record.error is None:
                selected.append((record.round, record.agent))
                if len(selected) == k:
                    break
        if len(selected) < k:
            raise RuntimeError(f"MoA quorum requires {k} successful proposals, got {len(selected)}")

        # Completion order decides membership. Keep the normal MoA prompt order within that set.
        deps = sorted(selected)
        answer = await call(replace(aggregator, deps=deps))
        answer.quorum_sources = [agent for _, agent in deps]
        await asyncio.gather(*pending)
        return answer.t_end
    except BaseException:
        # Also clean up on caller cancellation, which does not inherit from Exception.
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        raise
