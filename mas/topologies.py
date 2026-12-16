"""MAS topologies expressed as a DAG of LLM calls.

Each topology lists its call nodes in canonical order (round-major, agent-minor),
which is also the order of the original sequential MAD driver. A node's
dependencies are the calls whose outputs appear in its prompt.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

from . import prompts
from .data import Question, majority_vote, parse_answer

Key = tuple[int, int]  # (round or layer, agent)
SHARED_LAYOUTS = ("shared", "shared_revision", "shared_revision_concise")


@dataclass
class Node:
    round: int
    agent: int
    role: str
    deps: list[Key] = field(default_factory=list)

    @property
    def key(self) -> Key:
        return (self.round, self.agent)


def call_seed(base_seed: int, qid: str, key: Key) -> int:
    h = hashlib.sha256(f"{base_seed}|{qid}|{key[0]}|{key[1]}".encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


class Topology:
    name = "base"

    def __init__(self, n_agents: int, rounds: int):
        self.n = n_agents
        self.rounds = rounds

    def nodes(self, q: Question) -> list[Node]:
        raise NotImplementedError

    def messages(self, q: Question, node: Node, out: dict[Key, str]) -> list[dict]:
        raise NotImplementedError

    def final_outputs(self, q: Question, out: dict[Key, str]) -> list[str]:
        raise NotImplementedError

    def predict(self, q: Question, out: dict[Key, str]) -> str | None:
        return majority_vote([parse_answer(q.dataset, t) for t in self.final_outputs(q, out)])


class SelfConsistency(Topology):
    """N independent samples of the same prompt, majority vote, no communication."""
    name = "sc"

    def nodes(self, q):
        return [Node(0, i, "sampler") for i in range(self.n)]

    def messages(self, q, node, out):
        return [{"role": "user", "content": prompts.question_prompt(q)}]

    def final_outputs(self, q, out):
        return [out[(0, i)] for i in range(self.n)]


class Debate(Topology):
    """Multi-agent debate (Du et al.) with dense or sparse communication.

    layout="baseline": each agent keeps its own conversation and receives its peers'
        previous answers as a new user turn (original MAD code).
    layout="shared": cache-aware layout (T2). Shared content first (question, then
        every finished round's answers in fixed agent order); the agent-specific
        instruction comes last. Only meaningful for dense debate.
    The shared_revision and shared_revision_concise layouts keep this prefix
    and explicitly ask each agent to revise its own most recent answer.
    """

    def __init__(self, n_agents, rounds, sparse=False, degree=2, routing="ring", layout="baseline"):
        super().__init__(n_agents, rounds)
        self.sparse = sparse
        self.degree = degree
        self.routing = routing
        self.layout = layout
        self.name = "sparse_mad" if sparse else "dense_mad"
        if layout not in ("baseline", *SHARED_LAYOUTS):
            raise ValueError(f"unknown debate layout {layout}")
        if layout in SHARED_LAYOUTS and sparse:
            raise ValueError("shared layout needs every agent to see the same answers (dense debate)")
        if sparse and routing not in ("ring", "random"):
            raise ValueError(f"unknown sparse routing {routing}")
        if sparse and (degree < 1 or (routing == "ring" and degree % 2)):
            raise ValueError("sparse degree must be positive and a symmetric ring needs even degree")
        if sparse and degree >= n_agents - 1:
            raise ValueError("sparse debate needs degree < n_agents - 1")

    def peers(self, q: Question, i: int, r: int) -> list[int]:
        """Agents whose round r-1 answers agent i reads in round r."""
        others = [j for j in range(self.n) if j != i]
        if not self.sparse:
            return others
        if self.routing == "ring":
            half = self.degree // 2
            ps = [(i + d) % self.n for d in range(-half, half + 1) if d != 0]
            return sorted(set(ps))
        # distinct random peers, re-drawn every round, seeded per question
        rng = random.Random(f"{q.qid}|{r}|{i}")
        return sorted(rng.sample(others, self.degree))

    def nodes(self, q):
        out = []
        for r in range(self.rounds):
            for i in range(self.n):
                deps = [] if r == 0 else [(r - 1, i)] + [(r - 1, p) for p in self.peers(q, i, r)]
                out.append(Node(r, i, "debater", sorted(set(deps))))
        return out

    def messages(self, q, node, out):
        r, i = node.round, node.agent
        if self.layout in SHARED_LAYOUTS and r > 0:
            msgs = [{"role": "user", "content": prompts.question_prompt(q)}]
            for k in range(r):
                block = prompts.shared_round_block(q, k, [out[(k, j)] for j in range(self.n)])
                msgs.append({"role": "user", "content": block})
            if self.layout == "shared":
                suffix = prompts.shared_suffix(q, i)
            else:
                suffix = prompts.revision_suffix(q, i, r, concise=self.layout == "shared_revision_concise")
            msgs.append({"role": "user", "content": suffix})
            return msgs
        msgs = [{"role": "user", "content": prompts.question_prompt(q)}]
        for k in range(1, r + 1):
            msgs.append({"role": "assistant", "content": out[(k - 1, i)]})
            peer_answers = [out[(k - 1, p)] for p in self.peers(q, i, k)]
            msgs.append({"role": "user", "content": prompts.debate_message(q, peer_answers)})
        return msgs

    def final_outputs(self, q, out):
        return [out[(self.rounds - 1, i)] for i in range(self.n)]


class MixtureOfAgents(Topology):
    """MoA (Wang et al.): `rounds` layers; the last layer is a single aggregator."""
    name = "moa"

    def nodes(self, q):
        out = []
        for layer in range(self.rounds):
            width = 1 if layer == self.rounds - 1 else self.n
            deps = [] if layer == 0 else [(layer - 1, j) for j in range(self.n)]
            role = "proposer" if layer == 0 else ("aggregator" if width == 1 else "refiner")
            out += [Node(layer, i, role, list(deps)) for i in range(width)]
        return out

    def messages(self, q, node, out):
        user = {"role": "user", "content": prompts.question_prompt(q)}
        if node.round == 0:
            return [user]
        # The scheduler can narrow a quorum aggregator to the first k completed parents.
        refs = [out[key] for key in node.deps]
        return [{"role": "system", "content": prompts.moa_system(refs)}, user]

    def final_outputs(self, q, out):
        return [out[(self.rounds - 1, 0)]]


def build_topology(name: str, n_agents: int, rounds: int, layout: str = "baseline",
                   routing: str = "ring", degree: int = 2) -> Topology:
    if name == "sc":
        return SelfConsistency(n_agents, 1)
    if name == "dense_mad":
        return Debate(n_agents, rounds, sparse=False, layout=layout)
    if name == "sparse_mad":
        return Debate(n_agents, rounds, sparse=True, degree=degree, routing=routing, layout=layout)
    if name == "moa":
        return MixtureOfAgents(n_agents, rounds)
    raise ValueError(f"unknown topology {name}")
