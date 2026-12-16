#!/usr/bin/env python
"""Inspect exact shared token prefixes for real debate prompts without a GPU."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mas.data import Question
from mas.topologies import SHARED_LAYOUTS, build_topology

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def common_prefix_length(sequences):
    """Number of identical initial token IDs across every sequence."""
    for index, column in enumerate(zip(*sequences)):
        if any(token != column[0] for token in column[1:]):
            return index
    return min(map(len, sequences))


def inspect(tokenizer, q, n_agents=6, rounds=3):
    rows = []
    # Controlled prior outputs isolate the prompt layout from sampling variation.
    outputs = {(r, a): f"Round {r + 1}, agent {a + 1}: candidate answer with reasoning."
               for r in range(rounds) for a in range(n_agents)}
    for r in range(1, rounds):
        prefixes = {}
        for layout in ("baseline", *SHARED_LAYOUTS):
            topo = build_topology("dense_mad", n_agents, rounds, layout)
            messages = [topo.messages(q, node, outputs) for node in topo.nodes(q)
                        if node.round == r]
            if layout in SHARED_LAYOUTS:
                assert all(m[:-1] == messages[0][:-1] for m in messages)
            # Match the chat-completions prompt format, including generation marker.
            tokens = [tokenizer.apply_chat_template(m, tokenize=True,
                       add_generation_prompt=True, return_dict=False) for m in messages]
            prefix = common_prefix_length(tokens)
            prefixes[layout] = tokens[0][:prefix]
            rows.append({"dataset": q.dataset, "round": r + 1, "layout": layout,
                         "common_prefix_tokens": prefix,
                         "min_prompt_tokens": min(map(len, tokens)),
                         "max_prompt_tokens": max(map(len, tokens))})
        for layout in SHARED_LAYOUTS[1:]:
            if prefixes[layout][:len(prefixes["shared"])] != prefixes["shared"]:
                raise ValueError(f"{q.dataset} round {r + 1}: {layout} changed shared prefix")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default=MODEL, help="HF repository or local snapshot")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/tables/module_c/prefix_check.csv"))
    args = parser.parse_args()
    from transformers import AutoTokenizer
    kwargs = {"local_files_only": args.local_files_only}
    if args.tokenizer == MODEL:
        kwargs["revision"] = REVISION
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, **kwargs)
    questions = [
        Question("example-math", "gsm8k", "What is 12 plus 18?", "30"),
        Question("example-mc", "mmlu_pro", "Which number is even?", "B",
                 options=["3", "4", "5"], category="math"),
    ]
    rows = [row for q in questions for row in inspect(tokenizer, q)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} comparisons to {args.out}")


if __name__ == "__main__":
    main()
