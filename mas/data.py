"""Datasets, answer parsing, and grading.

Question subsets are drawn with a fixed shuffle seed so that a run with n=50 uses
the first 50 questions of the n=300 subset (nested subsets).
"""
from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass


@dataclass
class Question:
    qid: str
    dataset: str
    question: str
    gold: str
    options: list[str] | None = None
    category: str | None = None


# Pinned dataset snapshots (Hugging Face Hub revisions) for reproducibility.
DATASETS = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be",
                 "data/test-00000-of-00001.parquet"),
}


def _test_split(name: str):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    repo, rev, fname = DATASETS[name]
    path = hf_hub_download(repo, fname, repo_type="dataset", revision=rev)
    return pd.read_parquet(path).to_dict("records")


def load_questions(name: str, n: int, subset_seed: int = 0, offset: int = 0) -> list[Question]:
    """Return questions [offset, offset+n) of a seeded shuffle of the test split."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name}")
    rows = _test_split(name)
    order = list(range(len(rows)))
    random.Random(subset_seed).shuffle(order)
    out = []
    for i in order[offset:offset + n]:
        ex = rows[i]
        if name == "gsm8k":
            gold = norm_number(ex["answer"].split("####")[-1].strip())
            out.append(Question(f"gsm8k-{i}", "gsm8k", ex["question"].strip(), gold))
        else:
            out.append(Question(f"mmlupro-{ex['question_id']}", "mmlu_pro", ex["question"].strip(),
                                ex["answer"].strip().upper(), options=list(ex["options"]),
                                category=ex["category"]))
    return out


# ---------------------------------------------------------------- parsing
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def norm_number(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").strip()
    try:
        v = float(s)
    except ValueError:
        return None
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.6g}"


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, with balanced braces."""
    start = text.rfind("\\boxed")
    if start < 0:
        return None
    i = text.find("{", start)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None


def parse_gsm8k(text: str | None) -> str | None:
    if not text:
        return None
    boxed = last_boxed(text)
    if boxed is not None:
        cleaned = boxed.replace("{,}", ",").replace("\\!", "").replace("\\,", "")
        nums = _NUM.findall(cleaned)
        if nums:
            return norm_number(nums[-1])
    nums = _NUM.findall(text)
    return norm_number(nums[-1]) if nums else None


_MC_PATTERNS = [
    re.compile(r"answer is:?\s*\(?\s*\**\s*([A-J])\b", re.IGNORECASE),
    re.compile(r"\\boxed\{\s*\(?([A-J])\)?\s*\}"),
    re.compile(r"[Aa]nswer:\s*\(?\**([A-J])\b"),
]


def parse_mc(text: str | None) -> str | None:
    if not text:
        return None
    for pat in _MC_PATTERNS:
        m = pat.findall(text)
        if m:
            return m[-1].upper()
    return None


def parse_answer(dataset: str, text: str | None) -> str | None:
    return parse_gsm8k(text) if dataset == "gsm8k" else parse_mc(text)


def is_correct(dataset: str, pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    if dataset == "gsm8k":
        try:
            return abs(float(pred) - float(gold)) < 1e-6
        except ValueError:
            return False
    return pred == gold


def majority_vote(answers: list[str | None]) -> str | None:
    """Most frequent non-empty answer; ties go to the answer seen first (lowest agent id)."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    counts = Counter(valid)
    best = max(counts.values())
    for a in valid:
        if counts[a] == best:
            return a
    return None
