"""CPU regression checks for the T2 revision layouts."""
import csv
from fnmatch import fnmatchcase
from pathlib import Path
import unittest

import yaml

from mas.data import Question
from mas.topologies import SHARED_LAYOUTS, build_topology
from scripts.prefix_check import common_prefix_length, inspect


class CharacterTokenizer:
    """Deterministic stand-in for structural regression tests only."""
    def apply_chat_template(self, messages, **kwargs):
        return list("\n".join(m["role"] + ":" + m["content"] for m in messages))


class TestCLayouts(unittest.TestCase):
    def test_shared_content_and_explicit_ownership(self):
        q = Question("test", "gsm8k", "2 + 2?", "4")
        history = {(r, a): f"Answer {r}/{a}" for r in range(3) for a in range(6)}
        base = build_topology("dense_mad", 6, 3, "shared")
        for layout in SHARED_LAYOUTS[1:]:
            variant = build_topology("dense_mad", 6, 3, layout)
            for node in variant.nodes(q):
                old = base.messages(q, node, history)
                new = variant.messages(q, node, history)
                if node.round == 0:
                    self.assertEqual(old, new)
                else:
                    self.assertEqual(old[:-1], new[:-1])
                    self.assertIn(f"Round {node.round}", new[-1]["content"])
                    self.assertIn(f"Agent {node.agent + 1}", new[-1]["content"])
                    self.assertIn("Revise errors", new[-1]["content"])
                    self.assertEqual("Be concise" in new[-1]["content"],
                                     layout == "shared_revision_concise")

    def test_sparse_configuration_errors(self):
        for kwargs in ({"layout": "shared"}, {"routing": "typo"}, {"degree": 3}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_topology("sparse_mad", 6, 3, **kwargs)

    def test_routing(self):
        q = Question("test", "gsm8k", "2 + 2?", "4")
        ring = build_topology("sparse_mad", 6, 3, routing="ring")
        random = build_topology("sparse_mad", 6, 3, routing="random")
        self.assertEqual(ring.peers(q, 0, 1), [1, 5])
        self.assertNotEqual(ring.nodes(q), random.nodes(q))
        for r in (1, 2):
            for i in range(6):
                peers = random.peers(q, i, r)
                self.assertEqual(peers, random.peers(q, i, r))
                self.assertEqual(len(set(peers)), 2)
                self.assertNotIn(i, peers)

    def test_followup_manifest(self):
        from scripts.run_suite import DEFAULTS, workload_name
        configs = Path(__file__).resolve().parents[1] / "configs"
        runs = set()
        for suite in ("final_c2_layouts", "final_c3_routing"):
            spec = yaml.safe_load((configs / f"{suite}.yaml").read_text())
            for workload in spec["workloads"]:
                for seed in range(3):
                    w = DEFAULTS | spec["defaults"] | workload | {"seed": seed}
                    runs.add(f"results/runs/{suite}/{spec['engines'][0]['tag']}/{workload_name(w)}")
        self.assertEqual(len(runs), 30)
        covered = set()
        with (configs / "module_c_followup.csv").open() as handle:
            for row in csv.DictReader(handle):
                arms = [{run for run in runs if fnmatchcase(run, row[key])}
                        for key in ("baseline", "variant")]
                self.assertEqual([len(a) for a in arms], [3, 3])
                self.assertTrue(arms[0].isdisjoint(arms[1]))
                covered.update(*arms)
        self.assertEqual(covered, {run for run in runs if "-C32-q300-" in run})

    def test_prefix_algorithm(self):
        self.assertEqual(common_prefix_length([[1, 2, 3], [1, 2, 4], [1, 2]]), 2)
        self.assertEqual(common_prefix_length([[1], [2]]), 0)
        q = Question("test", "mmlu_pro", "Which is even?", "B",
                     ["3", "4"], "math")
        self.assertEqual(len(inspect(CharacterTokenizer(), q)), 8)


if __name__ == "__main__":
    unittest.main()
