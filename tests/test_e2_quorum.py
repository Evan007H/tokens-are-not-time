"""CPU checks for MoA quorum, run with python -m unittest discover -s tests."""
import asyncio
import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mas.client import CallRecord
from mas.data import Question
from mas.driver import run_job, run_workload
from mas.prompts import moa_system
from mas.summarize import summarize
from mas.topologies import build_topology
from scripts.run_suite import DEFAULTS, workload_name


QUESTION = Question("gsm8k-test", "gsm8k", "What is 1 + 1?", "2")


class ControlledClient:
    """Each proposer returns only when the test releases its agent id."""

    def __init__(self, now, failures=()):
        self.now = now
        self.failures = set(failures)
        self.release = [asyncio.Event() for _ in range(6)]
        self.returned = [asyncio.Event() for _ in range(6)]
        self.aggregated = asyncio.Event()
        self.requests = {}

    async def chat(self, messages, seed, meta):
        role, agent = meta['role'], meta['agent']
        self.requests[(role, agent)] = (messages, seed)
        start = self.now()
        if role == 'proposer':
            await self.release[agent].wait()
            text = f'proposal {agent}'
            error = 'simulated HTTP failure' if agent in self.failures else None
            self.returned[agent].set()
        else:
            text, error = r'\boxed{2}', None
            self.aggregated.set()
        return CallRecord(job_id=meta['job_id'], qid=meta['qid'], role=role, agent=agent,
                          round=meta['round'], seed=seed, t_submit=start, t_first=self.now(),
                          t_end=self.now(), prompt_tokens=8, completion_tokens=2, cached_tokens=0,
                          finish_reason='stop', n_chunks=1, text=text, error=error)

    async def finish(self, agent):
        self.release[agent].set()
        await asyncio.wait_for(self.returned[agent].wait(), timeout=2)


class QuorumTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = itertools.count(1).__next__
        self.enterContext(patch('mas.driver.time', SimpleNamespace(time=self.now)))
        self.moa = build_topology('moa', 6, 2)

    async def test_first_successes_start_aggregation_and_stragglers_are_charged(self):
        # Agent 3 fails first. Agent 0 remains busy after the final answer is delivered.
        client = ControlledClient(self.now, failures=[3])
        calls = []
        job_task = asyncio.create_task(run_job(client, self.moa, QUESTION, 'job-0', 'quorum',
                                                42, calls, quorum_k=4))
        for agent in (3, 5, 2, 4):
            await client.finish(agent)
        self.assertFalse(client.aggregated.is_set())
        await client.finish(1)
        await asyncio.wait_for(client.aggregated.wait(), timeout=2)
        self.assertFalse(job_task.done())
        await client.finish(0)
        job = await asyncio.wait_for(job_task, timeout=2)

        selected = [1, 2, 4, 5]
        messages, _ = client.requests['aggregator', 0]
        self.assertEqual(messages[0]['content'], moa_system([f'proposal {i}' for i in selected]))
        aggregator = next(c for c in calls if c.role == 'aggregator')
        self.assertEqual(aggregator.row()['quorum_sources'], selected)
        straggler = next(c for c in calls if c.role == 'proposer' and c.agent == 0)
        self.assertLess(job.t_end, straggler.t_end)
        self.assertGreaterEqual(job.t_end, aggregator.t_end)
        self.assertEqual((job.n_calls, job.n_errors, job.correct), (7, 1, True))

        summary = summarize({'dataset': 'gsm8k', 'dispatch': 'quorum', 'quorum_k': 4},
                            [job], calls, [], [], {}, {})
        self.assertGreaterEqual(summary['gpu_s_per_q'], straggler.t_end - job.t_start)
        self.assertEqual(summary['jct_mean_s'], job.jct)
        phase_total = sum(summary[f'phase_{phase}_s'] for phase in ('prefill', 'decode', 'idle'))
        self.assertAlmostEqual(phase_total, job.jct)

    async def test_five_successes_are_required_for_k5(self):
        client = ControlledClient(self.now)
        calls = []
        job_task = asyncio.create_task(run_job(client, self.moa, QUESTION, 'job-0', 'quorum',
                                                42, calls, quorum_k=5))
        for agent in (5, 4, 3, 2):
            await client.finish(agent)
        self.assertFalse(client.aggregated.is_set())
        await client.finish(1)
        await asyncio.wait_for(client.aggregated.wait(), timeout=2)
        await client.finish(0)
        await asyncio.wait_for(job_task, timeout=2)
        self.assertEqual(next(c for c in calls if c.role == 'aggregator').quorum_sources,
                         [1, 2, 3, 4, 5])

    async def test_closed_loop_slot_held_until_unused_calls_finish(self):
        second = Question('gsm8k-other', 'gsm8k', 'What is 0 + 2?', '2')
        clients = {q.qid: ControlledClient(self.now) for q in (QUESTION, second)}

        class PerQuestionClient:
            async def chat(self, messages, seed, meta):
                return await clients[meta['qid']].chat(messages, seed, meta)

        workload = asyncio.create_task(run_workload(PerQuestionClient(), self.moa, [QUESTION, second],
                                                    'quorum', 42, concurrency=1, quorum_k=4))
        first = clients[QUESTION.qid]
        for i in range(4):
            await first.finish(i)
        await asyncio.wait_for(first.aggregated.wait(), timeout=2)
        self.assertFalse(clients[second.qid].requests)
        await first.finish(4)
        await first.finish(5)
        for gate in clients[second.qid].release:
            gate.set()
        jobs, calls = await asyncio.wait_for(workload, timeout=2)
        self.assertEqual([j.qid for j in jobs], [QUESTION.qid, second.qid])
        last_first_call = max(c.t_end for c in calls if c.qid == QUESTION.qid)
        first_second_call = min(c.t_submit for c in calls if c.qid == second.qid)
        self.assertGreaterEqual(first_second_call, last_first_call)

    async def test_full_quorum_matches_dag_prompts_and_seeds(self):
        runs = []
        for dispatch, options in [('dag', {}), ('quorum', {'quorum_k': 6})]:
            client = ControlledClient(self.now)
            calls = []
            task = asyncio.create_task(run_job(client, self.moa, QUESTION, 'job-0', dispatch,
                                               42, calls, **options))
            for agent in reversed(range(6)):
                await client.finish(agent)
            job = await asyncio.wait_for(task, timeout=2)
            if dispatch == 'dag':
                self.assertTrue(all('quorum_sources' not in c.row() for c in calls))
            runs.append((client.requests, job.pred, job.n_calls))
        self.assertEqual(runs[0], runs[1])

    async def test_failed_quorum_never_submits_partial_prompt(self):
        client = ControlledClient(self.now, failures=[1, 3, 4])
        for gate in client.release:
            gate.set()
        with self.assertRaises(RuntimeError):
            await asyncio.wait_for(run_job(client, self.moa, QUESTION, 'job-0', 'quorum',
                                           42, [], quorum_k=4), timeout=2)
        self.assertFalse(client.aggregated.is_set())

    async def test_cancelling_job_drains_its_proposer_tasks(self):
        waiting = set()
        all_started = asyncio.Event()

        class BlockingClient:
            async def chat(self, messages, seed, meta):
                agent = meta['agent']
                waiting.add(agent)
                if len(waiting) == 6:
                    all_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    waiting.remove(agent)

        task = asyncio.create_task(run_job(BlockingClient(), self.moa, QUESTION, 'job-0',
                                           'quorum', 42, [], quorum_k=4))
        await asyncio.wait_for(all_started.wait(), timeout=2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)
        self.assertFalse(waiting)

    async def test_invalid_threshold_rejected_before_any_request(self):
        for invalid in (None, 0, 7, 4.5, True):
            with self.subTest(invalid=invalid):
                client = ControlledClient(self.now)
                with self.assertRaises(ValueError):
                    await asyncio.wait_for(run_job(client, self.moa, QUESTION, 'job-0', 'quorum',
                                                   42, [], quorum_k=invalid), timeout=2)
                self.assertFalse(client.requests)

    async def test_unsupported_modes_rejected_before_any_request(self):
        for topology, dispatch in [(self.moa, 'dag'), (build_topology('moa', 6, 3), 'quorum'),
                                   (build_topology('sc', 6, 2), 'quorum')]:
            with self.subTest(topology=topology.name, rounds=topology.rounds, dispatch=dispatch):
                client = ControlledClient(self.now)
                with self.assertRaises(ValueError):
                    await asyncio.wait_for(run_job(client, topology, QUESTION, 'job-0', dispatch,
                                                   42, [], quorum_k=4), timeout=2)
                self.assertFalse(client.requests)

    def test_result_paths_distinguish_quorums_and_preserve_dag_name(self):
        base = dict(DEFAULTS, topology='moa', n_agents=6, rounds=2, dispatch='dag')
        dag_name = 'gsm8k-moa-N6R2-dag-baseline-C1-q30-s0'
        self.assertEqual(workload_name(base), dag_name)
        for k in (4, 5):
            self.assertEqual(workload_name(dict(base, dispatch='quorum', quorum_k=k)),
                             dag_name.replace('-dag-', '-quorum-') + f'-k{k}')


if __name__ == '__main__':
    unittest.main()
