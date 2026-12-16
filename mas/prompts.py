"""Prompt templates.

GSM8K debate prompts follow the original multi-agent debate code
(composable-models/llm_multiagent_debate, gsm/gen_gsm.py). The MoA aggregation
prompt follows togethercomputer/MoA (utils.inject_references_to_messages).
MMLU-Pro prompts ask for brief answers so that the workload is prefill-heavy.
"""
from __future__ import annotations

from .data import Question

LETTERS = "ABCDEFGHIJ"

# ------------------------------------------------------------------ question
GSM_QUESTION = ("Can you solve the following math problem? {question} Explain your reasoning. "
                "Your final answer should be a single numerical number, in the form \\boxed{{answer}}, "
                "at the end of your response. ")

MC_QUESTION = ("Answer the following multiple-choice question about {category}. Think briefly "
               "(at most three sentences), then end your response with \"The answer is (X)\" where X "
               "is the letter of the correct option.\n\nQuestion: {question}\nOptions:\n{options}")


def question_prompt(q: Question) -> str:
    if q.dataset == "gsm8k":
        return GSM_QUESTION.format(question=q.question)
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(q.options or []))
    return MC_QUESTION.format(category=q.category, question=q.question, options=opts)


# --------------------------------------------- baseline debate layout (Du et al.)
def _closing(q: Question) -> str:
    if q.dataset == "gsm8k":
        return ("\n\n Using the solutions from other agents as additional information, can you provide "
                "your answer to the math problem? \n The original math problem is {question}. Your final "
                "answer should be a single numerical number, in the form \\boxed{{answer}}, at the end of "
                "your response.").format(question=q.question)
    return ("\n\n Using the answers from other agents as additional information, can you provide your "
            "answer to the question? Think briefly (at most three sentences), then end your response with "
            "\"The answer is (X)\".")


def debate_message(q: Question, peer_answers: list[str]) -> str:
    """User turn appended to an agent's own conversation (original MAD layout)."""
    if q.dataset == "gsm8k":
        head, item = "These are the solutions to the problem from other agents: ", "\n\n One agent solution: ```{}```"
    else:
        head, item = "These are the answers to the question from other agents: ", "\n\n One agent answer: ```{}```"
    return head + "".join(item.format(a) for a in peer_answers) + _closing(q)


# ------------------------------------------- cache-aware debate layout (T2)
def shared_round_block(q: Question, round_idx: int, answers: list[str]) -> str:
    """All answers of one finished round, in fixed agent order. Identical for every agent."""
    noun = "solution" if q.dataset == "gsm8k" else "answer"
    parts = [f"Round {round_idx + 1} {noun}s from all agents:"]
    for i, a in enumerate(answers):
        parts.append(f"\n\n Agent {i + 1} {noun}: ```{a}```")
    return "".join(parts)


def shared_suffix(q: Question, agent_idx: int) -> str:
    """Agent-specific instruction placed last so that everything before it is a shared prefix."""
    noun = "solution" if q.dataset == "gsm8k" else "answer"
    return (f"You are Agent {agent_idx + 1}. Your own previous {noun}s are the ones labeled Agent "
            f"{agent_idx + 1} above; the others come from other agents." + _closing(q))


def revision_suffix(q: Question, agent_idx: int, round_idx: int, concise: bool = False) -> str:
    """Keep the revision instruction in the agent-specific final message."""
    noun = "solution" if q.dataset == "gsm8k" else "answer"
    agent = agent_idx + 1
    suffix = (
        f"You are Agent {agent}. In Round {round_idx}, the {noun} labeled Agent {agent} "
        f"is your own previous {noun}. Review it against the other agents' {noun}s. "
        "Revise errors and retain reasoning that is already correct. "
        "Return a complete final answer that can be graded independently."
    )
    if concise:
        suffix += " Be concise: avoid repeating reasoning that is unnecessary for the final answer."
    return suffix + _closing(q)


# --------------------------------------------------------------- MoA
MOA_SYSTEM = ("You have been provided with a set of responses from various open-source models to the latest "
              "user query. Your task is to synthesize these responses into a single, high-quality response. "
              "It is crucial to critically evaluate the information provided in these responses, recognizing "
              "that some of it may be biased or incorrect. Your response should not simply replicate the given "
              "answers but should offer a refined, accurate, and comprehensive reply to the instruction. Ensure "
              "your response is well-structured, coherent, and adheres to the highest standards of accuracy "
              "and reliability.\n\nResponses from models:")


def moa_system(refs: list[str]) -> str:
    return MOA_SYSTEM + "".join(f"\n{i + 1}. {r}" for i, r in enumerate(refs))
