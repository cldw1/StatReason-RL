"""Paired GSM8K prompt experiment. The published pilot judge is the only scorer."""
from collections import Counter
from statistics import mean

import numpy as np

from src.evaluation.answer_diagnostics import _latex_scalar
from src.rewards.numeric import NumericParseError, verify_completion
from src.rewards.reference_math import verify_boxed_completion
from src.third_party.datawhale_dapo import extract_last_boxed


INSTRUCTION = (
    "\n\nSolve the problem step by step. Finish with exactly one final line of the form "
    r"\boxed{number}. Put only the numerical answer inside the box. "
    "Write any explanation and units before that line. Stop after the closing brace."
)


def explicit_prompt(tokenizer, record, limit):
    messages = [{"role": "user", "content": record["question"].strip() + INSTRUCTION}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    if len(tokenizer.encode(text, add_special_tokens=False)) > limit:
        raise ValueError(f"Prompt exceeds limit for {record['id']}")
    return text


def grade(text, record, truncated):
    v = verify_boxed_completion(text, record, truncated=truncated)
    nonterminal_match = False
    if v.reason == "nonterminal_or_incomplete_boxed_answer":
        candidate = extract_last_boxed(text)
        if candidate is not None:
            try:
                scalar = _latex_scalar(candidate)
            except NumericParseError:
                pass
            else:
                nonterminal_match = verify_completion("FINAL_ANSWER: " + scalar, record).strict_correct
    return dict(correct=v.strict_correct, format_valid=v.format_valid, reason=v.reason,
                nonterminal_match=nonterminal_match, truncated=truncated)


def summarize(rows, draws):
    if not rows or len({r["id"] for r in rows}) != len(rows) or any(len(r["samples"]) != draws for r in rows):
        raise ValueError("Expected one complete group per distinct question")
    groups = [r["samples"] for r in rows]
    samples = [s for group in groups for s in group]
    return dict(questions=len(rows), draws=len(samples), correct=sum(s["correct"] for s in samples),
                sample_accuracy=mean(s["correct"] for s in samples),
                format_valid=sum(s["format_valid"] for s in samples),
                nonterminal_matches=sum(s["nonterminal_match"] for s in samples),
                truncated=sum(s["truncated"] for s in samples),
                mixed_correctness_groups=sum(len({s["correct"] for s in group}) > 1 for group in groups),
                generated_tokens=sum(s["tokens"] for s in samples),
                reasons=dict(Counter(s["reason"] for s in samples)))


def paired_accuracy(control, candidate, seed):
    if not control or [r["id"] for r in control] != [r["id"] for r in candidate]:
        raise ValueError("Paired question IDs must match")
    def rate(row):
        return mean(s["correct"] for s in row["samples"])
    diff = np.array([rate(b) - rate(a) for a, b in zip(control, candidate, strict=True)])
    boot = np.random.default_rng(seed).choice(diff, size=(10000, len(diff))).mean(axis=1)
    return dict(delta_pp=float(100 * diff.mean()), question_bootstrap95_pp=(100 * np.quantile(boot, [.025, .975])).tolist(),
                questions_improved=int((diff > 0).sum()), questions_worse=int((diff < 0).sum()))
