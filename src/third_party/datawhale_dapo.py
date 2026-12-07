"""Extracted unchanged from Datawhale Agentic RL Lab (Apache-2.0).

Revision: 75fbe27f94593501bff5dbd4dd99998fc8e4d3b1.
Sources: experiments/dapo/reward.py and experiments/dapo/rollout.py.
Only prompt building, boxed extraction and overlong penalty are included.
Local strict scalar validation wraps these functions outside this module.
License: THIRD_PARTY_LICENSES/datawhale-agentic-rl-lab.txt
"""
from __future__ import annotations
from typing import Any

QUESTION_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)

def build_prompt_tokens(
    tokenizer: Any,
    question: str,
    *,
    max_prompt_tokens: int,
) -> list[int]:
    """用模型 chat template 构造单轮数学题 prompt。"""
    content = question.strip() + QUESTION_SUFFIX
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    tokens = list(tokenizer.encode(prompt, add_special_tokens=False))
    if not tokens:
        raise ValueError("prompt tokens are empty")
    if len(tokens) > max_prompt_tokens:
        raise ValueError(
            f"prompt has {len(tokens)} tokens, exceeding {max_prompt_tokens}"
        )
    return tokens

def extract_last_boxed(text: str) -> str | None:
    """从末尾向前找到最后一个完整的 ``\\boxed{...}``，支持嵌套括号。"""
    end = len(text)
    while True:
        marker = text.rfind("\\boxed", 0, end)
        if marker < 0:
            return None
        left = text.find("{", marker)
        if left < 0:
            end = marker
            continue
        depth = 0
        for position in range(left, len(text)):
            if text[position] == "{":
                depth += 1
            elif text[position] == "}":
                depth -= 1
                if depth == 0:
                    return text[left + 1 : position].strip()
        end = marker

def soft_overlong_penalty(
    completion_tokens: int,
    *,
    max_tokens: int,
    overlong_cache: int,
) -> float:
    """按 DAPO 的分段线性规则返回 ``[-1, 0]`` 长度惩罚。"""
    if completion_tokens < 0:
        raise ValueError("completion_tokens must be >= 0")
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    if not 1 <= overlong_cache <= max_tokens:
        raise ValueError("overlong_cache must be in [1, max_tokens]")

    penalty_start = max_tokens - overlong_cache
    if completion_tokens <= penalty_start:
        return 0.0
    if completion_tokens <= max_tokens:
        return -(completion_tokens - penalty_start) / overlong_cache
    return -1.0
