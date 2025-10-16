from __future__ import annotations

import os
from typing import List, Optional, Any


try:
    from tau_bench.model_utils.model.utils import approx_num_tokens
except Exception:  # pragma: no cover - fallback when utils unavailable
    approx_num_tokens = None

from litellm import completion


def count_tokens(text: str) -> int:
    if approx_num_tokens is not None:
        return approx_num_tokens(text)
    return len(text.split())


def _should_use_reasoning() -> bool:
    env_value = os.getenv("TAU_BENCH_SUMMARY_USE_REASONING", "1").strip().lower()
    return env_value not in {"0", "false", "no", ""}


def _format_memories(memories: List[str]) -> str:
    return "\n\n".join(memories)


def compress_memories(
    memories: List[str],
    latest_memory: Optional[str],
    model: str,
    provider: str,
    reasoning_effort: Optional[str],
) -> List[str]:
    if not memories:
        return [latest_memory] if latest_memory else []
    instructions = (
        "You are condensing prior agent memory items so that future tasks still benefit "
        "from the lessons learned.\n"
        "Combine the provided memory items into at most 3 new memory items.\n"
        "Keep the Markdown format exactly as:\n"
        "# Memory Item i\n"
        "## Title: ...\n"
        "## Description: ...\n"
        "## Content: ...\n"
        "Focus on generalisable insights, avoid specific IDs or string literals."
    )
    content = _format_memories(memories)
    user_content = f"{instructions}\n\n# Existing Memory Items\n{content}"
    kwargs: dict[str, Any] = {}
    if reasoning_effort and _should_use_reasoning():
        kwargs["reasoning"] = {"effort": reasoning_effort}
    res = completion(
        model=model,
        custom_llm_provider=provider,
        messages=[
            {
                "role": "system",
                "content": "You summarise agent memory items for future tasks.",
            },
            {"role": "user", "content": user_content},
        ],
        **kwargs,
    )
    compressed = res.choices[0].message.content.strip()
    result: List[str] = []
    if compressed:
        result.append(compressed)
    if latest_memory:
        result.append(latest_memory)
    return result
