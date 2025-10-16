# Copyright Sierra

import argparse
import os
from typing import Any, List
from tau_bench.types import RunConfig
from tau_bench.run import run
from litellm import provider_list
from tau_bench.envs.user import UserStrategy


def _get_env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def parse_args() -> RunConfig:
    default_model = _get_env("TAU_BENCH_MODEL")
    default_model_provider = _get_env("TAU_BENCH_MODEL_PROVIDER")
    default_user_model = _get_env("TAU_BENCH_USER_MODEL")
    default_user_model_provider = _get_env("TAU_BENCH_USER_MODEL_PROVIDER")
    default_summary_model = _get_env("TAU_BENCH_SUMMARY_MODEL")
    default_summary_model_provider = _get_env("TAU_BENCH_SUMMARY_MODEL_PROVIDER")
    default_summary_effort = _get_env("TAU_BENCH_SUMMARY_EFFORT")

    parser = argparse.ArgumentParser()
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument(
        "--env", type=str, choices=["retail", "airline"], default="retail"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=default_model,
        help="The model to use for the agent",
    )
    parser.add_argument(
        "--model-provider",
        type=str,
        choices=provider_list,
        default=default_model_provider,
        help="The model provider for the agent",
    )
    parser.add_argument(
        "--user-model",
        type=str,
        default=default_user_model or "gpt-4o",
        help="The model to use for the user simulator",
    )
    parser.add_argument(
        "--user-temperature",
        type=float,
        default=float(_get_env("TAU_BENCH_USER_TEMPERATURE") or 0.0),
        help="Sampling temperature for the user simulator",
    )
    parser.add_argument(
        "--summary-model",
        type=str,
        default=default_summary_model or "gpt-5-mini-2025-08-07",
        help="The model to use for intermediate summaries",
    )
    parser.add_argument(
        "--summary-model-provider",
        type=str,
        choices=provider_list,
        default=default_summary_model_provider,
        help="The model provider for intermediate summaries (defaults to --model-provider)",
    )
    parser.add_argument(
        "--summary-effort",
        type=str,
        default=default_summary_effort or "medium",
        choices=["low", "medium", "high"],
        help="Reasoning effort setting for summary calls",
    )
    parser.add_argument(
        "--user-model-provider",
        type=str,
        choices=provider_list,
        default=default_user_model_provider,
        help="The model provider for the user simulator",
    )
    parser.add_argument(
        "--agent-strategy",
        type=str,
        default="tool-calling",
        choices=["tool-calling", "act", "react", "few-shot"],
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(_get_env("TAU_BENCH_TEMPERATURE") or 0.0),
        help="The sampling temperature for the action model",
    )
    parser.add_argument(
        "--task-split",
        type=str,
        default="test",
        choices=["train", "test", "dev"],
        help="The split of tasks to run (only applies to the retail domain for now",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=-1, help="Run all tasks if -1")
    parser.add_argument("--task-ids", type=int, nargs="+", help="(Optional) run only the tasks with the given IDs")
    parser.add_argument("--log-dir", type=str, default="results")
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=1,
        help="Number of tasks to run in parallel",
    )
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--shuffle", type=int, default=0)
    parser.add_argument("--user-strategy", type=str, default="llm", choices=[item.value for item in UserStrategy])
    parser.add_argument("--few-shot-displays-path", type=str, help="Path to a jsonlines file containing few shot displays")
    args = parser.parse_args()

    missing_flags = []
    if args.model is None:
        missing_flags.append("--model or TAU_BENCH_MODEL")
    if args.model_provider is None:
        missing_flags.append("--model-provider or TAU_BENCH_MODEL_PROVIDER")
    resolved_user_model_provider = args.user_model_provider or args.model_provider
    if resolved_user_model_provider is None:
        missing_flags.append("--user-model-provider or TAU_BENCH_USER_MODEL_PROVIDER")
    if missing_flags:
        formatted = ", ".join(missing_flags)
        raise ValueError(f"Missing required configuration: {formatted}")

    args.user_model_provider = resolved_user_model_provider

    print(args)
    return RunConfig(
        model_provider=args.model_provider,
        user_model_provider=args.user_model_provider,
        model=args.model,
        user_model=args.user_model,
        user_temperature=args.user_temperature,
        summary_model=args.summary_model,
        summary_model_provider=args.summary_model_provider or args.model_provider,
        summary_effort=args.summary_effort,
        num_trials=args.num_trials,
        env=args.env,
        agent_strategy=args.agent_strategy,
        temperature=args.temperature,
        task_split=args.task_split,
        start_index=args.start_index,
        end_index=args.end_index,
        task_ids=args.task_ids,
        log_dir=args.log_dir,
        max_concurrency=args.max_concurrency,
        seed=args.seed,
        shuffle=args.shuffle,
        user_strategy=args.user_strategy,
        few_shot_displays_path=args.few_shot_displays_path,
    )


def main():
    config = parse_args()
    run(config)


if __name__ == "__main__":
    main()
MEMORY_TOKEN_LIMIT = int(os.getenv("TAU_BENCH_MEMORY_TOKEN_LIMIT", "18000"))


def _memory_token_count(memory_items: list[str]) -> int:
    if not memory_items:
        return 0
    return approx_num_tokens("\n\n".join(memory_items))


def _summarize_memory_block(memories: list[str], config: RunConfig) -> str:
    provider = config.summary_model_provider or config.model_provider
    if provider is None:
        raise ValueError("No summary provider available for memory compression")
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
    content = "\n\n".join(memories)
    kwargs: dict[str, Any] = {}
    if config.summary_effort:
        kwargs["reasoning"] = {"effort": config.summary_effort}
    res = completion(
        model=config.summary_model,
        custom_llm_provider=provider,
        messages=[
            {"role": "system", "content": "You summarise agent memory items for future tasks."},
            {
                "role": "user",
                "content": f"{instructions}\n\n# Existing Memory Items\n{content}",
            },
        ],
        **kwargs,
    )
    return res.choices[0].message.content.strip()


def _compress_memories_if_needed(memories_snapshot: list[str], config: RunConfig) -> list[str]:
    if _memory_token_count(memories_snapshot) <= MEMORY_TOKEN_LIMIT:
        return memories_snapshot
    if len(memories_snapshot) <= 1:
        return memories_snapshot
    latest = memories_snapshot[-1]
    earlier = memories_snapshot[:-1]
    try:
        compressed = _summarize_memory_block(earlier, config)
    except Exception as err:
        print(f"[Memory compression ERROR] {err}")
        return [latest]
    if not compressed:
        return [latest]
    new_memories = [compressed, latest]
    if _memory_token_count(new_memories) > MEMORY_TOKEN_LIMIT:
        return [latest]
    return new_memories
