# Copyright Sierra

import argparse
import os
from typing import List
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


def _get_bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", ""}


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
        "--repeat-per-task",
        action="store_true",
        help="Run each task num-trials times consecutively before moving to the next task",
    )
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
    default_memory_enabled = _get_bool_env("TAU_BENCH_ENABLE_MEMORY_SUMMARIES", False)
    parser.add_argument(
        "--enable-memory-summaries",
        dest="enable_memory_summaries",
        action="store_true",
        default=default_memory_enabled,
        help="Persist successful task summaries as memory for later tasks",
    )
    parser.add_argument(
        "--disable-memory-summaries",
        dest="enable_memory_summaries",
        action="store_false",
        help="Disable memory summaries (no prior lessons injected)",
    )
    default_task_summary_enabled = _get_bool_env(
        "TAU_BENCH_ENABLE_TASK_SUMMARIES", True
    )
    parser.add_argument(
        "--enable-task-summaries",
        dest="enable_task_summaries",
        action="store_true",
        default=default_task_summary_enabled,
        help="Generate per-task summaries",  # keep results annotations
    )
    parser.add_argument(
        "--disable-task-summaries",
        dest="enable_task_summaries",
        action="store_false",
        help="Skip per-task summaries",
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
        enable_memory_summaries=args.enable_memory_summaries,
        enable_task_summaries=args.enable_task_summaries,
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
        repeat_per_task=args.repeat_per_task,
    )


def main():
    config = parse_args()
    run(config)


if __name__ == "__main__":
    main()
