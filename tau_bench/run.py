# Copyright Sierra

import os
import json
import random
import traceback
from math import comb
import multiprocessing
from typing import List, Dict, Any
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from tau_bench.envs import get_env
from tau_bench.agents.base import Agent
from tau_bench.types import EnvRunResult, RunConfig
from litellm import provider_list
from tau_bench.envs.user import UserStrategy
from tau_bench.memory_utils import compress_memories, count_tokens

MEMORY_TOKEN_LIMIT = int(os.getenv("TAU_BENCH_MEMORY_TOKEN_LIMIT", "8000"))
ENABLE_MEMORY_COMPRESSION = os.getenv("TAU_BENCH_ENABLE_MEMORY_COMPRESSION", "0").strip().lower() not in {"0", "false", "no", ""}


def _memory_token_count(memory_items: List[str]) -> int:
    if not memory_items:
        return 0
    return count_tokens("\n\n".join(memory_items))


def run(config: RunConfig) -> List[EnvRunResult]:
    assert config.env in ["retail", "airline"], "Only retail and airline envs are supported"
    assert config.model_provider in provider_list, "Invalid model provider"
    assert config.user_model_provider in provider_list, "Invalid user model provider"
    assert config.agent_strategy in ["tool-calling", "act", "react", "few-shot"], "Invalid agent strategy"
    assert config.task_split in ["train", "test", "dev"], "Invalid task split"
    assert config.user_strategy in [item.value for item in UserStrategy], "Invalid user strategy"
    summary_provider = config.summary_model_provider or config.model_provider
    assert summary_provider in provider_list, "Invalid summary model provider"
    config.summary_model_provider = summary_provider

    random.seed(config.seed)
    time_str = datetime.now().strftime("%m%d%H%M%S")
    model_name = config.model.split("/")[-1] if config.model else "unknown-model"
    user_model_name = (
        config.user_model.split("/")[-1] if config.user_model else "unknown-user-model"
    )
    ckpt_path = (
        f"{config.log_dir}/{config.agent_strategy}-{model_name}-{config.temperature}"
        f"_range_{config.start_index}-{config.end_index}_user-{user_model_name}-"
        f"{config.user_strategy}_{time_str}.json"
    )
    if not os.path.exists(config.log_dir):
        os.makedirs(config.log_dir)

    print(f"Loading user with strategy: {config.user_strategy}")
    env = get_env(
        config.env,
        user_strategy=config.user_strategy,
        user_model=config.user_model,
        user_provider=config.user_model_provider,
        task_split=config.task_split,
        user_temperature=config.user_temperature,
    )
    agent = agent_factory(
        tools_info=env.tools_info,
        wiki=env.wiki,
        config=config,
    )
    end_index = (
        len(env.tasks) if config.end_index == -1 else min(config.end_index, len(env.tasks))
    )
    results: List[EnvRunResult] = []
    lock = multiprocessing.Lock()
    memories: List[str] = []
    if config.task_ids and len(config.task_ids) > 0:
        print(f"Running tasks {config.task_ids} (checkpoint path: {ckpt_path})")
    else:
        print(
            f"Running tasks {config.start_index} to {end_index} (checkpoint path: {ckpt_path})"
    )
    for i in range(config.num_trials):
        if config.task_ids and len(config.task_ids) > 0:
            idxs = config.task_ids
        else:
            idxs = list(range(config.start_index, end_index))
        if config.shuffle:
            random.shuffle(idxs)

        def _run(idx: int) -> EnvRunResult:
            with lock:
                current_memories = list(memories)
            isolated_env = get_env(
                config.env,
                user_strategy=config.user_strategy,
                user_model=config.user_model,
                task_split=config.task_split,
                user_provider=config.user_model_provider,
                task_index=idx,
                user_temperature=config.user_temperature,
            )

            print(f"Running task {idx}")
            solve_result = None
            try:
                solve_result = agent.solve(
                    env=isolated_env,
                    task_index=idx,
                    memories=current_memories,
                )
                result = EnvRunResult(
                    task_id=idx,
                    reward=solve_result.reward,
                    info=solve_result.info,
                    traj=solve_result.messages,
                    trial=i,
                )
            except Exception as e:
                result = EnvRunResult(
                    task_id=idx,
                    reward=0.0,
                    info={"error": str(e), "traceback": traceback.format_exc()},
                    traj=[],
                    trial=i,
                )
            print(
                "✅" if result.reward == 1 else "❌",
                f"task_id={idx}",
                result.info,
            )
            print("-----")
            info_dict = result.info if isinstance(result.info, dict) else None
            summaries = info_dict.get("summaries") if info_dict else None
            new_memory_items: List[str] = []
            if summaries:
                for summary_entry in summaries:
                    if (
                        isinstance(summary_entry, dict)
                        and summary_entry.get("type") == "task"
                        and isinstance(summary_entry.get("summary"), str)
                    ):
                        new_memory_items.append(summary_entry["summary"])
            compress_input: List[str] | None = None
            with lock:
                data = []
                if os.path.exists(ckpt_path):
                    with open(ckpt_path, "r") as f:
                        data = json.load(f)
                with open(ckpt_path, "w") as f:
                    json.dump(data + [result.model_dump()], f, indent=2)
                if new_memory_items:
                    memories.append(new_memory_items[-1])
                    if _memory_token_count(memories) > MEMORY_TOKEN_LIMIT:
                        compress_input = list(memories)
            if compress_input is not None:
                latest_memory = compress_input[-1] if compress_input else None
                earlier_memories = compress_input[:-1] if len(compress_input) > 1 else []
                compressed_memories: List[str]
                if ENABLE_MEMORY_COMPRESSION and earlier_memories:
                    provider = config.summary_model_provider or config.model_provider
                    if provider is None:
                        compressed_memories = [latest_memory] if latest_memory else []
                    else:
                        try:
                            compressed_memories = compress_memories(
                                memories=earlier_memories,
                                latest_memory=latest_memory,
                                model=config.summary_model,
                                provider=provider,
                                reasoning_effort=config.summary_effort,
                            )
                        except Exception as err:
                            print(f"[Memory compression ERROR] {err}")
                            compressed_memories = [latest_memory] if latest_memory else []
                else:
                    # compression disabled: keep only the latest memory to stay within limits
                    compressed_memories = [latest_memory] if latest_memory else []
                if _memory_token_count(compressed_memories) > MEMORY_TOKEN_LIMIT:
                    compressed_memories = [latest_memory] if latest_memory else []
                with lock:
                    memories[:] = [m for m in compressed_memories if m]
            return result

        with ThreadPoolExecutor(max_workers=config.max_concurrency) as executor:
            res = list(executor.map(_run, idxs))
            results.extend(res)

    display_metrics(results)

    with open(ckpt_path, "w") as f:
        json.dump([result.model_dump() for result in results], f, indent=2)
        print(f"\n📄 Results saved to {ckpt_path}\n")
    return results


def agent_factory(
    tools_info: List[Dict[str, Any]], wiki, config: RunConfig
) -> Agent:
    summarizer_kwargs = dict(
        summary_model=config.summary_model,
        summary_provider=config.summary_model_provider,
        summary_effort=config.summary_effort,
    )
    if config.agent_strategy == "tool-calling":
        # native tool calling
        from tau_bench.agents.tool_calling_agent import ToolCallingAgent

        return ToolCallingAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=config.model,
            provider=config.model_provider,
            temperature=config.temperature,
            **summarizer_kwargs,
        )
    elif config.agent_strategy == "act":
        # `act` from https://arxiv.org/abs/2210.03629
        from tau_bench.agents.chat_react_agent import ChatReActAgent

        return ChatReActAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=config.model,
            provider=config.model_provider,
            use_reasoning=False,
            temperature=config.temperature,
            **summarizer_kwargs,
        )
    elif config.agent_strategy == "react":
        # `react` from https://arxiv.org/abs/2210.03629
        from tau_bench.agents.chat_react_agent import ChatReActAgent

        return ChatReActAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=config.model,
            provider=config.model_provider,
            use_reasoning=True,
            temperature=config.temperature,
            **summarizer_kwargs,
        )
    elif config.agent_strategy == "few-shot":
        from tau_bench.agents.few_shot_agent import FewShotToolCallingAgent
        assert config.few_shot_displays_path is not None, "Few shot displays path is required for few-shot agent strategy"
        with open(config.few_shot_displays_path, "r") as f:
            few_shot_displays = [json.loads(line)["messages_display"] for line in f]

        return FewShotToolCallingAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=config.model,
            provider=config.model_provider,
            few_shot_displays=few_shot_displays,
            temperature=config.temperature,
            **summarizer_kwargs,
        )
    else:
        raise ValueError(f"Unknown agent strategy: {config.agent_strategy}")


def display_metrics(results: List[EnvRunResult]) -> None:
    def is_successful(reward: float) -> bool:
        return (1 - 1e-6) <= reward <= (1 + 1e-6)

    num_trials = len(set([r.trial for r in results]))
    rewards = [r.reward for r in results]
    avg_reward = sum(rewards) / len(rewards)
    # c from https://arxiv.org/pdf/2406.12045
    c_per_task_id: dict[int, int] = {}
    for result in results:
        if result.task_id not in c_per_task_id:
            c_per_task_id[result.task_id] = 1 if is_successful(result.reward) else 0
        else:
            c_per_task_id[result.task_id] += 1 if is_successful(result.reward) else 0
    pass_hat_ks: dict[int, float] = {}
    for k in range(1, num_trials + 1):
        sum_task_pass_hat_k = 0
        for c in c_per_task_id.values():
            sum_task_pass_hat_k += comb(c, k) / comb(num_trials, k)
        pass_hat_ks[k] = sum_task_pass_hat_k / len(c_per_task_id)
    print(f"🏆 Average reward: {avg_reward}")
    print("📈 Pass^k")
    for k, pass_hat_k in pass_hat_ks.items():
        print(f"  k={k}: {pass_hat_k}")
