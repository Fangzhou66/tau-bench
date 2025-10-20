# Copyright Sierra

import json
from litellm import completion
from typing import List, Optional, Dict, Any

from tau_bench.agents.base import Agent
from tau_bench.envs.base import Env
from tau_bench.model_utils.summarizer import ConversationSummarizer
from tau_bench.types import SolveResult, Action, RESPOND_ACTION_NAME


class ToolCallingAgent(Agent):
    def __init__(
        self,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        model: str,
        provider: str,
        temperature: float = 0.0,
        summary_model: str = "gpt-5-mini-2025-08-07",
        summary_provider: str = "openai",
        summary_effort: str = "medium",
        enable_summaries: bool = True,
    ):
        self.tools_info = tools_info
        self.wiki = wiki
        self.model = model
        self.provider = provider
        self.temperature = temperature
        self.summary_model = summary_model
        self.summary_provider = summary_provider
        self.summary_effort = summary_effort
        self.enable_summaries = enable_summaries

    def solve(
        self,
        env: Env,
        task_index: Optional[int] = None,
        max_num_steps: int = 30,
        memories: Optional[List[str]] = None,
        summaries_enabled: Optional[bool] = None,
    ) -> SolveResult:
        total_cost = 0.0
        env_reset_res = env.reset(task_index=task_index)
        obs = env_reset_res.observation
        info = env_reset_res.info.model_dump()
        task_instruction: Optional[str] = None
        if getattr(env_reset_res.info, "task", None) is not None:
            task_instruction = getattr(env_reset_res.info.task, "instruction", None)
        reward = 0.0
        memory_section = ""
        if memories:
            joined_memories = "\n\n".join(memories)
            memory_section = f"\n\n# Memory Items\n{joined_memories}"
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": f"{self.wiki}{memory_section}"},
            {"role": "user", "content": obs},
        ]
        use_summaries = self.enable_summaries if summaries_enabled is None else summaries_enabled
        summarizer: Optional[ConversationSummarizer] = None
        if use_summaries:
            summarizer = ConversationSummarizer(
                model=self.summary_model,
                provider=self.summary_provider,
                effort=self.summary_effort,
            )
        task_summary: Optional[str] = None
        summary_error: Optional[str] = None

        for _ in range(max_num_steps):
            res = completion(
                messages=messages,
                model=self.model,
                custom_llm_provider=self.provider,
                tools=self.tools_info,
                temperature=self.temperature,
            )
            next_message = res.choices[0].message.model_dump()
            total_cost += res._hidden_params.get("response_cost") or 0
            action = message_to_action(next_message)
            env_response = env.step(action)
            reward = env_response.reward
            info = {**info, **env_response.info.model_dump()}
            if action.name != RESPOND_ACTION_NAME:
                next_message["tool_calls"] = next_message["tool_calls"][:1]
                messages.extend(
                    [
                        next_message,
                        {
                            "role": "tool",
                            "tool_call_id": next_message["tool_calls"][0]["id"],
                            "name": next_message["tool_calls"][0]["function"]["name"],
                            "content": env_response.observation,
                        },
                    ]
                )
            else:
                messages.extend(
                    [
                        next_message,
                        {"role": "user", "content": env_response.observation},
                    ]
                )
            if env_response.done:
                break

        def _status_from_reward(value: float) -> str:
            return "success" if abs(value - 1.0) <= 1e-6 else "failure"

        status = _status_from_reward(reward)
        should_summarize = summarizer is not None and use_summaries
        if should_summarize:
            try:
                task_summary = summarizer.summarize_task(
                    messages=messages,
                    reward=reward,
                    user_query=task_instruction or obs,
                )
                print(f"[Task Summary] {task_summary}")
            except Exception as err:
                summary_error = str(err)
                print(f"[Task Summary ERROR] {err}")

            if task_summary is not None:
                info["summaries"] = [
                    {
                        "type": "task",
                        "status": status,
                        "summary": task_summary,
                    }
                ]
            elif summary_error is not None:
                info["summaries"] = [
                    {
                        "type": "task",
                        "status": status,
                        "error": summary_error,
                    }
                ]

        return SolveResult(
            reward=reward,
            info=info,
            messages=messages,
            total_cost=total_cost,
        )


def message_to_action(
    message: Dict[str, Any],
) -> Action:
    if "tool_calls" in message and message["tool_calls"] is not None and len(message["tool_calls"]) > 0 and message["tool_calls"][0]["function"] is not None:
        tool_call = message["tool_calls"][0]
        return Action(
            name=tool_call["function"]["name"],
            kwargs=json.loads(tool_call["function"]["arguments"]),
        )
    else:
        return Action(name=RESPOND_ACTION_NAME, kwargs={"content": message["content"]})
