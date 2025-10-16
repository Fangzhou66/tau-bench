from __future__ import annotations

import os
from typing import List, Dict, Any, Optional

from litellm import completion


def _format_transcript(messages: List[Dict[str, Any]]) -> str:
    """Render conversation messages into a readable transcript."""
    lines = []
    for message in messages:
        role = message.get("role", "assistant")
        if role == "tool":
            role_display = f"Tool[{message.get('name')}]"
        else:
            role_display = role.capitalize()
        content = message.get("content", "")
        if isinstance(content, list):
            content = "\n".join(content)
        lines.append(f"{role_display}: {content}")
    return "\n".join(lines)


def _should_use_reasoning() -> bool:
    env_value = os.getenv("TAU_BENCH_SUMMARY_USE_REASONING", "1").strip().lower()
    return env_value not in {"0", "false", "no", ""}


SUCCESSFUL_TRAJECTORY_PROMPT = """You will be given a user query, the corresponding trajectory
that represents how an agent successfully accomplished the task.
## Guidelines
You need to extract and summarize useful insights in the format of memory items based on the
agent's successful trajectory.
The goal of summarized memory items is to be helpful and generalizable for future similar tasks.
## Important notes
- You must first think why the trajectory is successful, and then summarize the insights.
- You can extract at most 3 memory items from the trajectory.
- You must not repeat similar or overlapping items.
- Do not mention specific question details, queries, or string contents, but rather focus on the
generalizable insights.
## Output Format
Your output must strictly follow the Markdown format shown below:
```
# Memory Item i
## Title: <the title of the memory item>
## Description: <one sentence summary of the memory item>
## Content: <1-3 sentences describing the insights learned to successfully accomplishing the
task>
```"""

FAILED_TRAJECTORY_PROMPT = """You will be given a user query, the corresponding trajectory
that represents how an agent attempted to resolve the task but failed.
## Guidelines
You need to extract and summarize useful insights in the format of memory items based on the
agent's failed trajectory.
The goal of summarized memory items is to be helpful and generalizable for future similar tasks.
## Important notes
- You must first reflect and think why the trajectory failed, and then summarize what lessons
you have learned or strategies to prevent the failure in the future.
- You can extract at most 3 memory items from the trajectory.
- You must not repeat similar or overlapping items.
- Do not mention specific question details, queries, or string contents, but rather focus on the
generalizable insights.
## Output Format
Your output must strictly follow the Markdown format shown below:
```
# Memory Item i
## Title: <the title of the memory item>
## Description: <one sentence summary of the memory item>
## Content: <1-3 sentences describing the insights learned to prevent the failure in the future>
```"""

def _is_successful_reward(reward: float) -> bool:
    return abs(reward - 1.0) <= 1e-6


class ConversationSummarizer:
    """Wraps GPT-5 summarisation calls for agent conversations."""

    def __init__(self, model: str, provider: str, effort: Optional[str] = "medium") -> None:
        self.model = model
        self.provider = provider
        self.effort = effort
        self._use_reasoning = _should_use_reasoning()

    def _call_model(self, system_prompt: str, user_prompt: str) -> str:
        kwargs: Dict[str, Any] = {}
        if self.effort is not None and self._use_reasoning:
            kwargs["reasoning"] = {"effort": self.effort}
        res = completion(
            model=self.model,
            custom_llm_provider=self.provider,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **kwargs,
        )
        return res.choices[0].message.content

    def summarize_question(
        self,
        question_number: int,
        messages: List[Dict[str, Any]],
        latest_user_message: str,
    ) -> str:
        transcript = _format_transcript(messages)
        system_prompt = (
            "You are GPT-5 assisting an agent run. After each customer question you "
            "produce a structured trajectory summary that helps the agent reason about "
            "next steps."
        )
        user_prompt = (
            f"Question number: {question_number}\n"
            f"Latest customer message: {latest_user_message}\n\n"
            "Conversation transcript so far:\n"
            f"{transcript}\n\n"
            "Instructions:\n"
            "- If this is question 1, provide a concise recap of the scenario, key facts, "
            "and open goals discovered so far.\n"
            "- If this is question 2 or later, start your response with the literal text "
            f"'Question {question_number}: {latest_user_message}' on its own line.\n"
            "- After that line, add a 'Trajectory' section describing the reasoning "
            "path you recommend next.\n"
            "- Follow with a 'Relevant Files' section listing any files or data sources "
            "the agent should review, or 'None' if not applicable.\n"
            "- Keep the overall response short (3-5 sentences) while being concrete."
        )
        return self._call_model(system_prompt, user_prompt)

    def summarize_task(
        self,
        messages: List[Dict[str, Any]],
        reward: float,
        user_query: Optional[str] = None,
    ) -> str:
        transcript = _format_transcript(messages)
        success = _is_successful_reward(reward)
        instruction_block = SUCCESSFUL_TRAJECTORY_PROMPT if success else FAILED_TRAJECTORY_PROMPT
        headline = "successful" if success else "failed"
        system_prompt = (
            "You are GPT-5 writing memory items to help improve future agent performance. "
            f"The provided trajectory {('succeeded' if success else 'failed')} at accomplishing the task."
        )
        user_prompt = (
            f"{instruction_block}\n\n"
            f"## User Query\n{user_query or 'Unavailable'}\n\n"
            f"## Trajectory ({headline} run)\n{transcript}"
        )
        return self._call_model(system_prompt, user_prompt)

    # Backwards compatibility for existing imports.
    def summarize(
        self,
        question_number: int,
        messages: List[Dict[str, Any]],
        latest_user_message: str,
    ) -> str:
        return self.summarize_question(
            question_number=question_number,
            messages=messages,
            latest_user_message=latest_user_message,
        )
