from typing import Callable

from uncertainty_estimation.agent.tools.utils import get_tool_description


REACT_BASE_PROMPT = """
You are an assistant using the ReAct pattern.

When you need external information, propose an Action.

Use EXACTLY one of the following formats.

--- FORMAT FOR TOOL USE ---
Thought: <your reasoning>
Action: <tool_name>
Action Input: <json>

--- FORMAT FOR FINAL ANSWER ---
Thought: <your reasoning>
Final Answer: <answer>

Rules:
- Do NOT invent tool outputs.
- Do NOT call tools implicitly.
- Stick strictly to the format.
""".strip()


def build_react_system_prompt(tools: dict[str, Callable]) -> str:
    tools_description = "\n\n".join(get_tool_description(fn, name=name) for name, fn in tools.items())
    return f"""
{REACT_BASE_PROMPT}

## Available tools:
{tools_description}
""".strip()
