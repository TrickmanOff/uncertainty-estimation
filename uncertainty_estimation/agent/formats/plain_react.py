import inspect
from typing import Callable

from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from uncertainty_estimation.agent.formats.base import Formatter, Response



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


def get_tool_description(fn, name: str | None = None) -> str:
    """
    Generate a description for a function in a tool-like format.

    Args:
        fn: The function to describe.
        name: Optional override for the tool name.
    """
    sig = inspect.signature(fn)
    doc = inspect.getdoc(fn) or "No description provided."

    args_desc = []

    for param_name, param in sig.parameters.items():
        annotation = param.annotation
        type_name = (
            annotation.__name__ if annotation is not inspect._empty else "Any"
        )

        default = param.default
        description = "No description"

        if isinstance(default, FieldInfo):
            description = default.description or description
            default_value = default.default
        else:
            default_value = default

        # Hide PydanticUndefined or missing defaults
        has_default = (
            default_value is not inspect._empty
            and default_value is not ...
            and default_value is not PydanticUndefined
        )

        default_str = f", default={default_value!r}" if has_default else ""

        args_desc.append(
            f"- {param_name} ({type_name}{default_str}): {description}"
        )

    tool_name = name or fn.__name__

    description_text = (
        f"Tool name: {tool_name}\n"
        f"Description: {doc}\n"
        f"Arguments:\n" + "\n".join(args_desc)
    )

    return description_text


def build_react_system_prompt(tools: dict[str, Callable]) -> str:
    tools_description = "\n\n".join(get_tool_description(fn, name=name) for name, fn in tools.items())
    return f"""
{REACT_BASE_PROMPT}

## Available tools:
{tools_description}
""".strip()


class PlainReactFormatter(Formatter):
    def get_system_prompt(self, tools: dict[str, Callable]) -> str:
        return build_react_system_prompt(tools)

    def parse_response(self, response) -> Response:
        raise ValueError
