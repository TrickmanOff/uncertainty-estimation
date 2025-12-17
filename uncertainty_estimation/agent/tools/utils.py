import inspect
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined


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
