import langchain_core.tools  # this import is necessary for the following one
from langchain_core.utils.function_calling import convert_to_openai_function


def get_tool_description(fn, name: str | None = None) -> dict:
    """
    Generate a JSON-schema tool description using LangChain.
    """
    schema = convert_to_openai_function(fn)

    if name is not None:
        schema["name"] = name

    return {"type": "function", "function": schema}
