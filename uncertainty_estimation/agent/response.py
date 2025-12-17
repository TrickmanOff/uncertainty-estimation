import json
from typing import Optional, Literal

from pydantic import BaseModel, model_validator


class ReactResponse(BaseModel):
    thought: str
    type: Literal["action", "final_answer"]
    action: Optional[str] = None
    action_input: Optional[dict] = None
    final_answer: Optional[str] = None

    text: str

    @model_validator(mode="before")
    def parse_react_response(cls, values):
        """
        Parse raw model response into structured fields.
        """
        text = values.get("text", "")
        thought, rest = None, None

        # Extract Thought
        if text.startswith("Thought:"):
            parts = text.split("\n", 1)
            thought = parts[0].replace("Thought:", "").strip()
            rest = parts[1] if len(parts) > 1 else ""
        else:
            rest = text

        values["thought"] = thought or ""

        # Determine type
        if rest.startswith("Final Answer:"):
            values["type"] = "final_answer"
            values["final_answer"] = rest.replace("Final Answer:", "").strip()
        elif rest.startswith("Action:"):
            values["type"] = "action"
            lines = rest.split("\n")
            values["action"] = lines[0].replace("Action:", "").strip()
            if len(lines) > 1 and lines[1].startswith("Action Input:"):
                try:
                    values["action_input"] = json.loads(lines[1].replace("Action Input:", "").strip())
                except json.JSONDecodeError:
                    values["action_input"] = lines[1].replace("Action Input:", "").strip()
        else:
            raise ValueError("Response does not match ReAct format.")

        return values
