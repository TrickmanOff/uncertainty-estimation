import abc
from typing import Callable, Literal

from pydantic import BaseModel


class Response(BaseModel):
    thought: str
    type: Literal["action", "final_answer"]
    action: str | None = None
    action_input: dict | None = None
    final_answer: str | None = None

    text: str


class Formatter(abc.ABC):
    @abc.abstractmethod
    def get_system_prompt(self, tools: dict[str, Callable]) -> str:
        pass

    @abc.abstractmethod
    def parse_response(self, response) -> Response:
        pass

    # @abc.abstractmethod
    # def add_observation(self, prompt: str, )
