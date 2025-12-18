import itertools
import json
import logging
from typing import Callable

import openai
from pydantic import ValidationError

from uncertainty_estimation.agent.formats.openai import get_tool_description
# from uncertainty_estimation.agent.prompt_builder import build_react_system_prompt
from uncertainty_estimation.agent.response import ReactResponse


logger = logging.getLogger(__name__)


class Agent:
    def __init__(
        self,
        llm_config: dict,
        tools_to_use: dict[str, Callable],
        max_rounds: int = 8,
        system_prompt: str = "You are a helpful assistant.",
    ):
        # self._system_prompt = build_react_system_prompt(tools_to_use)
        self._system_prompt = system_prompt
        self._llm = openai.AsyncClient(
            base_url=llm_config['base_url'],
            api_key=llm_config['api_key'],
        )
        self._llm_gen_kwargs = llm_config.get('gen_kwargs', {})
        self._max_rounds = max_rounds
        self._tools_descriptions = [get_tool_description(fn, name) for name, fn in tools_to_use.items()]
        self._tools = tools_to_use

    async def single_generate(self, messages):
        raw_response = await self._llm.chat.completions.create(
            messages=messages,
            tools=self._tools_descriptions,
            **self._llm_gen_kwargs,
        )

        response = raw_response.choices[0].message
        return response

    async def generate(self, user_prompt: str):
        """
        :returns: {
            "full_prompt": ...,   # includes tool call
            "answer": ...,
            "final_answer": ...
        }
        """
        messages = [
            {'role': 'system', 'content': self._system_prompt},
            {'role': 'user', 'content': user_prompt},
        ]

        num_tool_calls = 0

        for round_i in itertools.count():
            if round_i == self._max_rounds - 1:
                messages.append({'role': 'user', 'content': 'You cannot use tools anymore. Provide your final answer now.'})
            if round_i == self._max_rounds:
                logger.warning(f"Exceeded the maximum number of rounds ({self._max_rounds})")
                return {
                    "full_prompt": messages,
                    "answer": None,
                }
                # raise RuntimeError(f"Exceeded the maximum number of rounds ({self._max_rounds})")

            response = await self.single_generate(messages)
            logger.debug(response)

            messages.append(response)

            if response.tool_calls:
                for tool_call in response.tool_calls:
                    num_tool_calls += 1
                    tool_name = tool_call.function.name
                    tool_kwargs = json.loads(tool_call.function.arguments)
                    tool = self._tools[tool_name]
                    tool_output = tool(**tool_kwargs)
                    observation = json.dumps(tool_output)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(observation),
                    })
            else:
                return {
                    "full_prompt": messages,
                    "answer": response.content,
                    "num_tool_calls": num_tool_calls,
                }

        raise RuntimeError
