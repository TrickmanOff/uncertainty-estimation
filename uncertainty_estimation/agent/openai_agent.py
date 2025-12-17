import itertools
import json
import logging
from typing import Callable

import openai

from uncertainty_estimation.agent.prompt_builder import build_react_system_prompt
from uncertainty_estimation.agent.response import ReactResponse


logger = logging.getLogger(__name__)


class Agent:
    def __init__(
        self,
        llm_config: dict,
        tools_to_use: dict[str, Callable],
        max_rounds: int = 8,
    ):
        self._system_prompt = build_react_system_prompt(tools_to_use)
        self._llm = openai.AsyncClient(
            base_url=llm_config['base_url'],
            api_key=llm_config['api_key'],
        )
        self._llm_gen_kwargs = llm_config.get('gen_kwargs', {})
        self._max_rounds = max_rounds
        self._tools = tools_to_use

    async def single_generate(self, prompt) -> ReactResponse:
        raw_response = await self._llm.chat.completions.create(
            messages=prompt,
            **self._llm_gen_kwargs,
        )
        response_content: str = raw_response.choices[0].message.content
        return ReactResponse(text=response_content)

    async def generate(self, user_prompt: str) -> dict:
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

        for round_i in itertools.count():
            if round_i == self._max_rounds:
                raise RuntimeError(f"Exceeded the maximum number of rounds ({self._max_rounds})")

            response = await self.single_generate(messages)
            logger.debug(response)
            if response.type == "action":
                fn = self._tools[response.action]
                kwargs = response.action_input
                fn_output = fn(**kwargs)
                observation = json.dumps(fn_output)
                # TODO: use completions API and pass all tool calls inside one message from assistant
                messages.append({'role': 'tool', 'content': response.text + f"\nObservation: {observation}"})

            elif response.type == "final_answer":
                return {
                    "full_prompt": messages,
                    "answer": response,
                    "final_answer": response.final_answer,
                }
            else:
                raise ValueError

        raise RuntimeError
