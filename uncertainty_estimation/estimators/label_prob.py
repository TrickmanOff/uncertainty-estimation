import asyncio
from typing import Callable

from uncertainty_estimation.estimators.base import UncertaintyEstimator
from uncertainty_estimation.agent.openai_agent import Agent


def normalize_str(s: str) -> str:
    s = s.lower()
    s = ' '.join(s.split())
    return s


class LabelProbUncertaintyEstimator(UncertaintyEstimator):
    def __init__(self, answer_extractor: Callable, num_labels: int = 5, match_method="exatch_match"):
        self._answer_extractor = answer_extractor
        self._num_labels = num_labels
        self._match_method = match_method

        if match_method != "exatch_match":
            raise ValueError

    def _are_answers_same(self, target_ans, other_ans) -> bool:
        if self._match_method == "exatch_match":
            return normalize_str(target_ans) == normalize_str(other_ans)
        else:
            raise ValueError

    async def generate(self, agent: Agent, user_prompt: str) -> dict:
        response = await agent.generate(user_prompt)
        main_answer = response['answer']
        if main_answer is None:
            return {'answer': None, 'confidence': 0.}

        main_answer = self._answer_extractor(main_answer)
        raw_answers = [main_answer]
        prompt_with_calls = response['full_prompt'][:-1]

        tasks = [
            agent.single_generate(prompt_with_calls)
            for i in range(self._num_labels - 1)
        ]
        other_responses = await asyncio.gather(*tasks)

        for resp in other_responses:
            raw_answers.append(resp.content)

        answers = [
            self._answer_extractor(raw_answer)
            if raw_answer is not None else None
            for raw_answer in raw_answers
        ]

        same_as_main_cnt = 0
        for answer in answers:
            same_as_main_cnt += self._are_answers_same(main_answer, answer)

        confidence = same_as_main_cnt / len(answers)

        response['uncertainty_estimation'] = {
            'main_answer': main_answer,
            'answers': answers,
            'confidence': confidence,
        }

        return response
