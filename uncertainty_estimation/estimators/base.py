import abc

from uncertainty_estimation.agent.openai_agent import Agent


class UncertaintyEstimator(abc.ABC):
    @abc.abstractmethod
    async def generate(self, agent: Agent, user_prompt: str) -> dict:
        """
        {
            "answer": ...,
            "confidence": ...
        }
        """
        pass
