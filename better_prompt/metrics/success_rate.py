from typing import Literal

from langchain.chat_models import init_chat_model
from pydantic import BaseModel

from better_prompt.utils import load_prompt_template


class SuccessRateEvaluatorOutput(BaseModel):
    score: Literal[0, 50, 100]
    explanation: str


class SuccessRateEvaluator:
    def __init__(
        self,
    ):
        self._llm_judger = init_chat_model(
            model="gpt-5.1", temperature=0.3
        ).with_structured_output(SuccessRateEvaluatorOutput)
        self._evaluator_name = "success_rate"

    def __call__(
        self,
        question: dict,
        agent_answer: dict,
        reference_answer: dict,
    ) -> dict:
        prompt = load_prompt_template(
            "prompts/success-rate-prompt.txt",
            {
                "question": question,
                "reference_answer": reference_answer,
                "agent_answer": agent_answer,
            },
        )
        response = self._llm_judger.invoke(prompt)

        return {
            "key": self._evaluator_name,
            "score": response.score,
            "explanation": response.explanation,
        }
