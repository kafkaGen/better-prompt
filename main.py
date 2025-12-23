from dotenv import load_dotenv

load_dotenv()

import json

from evaluation.metrics.success_rate import SuccessRateEvaluator
from gaia_agent.agents.main_agent import run_agent
from gaia_agent.models import SystemInputs, UserInputs
from gaia_agent.utils import get_date, load_prompt_template


def main() -> None:
    with open("data/gaia/validation_enriched.json") as f:
        data = json.load(f)

    for item in data[:1]:
        system_inputs = SystemInputs(
            system_prompt=load_prompt_template(
                "prompts/gaia-agent-prompt.txt",
                {
                    "current_date": get_date(),
                },
            )
        )
        user_inputs = UserInputs(
            user_prompt=item["Question"],
            additional_context=item.get("context", None),
            additional_image_base64=item.get("image_base64", None),
        )
        agent_answer = run_agent(system_inputs, user_inputs)
        success_rate = SuccessRateEvaluator()(
            question=item["Question"],
            agent_answer=agent_answer,
            reference_answer=item["Final answer"],
        )
        print(success_rate)


if __name__ == "__main__":
    main()
