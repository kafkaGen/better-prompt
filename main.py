from dotenv import load_dotenv

load_dotenv()

import json

from better_prompt.metrics.success_rate import SuccessRateEvaluator
from better_prompt.trainers.beam_trainer import BeamTrainer
from better_prompt.utils import load_dataset, load_prompt_template
from gaia_agent.models import SystemInputs
from gaia_agent.utils import get_date


def main() -> None:
    train_ds = load_dataset("data/gaia/train.json")
    val_ds = load_dataset("data/gaia/val.json")

    system_inputs = SystemInputs(
        system_prompt=load_prompt_template(
            "prompts/gaia-agent-prompt.txt",
            {
                "current_date": get_date(),
            },
        )
    )

    # 2.66 -> 0.12
    with open("final_result/epoch_3_best_system_inputs.json") as f:
        system_inputs = SystemInputs.model_validate(json.load(f))

    trainer = BeamTrainer(
        system_inputs=system_inputs,
        train_ds=train_ds,
        val_ds=val_ds,
        eval_metric=SuccessRateEvaluator(),
        num_epochs=1,
        num_beams=1,
        batch_size=8,
        candidates_per_train_run=1,
        eval_every=1,
    )

    trainer.run()


if __name__ == "__main__":
    main()
