from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from gaia_agent.models import SystemInputs

# Callable signature: eval(question, agent_answer, reference_answer) -> Any
EvaluationMetric = Callable[[Any, Any, Any], Any]


@dataclass
class DatasetSample:
    question: str
    reference_answer: str
    context: str | None = None
    image_base64: str | None = None
    reference_flow: str | None = None


@dataclass
class PromptCandidate:
    id: str
    system_inputs: SystemInputs
    epoch_created: int
    train_loss: float | None = None
    eval_loss: float | None = None


@dataclass
class TrainingStepRecord:
    epoch: int
    candidate_id: str
    train_loss: float | None
    eval_loss: float | None
