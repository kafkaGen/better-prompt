from __future__ import annotations

import csv
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
from langchain.chat_models import init_chat_model
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage
from pydantic import BaseModel
from tqdm import tqdm

from better_prompt.types import (
    DatasetSample,
    EvaluationMetric,
    PromptCandidate,
    TrainingStepRecord,
)
from better_prompt.utils import load_prompt_template
from gaia_agent.agents.main_agent import run_agent
from gaia_agent.models import SystemInputs, UserInputs


class PromptCandidatePool:
    """
    In-memory store for prompt candidates and their metrics.
    """

    def __init__(self, higher_is_better: bool = True):
        self._candidates: dict[str, PromptCandidate] = {}
        self.higher_is_better = higher_is_better

    def save_candidate(self, candidate: PromptCandidate) -> None:
        """
        Insert or update a candidate. Caller sets train_loss before saving.
        """
        self._candidates[candidate.id] = candidate

    def top_k_by_train_loss(self, k: int) -> list[PromptCandidate]:
        """
        Return top-k candidates ordered by train loss in the configured direction.
        Candidates without train_loss are deprioritized.
        """
        sorted_candidates = sorted(
            self._candidates.values(),
            key=self._train_sort_key,
        )
        if self.higher_is_better:
            sorted_candidates.reverse()
        return sorted_candidates[:k]

    def best_by_eval_loss(self) -> PromptCandidate | None:
        """
        Return the candidate with the best eval loss in the configured direction.
        """
        candidates = [c for c in self._candidates.values() if c.eval_loss is not None]
        if not candidates:
            return None

        best = (
            max(candidates, key=lambda c: c.eval_loss)
            if self.higher_is_better
            else min(candidates, key=lambda c: c.eval_loss)
        )
        return best

    def __len__(self) -> int:
        return len(self._candidates)

    def _train_sort_key(self, candidate: PromptCandidate) -> float:
        loss = candidate.train_loss
        if loss is None:
            return float("-inf") if self.higher_is_better else float("inf")
        return loss


@dataclass
class BeamTrainerResult:
    run_dir: Path
    best_candidate: PromptCandidate | None


class SystemInputsProblem(BaseModel):
    problem_description: str
    proposed_improvements: str


class SystemInputsProblems(BaseModel):
    reasoning: str
    problems: list[SystemInputsProblem]


# TODO: run and hardly debug on each step to ensure correct logic as designed
class BeamTrainer:
    """
    Simple Beam-style trainer that evaluates prompt candidates and keeps the best.
    Candidate generation is a placeholder; current focus is orchestration and tracking.
    """

    def __init__(
        self,
        system_inputs: SystemInputs,
        train_ds: list[DatasetSample],
        val_ds: list[DatasetSample],
        eval_metric: EvaluationMetric,
        *,
        num_epochs: int = 1,
        num_beams: int = 2,
        batch_size: int = 2,
        candidates_per_train_run: int = 2,
        eval_every: int = 2,
        higher_is_better: bool = True,
        agent_runner=run_agent,
        run_root: Path | str = Path("runs"),
    ):
        self.initial_system_inputs = system_inputs
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.eval_metric = eval_metric
        self.num_epochs = num_epochs
        self.num_beams = num_beams
        self.batch_size = batch_size
        self.candidates_per_train_run = candidates_per_train_run
        self.eval_every = eval_every
        self.higher_is_better = higher_is_better
        self.agent_runner = agent_runner
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(run_root) / f"beam_trainer_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.pool = PromptCandidatePool(higher_is_better=higher_is_better)
        self.training_history: list[TrainingStepRecord] = []

    def run(self) -> None:
        print()
        print()
        print()
        print(f"Training start: epochs={self.num_epochs}, beams={self.num_beams}")
        print("Evaluating initial system inputs on validation set...")
        # val_score = self._evaluate_candidate(self.val_ds, self.initial_system_inputs)

        initial_candidate = PromptCandidate(
            id="0",
            system_inputs=self.initial_system_inputs,
            epoch_created=0,
            # eval_loss=val_score,
        )
        self.pool.save_candidate(initial_candidate)
        self.training_history.append(
            TrainingStepRecord(
                epoch=0,
                candidate_id=initial_candidate.id,
                train_loss=None,
                eval_loss=initial_candidate.eval_loss,
            )
        )
        self._save_training_state(0, self.training_history, initial_candidate)
        print(
            f"Initial candidate {initial_candidate.id} eval_score={initial_candidate.eval_loss}"
        )

        for epoch in range(1, self.num_epochs + 1):
            print(f"Epoch {epoch} start")
            # get top k candidates by train loss
            train_candidates = self.pool.top_k_by_train_loss(self.num_beams)
            if not train_candidates:
                print(f"No candidates available for training at epoch {epoch}.")
                break

            epoch_train_losses: dict[str, float] = {}

            for i, candidate in enumerate(train_candidates):
                print(
                    f"Epoch {epoch} training candidate {candidate.id} "
                    f"(train_loss={candidate.train_loss}). {i + 1}/{len(train_candidates)}"
                )
                # for each candidate train k childs
                for run_idx in range(self.num_beams):
                    print(
                        f"Epoch {epoch} candidate {candidate.id} "
                        f"child {run_idx + 1}/{self.num_beams}"
                    )
                    training_result = self._train_candidate(candidate=candidate)
                    if training_result is None:
                        raise NotImplementedError(
                            "Training loop not implemented yet. "
                            "Update _train_candidate to return a new candidate and loss."
                        )
                    new_system_inputs, train_loss = training_result
                    new_candidate = PromptCandidate(
                        id=f"{epoch}_{run_idx}_parrent:{candidate.id}",
                        system_inputs=new_system_inputs,
                        epoch_created=epoch,
                        train_loss=train_loss,
                    )
                    self.pool.save_candidate(new_candidate)
                    epoch_train_losses[new_candidate.id] = train_loss
                    print(
                        f"Epoch {epoch} candidate {candidate.id} "
                        f"child {run_idx + 1} train_loss={train_loss}"
                    )

            # evaluate the best candidate from this epoch on the validation set
            if not epoch_train_losses:
                print(f"No new candidates produced in epoch {epoch}.")
                continue

            best_candidate_id = (
                max(epoch_train_losses, key=epoch_train_losses.get)
                if self.higher_is_better
                else min(epoch_train_losses, key=epoch_train_losses.get)
            )
            best_candidate = self.pool._candidates[best_candidate_id]

            if (epoch - 1) % self.eval_every == 0:
                best_candidate_val_score = self._evaluate_candidate(
                    self.val_ds, best_candidate.system_inputs
                )
                best_candidate.eval_loss = best_candidate_val_score
                print(
                    f"Epoch {epoch} best candidate {best_candidate.id} "
                    f"eval_score={best_candidate.eval_loss}"
                )
            else:
                print(
                    f"Skipping evaluation for epoch {epoch} (eval_every={self.eval_every})."
                )

            self.pool.save_candidate(best_candidate)
            training_step_record = TrainingStepRecord(
                epoch=epoch,
                candidate_id=best_candidate.id,
                train_loss=best_candidate.train_loss,
                eval_loss=best_candidate.eval_loss,
            )
            self.training_history.append(training_step_record)
            self._save_training_state(epoch, self.training_history, best_candidate)

        print(f"Training ended. Results saved to {self.run_dir}")

    def _evaluate_candidate(
        self, dataset: list[DatasetSample], system_inputs: SystemInputs
    ) -> float:
        if not dataset:
            raise ValueError("Dataset subset must contain at least one sample.")

        scores: list[float] = []
        for sample in tqdm(dataset, desc="Evaluating", leave=False):
            user_inputs = UserInputs(
                user_prompt=sample.question,
                additional_context=sample.context,
                additional_image_base64=sample.image_base64,
            )
            agent_answer, _ = self.agent_runner(system_inputs, user_inputs)
            metric_output = self.eval_metric(
                sample.question, agent_answer, sample.reference_answer
            )
            scores.append(float(metric_output["score"]))

        return sum(scores) / len(scores)

    def _train_candidate(
        self,
        candidate: PromptCandidate,
    ) -> tuple[SystemInputs, float]:
        if not self.train_ds:
            raise ValueError("Training dataset must contain at least one sample.")

        shuffled_train_ds = list(self.train_ds)
        random.shuffle(shuffled_train_ds)

        current_system_inputs = candidate.system_inputs
        batch_losses: list[float] = []

        for i, batch_start in enumerate(
            range(0, len(shuffled_train_ds), self.batch_size)
        ):
            print(
                f"Processing batch {i + 1} of {len(shuffled_train_ds) // self.batch_size}"
            )
            batch = shuffled_train_ds[batch_start : batch_start + self.batch_size]
            if not batch:
                continue

            with ThreadPoolExecutor(max_workers=min(4, len(batch))) as executor:
                futures = [
                    executor.submit(
                        self._run_sample_with_analysis, current_system_inputs, sample
                    )
                    for sample in batch
                ]
                problems = []
                for future in futures:
                    try:
                        result = future.result(
                            timeout=360
                        )  # 6 minute timeout per sample
                        problems.extend(result.problems)
                    except FuturesTimeoutError:
                        print("Sample analysis timed out, skipping.")
                    except Exception as e:
                        print(f"Sample analysis failed: {e}, skipping.")
                # [problems.extend(future.result().problems) for future in futures]
            print(f"Collected {len(problems)} problems for batch {i + 1}.")

            if self.candidates_per_train_run <= 0:
                raise ValueError("candidates_per_train_run must be greater than zero.")

            candidate_system_inputs: list[SystemInputs] = []
            for i in range(self.candidates_per_train_run):
                print(
                    f"Running inputs enhancement {i + 1} from {self.candidates_per_train_run}."
                )
                new_system_inputs = self._inputs_enhancement(
                    current_system_inputs, problems
                )
                candidate_system_inputs.append(new_system_inputs)

            best_system_inputs: SystemInputs | None = None
            best_loss: float | None = None
            for system_inputs in candidate_system_inputs:
                train_loss = self._evaluate_candidate(batch, system_inputs)
                if best_loss is None:
                    best_loss = train_loss
                    best_system_inputs = system_inputs
                    continue
                is_better = (
                    train_loss > best_loss
                    if self.higher_is_better
                    else train_loss < best_loss
                )
                if is_better:
                    best_loss = train_loss
                    best_system_inputs = system_inputs

            if best_system_inputs is None or best_loss is None:
                raise ValueError("Failed to select a best candidate for the batch.")

            time.sleep(60)

            current_system_inputs = best_system_inputs
            batch_losses.append(best_loss)

        if not batch_losses:
            raise ValueError("No training batches were processed.")

        mean_loss = sum(batch_losses) / len(batch_losses)
        return current_system_inputs, mean_loss

    def _run_sample_with_analysis(
        self, system_inputs: SystemInputs, sample: DatasetSample
    ) -> SystemInputsProblems:
        print("Got sample.")
        user_inputs = UserInputs(
            user_prompt=sample.question,
            additional_context=sample.context,
            additional_image_base64=sample.image_base64,
        )
        agent_output, traces = self.agent_runner(system_inputs, user_inputs)
        problems = self._analyze_problem(system_inputs, sample, traces)
        print("Returning problems.")
        return problems

    def _analyze_problem(
        self,
        system_inputs: SystemInputs,
        sample: DatasetSample,
        traces: list[object],
    ) -> SystemInputsProblems:
        print("Analyzing problem.")
        llm = init_chat_model(model="gpt-5.1", temperature=0.3).with_structured_output(
            SystemInputsProblems
        )

        def pretty_trace(trace: object) -> str:
            if isinstance(trace, ResponseFunctionToolCall):
                return f"Tool call: {trace.name}, call_id: {trace.call_id}. Arguments: {trace.arguments}"
            if isinstance(trace, dict):
                return f"Result of tool call {trace['call_id']}: {trace['output']}"
            if isinstance(trace, ResponseOutputMessage):
                return f"Final answer: {trace.content[0].text}"
            else:
                raise ValueError(f"Unknown trace type: {type(trace)}")

        agent_trace = "\n##################### \n".join(
            pretty_trace(item.raw_item).strip() for item in traces
        )
        human_trace = sample.reference_flow or "N/A"
        system_inputs_text = system_inputs.model_dump_json(indent=4)

        prompt = load_prompt_template(
            "prompts/analyze-problem-agent-prompt.txt",
            {
                "question": sample.question,
                "agent_trace": agent_trace,
                "human_trace": human_trace,
                "reference_answer": sample.reference_answer,
                "system_inputs": system_inputs_text,
            },
        )

        return llm.invoke(prompt)

    def _inputs_enhancement(
        self,
        system_inputs: SystemInputs,
        problems: list[SystemInputsProblem],
    ) -> SystemInputs:
        llm = init_chat_model(model="gpt-5.1", temperature=0.3).with_structured_output(
            SystemInputs
        )

        system_inputs_text = system_inputs.model_dump_json(indent=4)
        problems_text = json.dumps(
            [problem.model_dump() for problem in problems],
            indent=4,
            ensure_ascii=True,
        )
        if not problems_text:
            problems_text = "No problems were detected."

        prompt = load_prompt_template(
            "prompts/inputs-enhancement-agent-prompt.txt",
            {
                "system_inputs": system_inputs_text,
                "problems": problems_text,
            },
        )

        return llm.invoke(prompt)

    def _save_training_state(
        self,
        epoch: int,
        history: list[TrainingStepRecord],
        best_candidate: PromptCandidate,
    ) -> None:
        if not history:
            raise ValueError("No training history to save.")
        if best_candidate is None:
            raise ValueError("Best candidate is required to save training state.")

        csv_path = self.run_dir / "training_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file, fieldnames=["epoch", "train_loss", "val_loss", "timestamp"]
            )
            writer.writeheader()
            for record in history:
                writer.writerow(
                    {
                        "epoch": record.epoch,
                        "train_loss": record.train_loss,
                        "val_loss": record.eval_loss,
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                )

        system_inputs_path = self.run_dir / f"epoch_{epoch}_best_system_inputs.json"
        system_inputs_path.write_text(
            best_candidate.system_inputs.model_dump_json(indent=4),
            encoding="utf-8",
        )

        epochs = [record.epoch for record in history]
        train_losses = [
            record.train_loss if record.train_loss is not None else float("nan")
            for record in history
        ]
        val_losses = [
            record.eval_loss if record.eval_loss is not None else float("nan")
            for record in history
        ]

        plt.figure(figsize=(6, 4))
        plt.plot(epochs, train_losses, label="train")
        plt.plot(epochs, val_losses, label="val")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.run_dir / "training_curve.png")
        plt.close()
