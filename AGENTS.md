## Purpose
- Build an automated prompt-optimization tool that iteratively improves AI agent instructions.
- Accept an initial prompt, tool specs, and a dataset of inputs with desired outputs; refine prompts until agent behavior matches targets.
- Provide a lightweight testing ground (GAIA agent) to develop and validate the optimizer on a concrete benchmark.

## Aim
- Deliver reproducible prompt improvement with clear performance metrics.
- Support pluggable trainers, starting with Beam search; Evolutionary/Pareto trainers planned next.
- Keep components composable so new datasets, tools, and agent backends can slot in with minimal changes.

## Approach
- **Data-in/data-out loop:** Run agents on a dataset split, score against desired outputs, and reflect changes back into prompt candidates.
- **Tight orchestration:** Central Runner governs epochs, evaluation cadence, and checkpointing of top prompts.
- **Metric-driven selection:** Maintain a pool of prompt candidates with tracked scores; surface the current best set for further training or evaluation.
- **Iterative refinement:** Each training iteration produces an updated prompt based on observed gaps, then re-evaluates to measure lift.

## Project Layout
- `gaia_agent/`: Reference/testing agent implementing the GAIA challenge; used to exercise the optimizer end-to-end.
- `data/`: GAIA dataset with access helpers; scripts in `scripts/` ease retrieval and formatting.
- `prompts/`: Baseline prompts for experiments.
- `evaluation/`: Metrics and helper scripts for partial or full dataset evaluation.
- Core tool code lives in `better-prompt/` and `main.py`.

## Core Components (better-prompt)
- `PromptCandidatePool`: Stores prompt candidates, tracks performance metrics, and returns top-k for training/eval.
- `Runner`: Orchestrates full runs—epoch tracking, when to train vs. evaluate, and overall control flow.
- `TrainLoop`: Runs one training iteration—executes the agent on a dataset slice, reflects prompt changes, evaluates, and returns the updated prompt.
- Trainers:
  - `BeamTrainer`: Current trainer using beam search over prompt candidates.
  - `EvolutionParetoTrainer`: Planned trainer for evolutionary/Pareto-style exploration.

## Usage Flow (conceptual)
1) Provide initial prompt + tool specs + dataset with desired outputs.
2) Runner kicks off training epochs via the selected trainer.
3) TrainLoop executes agents, reflects improvements, and updates `PromptCandidatePool`.
4) Runner periodically evaluates and surfaces best-performing prompts for reporting or deployment.

## Coding Conventions
- Keep existing inline comments; they help navigate the logic flow.
- Prefer simple `print()` statements for run-time verbosity; avoid introducing logging unless explicitly requested.
