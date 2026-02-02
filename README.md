# Better Prompt

> Automated prompt optimization framework for AI agents using iterative refinement and beam search

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

## Overview

Better Prompt is a data-driven framework for automatically improving AI agent instructions. Instead of manually tuning prompts through trial and error, this tool iteratively refines them using dataset feedback, beam search optimization, and structured reflection on agent failures.

### Key Features

- **Automated Prompt Evolution**: Iteratively improve agent instructions through data-driven feedback loops
- **Beam Search Optimization**: Maintain and evolve multiple prompt candidates simultaneously 
- **Metric-Driven Selection**: Track performance across training and validation datasets
- **Pluggable Architecture**: Easily swap agents, datasets, evaluation metrics, and optimization strategies
- **Production-Ready**: Includes retry logic, timeout handling, structured logging, and checkpointing
- **Visualization Tools**: Generate training curves and analyze optimization progress

### How It Works

1. **Start with an initial prompt** and a dataset of inputs with expected outputs
2. **Run your agent** on training samples, collecting successes and failures
3. **Analyze gaps** between expected and actual behavior using LLM-based reflection
4. **Generate improved candidates** by proposing targeted modifications
5. **Evaluate candidates** on validation data to measure real improvement
6. **Iterate** until performance converges or reaches your target

The framework uses beam search to maintain diversity in prompt candidates, ensuring exploration of the optimization space while exploiting promising directions.

## Quick Start

### Prerequisites

- Python 3.12 or higher
- OpenAI API key (for the GAIA agent example)
- [uv](https://github.com/astral-sh/uv) package manager (recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/kafkaGen/better-prompt.git
cd better-prompt

# Install dependencies with uv
uv sync --group gaia-agent

# Or with pip
pip install -e .
pip install -e ".[gaia-agent]"
```

### Configuration

Create a `.env` file based on `.env.example`:

```bash
cp .env.example .env
```

Add your API keys:
```env
OPENAI_API_KEY=your_openai_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
E2B_API_KEY=your_e2b_api_key_here
```

### Running Your First Optimization

```python
from better_prompt.trainers.beam_trainer import BeamTrainer
from better_prompt.metrics.success_rate import SuccessRateEvaluator
from better_prompt.utils import load_dataset, load_prompt_template
from gaia_agent.models import SystemInputs
from gaia_agent.utils import get_date

# Load your datasets
train_ds = load_dataset("data/gaia/train.json")
val_ds = load_dataset("data/gaia/val.json")

# Initialize with your baseline prompt
system_inputs = SystemInputs(
    system_prompt=load_prompt_template(
        "prompts/gaia-agent-prompt.txt",
        {"current_date": get_date()}
    )
)

# Configure and run the trainer
trainer = BeamTrainer(
    system_inputs=system_inputs,
    train_ds=train_ds,
    val_ds=val_ds,
    eval_metric=SuccessRateEvaluator(),
    num_epochs=5,
    num_beams=2,
    batch_size=8,
    candidates_per_train_run=2,
    eval_every=1,
)

result = trainer.run()
print(f"Results saved to: {result.run_dir}")
```

## Project Structure

```
better-prompt/
├── better_prompt/          # Core optimization framework
│   ├── trainers/          # Optimization strategies (BeamTrainer, etc.)
│   ├── metrics/           # Evaluation metrics (success rate, etc.)
│   ├── types.py           # Core data types
│   └── utils.py           # Helper functions
├── gaia_agent/            # Reference agent (GAIA benchmark)
│   ├── agents/            # Agent implementations
│   ├── tools/             # Agent tools (search, calculator, etc.)
│   └── models.py          # Agent data models
├── prompts/               # Prompt templates
├── scripts/               # Utility scripts
│   ├── download_gaia_dataset.py
│   ├── split_dataset.py
│   └── plot_training.py
├── data/                  # Datasets (gitignored)
└── runs/                  # Training runs (gitignored)
```

## Core Concepts

### Prompt Candidate Pool

Manages a collection of prompt candidates, tracking their performance metrics:

- Stores system inputs and associated metadata
- Ranks candidates by training and validation loss
- Supports configurable optimization direction (higher/lower is better)

### Beam Trainer

Implements beam search over the prompt space:

1. **Initialization**: Start with one or more baseline prompts
2. **Epoch Loop**: For each training epoch:
   - Select top-k candidates (beam width)
   - For each candidate, run training iteration
   - Generate child candidates through reflection
   - Evaluate children and add to pool
   - Track best candidate on validation set
3. **Checkpointing**: Save metrics, prompts, and visualizations

### Training Loop

Single iteration of prompt improvement:

1. Sample a batch from the training dataset
2. Run agent in parallel on all samples
3. Collect failures and analyze gaps
4. Generate N improved prompt variants
5. Evaluate variants on the same batch
6. Return best performing candidate

### Evaluation Metrics

Pluggable scoring functions that compare agent outputs to references:

- **SuccessRateEvaluator**: LLM-judged correctness (0/50/100 scale)
- Custom metrics: Implement `EvaluationMetric` interface

## Example: GAIA Agent

The repository includes a reference agent implementation for the [GAIA benchmark](https://huggingface.co/datasets/gaia-benchmark/GAIA) - a challenging set of real-world questions requiring multi-step reasoning, tool use, and grounding.

### GAIA Agent Tools

- **Web Search** (Tavily): Retrieve current information from the internet
- **Python Calculator** (E2B): Execute Python code in a sandboxed environment
- **YouTube Transcript**: Extract and summarize video content
- **Think**: Structured reasoning step tracking

### Dataset Preparation

```bash
# Download GAIA dataset
python scripts/download_gaia_dataset.py

# Enrich with document context
python scripts/filter_enrich_gaia_dataset.py

# Split into train/val
python scripts/split_dataset.py
```

### Results

The BeamTrainer produces:

- **`training_metrics.csv`**: Epoch-by-epoch train/val loss
- **`training_curve.png`**: Visualization of optimization progress
- **`epoch_N_best_system_inputs.json`**: Checkpointed prompts
- **`logs/`**: Detailed execution traces for debugging

Example training curve showing improvement from 46% to 54% validation accuracy:

```
Epoch 0: Val Loss = 45.8%
Epoch 1: Val Loss = 49.2%  (+3.4%)
Epoch 2: Val Loss = 52.1%  (+2.9%)
Epoch 3: Val Loss = 54.5%  (+2.4%)
```

## Advanced Usage

### Custom Agents

Implement your agent with this interface:

```python
def run_agent(system_inputs: SystemInputs, user_inputs: UserInputs) -> str:
    """
    Run your agent and return the answer.
    
    Args:
        system_inputs: System prompt and configuration
        user_inputs: User query, optional context and image
        
    Returns:
        Agent's answer as a string
    """
    # Your implementation here
    pass
```

### Custom Metrics

Define evaluation functions matching this signature:

```python
from better_prompt.types import EvaluationMetric

def my_metric(question: Any, agent_answer: Any, reference_answer: Any) -> dict:
    """
    Evaluate agent performance.
    
    Returns:
        dict with 'score', 'key', and optional metadata
    """
    return {
        "key": "my_metric",
        "score": computed_score,
        "explanation": "Why this score was given"
    }
```

### Custom Datasets

Structure your dataset as JSON:

```json
[
  {
    "Question": "What is the capital of France?",
    "Final answer": "Paris",
    "context": "Optional additional context",
    "image_base64": "Optional base64 encoded image"
  }
]
```

Load with:
```python
from better_prompt.utils import load_dataset
samples = load_dataset("path/to/dataset.json")
```

## Visualization

Generate training curves from saved metrics:

```bash
python scripts/plot_training.py runs/beam_trainer_20260109_213000/
```

This creates publication-ready plots showing train/val performance over epochs.

## Roadmap

- [x] BeamTrainer with parallel execution
- [x] PromptCandidatePool for managing optimization state
- [x] GAIA agent reference implementation
- [x] Training visualization tools
- [ ] EvolutionaryTrainer with mutation/crossover
- [ ] ParetoTrainer for multi-objective optimization
- [ ] Support for additional benchmarks (HotpotQA, StrategyQA)
- [ ] Web UI for monitoring training runs
- [ ] Distributed training across multiple workers
- [ ] Prompt versioning and A/B testing utilities

## Development

### Running Tests

```bash
# Run test agent on a single sample
python -c "
from gaia_agent.agents.main_agent import run_agent
from gaia_agent.models import SystemInputs, UserInputs
from better_prompt.utils import load_prompt_template
from gaia_agent.utils import get_date

system_inputs = SystemInputs(
    system_prompt=load_prompt_template(
        'prompts/gaia-agent-prompt.txt',
        {'current_date': get_date()}
    )
)
user_inputs = UserInputs(user_prompt='What is 2+2?')
answer = run_agent(system_inputs, user_inputs)
print(answer)
"
```

### Code Style

The project follows these conventions (see `AGENTS.md`):

- Keep existing inline comments for logic flow documentation
- Use simple `print()` statements for runtime verbosity
- Prefer composable components over monolithic implementations
- Write clear, self-documenting code

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes with clear commit messages
4. Push to your fork (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use Better Prompt in your research, please cite:

```bibtex
@software{better_prompt2025,
  author = {kafkaGen},
  title = {Better Prompt: Automated Prompt Optimization Framework},
  year = {2025},
  url = {https://github.com/kafkaGen/better-prompt}
}
```

## Acknowledgments

- Built for the [GAIA benchmark](https://huggingface.co/datasets/gaia-benchmark/GAIA)
- Inspired by prompt optimization research in AutoPrompt, APE, and DSPy
- Uses [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) for agent orchestration

## Contact

- GitHub: [@kafkaGen](https://github.com/kafkaGen)
- Issues: [GitHub Issues](https://github.com/kafkaGen/better-prompt/issues)

---

**Note**: This is an active research project. APIs may change as we explore different optimization strategies. Pin to a specific commit for production use.
