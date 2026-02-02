import json
from pathlib import Path
from typing import Any

from better_prompt.types import DatasetSample


def load_prompt_template(
    template_path: str | Path, replacements: dict[str, str]
) -> str:
    """
    Load a prompt template file and replace named fields.

    Args:
        template_path: Path to the template file.
        replacements: Mapping of placeholder names to replacement strings.
    """
    path = Path(template_path)
    raw_template = path.read_text(encoding="utf-8")

    try:
        return raw_template.format(**replacements)
    except KeyError as exc:
        missing = exc.args[0]
        msg = f"Missing replacement for '{missing}' in prompt template {path}"
        raise ValueError(msg) from exc


def load_dataset(path: str | Path) -> list[DatasetSample]:
    """
    Load a GAIA-style dataset JSON file into a list of DatasetSample objects.
    """
    data_path = Path(path)
    items: list[Any] = json.loads(data_path.read_text(encoding="utf-8"))

    samples: list[DatasetSample] = []
    for idx, item in enumerate(items):
        question = item.get("Question") or item.get("question")
        reference = item.get("Final answer") or item.get("reference_answer")
        if question is None or reference is None:
            raise ValueError(f"Dataset item {idx} missing required fields.")
        samples.append(
            DatasetSample(
                question=question,
                reference_answer=reference,
                context=item.get("context")[:10_000] if item.get("context") else None,
                image_base64=item.get("image_base64"),
                reference_flow=f"Human steps: {item['Annotator Metadata']['Steps']}. Tools used: {item['Annotator Metadata']['Tools']}.",
            )
        )
    return samples
