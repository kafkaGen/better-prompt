from datetime import datetime
from pathlib import Path

import pytz
from langchain.chat_models import init_chat_model
from langchain_text_splitters import RecursiveCharacterTextSplitter

from gaia_agent.config import config
from gaia_agent.logger import get_logger
from gaia_agent.models import ContentSummaryOutput

logger = get_logger()


def get_date(timezone: str = "UTC") -> str:
    try:
        current_datetime = datetime.now(pytz.timezone(timezone))
    except pytz.exceptions.UnknownTimeZoneError:
        logger.warning(f"Unknown timezone '{timezone}', using UTC instead.")
        current_datetime = datetime.now(pytz.UTC)

    return current_datetime.strftime("%A, %d.%m.%Y")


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


def summarize_content(
    content: str,
    summary_focus: str | None = None,
) -> str:
    if len(content) < config.min_content_length:
        return content

    if summary_focus is None:
        summary_focus = (
            "No summary focus provided. Summarize the content in a concise way."
        )

    content_chunks = RecursiveCharacterTextSplitter(
        chunk_size=config.max_content_length,
    ).split_text(content)

    summarizer_llm = init_chat_model(
        **config.summarizer_llm_config,
    ).with_structured_output(ContentSummaryOutput)

    summary = "No summary provided yet."
    for chunk in content_chunks:
        try:
            summarizer_response = summarizer_llm.invoke(
                load_prompt_template(
                    "gaia_agent/prompts/summary-agent-prompt.txt",
                    {
                        "previous_summary": summary,
                        "summary_focus": summary_focus,
                        "content": chunk,
                        "current_date": get_date(),
                    },
                )
            )
            references = "\n".join(
                [
                    f"- {reference}"
                    for reference in summarizer_response.useful_references
                ]
            )
            summary = (
                f"<summary>\n{summarizer_response.summary}\n</summary>\n"
                f"<useful_references>\n{references}\n</useful_references>\n"
            )
        except Exception as e:
            logger.error(f"Failed to summarize content: {e}")
            summary = "Failed to summarize provided content."

    return summary
