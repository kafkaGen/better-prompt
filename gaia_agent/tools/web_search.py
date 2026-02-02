import json
from typing import Any

from agents import RunContextWrapper
from tavily import TavilyClient

from gaia_agent.logger import get_logger

tavily_client = TavilyClient()

logger = get_logger(__name__)


# function tool
async def web_search(
    ctx: RunContextWrapper[Any],
    args: str,
) -> str:
    """
    Search the internet for the most recent and relevant public information
    on provided topic.

    Usage Note:
        Use this tool when you need to find fresh information not present in the
        assistant's memory to answer the user's question.

    Args:
        query (str): A natural language question or topic for search engine.
    """
    args = json.loads(args)
    query = args.get("query", "")

    try:
        response = tavily_client.search(
            query=query,
            search_depth="advanced",
            max_results=3,
        )
        result_str = json.dumps(response["results"], indent=4)

        return result_str

    except Exception as e:
        logger.error(f"Error searching the internet: {e}")
        return f"ERROR in tool: {e}"


# function tool
async def fetch_webpage_text(
    ctx: RunContextWrapper[Any],
    args: str,
) -> dict:
    """
    Extract full text content from given web URLs.

    Args:
        urls (str or List[str]): One or more URLs to extract content from.
                                    Example: "https://example.com" or ["https://a.com",
                                    "https://b.com"]

    Returns:
        dict: A structured dictionary with:
            - results (List[dict]): Each entry includes:
                - url (str)
                - title (str)
                - content (str): cleaned readable text
                - metadata (dict)

    Usage Note:
        Use this tool when URLs are known and full article or page content is
        needed for deeper analysis.
    """
    args = json.loads(args)
    url = args.get("url", "")

    response = tavily_client.extract(
        urls=url,
        extract_depth="advanced",
        include_images=False,
    )
    try:
        result_str = json.dumps(response["results"][0], indent=4)
    except Exception:
        result_str = "failed to fetch webpage text."

    return result_str
