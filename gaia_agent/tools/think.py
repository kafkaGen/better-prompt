import json
from typing import Any

from agents import RunContextWrapper


# function tool
async def think(
    ctx: RunContextWrapper[Any],
    args: str,
) -> str:
    """
    Pause to think, plan, and reflect on tasks or problems before taking action.

    This tool allows systematic reasoning, planning, and reflection without
    performing any external actions or modifying data. Use it to break down complex
    problems, analyze previous attempts, plan next steps, or reflect on results
    before proceeding.

    Args:
        thought (str): The reasoning, planning, or reflection content. Can include:
            - Problem analysis and breakdown
            - Step-by-step planning for complex tasks
            - Review of previous attempts and lessons learned
            - Reflection on tool results and next actions
            - Strategic thinking about approach or methodology
    """
    args = json.loads(args)
    thought = args.get("thought", "")
    return thought
