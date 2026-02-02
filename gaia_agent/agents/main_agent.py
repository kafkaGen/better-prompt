import random
import time
from functools import wraps
from typing import Any
from uuid import uuid4

import openai
from agents import Agent, ModelSettings, RunItem, Runner
from agents.items import MessageOutputItem
from agents.tool import FunctionTool
from openai.types.responses import ResponseOutputMessage, ResponseOutputText

from gaia_agent.config import config
from gaia_agent.logger import get_logger
from gaia_agent.models import SystemInputs, UserInputs
from gaia_agent.tools.python_calculator import python_calculator
from gaia_agent.tools.think import think
from gaia_agent.tools.web_search import web_search
from gaia_agent.tools.youtube_script import get_youtube_video_content


def get_agent(
    system_prompt: str,
    youtube_tool_name: str,
    youtube_tool_description: str,
    think_tool_name: str,
    think_tool_description: str,
    web_search_tool_name: str,
    web_search_tool_description: str,
    # fetch_webpage_text_tool_name: str,
    # fetch_webpage_text_tool_description: str,
    python_calculator_tool_name: str,
    python_calculator_tool_description: str,
) -> Agent:
    return Agent(
        model=config.model,
        model_settings=ModelSettings(**config.model_settings),
        tools=[
            FunctionTool(
                name=web_search_tool_name,
                description=web_search_tool_description,
                params_json_schema={
                    "properties": {
                        "query": {"title": "Query", "type": "string"},
                    },
                    "required": ["query"],
                    "title": "Args",
                    "type": "object",
                },
                on_invoke_tool=web_search,
            ),
            # FunctionTool(
            #     name=fetch_webpage_text_tool_name,
            #     description=fetch_webpage_text_tool_description,
            #     params_json_schema={
            #         "properties": {
            #             "url": {"title": "Url", "type": "string"},
            #         },
            #         "required": ["url"],
            #         "title": "Args",
            #         "type": "object",
            #     },
            #     on_invoke_tool=fetch_webpage_text,
            # ),
            FunctionTool(
                name=python_calculator_tool_name,
                description=python_calculator_tool_description,
                params_json_schema={
                    "properties": {
                        "python_code": {"title": "Python Code", "type": "string"},
                    },
                    "required": ["python_code"],
                    "title": "Args",
                    "type": "object",
                },
                on_invoke_tool=python_calculator,
            ),
            FunctionTool(
                name=youtube_tool_name,
                description=youtube_tool_description,
                params_json_schema={
                    "properties": {
                        "video_url": {"title": "Video Url", "type": "string"},
                        "summary_focus": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "title": "Summary Focus",
                        },
                    },
                    "required": ["video_url"],
                    "title": "Args",
                    "type": "object",
                },
                on_invoke_tool=get_youtube_video_content,
            ),
            FunctionTool(
                name=think_tool_name,
                description=think_tool_description,
                params_json_schema={
                    "properties": {"thought": {"title": "Thought", "type": "string"}},
                    "required": ["thought"],
                    "title": "Args",
                    "type": "object",
                },
                on_invoke_tool=think,
            ),
        ],
        name="General AI Assistant",
        instructions=system_prompt,
    )


def _retry_on_rate_limit(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        delays = [10, 20, 30]
        for attempt in range(len(delays) + 1):
            try:
                return func(*args, **kwargs)
            except openai.RateLimitError:
                if attempt >= len(delays):
                    raise
                delay = delays[attempt] + random.uniform(0, 5)
                logger.warning(
                    "Rate limit hit. Retry %s/%s in %.1fs.",
                    attempt + 1,
                    len(delays),
                    delay,
                )
                time.sleep(delay)

    return wrapper


@_retry_on_rate_limit
def run_agent(
    system_inputs: SystemInputs, user_inputs: UserInputs
) -> tuple[Any, list[RunItem]]:
    prompt = f"""
    <user_request>
    {user_inputs.user_prompt}
    </user_request>
    """.strip()

    if user_inputs.additional_context:
        prompt = f"""
        <additional_context>
        {user_inputs.additional_context}
        </additional_context>
        {prompt}
        """.strip()

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": prompt,
                }
            ],
        }
    ]
    if user_inputs.additional_image_base64:
        messages[0]["content"].append(
            {
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{user_inputs.additional_image_base64}",
                "detail": "auto",
            }
        )

    try:
        agent = get_agent(
            system_prompt=system_inputs.system_prompt,
            youtube_tool_name=system_inputs.youtube_tool_name,
            youtube_tool_description=system_inputs.youtube_tool_description,
            think_tool_name=system_inputs.think_tool_name,
            think_tool_description=system_inputs.think_tool_description,
            web_search_tool_name=system_inputs.web_search_tool_name,
            web_search_tool_description=system_inputs.web_search_tool_description,
            # fetch_webpage_text_tool_name=system_inputs.fetch_webpage_text_tool_name,
            # fetch_webpage_text_tool_description=system_inputs.fetch_webpage_text_tool_description,
            python_calculator_tool_name=system_inputs.python_calculator_tool_name,
            python_calculator_tool_description=system_inputs.python_calculator_tool_description,
        )
        result = Runner.run_sync(
            agent,
            messages,
        )
        return result.final_output, result.new_items
    except Exception as e:
        logger.error(f"Error running agent: {e}")
        return (
            f"Agent failed to run. Error: {e}",
            [
                MessageOutputItem(
                    raw_item=ResponseOutputMessage(
                        id=str(uuid4()),
                        content=[
                            ResponseOutputText(
                                text=f"Agent failed to run. Error: {e}",
                                type="output_text",
                                annotations=[],
                                logprobs=None,
                            )
                        ],
                        role="assistant",
                        status="completed",
                        type="message",
                    ),
                    type="message_output_item",
                    agent=agent,
                ),
            ],
        )


logger = get_logger(__name__)
