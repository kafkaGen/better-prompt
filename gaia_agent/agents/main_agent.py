from agents import Agent, ModelSettings, Runner
from agents.tool import FunctionTool

from gaia_agent.config import config
from gaia_agent.models import Inputs
from gaia_agent.tools.python_calculator import python_calculator
from gaia_agent.tools.think import think
from gaia_agent.tools.web_search import fetch_webpage_text, web_search
from gaia_agent.tools.youtube_script import get_youtube_video_content

AGENT = None


def get_agent(
    system_prompt: str,
    youtube_tool_name: str,
    youtube_tool_description: str,
    think_tool_name: str,
    think_tool_description: str,
    web_search_tool_name: str,
    web_search_tool_description: str,
    fetch_webpage_text_tool_name: str,
    fetch_webpage_text_tool_description: str,
    python_calculator_tool_name: str,
    python_calculator_tool_description: str,
) -> Agent:
    global AGENT
    if AGENT is None:
        AGENT = Agent(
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
                FunctionTool(
                    name=fetch_webpage_text_tool_name,
                    description=fetch_webpage_text_tool_description,
                    params_json_schema={
                        "properties": {
                            "url": {"title": "Url", "type": "string"},
                        },
                        "required": ["url"],
                        "title": "Args",
                        "type": "object",
                    },
                    on_invoke_tool=fetch_webpage_text,
                ),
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
                        "properties": {
                            "thought": {"title": "Thought", "type": "string"}
                        },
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
    return AGENT


def run_agent(inputs: Inputs) -> str:
    result = Runner.run_sync(
        get_agent(
            system_prompt=inputs.system_prompt,
            youtube_tool_name=inputs.youtube_tool_name,
            youtube_tool_description=inputs.youtube_tool_description,
            think_tool_name=inputs.think_tool_name,
            think_tool_description=inputs.think_tool_description,
            web_search_tool_name=inputs.web_search_tool_name,
            web_search_tool_description=inputs.web_search_tool_description,
            fetch_webpage_text_tool_name=inputs.fetch_webpage_text_tool_name,
            fetch_webpage_text_tool_description=inputs.fetch_webpage_text_tool_description,
            python_calculator_tool_name=inputs.python_calculator_tool_name,
            python_calculator_tool_description=inputs.python_calculator_tool_description,
        ),
        inputs.user_prompt,
    )
    return result.final_output
