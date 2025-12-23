from pydantic import BaseModel


class ContentSummaryOutput(BaseModel):
    summary: str
    useful_references: list[str]


class SystemInputs(BaseModel):
    system_prompt: str

    web_search_tool_name: str = "web_search"
    web_search_tool_description: str = "Search the internet for the most recent and relevant public information on provided topic."

    # fetch_webpage_text_tool_name: str = "fetch_webpage_text"
    # fetch_webpage_text_tool_description: str = (
    #     "Extract full text content from given web URLs."
    # )

    python_calculator_tool_name: str = "python_calculator"
    python_calculator_tool_description: str = (
        "Calculator - deterministic Python execution for math and data operations."
    )

    youtube_tool_name: str = "get_youtube_video_content"
    youtube_tool_description: str = "Get the content of a YouTube video"

    think_tool_name: str = "think"
    think_tool_description: str = (
        "Pause to think, plan, and reflect on tasks or problems before taking action"
    )


class UserInputs(BaseModel):
    user_prompt: str
    additional_context: str | None = None
    additional_image_base64: str | None = None
