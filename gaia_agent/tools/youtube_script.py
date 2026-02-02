import json
from typing import Any

from agents import RunContextWrapper
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    YouTubeTranscriptApiException,
)
from yt_dlp import YoutubeDL

from gaia_agent.exception import InvalidYouTubeVideoURL
from gaia_agent.logger import get_logger
from gaia_agent.utils import summarize_content

logger = get_logger(__name__)
yta = YouTubeTranscriptApi()


def get_video_id(video_url: str) -> str:
    try:
        if "v=" in video_url:
            video_id = video_url.split("v=")[1].split("&")[0][:11]
        elif "youtu.be" in video_url:
            video_id = video_url.split("/")[-1].split("?")[0][:11]
        else:
            raise InvalidYouTubeVideoURL(f"Invalid video URL: {video_url}")
    except (IndexError, InvalidYouTubeVideoURL) as e:
        raise InvalidYouTubeVideoURL(
            f"Invalid YouTube video URL - {video_url}. Available formats: "
            "https://www.youtube.com/watch?v=<video_id> or "
            "https://youtu.be/<video_id>."
        ) from e

    return video_id


def get_youtube_title(video_url: str) -> str:
    ydl_opts = {"quiet": True, "skip_download": True, "no_warnings": True}
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(video_url, download=False)

    return info.get("title")


def get_youtube_transcript(video_id: str) -> str:
    try:
        video_data = yta.fetch(video_id)
    except NoTranscriptFound:
        video_data = next(iter(yta.list(video_id))).fetch()

    transcript = "".join([snippet.text for snippet in video_data.snippets])
    transcript = transcript.replace("\xa0", " ").replace("\n", "")
    return transcript


# function tool
async def get_youtube_video_content(
    ctx: RunContextWrapper[Any],
    args: str,
) -> str:
    """
    YouTube Video Content Extractor - extracts and summarizes video transcripts.

    WHEN TO USE:
    - Need to analyze, summarize, or extract information from YouTube videos

    CAPABILITIES:
    - Provides summarization of video content
    - Supports focused summarization on specific topics/themes

    REQUIREMENTS:
    - Provide complete YouTube URL (youtube.com/watch?v=... or youtu.be/...)
    - Use summary_focus parameter to target specific aspects when needed

    Args:
        video_url (str): Complete YouTube video URL in supported format.
        summary_focus (str | None): Optional focus topic for targeted summarization.
    """
    args = json.loads(args)
    video_url = args.get("video_url", "")
    summary_focus = args.get("summary_focus")

    try:
        try:
            video_id = get_video_id(video_url)
        except InvalidYouTubeVideoURL as e:
            logger.error(f"Error getting YouTube video ID: {e}")
            summary = f"ERROR: {e}"
            return summary

        try:
            video_transcript = get_youtube_transcript(video_id)
        except YouTubeTranscriptApiException as e:
            logger.error(f"Unable to fetch YouTube transcript: {e}")
            summary = (
                "ERROR: Unable to fetch YouTube transcript to video with URL "
                f"{video_url}. Mostly video is unavailable."
            )
            return summary

        try:
            video_title = get_youtube_title(video_url)
        except Exception as e:
            logger.error(f"Error getting YouTube video title: {e}")
            video_title = ""

        content = f"{video_title}\n\n{video_transcript}".strip()

        summary = summarize_content(content, summary_focus)

        return summary
    except Exception as e:
        logger.error(f"Error getting YouTube video content: {e}")
        return f"ERROR in tool: {e}"
