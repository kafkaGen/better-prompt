from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # secrets
    openai_api_key: SecretStr
    tavily_api_key: SecretStr
    e2b_api_key: SecretStr

    # main agent
    model: str = "gpt-4.1"
    model_settings: dict = {
        "temperature": 0.3,
    }

    # summarization
    summarizer_llm_config: dict = {
        "model": "gpt-4o-mini",
        "temperature": 0.3,
    }
    min_content_length: int = 100
    max_content_length: int = 10000

    logger_level: str = "DEBUG"


config = Config()
