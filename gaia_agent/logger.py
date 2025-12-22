import logging
import os
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler

from gaia_agent.config import config

BASE_LOGGER_NAME = "gaia-agent"


class ColorFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG: "\033[36m",  # Cyan
        logging.INFO: "\033[32m",  # Green
        logging.WARNING: "\033[33m",  # Yellow
        logging.ERROR: "\033[31m",  # Red
        logging.CRITICAL: "\033[35m",  # Magenta
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelno, "")
        message = super().format(record)
        return f"{color}{message}{self.RESET}"


def _setup_base_logger() -> logging.Logger:
    logger = logging.getLogger(BASE_LOGGER_NAME)

    if getattr(logger, "_configured", False):
        return logger

    logger.setLevel(config.logger_level)

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    formatter = logging.Formatter(fmt, datefmt)
    color_formatter = ColorFormatter(fmt, datefmt)

    # Console handler with colors
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(color_formatter)
    logger.addHandler(console_handler)

    # File handler with rotation
    filename = f"logs/gaia-agent/{datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S')}.log"
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    file_handler = RotatingFileHandler(
        filename,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = True
    logger._configured = True

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    base_logger = _setup_base_logger()

    if name is None or name == BASE_LOGGER_NAME:
        return base_logger

    return logging.getLogger(f"{BASE_LOGGER_NAME}.{name}")
