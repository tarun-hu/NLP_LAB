"""
Shared utility functions for NLP_LAB.
Includes text helpers, formatting, timings, logging, and metrics helpers.
"""
import time
import logging
import re
from typing import Dict, Any, List

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("NLP_LAB")


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger with the given name."""
    return logging.getLogger(f"NLP_LAB.{name}")


def timer(func):
    """Decorator to measure and log function execution time."""
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        duration = time.perf_counter() - start
        logger.info(f"{func.__name__} executed in {duration:.3f} seconds")
        return result
    return wrapper


def clean_text_basic(text: str) -> str:
    """Basic whitespace normalization and sanitization."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def format_duration(seconds: float) -> str:
    """Format duration in seconds to a human-readable string."""
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.2f} s"
