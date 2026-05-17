"""Configuration management for the news summarizer lab.

Run:
    python config.py

The module does not validate on import so that unit tests can run without real API keys.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable

from dotenv import load_dotenv


load_dotenv()


def _get_int(name: str, default: int) -> int:
    """Read an integer environment variable with a safe default."""
    value = os.getenv(name)
    if value in (None, ""):
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _get_float(name: str, default: float) -> float:
    """Read a float environment variable with a safe default."""
    value = os.getenv(name)
    if value in (None, ""):
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc


@dataclass(frozen=True)
class Config:
    """Application configuration loaded from environment variables."""

    # API keys
    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
    ANTHROPIC_API_KEY: str | None = os.getenv("ANTHROPIC_API_KEY")
    NEWS_API_KEY: str | None = os.getenv("NEWS_API_KEY")

    # Environment
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")

    # API configuration
    MAX_RETRIES: int = _get_int("MAX_RETRIES", 3)
    REQUEST_TIMEOUT: int = _get_int("REQUEST_TIMEOUT", 30)

    # Models
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")

    # Cost control
    DAILY_BUDGET: float = _get_float("DAILY_BUDGET", 5.00)

    # Rate limits: requests per minute
    OPENAI_RPM: int = _get_int("OPENAI_RPM", 500)
    ANTHROPIC_RPM: int = _get_int("ANTHROPIC_RPM", 50)
    NEWS_API_RPM: int = _get_int("NEWS_API_RPM", 100)

    # Reliability settings
    CIRCUIT_FAILURE_THRESHOLD: int = _get_int("CIRCUIT_FAILURE_THRESHOLD", 3)
    CIRCUIT_RECOVERY_TIMEOUT: float = _get_float("CIRCUIT_RECOVERY_TIMEOUT", 30.0)
    BACKOFF_BASE_DELAY: float = _get_float("BACKOFF_BASE_DELAY", 1.0)
    BACKOFF_MAX_DELAY: float = _get_float("BACKOFF_MAX_DELAY", 30.0)

    @classmethod
    def validate(cls, require_anthropic: bool = True) -> None:
        """Validate that required configuration is present.

        Args:
            require_anthropic: Set to False only for testing OpenAI-only workflows.

        Raises:
            ValueError: If required environment variables are missing.
        """
        required: list[tuple[str, str | None]] = [
            ("OPENAI_API_KEY", cls.OPENAI_API_KEY),
            ("NEWS_API_KEY", cls.NEWS_API_KEY),
        ]

        if require_anthropic:
            required.append(("ANTHROPIC_API_KEY", cls.ANTHROPIC_API_KEY))

        missing = [name for name, value in required if not value]

        if missing:
            raise ValueError(
                "Missing required configuration: "
                + ", ".join(missing)
                + "\nCreate a .env file from .env.example and add your API keys."
            )

        print(f"✓ Configuration validated for {cls.ENVIRONMENT} environment")

    @classmethod
    def display_safe_summary(cls) -> None:
        """Print a safe environment summary without revealing secret keys."""
        def present(value: str | None) -> str:
            return "set" if value else "missing"

        print("Environment summary")
        print("-------------------")
        print(f"ENVIRONMENT: {cls.ENVIRONMENT}")
        print(f"OPENAI_API_KEY: {present(cls.OPENAI_API_KEY)}")
        print(f"ANTHROPIC_API_KEY: {present(cls.ANTHROPIC_API_KEY)}")
        print(f"NEWS_API_KEY: {present(cls.NEWS_API_KEY)}")
        print(f"MAX_RETRIES: {cls.MAX_RETRIES}")
        print(f"REQUEST_TIMEOUT: {cls.REQUEST_TIMEOUT}")
        print(f"DAILY_BUDGET: ${cls.DAILY_BUDGET:.2f}")
        print(f"OPENAI_RPM: {cls.OPENAI_RPM}")
        print(f"ANTHROPIC_RPM: {cls.ANTHROPIC_RPM}")
        print(f"NEWS_API_RPM: {cls.NEWS_API_RPM}")


if __name__ == "__main__":
    Config.display_safe_summary()
    Config.validate()
