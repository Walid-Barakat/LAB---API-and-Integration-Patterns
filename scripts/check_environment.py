"""Environment checker for beginners.

Run:
    python scripts/check_environment.py

This does not print or expose secret API keys.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = [
    ".env.example",
    ".gitignore",
    "requirements.txt",
    "config.py",
    "reliability.py",
    "news_api.py",
    "llm_providers.py",
    "summarizer.py",
    "test_summarizer.py",
    "main.py",
    "notebooks/news_summarizer_lab.ipynb",
]


def check_python() -> None:
    """Check Python version."""
    print("Python")
    print("------")
    print(f"Executable: {sys.executable}")
    print(f"Version: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")

    if sys.version_info < (3, 10):
        print("✗ Python 3.10+ is required.")
    else:
        print("✓ Python version is OK.")


def check_files() -> None:
    """Check expected lab files exist."""
    print("\nProject files")
    print("-------------")
    for relative in REQUIRED_FILES:
        path = ROOT / relative
        print(("✓" if path.exists() else "✗") + f" {relative}")


def check_packages() -> None:
    """Check import availability for required packages."""
    print("\nPython packages")
    print("---------------")
    packages = [
        "openai",
        "anthropic",
        "requests",
        "dotenv",
        "aiohttp",
        "tiktoken",
        "pytest",
        "jupyter",
        "ipykernel",
    ]

    for package in packages:
        available = importlib.util.find_spec(package) is not None
        print(("✓" if available else "✗") + f" {package}")


def main() -> None:
    """Run all checks."""
    check_python()
    check_files()
    check_packages()

    print("\nNext steps")
    print("----------")
    print("1. Copy .env.example to .env and add real API keys.")
    print("2. Run: python config.py")
    print("3. Run: pytest test_summarizer.py -v")
    print("4. Run: python main.py")


if __name__ == "__main__":
    main()
