"""Main application entry point."""

from __future__ import annotations

import asyncio
import sys

from config import Config
from summarizer import AsyncNewsSummarizer, NewsSummarizer


VALID_CATEGORIES = {"business", "entertainment", "general", "health", "science", "sports", "technology"}


def _ask_category() -> str:
    """Ask the user for a NewsAPI category."""
    category = input(
        "\nEnter news category "
        "(technology/business/health/general/science/sports): "
    ).strip().lower()

    if not category:
        return "technology"

    if category not in VALID_CATEGORIES:
        print(f"Unknown category {category!r}. Using technology.")
        return "technology"

    return category


def _ask_num_articles() -> int:
    """Ask the user for article count and clamp it to 1-10."""
    raw = input("How many articles to process? (1-10): ").strip()

    try:
        num_articles = int(raw)
    except ValueError:
        return 3

    return max(1, min(10, num_articles))


def main() -> None:
    """Run the interactive news summarizer."""
    print("=" * 80)
    print("NEWS SUMMARIZER - Multi-Provider Edition")
    print("=" * 80)

    try:
        Config.validate()
    except ValueError as exc:
        print(f"\n✗ Configuration problem:\n{exc}")
        sys.exit(1)

    category = _ask_category()
    num_articles = _ask_num_articles()
    use_async = input("Use async processing? (y/n): ").strip().lower() == "y"

    print(f"\nFetching {num_articles} articles from category: {category}")

    try:
        if use_async:
            summarizer = AsyncNewsSummarizer()
            articles = summarizer.news_api.fetch_top_headlines(
                category=category,
                max_articles=num_articles,
            )
            if articles:
                print(f"\nProcessing {len(articles)} articles concurrently...")
                results = asyncio.run(
                    summarizer.process_articles_async(articles, max_concurrent=3)
                )
                summarizer.generate_report(results)
        else:
            summarizer = NewsSummarizer()
            articles = summarizer.news_api.fetch_top_headlines(
                category=category,
                max_articles=num_articles,
            )
            if articles:
                print(f"\nProcessing {len(articles)} articles...")
                results = summarizer.process_articles(articles)
                summarizer.generate_report(results)

        print("\n✓ Processing complete!")

    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
        sys.exit(0)
    except Exception as exc:
        print(f"\n✗ Error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
