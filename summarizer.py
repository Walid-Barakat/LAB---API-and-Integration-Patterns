"""Core news summarizer workflow."""

from __future__ import annotations

import asyncio
from typing import Any

from llm_providers import LLMProviders
from news_api import NewsAPI


class NewsSummarizer:
    """Summarize news articles using multiple LLM providers."""

    def __init__(
        self,
        news_api: NewsAPI | None = None,
        llm_providers: LLMProviders | None = None,
    ) -> None:
        self.news_api = news_api or NewsAPI()
        self.llm_providers = llm_providers or LLMProviders()

    def summarize_article(self, article: dict[str, str]) -> dict[str, str]:
        """Summarize one article and analyze the summary sentiment.

        Workflow:
            1. Use OpenAI for the first summary.
            2. If OpenAI fails, use Anthropic as the fallback summarizer.
            3. Use Anthropic for sentiment analysis.
            4. If Anthropic sentiment fails, use OpenAI as a fallback.
        """
        title = article.get("title", "")
        print(f"\nProcessing: {title[:70]}...")

        article_text = f"""Title: {article.get('title', '')}
Description: {article.get('description', '')}
Content: {article.get('content', '')[:750]}"""

        summary_prompt = f"""Summarize this news article in 2-3 sentences.

{article_text}
"""

        summary_provider = "openai"

        try:
            print(" → Summarizing with OpenAI...")
            summary = self.llm_providers.ask_openai(summary_prompt)
            print(" ✓ Summary generated")
        except Exception as exc:
            print(f" ✗ OpenAI summarization failed: {exc}")
            print(" → Falling back to Anthropic for summary...")
            summary = self.llm_providers.ask_anthropic(summary_prompt)
            summary_provider = "anthropic"

        sentiment_prompt = f"""Analyze the sentiment of this news summary.

Summary:
{summary}

Return:
- Overall sentiment: positive, negative, neutral, or mixed
- Confidence: 0-100%
- Key emotional tone

Keep it to 2-3 sentences.
"""

        sentiment_provider = "anthropic"

        try:
            print(" → Analyzing sentiment with Anthropic...")
            sentiment = self.llm_providers.ask_anthropic(sentiment_prompt)
            print(" ✓ Sentiment analyzed")
        except Exception as exc:
            print(f" ✗ Anthropic sentiment failed: {exc}")
            print(" → Falling back to OpenAI for sentiment...")
            sentiment = self.llm_providers.ask_openai(sentiment_prompt)
            sentiment_provider = "openai"

        return {
            "title": article.get("title", ""),
            "source": article.get("source", ""),
            "url": article.get("url", ""),
            "summary": summary,
            "summary_provider": summary_provider,
            "sentiment": sentiment,
            "sentiment_provider": sentiment_provider,
            "published_at": article.get("published_at", ""),
        }

    def process_articles(self, articles: list[dict[str, str]]) -> list[dict[str, str]]:
        """Process many articles one by one without stopping on one failure."""
        results: list[dict[str, str]] = []

        for article in articles:
            try:
                results.append(self.summarize_article(article))
            except Exception as exc:
                print(f"✗ Failed to process article: {exc}")

        return results

    def generate_report(self, results: list[dict[str, str]]) -> None:
        """Print a readable news and cost report."""
        print("\n" + "=" * 80)
        print("NEWS SUMMARY REPORT")
        print("=" * 80)

        for index, result in enumerate(results, start=1):
            print(f"\n{index}. {result['title']}")
            print(f"   Source: {result['source']} | Published: {result['published_at']}")
            print(f"   URL: {result['url']}")
            print(f"\n   SUMMARY ({result.get('summary_provider', 'unknown')}):")
            print(f"   {result['summary']}")
            print(f"\n   SENTIMENT ({result.get('sentiment_provider', 'unknown')}):")
            print(f"   {result['sentiment']}")
            print(f"\n   {'-' * 76}")

        summary = self.llm_providers.cost_tracker.get_summary()
        total_tokens = summary["total_input_tokens"] + summary["total_output_tokens"]

        print("\n" + "=" * 80)
        print("COST SUMMARY")
        print("=" * 80)
        print(f"Total requests: {summary['total_requests']}")
        print(f"Total cost: ${summary['total_cost']:.4f}")
        print(f"Total tokens: {total_tokens:,}")
        print(f"  Input: {summary['total_input_tokens']:,}")
        print(f"  Output: {summary['total_output_tokens']:,}")
        print(f"Average cost per request: ${summary['average_cost']:.6f}")
        print("=" * 80)


class AsyncNewsSummarizer(NewsSummarizer):
    """Async wrapper that processes multiple articles concurrently.

    The provider SDK calls are synchronous in this lab version, so this uses
    asyncio.to_thread. For a fully async implementation, call provider HTTP
    endpoints with an async HTTP client.
    """

    async def summarize_article_async(self, article: dict[str, str]) -> dict[str, str]:
        """Run summarize_article in a worker thread."""
        return await asyncio.to_thread(self.summarize_article, article)

    async def process_articles_async(
        self,
        articles: list[dict[str, str]],
        max_concurrent: int = 3,
    ) -> list[dict[str, str]]:
        """Process articles concurrently with a safety limit."""
        semaphore = asyncio.Semaphore(max_concurrent)

        async def process_with_limit(article: dict[str, str]) -> dict[str, str] | Exception:
            async with semaphore:
                try:
                    return await self.summarize_article_async(article)
                except Exception as exc:
                    return exc

        tasks = [process_with_limit(article) for article in articles]
        raw_results = await asyncio.gather(*tasks)
        return [item for item in raw_results if not isinstance(item, Exception)]


def demo() -> None:
    """Fetch two articles and run the summarizer."""
    summarizer = NewsSummarizer()
    articles = summarizer.news_api.fetch_top_headlines(category="technology", max_articles=2)

    if not articles:
        print("No articles fetched. Check your News API key.")
        return

    results = summarizer.process_articles(articles)
    summarizer.generate_report(results)


if __name__ == "__main__":
    demo()
