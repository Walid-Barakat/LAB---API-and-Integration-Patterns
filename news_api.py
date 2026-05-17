"""News API integration module."""

from __future__ import annotations

from typing import Any

import requests

from config import Config
from reliability import RateLimiter, retry_with_backoff


class NewsAPI:
    """Fetch news articles from NewsAPI."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or Config.NEWS_API_KEY
        self.base_url = "https://newsapi.org/v2"
        self.rate_limiter = RateLimiter(Config.NEWS_API_RPM)

    def fetch_top_headlines(
        self,
        category: str = "technology",
        country: str = "us",
        max_articles: int = 5,
    ) -> list[dict[str, str]]:
        """Fetch top headlines.

        Args:
            category: News category, for example technology, business, or health.
            country: Country code, for example us or gb.
            max_articles: Maximum number of articles to return.

        Returns:
            A list of normalized article dictionaries.
        """
        if not self.api_key:
            raise ValueError("NEWS_API_KEY is missing. Add it to your .env file.")

        self.rate_limiter.wait()

        url = f"{self.base_url}/top-headlines"
        params: dict[str, Any] = {
            "apiKey": self.api_key,
            "category": category,
            "country": country,
            "pageSize": max_articles,
        }

        def request_news() -> requests.Response:
            response = requests.get(url, params=params, timeout=Config.REQUEST_TIMEOUT)
            response.raise_for_status()
            return response

        try:
            response = retry_with_backoff(
                request_news,
                max_retries=Config.MAX_RETRIES,
                base_delay=Config.BACKOFF_BASE_DELAY,
                max_delay=Config.BACKOFF_MAX_DELAY,
                jitter=True,
                retry_exceptions=(requests.exceptions.RequestException,),
                label="NewsAPI request",
            )
            data = response.json()

            if data.get("status") != "ok":
                raise RuntimeError(f"News API error: {data.get('message', 'unknown error')}")

            articles = data.get("articles", [])
            processed_articles: list[dict[str, str]] = []

            for article in articles:
                processed_articles.append(
                    {
                        "title": article.get("title") or "",
                        "description": article.get("description") or "",
                        "content": article.get("content") or "",
                        "url": article.get("url") or "",
                        "source": (article.get("source") or {}).get("name", "Unknown"),
                        "published_at": article.get("publishedAt") or "",
                    }
                )

            print(f"✓ Fetched {len(processed_articles)} articles from News API")
            return processed_articles

        except requests.exceptions.RequestException as exc:
            print(f"✗ Error fetching news: {exc}")
            return []


if __name__ == "__main__":
    api = NewsAPI()
    articles = api.fetch_top_headlines(category="technology", max_articles=3)

    for index, article in enumerate(articles, start=1):
        print(f"\n{index}. {article['title']}")
        print(f"   Source: {article['source']}")
        print(f"   URL: {article['url']}")
