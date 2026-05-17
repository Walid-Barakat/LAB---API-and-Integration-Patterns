"""Unit tests for the news summarizer lab."""

from __future__ import annotations

from unittest.mock import Mock, patch

import pytest

from llm_providers import CostTracker, LLMProviders, count_tokens
from news_api import NewsAPI
from reliability import CircuitBreaker, backoff_delay
from summarizer import NewsSummarizer


class TestCostTracker:
    """Test cost tracking functionality."""

    def test_track_request(self) -> None:
        """Cost tracker stores request records and adds total cost."""
        tracker = CostTracker()
        cost = tracker.track_request("openai", "gpt-4o-mini", 100, 500)

        assert cost > 0
        assert tracker.total_cost == cost
        assert len(tracker.requests) == 1

    def test_get_summary(self) -> None:
        """Summary combines token totals across providers."""
        tracker = CostTracker()
        tracker.track_request("openai", "gpt-4o-mini", 100, 200)
        tracker.track_request("anthropic", "claude-3-5-sonnet-20241022", 150, 300)

        summary = tracker.get_summary()

        assert summary["total_requests"] == 2
        assert summary["total_cost"] > 0
        assert summary["total_input_tokens"] == 250
        assert summary["total_output_tokens"] == 500

    def test_budget_check(self) -> None:
        """Budget checker raises after budget is exceeded."""
        tracker = CostTracker()
        tracker.track_request("openai", "gpt-4o-mini", 100, 100)
        tracker.check_budget(10.00)

        tracker.total_cost = 15.00
        with pytest.raises(RuntimeError, match="budget.*exceeded"):
            tracker.check_budget(10.00)


class TestReliabilityHelpers:
    """Test backoff and circuit breaker behavior."""

    def test_backoff_without_jitter(self) -> None:
        """Backoff doubles delay when jitter is disabled."""
        assert backoff_delay(0, base_delay=1, jitter=False) == 1
        assert backoff_delay(1, base_delay=1, jitter=False) == 2
        assert backoff_delay(2, base_delay=1, jitter=False) == 4

    def test_circuit_breaker_opens_after_threshold(self) -> None:
        """Circuit opens after too many failures."""
        breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=60)

        assert breaker.can_call() is True
        breaker.record_failure()
        assert breaker.get_status()["state"] == "closed"

        breaker.record_failure()
        assert breaker.get_status()["state"] == "open"
        assert breaker.can_call() is False

    def test_circuit_breaker_resets_on_success(self) -> None:
        """Successful call closes and resets circuit."""
        breaker = CircuitBreaker(failure_threshold=1, recovery_timeout=60)
        breaker.record_failure()
        breaker.record_success()

        assert breaker.get_status()["state"] == "closed"
        assert breaker.get_status()["failure_count"] == 0


class TestTokenCounting:
    """Test token counting."""

    def test_count_tokens(self) -> None:
        """Token count should be positive for non-empty text."""
        text = "Hello, how are you?"
        count = count_tokens(text)

        assert count > 0
        assert count <= len(text)


class TestNewsAPI:
    """Test News API integration with mocked HTTP."""

    @patch("news_api.requests.get")
    def test_fetch_top_headlines(self, mock_get: Mock) -> None:
        """NewsAPI normalizes a successful response."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "status": "ok",
            "articles": [
                {
                    "title": "Test Article",
                    "description": "Test description",
                    "content": "Test content",
                    "url": "https://example.com",
                    "source": {"name": "Test Source"},
                    "publishedAt": "2026-01-19",
                }
            ],
        }
        mock_get.return_value = mock_response

        api = NewsAPI(api_key="test-key")
        articles = api.fetch_top_headlines(max_articles=1)

        assert len(articles) == 1
        assert articles[0]["title"] == "Test Article"
        assert articles[0]["source"] == "Test Source"


class TestLLMProviders:
    """Test LLM provider integration with mocked clients."""

    def test_ask_openai(self) -> None:
        """OpenAI response is extracted and cost is tracked."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test response"))]
        mock_client.chat.completions.create.return_value = mock_response

        providers = LLMProviders(openai_client=mock_client, anthropic_client=Mock())
        response = providers.ask_openai("Test prompt")

        assert response == "Test response"
        assert mock_client.chat.completions.create.called
        assert providers.cost_tracker.get_summary()["total_requests"] == 1

    def test_ask_anthropic(self) -> None:
        """Anthropic response is extracted and cost is tracked."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.content = [Mock(text="Anthropic response")]
        mock_client.messages.create.return_value = mock_response

        providers = LLMProviders(openai_client=Mock(), anthropic_client=mock_client)
        response = providers.ask_anthropic("Test prompt")

        assert response == "Anthropic response"
        assert mock_client.messages.create.called
        assert providers.cost_tracker.get_summary()["total_requests"] == 1

    def test_fallback_from_openai_to_anthropic(self) -> None:
        """Fallback returns Anthropic response if OpenAI fails."""
        openai_client = Mock()
        openai_client.chat.completions.create.side_effect = RuntimeError("OpenAI down")

        anthropic_client = Mock()
        anthropic_response = Mock()
        anthropic_response.content = [Mock(text="Fallback response")]
        anthropic_client.messages.create.return_value = anthropic_response

        providers = LLMProviders(
            openai_client=openai_client,
            anthropic_client=anthropic_client,
        )
        result = providers.ask_with_fallback("Test prompt", primary="openai")

        assert result["provider"] == "anthropic"
        assert result["response"] == "Fallback response"


class TestNewsSummarizer:
    """Test news summarizer workflow."""

    def test_initialization(self) -> None:
        """Summarizer accepts injected dependencies."""
        news_api = Mock()
        providers = Mock()
        summarizer = NewsSummarizer(news_api=news_api, llm_providers=providers)

        assert summarizer.news_api is news_api
        assert summarizer.llm_providers is providers

    def test_summarize_article(self) -> None:
        """Article summarization calls OpenAI then Anthropic."""
        providers = Mock()
        providers.ask_openai.return_value = "Test summary"
        providers.ask_anthropic.return_value = "Positive sentiment"

        summarizer = NewsSummarizer(news_api=Mock(), llm_providers=providers)
        article = {
            "title": "Test Article",
            "description": "Test description",
            "content": "Test content",
            "url": "https://example.com",
            "source": "Test Source",
            "published_at": "2026-01-19",
        }

        result = summarizer.summarize_article(article)

        assert result["title"] == "Test Article"
        assert result["summary"] == "Test summary"
        assert result["sentiment"] == "Positive sentiment"
        assert providers.ask_openai.called
        assert providers.ask_anthropic.called

    def test_openai_summary_fallback(self) -> None:
        """If OpenAI summary fails, Anthropic produces the summary."""
        providers = Mock()
        providers.ask_openai.side_effect = [RuntimeError("OpenAI down"), "OpenAI sentiment"]
        providers.ask_anthropic.side_effect = ["Fallback summary", "Anthropic sentiment"]

        summarizer = NewsSummarizer(news_api=Mock(), llm_providers=providers)
        article = {
            "title": "Fallback Article",
            "description": "Description",
            "content": "Content",
            "url": "https://example.com",
            "source": "Source",
            "published_at": "2026-01-19",
        }

        result = summarizer.summarize_article(article)

        assert result["summary"] == "Fallback summary"
        assert result["summary_provider"] == "anthropic"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
