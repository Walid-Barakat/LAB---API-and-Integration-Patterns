"""LLM provider integration with fallback support, cost tracking, and reliability."""

from __future__ import annotations

from typing import Any

from config import Config
from reliability import CircuitBreaker, RateLimiter, retry_with_backoff

try:
    import tiktoken
except ImportError:  # pragma: no cover - handled by requirements.txt in real runs
    tiktoken = None

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]

try:
    from anthropic import Anthropic
except ImportError:  # pragma: no cover
    Anthropic = None  # type: ignore[assignment]


# Pricing is per million tokens. Update these values if your provider pricing changes.
PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
}


class CostTracker:
    """Track estimated API costs across providers."""

    def __init__(self) -> None:
        self.total_cost = 0.0
        self.requests: list[dict[str, Any]] = []

    def track_request(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Track one model request and return its estimated cost."""
        pricing = PRICING.get(model, {"input": 3.0, "output": 15.0})
        input_cost = (input_tokens / 1_000_000) * pricing["input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]
        cost = input_cost + output_cost

        self.total_cost += cost
        self.requests.append(
            {
                "provider": provider,
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost": cost,
            }
        )

        return cost

    def get_summary(self) -> dict[str, float | int]:
        """Return cost summary statistics."""
        total_input = sum(item["input_tokens"] for item in self.requests)
        total_output = sum(item["output_tokens"] for item in self.requests)

        return {
            "total_requests": len(self.requests),
            "total_cost": self.total_cost,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "average_cost": self.total_cost / max(len(self.requests), 1),
        }

    def check_budget(self, daily_budget: float) -> None:
        """Raise if the estimated budget has been exceeded."""
        if self.total_cost >= daily_budget:
            raise RuntimeError(
                f"Daily budget of ${daily_budget:.2f} exceeded! "
                f"Current: ${self.total_cost:.2f}"
            )

        percent_used = (self.total_cost / daily_budget) * 100
        if percent_used >= 90:
            print(f"⚠ Warning: {percent_used:.1f}% of daily budget used")


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Count tokens in text with tiktoken, or estimate when unavailable."""
    if not text:
        return 0

    if tiktoken is None:
        return max(1, len(text) // 4)

    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except Exception:
        return max(1, len(text) // 4)


class LLMProviders:
    """Manage OpenAI and Anthropic with fallback, rate limiting, and circuit breakers."""

    def __init__(
        self,
        openai_client: Any | None = None,
        anthropic_client: Any | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        if openai_client is not None:
            self.openai_client = openai_client
        elif OpenAI is not None and Config.OPENAI_API_KEY:
            self.openai_client = OpenAI(api_key=Config.OPENAI_API_KEY)
        else:
            self.openai_client = None

        if anthropic_client is not None:
            self.anthropic_client = anthropic_client
        elif Anthropic is not None and Config.ANTHROPIC_API_KEY:
            self.anthropic_client = Anthropic(api_key=Config.ANTHROPIC_API_KEY)
        else:
            self.anthropic_client = None

        self.cost_tracker = cost_tracker or CostTracker()

        self.openai_limiter = RateLimiter(Config.OPENAI_RPM)
        self.anthropic_limiter = RateLimiter(Config.ANTHROPIC_RPM)

        self.openai_breaker = CircuitBreaker(
            failure_threshold=Config.CIRCUIT_FAILURE_THRESHOLD,
            recovery_timeout=Config.CIRCUIT_RECOVERY_TIMEOUT,
            name="openai",
        )
        self.anthropic_breaker = CircuitBreaker(
            failure_threshold=Config.CIRCUIT_FAILURE_THRESHOLD,
            recovery_timeout=Config.CIRCUIT_RECOVERY_TIMEOUT,
            name="anthropic",
        )

    def _ensure_openai(self) -> None:
        if self.openai_client is None:
            raise RuntimeError(
                "OpenAI client is not available. Install openai and set OPENAI_API_KEY."
            )

    def _ensure_anthropic(self) -> None:
        if self.anthropic_client is None:
            raise RuntimeError(
                "Anthropic client is not available. Install anthropic and set ANTHROPIC_API_KEY."
            )

    def ask_openai(self, prompt: str, model: str | None = None) -> str:
        """Ask OpenAI for a text response."""
        self._ensure_openai()

        if not self.openai_breaker.can_call():
            raise RuntimeError(f"OpenAI circuit is open: {self.openai_breaker.get_status()}")

        model = model or Config.OPENAI_MODEL
        input_tokens = count_tokens(prompt, model)

        def call() -> str:
            self.openai_limiter.wait()
            response = self.openai_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.choices[0].message.content or ""

        try:
            output_text = retry_with_backoff(
                call,
                max_retries=Config.MAX_RETRIES,
                base_delay=Config.BACKOFF_BASE_DELAY,
                max_delay=Config.BACKOFF_MAX_DELAY,
                jitter=True,
                label="OpenAI request",
            )
            self.openai_breaker.record_success()
        except Exception:
            self.openai_breaker.record_failure()
            raise

        output_tokens = count_tokens(output_text, model)
        self.cost_tracker.track_request("openai", model, input_tokens, output_tokens)
        self.cost_tracker.check_budget(Config.DAILY_BUDGET)

        return output_text

    def ask_anthropic(self, prompt: str, model: str | None = None) -> str:
        """Ask Anthropic Claude for a text response."""
        self._ensure_anthropic()

        if not self.anthropic_breaker.can_call():
            raise RuntimeError(
                f"Anthropic circuit is open: {self.anthropic_breaker.get_status()}"
            )

        model = model or Config.ANTHROPIC_MODEL
        input_tokens = count_tokens(prompt, model)

        def call() -> str:
            self.anthropic_limiter.wait()
            response = self.anthropic_client.messages.create(
                model=model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text

        try:
            output_text = retry_with_backoff(
                call,
                max_retries=Config.MAX_RETRIES,
                base_delay=Config.BACKOFF_BASE_DELAY,
                max_delay=Config.BACKOFF_MAX_DELAY,
                jitter=True,
                label="Anthropic request",
            )
            self.anthropic_breaker.record_success()
        except Exception:
            self.anthropic_breaker.record_failure()
            raise

        output_tokens = count_tokens(output_text, model)
        self.cost_tracker.track_request("anthropic", model, input_tokens, output_tokens)
        self.cost_tracker.check_budget(Config.DAILY_BUDGET)

        return output_text

    def ask_with_fallback(self, prompt: str, primary: str = "openai") -> dict[str, str]:
        """Ask one provider and fall back to the other provider on failure.

        Args:
            prompt: User prompt.
            primary: "openai" or "anthropic".

        Returns:
            Dictionary with provider used and response.
        """
        if primary not in {"openai", "anthropic"}:
            raise ValueError("primary must be 'openai' or 'anthropic'")

        ordered_providers = (
            ["openai", "anthropic"] if primary == "openai" else ["anthropic", "openai"]
        )
        errors: list[str] = []

        for provider in ordered_providers:
            try:
                print(f"Trying {provider}...")
                if provider == "openai":
                    response = self.ask_openai(prompt)
                else:
                    response = self.ask_anthropic(prompt)
                return {"provider": provider, "response": response}
            except Exception as exc:
                errors.append(f"{provider}: {exc}")
                print(f"✗ {provider} failed: {exc}")

        raise RuntimeError("All providers failed. " + " | ".join(errors))

    def get_status(self) -> dict[str, object]:
        """Return safe status for debugging."""
        return {
            "openai_breaker": self.openai_breaker.get_status(),
            "anthropic_breaker": self.anthropic_breaker.get_status(),
            "cost_summary": self.cost_tracker.get_summary(),
        }


if __name__ == "__main__":
    providers = LLMProviders()

    print("Testing OpenAI:")
    print(providers.ask_openai("What is Python? Answer in one sentence."))

    print("\nTesting Anthropic:")
    print(providers.ask_anthropic("What is Python? Answer in one sentence."))

    print("\nTesting fallback:")
    result = providers.ask_with_fallback("What is machine learning? Answer in one sentence.")
    print(f"Provider used: {result['provider']}")
    print(result["response"])

    print("\nCost summary:")
    print(providers.cost_tracker.get_summary())
