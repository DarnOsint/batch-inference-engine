"""
batch_inference_engine.processor
=================================
Chunk-level processor with rate-limit awareness and retry logic.

The processor does *not* call a real LLM API out of the box — it ships with a
pluggable ``backend`` callable so you can wire it to OpenAI, Anthropic,
Ollama, or any HTTP endpoint. A lightweight ``MockBackend`` is included for
testing and examples.
"""

from __future__ import annotations

import logging
import random
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

from batch_inference_engine.queue import InferenceRequest
from batch_inference_engine.results import InferenceResult, JobStatus

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Backend protocol
# ---------------------------------------------------------------------------

class BackendCallable(Protocol):
    """Any callable that accepts a single :class:`InferenceRequest` and returns
    a dict with at least ``text``, ``prompt_tokens``, ``completion_tokens``."""

    def __call__(self, request: InferenceRequest) -> Dict[str, Any]:
        ...


# ---------------------------------------------------------------------------
# Mock backend (useful for testing / demos)
# ---------------------------------------------------------------------------

class MockBackend:
    """Simulates LLM responses with configurable latency and error rate."""

    def __init__(
        self,
        mean_latency_ms: float = 200.0,
        error_rate: float = 0.05,
        rate_limit_rate: float = 0.02,
    ) -> None:
        self.mean_latency_ms = mean_latency_ms
        self.error_rate = error_rate
        self.rate_limit_rate = rate_limit_rate

    def __call__(self, request: InferenceRequest) -> Dict[str, Any]:
        latency = max(10.0, random.gauss(self.mean_latency_ms, self.mean_latency_ms * 0.2))
        time.sleep(latency / 1000.0)

        r = random.random()
        if r < self.rate_limit_rate:
            raise RateLimitError("429 Too Many Requests (simulated)", retry_after=1.0)
        if r < self.rate_limit_rate + self.error_rate:
            raise BackendError("500 Internal Server Error (simulated)")

        words = request.prompt.split()
        completion = f"[Mock response to: {' '.join(words[:8])}...]"
        prompt_tokens = len(words)
        completion_tokens = len(completion.split())
        return {
            "text": completion,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "model": request.model,
            "latency_ms": latency,
        }


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class BackendError(Exception):
    """Non-retryable backend error."""


class RateLimitError(Exception):
    """HTTP 429 or equivalent; carries a ``retry_after`` hint (seconds)."""

    def __init__(self, message: str, retry_after: float = 1.0) -> None:
        super().__init__(message)
        self.retry_after = retry_after


# ---------------------------------------------------------------------------
# Retry configuration
# ---------------------------------------------------------------------------

class RetryConfig:
    """Exponential backoff parameters."""

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 0.5,
        max_delay: float = 30.0,
        jitter: bool = True,
    ) -> None:
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.jitter = jitter

    def delay_for(self, attempt: int) -> float:
        """Compute wait time (seconds) for *attempt* (0-indexed)."""
        delay = min(self.base_delay * (2 ** attempt), self.max_delay)
        if self.jitter:
            delay *= 0.5 + random.random() * 0.5
        return delay


# ---------------------------------------------------------------------------
# Batch processor
# ---------------------------------------------------------------------------

class BatchProcessor:
    """
    Processes batches of :class:`InferenceRequest` objects by calling the
    configured *backend* callable.

    Parameters
    ----------
    backend:
        Any callable matching :class:`BackendCallable`. Defaults to
        :class:`MockBackend`.
    retry_config:
        Retry / backoff settings. Defaults to 3 retries.
    on_result:
        Optional callback invoked after each request completes or fails.
    """

    def __init__(
        self,
        backend: Optional[BackendCallable] = None,
        retry_config: Optional[RetryConfig] = None,
        on_result: Optional[Callable[[InferenceResult], None]] = None,
    ) -> None:
        self.backend: BackendCallable = backend or MockBackend()
        self.retry_config = retry_config or RetryConfig()
        self.on_result = on_result

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def process(self, requests: List[InferenceRequest]) -> List[InferenceResult]:
        """
        Process *requests* sequentially (call :meth:`process_chunk` for each
        natural chunk produced by the scheduler).

        Returns a list of :class:`InferenceResult` in the same order as input.
        """
        results: List[InferenceResult] = []
        for request in requests:
            result = self._run_single(request)
            results.append(result)
            if self.on_result:
                self.on_result(result)
        return results

    def process_chunk(self, chunk: List[InferenceRequest]) -> List[InferenceResult]:
        """
        Process a pre-formed chunk (sub-batch) and return results.

        This is the method the engine calls per optimized chunk.
        """
        return self.process(chunk)

    def handle_rate_limit(self, error: RateLimitError, attempt: int) -> None:
        """
        Sleep for the appropriate backoff duration on a rate-limit error.

        The wait is ``max(error.retry_after, computed_backoff)``.
        """
        computed = self.retry_config.delay_for(attempt)
        wait = max(error.retry_after, computed)
        logger.warning(
            "Rate limit hit (attempt %d). Backing off for %.2fs. reason=%s",
            attempt + 1,
            wait,
            str(error),
        )
        time.sleep(wait)

    def retry(
        self,
        request: InferenceRequest,
        attempt: int,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Attempt to (re)process *request*.

        Parameters
        ----------
        request:
            The request to retry.
        attempt:
            0-indexed attempt number (0 = first try).

        Returns
        -------
        (success, payload)
            ``success`` is *True* when the call succeeded; ``payload`` is the
            backend response dict or *None* on failure.
        """
        if attempt >= self.retry_config.max_retries + 1:
            return False, None
        if attempt > 0:
            delay = self.retry_config.delay_for(attempt - 1)
            logger.debug("Retry attempt %d for %s — sleeping %.2fs", attempt, request.request_id, delay)
            time.sleep(delay)
        try:
            payload = self.backend(request)
            return True, payload
        except RateLimitError as exc:
            self.handle_rate_limit(exc, attempt)
            return False, None
        except BackendError as exc:
            logger.error("Backend error for %s: %s", request.request_id, exc)
            return False, None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_single(self, request: InferenceRequest) -> InferenceResult:
        """Drive the retry loop for a single request."""
        started_at = time.time()
        last_error: Optional[str] = None

        for attempt in range(self.retry_config.max_retries + 1):
            try:
                payload = self.backend(request)
                completed_at = time.time()
                return InferenceResult(
                    request_id=request.request_id,
                    status=JobStatus.COMPLETED,
                    text=payload.get("text"),
                    model=payload.get("model", request.model),
                    prompt_tokens=payload.get("prompt_tokens", 0),
                    completion_tokens=payload.get("completion_tokens", 0),
                    total_tokens=payload.get("total_tokens", 0),
                    latency_ms=payload.get("latency_ms", (completed_at - started_at) * 1000),
                    completed_at=completed_at,
                )
            except RateLimitError as exc:
                last_error = str(exc)
                self.handle_rate_limit(exc, attempt)
            except BackendError as exc:
                last_error = str(exc)
                if attempt < self.retry_config.max_retries:
                    delay = self.retry_config.delay_for(attempt)
                    logger.warning(
                        "Backend error for %s (attempt %d/%d). Retrying in %.2fs.",
                        request.request_id,
                        attempt + 1,
                        self.retry_config.max_retries + 1,
                        delay,
                    )
                    time.sleep(delay)
            except Exception as exc:  # noqa: BLE001
                last_error = f"Unexpected error: {exc}"
                logger.exception("Unexpected error processing %s", request.request_id)
                break

        return InferenceResult(
            request_id=request.request_id,
            status=JobStatus.FAILED,
            error=last_error or "Max retries exceeded",
            completed_at=time.time(),
        )
