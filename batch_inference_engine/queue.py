"""
batch_inference_engine.queue
============================
Priority request queue backed by a heap.

Higher ``priority`` values are served first (max-heap semantics achieved by
storing negative priority values in a min-heap).
"""

from __future__ import annotations

import heapq
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class InferenceRequest(BaseModel):
    """A single LLM inference request."""

    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    prompt: str
    model: str = "gpt-4o-mini"
    priority: int = Field(default=5, ge=0, le=10)
    max_tokens: int = Field(default=512, ge=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    submitted_at: float = Field(default_factory=time.time)

    model_config = {"arbitrary_types_allowed": True}


@dataclass(order=True)
class _HeapItem:
    """Internal wrapper that gives heap items their ordering."""

    # Heap key: (negative priority, submission time) — gives max-priority, FIFO tie-break.
    neg_priority: int
    submitted_at: float
    request: InferenceRequest = field(compare=False)


class RequestQueue:
    """
    Thread-safe priority queue for :class:`InferenceRequest` objects.

    Priority range is 0–10 (inclusive); higher values are dequeued first.
    """

    def __init__(self) -> None:
        self._heap: List[_HeapItem] = []
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        # Index: request_id -> _HeapItem (for O(1) priority look-ups)
        self._index: Dict[str, _HeapItem] = {}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def enqueue(self, request: InferenceRequest) -> None:
        """Add *request* to the queue."""
        item = _HeapItem(
            neg_priority=-request.priority,
            submitted_at=request.submitted_at,
            request=request,
        )
        with self._not_empty:
            heapq.heappush(self._heap, item)
            self._index[request.request_id] = item
            self._not_empty.notify()

    def dequeue(self, block: bool = True, timeout: Optional[float] = None) -> Optional[InferenceRequest]:
        """
        Remove and return the highest-priority request.

        Parameters
        ----------
        block:
            If *True* (default) block until an item is available.
        timeout:
            Maximum seconds to wait when *block* is *True*.

        Returns
        -------
        InferenceRequest or None
            *None* is returned only when *block* is *False* and the queue is
            empty, or when *timeout* expires.
        """
        with self._not_empty:
            if block:
                deadline = None if timeout is None else time.monotonic() + timeout
                while not self._heap:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        return None
                    self._not_empty.wait(timeout=remaining)
            if not self._heap:
                return None
            item = heapq.heappop(self._heap)
            self._index.pop(item.request.request_id, None)
            return item.request

    def prioritize(self, request_id: str, new_priority: int) -> bool:
        """
        Update the priority of a queued request.

        The heap is rebuilt after the update (O(n)) which is acceptable for
        typical queue depths. Returns *True* if the request was found.
        """
        with self._lock:
            if request_id not in self._index:
                return False
            old_item = self._index[request_id]
            old_item.request.priority = max(0, min(10, new_priority))
            # Rebuild the heap with the updated value.
            new_item = _HeapItem(
                neg_priority=-old_item.request.priority,
                submitted_at=old_item.request.submitted_at,
                request=old_item.request,
            )
            self._heap = [
                (new_item if i.request.request_id == request_id else i)
                for i in self._heap
            ]
            heapq.heapify(self._heap)
            self._index[request_id] = new_item
            return True

    def get_size(self) -> int:
        """Return the number of requests currently in the queue."""
        with self._lock:
            return len(self._heap)

    def peek(self) -> Optional[InferenceRequest]:
        """Return the next request without removing it, or *None* if empty."""
        with self._lock:
            if not self._heap:
                return None
            return self._heap[0].request

    def is_empty(self) -> bool:
        """Return *True* when the queue contains no items."""
        with self._lock:
            return len(self._heap) == 0

    def snapshot(self) -> List[InferenceRequest]:
        """Return an unordered list of all queued requests (for diagnostics)."""
        with self._lock:
            return [item.request for item in self._heap]
