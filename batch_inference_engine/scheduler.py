"""
batch_inference_engine.scheduler
=================================
Batch optimizer and wait-time estimator.

The scheduler is responsible for:
1. Ordering requests to maximise throughput and respect priority.
2. Grouping requests into optimally-sized chunks for the processor.
3. Providing queue statistics and wait-time estimates.
"""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from batch_inference_engine.queue import InferenceRequest, RequestQueue

logger = logging.getLogger(__name__)


class SchedulerConfig:
    """Tuning parameters for the scheduler."""

    def __init__(
        self,
        default_chunk_size: int = 20,
        max_chunk_size: int = 100,
        min_chunk_size: int = 1,
        throughput_rps: float = 50.0,
    ) -> None:
        self.default_chunk_size = default_chunk_size
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        # Assumed requests-per-second for wait estimation.
        self.throughput_rps = throughput_rps


class BatchScheduler:
    """
    Plans and optimizes batches drawn from a :class:`RequestQueue`.

    Parameters
    ----------
    queue:
        The live request queue to inspect.
    config:
        Scheduler tuning parameters.
    """

    def __init__(
        self,
        queue: RequestQueue,
        config: Optional[SchedulerConfig] = None,
    ) -> None:
        self._queue = queue
        self.config = config or SchedulerConfig()
        # Track estimated processing position per request_id.
        self._position_index: Dict[str, int] = {}
        self._scheduled_at: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def schedule(self, requests: List[InferenceRequest]) -> List[InferenceRequest]:
        """
        Return an ordered execution plan for *requests*.

        Ordering rules (applied in precedence order):
        1. Higher ``priority`` first.
        2. Earlier ``submitted_at`` as a tie-breaker.
        """
        ordered = sorted(
            requests,
            key=lambda r: (-r.priority, r.submitted_at),
        )
        now = time.time()
        for pos, req in enumerate(ordered):
            self._position_index[req.request_id] = pos
            self._scheduled_at[req.request_id] = now
        logger.debug("Scheduled %d requests.", len(ordered))
        return ordered

    def optimize_batches(
        self,
        requests: List[InferenceRequest],
    ) -> List[List[InferenceRequest]]:
        """
        Group *requests* into chunks sized for efficient processing.

        Strategy:
        - Requests are first scheduled (ordered by priority).
        - They are then split into chunks of at most ``config.default_chunk_size``.
        - Chunks containing only high-priority items (priority >= 8) are kept
          smaller to reduce latency for urgent work.
        """
        ordered = self.schedule(requests)
        chunks: List[List[InferenceRequest]] = []
        i = 0
        while i < len(ordered):
            req = ordered[i]
            # Use a smaller chunk for high-priority requests to minimise latency.
            if req.priority >= 8:
                chunk_size = max(self.config.min_chunk_size, self.config.default_chunk_size // 4)
            else:
                chunk_size = self.config.default_chunk_size
            chunk_size = min(chunk_size, self.config.max_chunk_size)
            chunks.append(ordered[i : i + chunk_size])
            i += chunk_size
        logger.debug("Optimized %d requests into %d chunks.", len(requests), len(chunks))
        return chunks

    def get_queue_stats(self) -> Dict[str, Any]:
        """
        Return a snapshot of queue statistics.

        Keys
        ----
        size : int
            Total number of queued requests.
        priority_distribution : dict[int, int]
            Count of requests at each priority level.
        next_request_id : str | None
            ID of the next request to be dequeued.
        avg_priority : float
            Mean priority across all queued requests.
        """
        snapshot = self._queue.snapshot()
        size = len(snapshot)
        dist: Dict[int, int] = defaultdict(int)
        for req in snapshot:
            dist[req.priority] += 1
        avg = sum(r.priority for r in snapshot) / size if size else 0.0
        next_req = self._queue.peek()
        return {
            "size": size,
            "priority_distribution": dict(dist),
            "next_request_id": next_req.request_id if next_req else None,
            "avg_priority": round(avg, 2),
        }

    def estimate_wait(self, request_id: str) -> float:
        """
        Estimate how many seconds until *request_id* begins processing.

        The estimate is based on the request's position in the sorted queue
        and the configured ``throughput_rps``.

        Returns
        -------
        float
            Estimated wait in seconds, or ``-1.0`` if the request is not found
            in the queue.
        """
        snapshot = self._queue.snapshot()
        ordered = self.schedule(snapshot)
        id_list = [r.request_id for r in ordered]
        if request_id not in id_list:
            # May already be processing or unknown.
            return -1.0
        position = id_list.index(request_id)
        return position / max(self.config.throughput_rps, 1e-9)

    def chunk_size_for_load(self, queue_depth: int) -> int:
        """
        Dynamically pick a chunk size based on current queue depth.

        Larger queues benefit from larger chunks (amortise overhead).
        """
        if queue_depth <= 10:
            return self.config.min_chunk_size
        if queue_depth <= 100:
            return self.config.default_chunk_size
        return self.config.max_chunk_size
