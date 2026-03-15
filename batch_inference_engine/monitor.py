"""
batch_inference_engine.monitor
================================
Live throughput and error monitoring for batch inference jobs.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class JobEvent(str, Enum):
    SUBMITTED = "submitted"
    QUEUED = "queued"
    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRY = "retry"


@dataclass
class EventRecord:
    request_id: str
    event: JobEvent
    timestamp: float = field(default_factory=time.time)
    detail: Optional[str] = None


@dataclass
class JobTrace:
    request_id: str
    events: List[EventRecord] = field(default_factory=list)

    @property
    def latest_event(self) -> Optional[JobEvent]:
        return self.events[-1].event if self.events else None

    @property
    def is_done(self) -> bool:
        return self.latest_event in (
            JobEvent.COMPLETED,
            JobEvent.FAILED,
            JobEvent.CANCELLED,
        )

    @property
    def progress(self) -> float:
        """0.0–1.0 completion fraction based on lifecycle events seen."""
        _weights = {
            JobEvent.SUBMITTED: 0.05,
            JobEvent.QUEUED: 0.10,
            JobEvent.STARTED: 0.50,
            JobEvent.RETRY: 0.55,
            JobEvent.COMPLETED: 1.0,
            JobEvent.FAILED: 1.0,
            JobEvent.CANCELLED: 1.0,
        }
        seen = {e.event for e in self.events}
        return max((_weights.get(ev, 0.0) for ev in seen), default=0.0)


class BatchMonitor:
    """
    Tracks per-job lifecycle events and computes aggregate metrics.

    Parameters
    ----------
    throughput_window_seconds:
        Sliding window duration for throughput calculation (default: 60 s).
    """

    def __init__(self, throughput_window_seconds: float = 60.0) -> None:
        self._window = throughput_window_seconds
        self._lock = threading.RLock()
        # Per-job traces
        self._traces: Dict[str, JobTrace] = {}
        # Sliding window of (timestamp, request_id) for completed requests
        self._completions: Deque[Tuple[float, str]] = collections.deque()
        # Error counter: error_type -> count
        self._error_counts: Dict[str, int] = collections.defaultdict(int)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def track_job(
        self,
        request_id: str,
        event: JobEvent,
        detail: Optional[str] = None,
    ) -> None:
        """
        Record a lifecycle *event* for *request_id*.

        Parameters
        ----------
        request_id:
            The ID of the request being tracked.
        event:
            Which lifecycle event occurred.
        detail:
            Optional free-text detail (e.g. error message).
        """
        record = EventRecord(request_id=request_id, event=event, detail=detail)
        with self._lock:
            if request_id not in self._traces:
                self._traces[request_id] = JobTrace(request_id=request_id)
            self._traces[request_id].events.append(record)

            if event == JobEvent.COMPLETED:
                self._completions.append((record.timestamp, request_id))
                self._evict_old_completions(record.timestamp)
            elif event == JobEvent.FAILED:
                error_type = detail or "unknown"
                self._error_counts[error_type] += 1
                self._completions.append((record.timestamp, request_id))
                self._evict_old_completions(record.timestamp)

        logger.debug("Monitor: %s → %s", request_id[:8], event.value)

    def get_progress(self, request_id: str) -> float:
        """
        Return a 0.0–1.0 progress fraction for *request_id*.

        Returns ``-1.0`` if the request is unknown.
        """
        with self._lock:
            trace = self._traces.get(request_id)
        if trace is None:
            return -1.0
        return trace.progress

    def get_throughput(self) -> float:
        """
        Return the number of completed (or failed) requests per second over
        the sliding window defined by ``throughput_window_seconds``.
        """
        now = time.time()
        with self._lock:
            self._evict_old_completions(now)
            count = len(self._completions)
        return count / self._window

    def get_errors(self) -> Dict[str, int]:
        """
        Return a dict mapping error type/message to occurrence count.

        The dict is a copy; modifying it has no effect on the monitor.
        """
        with self._lock:
            return dict(self._error_counts)

    def get_job_trace(self, request_id: str) -> Optional[JobTrace]:
        """Return the full event trace for *request_id*, or *None*."""
        with self._lock:
            return self._traces.get(request_id)

    def summary(self) -> Dict[str, Any]:
        """Return a high-level summary dict suitable for logging or dashboards."""
        now = time.time()
        with self._lock:
            self._evict_old_completions(now)
            total_jobs = len(self._traces)
            completed = sum(
                1 for t in self._traces.values() if t.latest_event == JobEvent.COMPLETED
            )
            failed = sum(
                1 for t in self._traces.values() if t.latest_event == JobEvent.FAILED
            )
            cancelled = sum(
                1 for t in self._traces.values() if t.latest_event == JobEvent.CANCELLED
            )
            in_flight = sum(
                1
                for t in self._traces.values()
                if t.latest_event in (JobEvent.STARTED, JobEvent.RETRY)
            )
            error_counts = dict(self._error_counts)
            throughput = len(self._completions) / self._window

        return {
            "total_jobs": total_jobs,
            "completed": completed,
            "failed": failed,
            "cancelled": cancelled,
            "in_flight": in_flight,
            "throughput_rps": round(throughput, 4),
            "error_counts": error_counts,
            "window_seconds": self._window,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _evict_old_completions(self, now: float) -> None:
        """Remove entries older than the sliding window. Must be called under lock."""
        cutoff = now - self._window
        while self._completions and self._completions[0][0] < cutoff:
            self._completions.popleft()
