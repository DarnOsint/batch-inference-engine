"""
batch_inference_engine.results
===============================
In-memory result store with optional CSV export.
"""

from __future__ import annotations

import csv
import threading
import time
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class InferenceResult(BaseModel):
    """Outcome of a single LLM inference request."""

    request_id: str
    status: JobStatus = JobStatus.PENDING
    text: Optional[str] = None
    model: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
    completed_at: Optional[float] = None

    model_config = {"use_enum_values": True}

    @property
    def is_done(self) -> bool:
        return self.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)

    def to_csv_row(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "model": self.model or "",
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": round(self.latency_ms, 2),
            "error": self.error or "",
            "created_at": self.created_at,
            "completed_at": self.completed_at or "",
            "text_snippet": (self.text or "")[:120].replace("\n", " "),
        }


_CSV_FIELDNAMES = [
    "request_id",
    "status",
    "model",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "latency_ms",
    "error",
    "created_at",
    "completed_at",
    "text_snippet",
]


class ResultStore:
    """
    Thread-safe in-memory store for :class:`InferenceResult` objects.

    All operations are O(1) except :meth:`export_csv` which is O(n).
    """

    def __init__(self) -> None:
        self._store: Dict[str, InferenceResult] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def store(self, request_id: str, result: InferenceResult) -> None:
        """Persist *result* under *request_id*, overwriting any existing entry."""
        with self._lock:
            self._store[request_id] = result

    def get(self, request_id: str) -> Optional[InferenceResult]:
        """Return the result for *request_id*, or *None* if not found."""
        with self._lock:
            return self._store.get(request_id)

    def get_batch(self, request_ids: List[str]) -> Dict[str, Optional[InferenceResult]]:
        """
        Retrieve multiple results at once.

        Returns a dict mapping each *request_id* to its result (or *None* if
        not yet stored).
        """
        with self._lock:
            return {rid: self._store.get(rid) for rid in request_ids}

    def delete(self, request_id: str) -> bool:
        """Remove *request_id* from the store. Returns *True* if it existed."""
        with self._lock:
            return self._store.pop(request_id, None) is not None

    def export_csv(self, path: str | Path) -> int:
        """
        Write all stored results to a CSV file at *path*.

        Returns the number of rows written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            rows = [r.to_csv_row() for r in self._store.values()]
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)

    def count(self) -> int:
        """Return the number of stored results."""
        with self._lock:
            return len(self._store)

    def all_results(self) -> List[InferenceResult]:
        """Return a snapshot of all stored results."""
        with self._lock:
            return list(self._store.values())

    def pending_ids(self) -> List[str]:
        """Return IDs of results that are not yet in a terminal state."""
        with self._lock:
            return [
                rid
                for rid, result in self._store.items()
                if not result.is_done
            ]
