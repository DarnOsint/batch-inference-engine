"""
batch_inference_engine
======================
A high-throughput batch inference engine for LLMs.

Queues, prioritizes, and processes thousands of LLM requests efficiently
with built-in scheduling, retry handling, result storage, and live monitoring.

Public surface
--------------
BatchEngine      — top-level orchestrator (submit / get_result / cancel)
RequestQueue     — priority queue for incoming requests
BatchProcessor   — chunk-level processor with rate-limit and retry handling
BatchScheduler   — batch optimizer and wait-time estimator
ResultStore      — result persistence with CSV export
BatchMonitor     — throughput and error monitoring
"""

from batch_inference_engine.engine import BatchEngine
from batch_inference_engine.queue import RequestQueue
from batch_inference_engine.processor import BatchProcessor
from batch_inference_engine.scheduler import BatchScheduler
from batch_inference_engine.results import ResultStore, InferenceResult
from batch_inference_engine.monitor import BatchMonitor

__all__ = [
    "BatchEngine",
    "RequestQueue",
    "BatchProcessor",
    "BatchScheduler",
    "ResultStore",
    "InferenceResult",
    "BatchMonitor",
]

__version__ = "0.1.0"
__author__ = "DarnOsint"
