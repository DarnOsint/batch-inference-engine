## 💖 Support This Project — Donations Keep It Free!
Built for the developer and AI agent community. If this saved you hours of work, please consider donating:
- **Bitcoin (BTC):** `bc1pzwa89e05x3ym25729tdduc0t77ktpe2xf24mwlw6ryamx3dz6v9q478eul`
- **Solana (SOL):** `DScse4Skd1JpW3sc7RrdMeJdZVkUpXw6X98B28Uv9Gmp`
Every contribution keeps this project free and actively maintained. Thank you! 🙏
---

# Batch Inference Engine

A high-throughput batch inference engine for LLMs — queues, prioritizes, and processes thousands of LLM requests efficiently.

## Features

- **Priority Queue** — Submit requests with configurable priority levels; high-priority jobs jump the queue.
- **Batch Processing** — Automatically groups requests into optimal chunks for maximum throughput.
- **Smart Scheduling** — The scheduler analyzes queue depth, token budgets, and latency targets to order work.
- **Rate Limit Handling** — Exponential backoff with jitter and configurable retry policies.
- **Result Store** — Fast in-memory store with CSV export for offline analysis.
- **Live Monitoring** — Track throughput, error rates, and per-job progress in real time.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from batch_inference_engine import BatchEngine

engine = BatchEngine(max_workers=4, batch_size=20)
engine.start()

# Submit a single request
request_id = engine.submit(
    prompt="Summarize the history of Rome in three sentences.",
    model="gpt-4o-mini",
    priority=5,
)

# Submit a batch
ids = engine.submit_batch([
    {"prompt": "What is quantum entanglement?", "model": "gpt-4o-mini"},
    {"prompt": "Explain gradient descent.", "model": "gpt-4o-mini", "priority": 8},
])

# Poll for a result
result = engine.get_result(request_id, timeout=60)
print(result.text)

engine.stop()
```

## Project Structure

```
batch_inference_engine/
    __init__.py      — Public API re-exports
    engine.py        — BatchEngine orchestrator
    queue.py         — Priority request queue
    processor.py     — Chunk processor with retry logic
    scheduler.py     — Batch optimizer and wait-time estimator
    results.py       — Result storage and CSV export
    monitor.py       — Throughput and error monitoring
examples/
    batch_requests.py   — End-to-end batch submission example
    priority_queue.py   — Priority queue demonstration
```

## API Reference

### BatchEngine

| Method | Description |
|--------|-------------|
| `submit(prompt, model, priority, **kwargs)` | Enqueue a single request; returns `request_id`. |
| `submit_batch(requests)` | Enqueue a list of request dicts; returns list of `request_id`s. |
| `get_result(request_id, timeout)` | Block until result is ready; returns `InferenceResult`. |
| `get_status(request_id)` | Return current `JobStatus` without blocking. |
| `cancel(request_id)` | Cancel a pending or in-flight request. |

### RequestQueue

| Method | Description |
|--------|-------------|
| `enqueue(request)` | Add a request to the priority queue. |
| `dequeue()` | Pop the highest-priority request. |
| `prioritize(request_id, new_priority)` | Dynamically raise/lower a request's priority. |
| `get_size()` | Return current queue depth. |
| `peek()` | Inspect the next request without removing it. |

### BatchProcessor

| Method | Description |
|--------|-------------|
| `process(requests)` | Process a list of requests; returns results. |
| `process_chunk(chunk)` | Process a single batch chunk. |
| `handle_rate_limit(error)` | Apply backoff strategy on 429 responses. |
| `retry(request, attempt)` | Retry a failed request up to `max_retries`. |

### BatchScheduler

| Method | Description |
|--------|-------------|
| `schedule(requests)` | Produce an ordered execution plan. |
| `optimize_batches(requests)` | Group requests into optimal chunk sizes. |
| `get_queue_stats()` | Return queue depth, priority distribution, etc. |
| `estimate_wait(request_id)` | Estimate seconds until a request starts processing. |

### ResultStore

| Method | Description |
|--------|-------------|
| `store(request_id, result)` | Persist an `InferenceResult`. |
| `get(request_id)` | Retrieve a single result. |
| `get_batch(request_ids)` | Retrieve multiple results at once. |
| `delete(request_id)` | Remove a result from the store. |
| `export_csv(path)` | Write all results to a CSV file. |

### BatchMonitor

| Method | Description |
|--------|-------------|
| `track_job(request_id, event)` | Record a lifecycle event for a job. |
| `get_progress(request_id)` | Return completion percentage for a job. |
| `get_throughput()` | Return requests-per-second over a sliding window. |
| `get_errors()` | Return aggregated error counts by type. |

## License

MIT — see [LICENSE](LICENSE).
