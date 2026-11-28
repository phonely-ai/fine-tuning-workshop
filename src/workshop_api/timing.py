"""How long a chat request spent where, reported in response headers.

- service: the model's own time (the Bedrock call for Claude, the vLLM call for base and adapters);
  for a cached Claude answer, the service time of the original call.
- wait: time in our own queues (concurrency limits, capacity, adapter loading).
- total: wall-clock time of the request in this service.
"""

from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class Timing:
    """Milliseconds of service time and of waiting in our queues."""

    service_ms: int | None = None
    wait_ms: int = 0
    # The model's time as if it had a GPU to itself (base and adapters: estimated from the token
    # counts with constants measured on the event GPU; Claude: its service time). Simulated callers'
    # patience uses this, so a crowded room does not make the 4B look slow.
    model_ms: int | None = None

    def add_wait(self, since_perf_counter: float) -> None:
        """Add the time since `since_perf_counter` (a time.perf_counter() value) to the wait."""
        self.wait_ms += int((time.perf_counter() - since_perf_counter) * 1000)
