"""Request logging and metrics, with no extra dependencies.

Every request gets an id (returned in the `X-Request-ID` header) and one JSON log line with its method, route, status
and time. Counters and a latency histogram are kept in memory and printed in the Prometheus text format by
`/api/metrics`. Route templates (`/api/blocks/{block}`) are used as labels, never raw paths, so block ids cannot
blow up the number of label values. State resets when the process restarts.
"""

import json
import logging
import threading
import time
import uuid
from collections import defaultdict

log = logging.getLogger("aiops.request")
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests: dict = defaultdict(int)
        self.latency: dict = defaultdict(lambda: [0] * (len(BUCKETS) + 1))
        self.latency_sum: dict = defaultdict(float)
        self.counters: dict = defaultdict(int)

    def observe(self, route: str, status: int, seconds: float) -> None:
        with self.lock:
            self.requests[(route, status)] += 1
            hist = self.latency[route]
            for i, bound in enumerate(BUCKETS):
                if seconds <= bound:
                    hist[i] += 1
            hist[-1] += 1
            self.latency_sum[route] += seconds

    def count(self, name: str, **labels) -> None:
        with self.lock:
            self.counters[(name, tuple(sorted(labels.items())))] += 1

    def render(self) -> str:
        with self.lock:
            lines = ["# TYPE aiops_requests_total counter"]
            lines += [f'aiops_requests_total{{route="{r}",status="{s}"}} {n}' for (r, s), n in sorted(self.requests.items())]
            lines.append("# TYPE aiops_request_seconds histogram")
            for route, hist in sorted(self.latency.items()):
                lines += [f'aiops_request_seconds_bucket{{route="{route}",le="{b}"}} {hist[i]}' for i, b in enumerate(BUCKETS)]
                lines += [f'aiops_request_seconds_bucket{{route="{route}",le="+Inf"}} {hist[-1]}',
                          f'aiops_request_seconds_sum{{route="{route}"}} {self.latency_sum[route]:.6f}',
                          f'aiops_request_seconds_count{{route="{route}"}} {hist[-1]}']
            for (name, labels), n in sorted(self.counters.items()):
                tag = ",".join(f'{k}="{v}"' for k, v in labels)
                lines.append(f"{name}{{{tag}}} {n}" if tag else f"{name} {n}")
        return "\n".join(lines) + "\n"


def install(app, metrics: Metrics) -> None:
    """Add the request-id and timing middleware to a FastAPI app."""

    @app.middleware("http")
    async def watch(request, call_next):
        request_id = uuid.uuid4().hex[:12]
        began = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            seconds = time.perf_counter() - began
            route = getattr(request.scope.get("route"), "path", "unmatched")
            metrics.observe(route, status, seconds)
            log.info(json.dumps({"request_id": request_id, "method": request.method, "route": route, "status": status,
                                 "ms": round(seconds * 1000, 1)}))
