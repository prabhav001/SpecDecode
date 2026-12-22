"""Prometheus text exposition, hand-written (no client library needed)."""

from __future__ import annotations

import bisect
import threading

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0, 30.0)


class Histogram:
    def __init__(self, name: str, help_: str, buckets=LATENCY_BUCKETS):
        self.name, self.help, self.buckets = name, help_, tuple(buckets)
        self.counts = [0] * (len(self.buckets) + 1)
        self.sum = 0.0
        self.count = 0
        self._lock = threading.Lock()

    def observe(self, v: float) -> None:
        with self._lock:
            self.counts[bisect.bisect_left(self.buckets, v)] += 1
            self.sum += v
            self.count += 1

    def render(self) -> str:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        cum = 0
        for b, c in zip(self.buckets, self.counts):
            cum += c
            lines.append(f'{self.name}_bucket{{le="{b}"}} {cum}')
        lines.append(f'{self.name}_bucket{{le="+Inf"}} {self.count}')
        lines.append(f"{self.name}_sum {self.sum}")
        lines.append(f"{self.name}_count {self.count}")
        return "\n".join(lines)


def gauge(name: str, help_: str, value: float) -> str:
    return f"# HELP {name} {help_}\n# TYPE {name} gauge\n{name} {value}"


def counter(name: str, help_: str, value: float) -> str:
    return f"# HELP {name} {help_}\n# TYPE {name} counter\n{name} {value}"


class EngineMetrics:
    def __init__(self):
        self.ttft = Histogram("specdecode_time_to_first_token_seconds", "Time to first token")
        self.itl = Histogram(
            "specdecode_inter_token_latency_seconds",
            "Per-token inter-token latency (each emission's gap divided over the tokens it delivered)",
        )
        self.emission_gap = Histogram(
            "specdecode_emission_gap_seconds",
            "Time between emissions; a speculative emission carries several tokens (stall analysis)",
        )
        self.tpot = Histogram(
            "specdecode_time_per_output_token_seconds", "Per-request mean time per output token"
        )
        self.e2e = Histogram("specdecode_e2e_request_latency_seconds", "End-to-end request latency")
        self.requests_total = 0
        self.generated_tokens_total = 0

    def render(self, stats: dict) -> str:
        parts = [
            gauge("specdecode_num_requests_running", "Requests in the running batch", stats["running"]),
            gauge("specdecode_num_requests_waiting", "Requests waiting for admission", stats["waiting"]),
            gauge("specdecode_kv_blocks_used", "KV cache blocks in use", stats["blocks_used"]),
            gauge("specdecode_kv_blocks_total", "KV cache blocks", stats["num_blocks"]),
            gauge(
                "specdecode_kv_cache_usage_ratio",
                "Fraction of KV blocks in use",
                stats["blocks_used"] / max(1, stats["num_blocks"]),
            ),
            gauge(
                "specdecode_prefix_cache_hit_rate",
                "Prompt tokens served from the prefix cache",
                stats["prefix_cache_hit_rate"],
            ),
            counter("specdecode_preemptions_total", "Sequences preempted for memory", stats["preemptions"]),
            counter("specdecode_requests_total", "Finished requests", self.requests_total),
            counter("specdecode_generated_tokens_total", "Generated tokens", self.generated_tokens_total),
        ]
        spec = stats.get("speculative")
        if spec:
            parts += [
                gauge(
                    "specdecode_spec_acceptance_rate",
                    "Accepted / proposed draft tokens",
                    spec["acceptance_rate"],
                ),
                gauge("specdecode_spec_alpha", "Per-token acceptance (MLE)", spec["alpha"]),
                gauge(
                    "specdecode_spec_tokens_per_step",
                    "Mean tokens per target pass",
                    spec["measured_tokens_per_step"],
                ),
            ]
        parts += [h.render() for h in (self.ttft, self.itl, self.emission_gap, self.tpot, self.e2e)]
        return "\n".join(parts) + "\n"
