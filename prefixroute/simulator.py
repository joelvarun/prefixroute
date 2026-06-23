"""Discrete event simulator for prefix cache aware request routing.

Requests arrive in timestamp order. For each request the routing policy picks a
replica. The replica's radix cache reports how many leading tokens are already
cached; only the uncached remainder is charged prefill time. The replica is a
single FIFO server, so a request waits until the replica is free before its
prefill begins. Time to first token (TTFT) is the queue wait plus the prefill
time of the uncached tokens.

The simulator returns a Metrics object with the numbers the benchmark plots:
mean and p99 TTFT, total prefill tokens computed, cache hit rate, and the load
imbalance across replicas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .radix import RadixCache
from .router import Replica
from .workload import Request


@dataclass
class Metrics:
    policy: str
    mean_ttft_ms: float
    p99_ttft_ms: float
    prefill_tokens: int
    cache_hit_rate: float
    load_imbalance: float       # max replica busy time / mean replica busy time

    def as_row(self) -> str:
        return (
            f"{self.policy:<18} "
            f"mean_ttft={self.mean_ttft_ms:8.1f} ms  "
            f"p99_ttft={self.p99_ttft_ms:9.1f} ms  "
            f"prefill_tokens={self.prefill_tokens:>12,}  "
            f"hit_rate={self.cache_hit_rate:6.1%}  "
            f"imbalance={self.load_imbalance:5.2f}"
        )


@dataclass
class SimConfig:
    n_replicas: int = 4
    capacity_tokens: int = 4000        # per replica radix cache budget
    prefill_tokens_per_s: float = 10000.0


def simulate(policy, requests: List[Request], config: SimConfig) -> Metrics:
    """Run ``requests`` through ``policy`` and return aggregate metrics."""
    replicas = [Replica(RadixCache(config.capacity_tokens)) for _ in range(config.n_replicas)]
    busy_time = [0.0] * config.n_replicas

    ttfts: List[float] = []
    total_prefill_tokens = 0
    total_prompt_tokens = 0
    total_cached_tokens = 0

    for req in requests:
        now = req.arrival_s
        idx = policy.choose(req.tokens, replicas, now)
        rep = replicas[idx]

        cached = rep.cache.match(req.tokens)
        uncached = len(req.tokens) - cached
        service_s = uncached / config.prefill_tokens_per_s

        start = max(now, rep.free_at)
        wait_s = start - now
        ttft_s = wait_s + service_s
        rep.free_at = start + service_s
        busy_time[idx] += service_s
        rep.served += 1

        rep.cache.insert(req.tokens)

        ttfts.append(ttft_s * 1000.0)
        total_prefill_tokens += uncached
        total_prompt_tokens += len(req.tokens)
        total_cached_tokens += cached

    ttft_arr = np.array(ttfts)
    mean_busy = sum(busy_time) / len(busy_time)
    imbalance = (max(busy_time) / mean_busy) if mean_busy > 0 else 1.0

    return Metrics(
        policy=policy.name,
        mean_ttft_ms=float(ttft_arr.mean()),
        p99_ttft_ms=float(np.percentile(ttft_arr, 99)),
        prefill_tokens=int(total_prefill_tokens),
        cache_hit_rate=float(total_cached_tokens / total_prompt_tokens),
        load_imbalance=float(imbalance),
    )
