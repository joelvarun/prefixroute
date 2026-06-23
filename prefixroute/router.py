"""Routing policies for spreading requests across LLM serving replicas.

Every policy implements ``choose(tokens, replicas, now)`` and returns the index
of the replica that should serve the request. Policies may read each replica's
radix cache (to estimate the cached prefix length) and its projected free time
(to estimate queueing). The simulator owns the replica state and applies the
side effects of the decision.

Four policies are provided:

  RoundRobin       cache blind, perfectly balanced. The common gateway default.
  LeastLoaded      sends each request to the least busy replica. Balanced, still
                   cache blind.
  Affinity         sends each request to the replica with the longest cached
                   prefix. Maximizes cache reuse but creates hotspots when a few
                   tenants dominate traffic.
  AffinityBalanced prefers cache locality but refuses to pile onto a replica
                   that is already much busier than the least busy one, falling
                   back to the least loaded replica. This keeps most of the
                   cache benefit without the hotspot tail latency.
"""

from __future__ import annotations

from typing import List, Sequence


class Replica:
    """Mutable per replica state held by the simulator."""

    def __init__(self, cache):
        self.cache = cache
        self.free_at = 0.0          # wall clock time the replica becomes idle
        self.served = 0


class RoundRobin:
    name = "round_robin"

    def __init__(self):
        self._next = 0

    def choose(self, tokens: List[int], replicas: Sequence[Replica], now: float) -> int:
        idx = self._next % len(replicas)
        self._next += 1
        return idx


class LeastLoaded:
    name = "least_loaded"

    def choose(self, tokens: List[int], replicas: Sequence[Replica], now: float) -> int:
        return min(range(len(replicas)), key=lambda r: max(replicas[r].free_at, now))


class Affinity:
    name = "affinity"

    def choose(self, tokens: List[int], replicas: Sequence[Replica], now: float) -> int:
        best_idx = 0
        best_match = -1
        best_load = float("inf")
        for r, rep in enumerate(replicas):
            match = rep.cache.match(tokens)
            load = max(rep.free_at, now)
            if match > best_match or (match == best_match and load < best_load):
                best_idx, best_match, best_load = r, match, load
        return best_idx


class AffinityBalanced:
    """Cache aware routing with a load guard.

    ``load_slack_s`` is how far above the least busy replica a candidate is
    allowed to be before it is rejected in favor of load balancing. A larger
    slack favors cache locality; a smaller slack favors balance.
    """

    name = "affinity_balanced"

    def __init__(self, load_slack_s: float = 0.05):
        self.load_slack_s = load_slack_s

    def choose(self, tokens: List[int], replicas: Sequence[Replica], now: float) -> int:
        loads = [max(rep.free_at, now) for rep in replicas]
        min_load = min(loads)
        matches = [rep.cache.match(tokens) for rep in replicas]

        # Replicas that are not overloaded relative to the least busy one.
        allowed = [r for r in range(len(replicas)) if loads[r] <= min_load + self.load_slack_s]
        if not allowed:
            allowed = [min(range(len(replicas)), key=lambda r: loads[r])]

        # Among the allowed replicas, take the best cached prefix; break ties on
        # the lighter load.
        return max(allowed, key=lambda r: (matches[r], -loads[r]))


POLICIES = {
    RoundRobin().name: RoundRobin,
    LeastLoaded.name: LeastLoaded,
    Affinity.name: Affinity,
    AffinityBalanced.name: AffinityBalanced,
}
