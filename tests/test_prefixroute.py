"""Unit tests for the radix cache and routing policies."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prefixroute import (
    Affinity,
    AffinityBalanced,
    RadixCache,
    Replica,
    RoundRobin,
    SimConfig,
    WorkloadConfig,
    generate,
    simulate,
)


def test_match_empty_cache():
    cache = RadixCache(capacity_tokens=100)
    assert cache.match([1, 2, 3]) == 0


def test_insert_then_full_match():
    cache = RadixCache(capacity_tokens=100)
    cache.insert([1, 2, 3, 4])
    assert cache.match([1, 2, 3, 4]) == 4
    assert cache.match([1, 2, 3, 4, 5]) == 4  # only the cached prefix counts


def test_shared_prefix_is_counted_once():
    cache = RadixCache(capacity_tokens=100)
    cache.insert([1, 2, 3, 10])
    before = cache.size
    cache.insert([1, 2, 3, 20])  # shares the [1,2,3] prefix
    # Only the single new leaf token (20) should be added.
    assert cache.size == before + 1


def test_eviction_respects_budget():
    cache = RadixCache(capacity_tokens=10)
    for start in range(0, 100, 5):
        cache.insert(list(range(start, start + 5)))
    assert cache.size <= 10


def test_eviction_protects_reused_prefix():
    cache = RadixCache(capacity_tokens=30)
    hot_prefix = list(range(0, 10))
    # Keep touching the hot prefix while churning unique cold suffixes.
    for i in range(50):
        cache.match(hot_prefix)
        cache.insert(hot_prefix + [1000 + i])
        cache.insert([5000 + i, 5001 + i])  # cold, never reused
    assert cache.match(hot_prefix) == len(hot_prefix)


def test_round_robin_cycles():
    replicas = [Replica(RadixCache(100)) for _ in range(3)]
    policy = RoundRobin()
    picks = [policy.choose([1], replicas, 0.0) for _ in range(6)]
    assert picks == [0, 1, 2, 0, 1, 2]


def test_affinity_prefers_cached_replica():
    replicas = [Replica(RadixCache(100)) for _ in range(2)]
    replicas[1].cache.insert([1, 2, 3, 4, 5])
    policy = Affinity()
    assert policy.choose([1, 2, 3, 4, 5, 6], replicas, 0.0) == 1


def test_affinity_balanced_diverts_when_overloaded():
    replicas = [Replica(RadixCache(100)) for _ in range(2)]
    replicas[0].cache.insert([1, 2, 3, 4, 5])
    replicas[0].free_at = 10.0  # replica 0 is badly backed up
    policy = AffinityBalanced(load_slack_s=0.05)
    # Despite the better cache match on replica 0, the load guard sends it to 1.
    assert policy.choose([1, 2, 3, 4, 5, 6], replicas, 0.0) == 1


def test_affinity_beats_round_robin_on_ttft():
    requests = generate(WorkloadConfig(n_requests=800, seed=1))
    sim = SimConfig()
    rr = simulate(RoundRobin(), requests, sim)
    ab = simulate(AffinityBalanced(), requests, sim)
    assert ab.mean_ttft_ms < rr.mean_ttft_ms
    assert ab.cache_hit_rate > rr.cache_hit_rate


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
