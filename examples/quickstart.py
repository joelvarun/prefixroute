"""Minimal example: route a handful of requests with the prefixroute policy.

Run:
    python examples/quickstart.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prefixroute import AffinityBalanced, RadixCache, Replica

# Two replicas, each with a small radix cache.
replicas = [Replica(RadixCache(capacity_tokens=2000)) for _ in range(2)]
policy = AffinityBalanced(load_slack_s=0.05)

# A shared system prompt (tokens 1..50) reused by every request, plus a unique
# user turn appended to each.
system_prompt = list(range(1, 51))
turns = [
    system_prompt + [900, 901, 902],
    system_prompt + [910, 911],
    system_prompt + [920, 921, 922, 923],
]

now = 0.0
for i, tokens in enumerate(turns):
    idx = policy.choose(tokens, replicas, now)
    rep = replicas[idx]
    cached = rep.cache.match(tokens)
    uncached = len(tokens) - cached
    print(f"request {i}: routed to replica {idx}  "
          f"cached_prefix={cached:>3} tokens  prefill={uncached:>3} tokens")
    rep.cache.insert(tokens)
    now += 0.01

print("\nThe shared 50 token system prompt is prefilled once, then served from "
      "cache on every later request that lands on the same replica.")
