"""Synthetic multi-tenant request trace generator.

Real LLM gateways serve many tenants. Within a tenant, requests share a long
leading prefix: a system prompt, a tool schema, a few shot block. Across
tenants, those prefixes differ. Tenant popularity is heavily skewed, so a small
number of tenants produce most of the traffic. This module produces a trace with
those properties so routing policies can be compared on identical input.

A request is a plain dataclass:
  arrival_s  Poisson arrival time in seconds
  tenant     tenant id (drives the shared prefix)
  tokens     full prompt token id sequence (shared prefix followed by a unique
             suffix)
  prefix_len length of the shared, cacheable leading prefix
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class Request:
    arrival_s: float
    tenant: int
    tokens: List[int]
    prefix_len: int


@dataclass
class WorkloadConfig:
    n_requests: int = 4000
    n_tenants: int = 12
    prefix_len: int = 800          # shared system / few shot prefix per tenant
    suffix_min: int = 40           # unique user turn length, lower bound
    suffix_max: int = 160          # unique user turn length, upper bound
    zipf_a: float = 1.25           # tenant popularity skew (higher is more skewed)
    arrival_rate: float = 90.0     # mean requests per second (Poisson)
    seed: int = 7


def generate(config: WorkloadConfig) -> List[Request]:
    """Generate a reproducible request trace from ``config``."""
    rng = np.random.default_rng(config.seed)

    # Each tenant owns a disjoint token id range so prefixes never collide
    # across tenants but are identical within a tenant.
    tenant_prefixes: List[List[int]] = []
    for t in range(config.n_tenants):
        base = 1_000_000 + t * 100_000
        prefix = [base + i for i in range(config.prefix_len)]
        tenant_prefixes.append(prefix)

    # Skewed tenant popularity via a truncated Zipf distribution.
    ranks = np.arange(1, config.n_tenants + 1)
    weights = 1.0 / np.power(ranks, config.zipf_a)
    weights /= weights.sum()
    tenant_perm = rng.permutation(config.n_tenants)
    tenant_choices = rng.choice(config.n_tenants, size=config.n_requests, p=weights)
    tenant_choices = tenant_perm[tenant_choices]

    # Poisson arrivals: exponential inter arrival gaps.
    gaps = rng.exponential(1.0 / config.arrival_rate, size=config.n_requests)
    arrivals = np.cumsum(gaps)

    requests: List[Request] = []
    unique_token = 9_000_000
    for i in range(config.n_requests):
        tenant = int(tenant_choices[i])
        suffix_len = int(rng.integers(config.suffix_min, config.suffix_max + 1))
        suffix = list(range(unique_token, unique_token + suffix_len))
        unique_token += suffix_len
        tokens = tenant_prefixes[tenant] + suffix
        requests.append(
            Request(
                arrival_s=float(arrivals[i]),
                tenant=tenant,
                tokens=tokens,
                prefix_len=config.prefix_len,
            )
        )
    return requests
