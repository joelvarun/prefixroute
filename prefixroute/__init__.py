"""prefixroute: prefix cache affinity routing for multi-replica LLM serving."""

from .radix import RadixCache
from .router import (
    Affinity,
    AffinityBalanced,
    LeastLoaded,
    Replica,
    RoundRobin,
    POLICIES,
)
from .simulator import Metrics, SimConfig, simulate
from .workload import Request, WorkloadConfig, generate

__all__ = [
    "RadixCache",
    "RoundRobin",
    "LeastLoaded",
    "Affinity",
    "AffinityBalanced",
    "Replica",
    "POLICIES",
    "Metrics",
    "SimConfig",
    "simulate",
    "Request",
    "WorkloadConfig",
    "generate",
]

__version__ = "0.1.0"
