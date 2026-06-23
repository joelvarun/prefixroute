"""Run every routing policy on one shared trace and produce the results chart.

This is the script referenced by the README. It generates a multi-tenant
request trace, runs all four policies on the identical trace, prints a metrics
table, writes the numbers to docs/results.json, and renders the before / after
comparison chart to docs/before_after.png.

Usage:
    python examples/benchmark.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prefixroute import (  # noqa: E402
    Affinity,
    AffinityBalanced,
    LeastLoaded,
    RoundRobin,
    SimConfig,
    WorkloadConfig,
    generate,
    simulate,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(os.path.dirname(HERE), "docs")

PRETTY = {
    "round_robin": "Round robin\n(baseline)",
    "least_loaded": "Least loaded",
    "affinity": "Affinity\n(naive)",
    "affinity_balanced": "Affinity balanced\n(prefixroute)",
}


def run():
    workload = WorkloadConfig()
    sim = SimConfig()
    requests = generate(workload)

    policies = [RoundRobin(), LeastLoaded(), Affinity(), AffinityBalanced()]
    results = [simulate(p, requests, sim) for p in policies]

    print(f"trace: {workload.n_requests} requests, {workload.n_tenants} tenants, "
          f"{sim.n_replicas} replicas, {sim.capacity_tokens} token cache per replica\n")
    for m in results:
        print(m.as_row())

    os.makedirs(DOCS, exist_ok=True)
    payload = {
        "workload": workload.__dict__,
        "sim": sim.__dict__,
        "results": [m.__dict__ for m in results],
    }
    with open(os.path.join(DOCS, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    make_chart(results)
    return results


def make_chart(results):
    order = ["round_robin", "least_loaded", "affinity", "affinity_balanced"]
    by_name = {m.policy: m for m in results}
    labels = [PRETTY[n] for n in order]

    mean_ttft = [by_name[n].mean_ttft_ms for n in order]
    p99_ttft = [by_name[n].p99_ttft_ms for n in order]
    hit = [by_name[n].cache_hit_rate * 100 for n in order]
    prefill = [by_name[n].prefill_tokens / 1e6 for n in order]

    colors = ["#9aa0a6", "#7e8a97", "#4c8bf5", "#1a73e8"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))

    panels = [
        ("Mean time to first token", "ms (lower is better)", mean_ttft),
        ("p99 time to first token", "ms (lower is better)", p99_ttft),
        ("Prefix cache hit rate", "percent (higher is better)", hit),
        ("Total prefill tokens computed", "millions (lower is better)", prefill),
    ]

    for ax, (title, ylabel, values) in zip(axes, panels):
        bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        top = max(values) if max(values) > 0 else 1.0
        ax.set_ylim(0, top * 1.18)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + top * 0.02,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle(
        "Prefix cache affinity routing across 4 LLM replicas (12 tenants, skewed load)",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(DOCS, "before_after.png")
    fig.savefig(out, dpi=130)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    run()
