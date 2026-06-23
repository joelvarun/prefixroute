"""Radix prefix cache model for a single LLM serving replica.

Each replica caches the KV state of token prefixes it has already processed.
A radix (prefix) tree stores every cached token as a node. Two requests that
share a leading token sequence share the corresponding path of nodes, so the
shared prefill work is only paid once. The cache has a bounded token budget;
when it overflows, least recently used leaf nodes are evicted first, which is
the same shape of eviction used by production radix KV caches.

The model is deliberately compute oriented: matching a prompt returns how many
leading tokens are already cached, so the simulator can charge prefill cost for
the uncached remainder only.
"""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple


class _Node:
    __slots__ = ("token", "parent", "children", "last_access")

    def __init__(self, token: Optional[int], parent: "Optional[_Node]", clock: int):
        self.token = token
        self.parent = parent
        self.children: Dict[int, _Node] = {}
        self.last_access = clock


class RadixCache:
    """Token level radix cache with LRU eviction under a fixed token budget.

    Parameters
    ----------
    capacity_tokens:
        Maximum number of token nodes the cache may hold. The root is not
        counted. When an insert pushes the count above this value, least
        recently used leaves are removed until the cache fits again.
    """

    def __init__(self, capacity_tokens: int):
        if capacity_tokens < 1:
            raise ValueError("capacity_tokens must be at least 1")
        self.capacity_tokens = capacity_tokens
        self._root = _Node(token=None, parent=None, clock=0)
        self._size = 0
        self._clock = 0

    @property
    def size(self) -> int:
        """Number of cached token nodes currently resident."""
        return self._size

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def match(self, tokens: List[int]) -> int:
        """Return the number of leading tokens of ``tokens`` already cached.

        Matching refreshes the recency of every node it touches, so frequently
        reused prefixes are protected from eviction.
        """
        node = self._root
        matched = 0
        now = self._tick()
        for tok in tokens:
            child = node.children.get(tok)
            if child is None:
                break
            child.last_access = now
            node = child
            matched += 1
        return matched

    def insert(self, tokens: List[int]) -> None:
        """Insert a full prompt, creating any missing nodes, then evict.

        Returns nothing. After insertion the cache is guaranteed to respect its
        token budget.
        """
        node = self._root
        now = self._tick()
        for tok in tokens:
            child = node.children.get(tok)
            if child is None:
                child = _Node(token=tok, parent=node, clock=now)
                node.children[tok] = child
                self._size += 1
            else:
                child.last_access = now
            node = child
        self._evict_if_needed()

    def _evict_if_needed(self) -> None:
        if self._size <= self.capacity_tokens:
            return
        # Build a min heap of the current leaves keyed by recency, then pop the
        # oldest leaf repeatedly. When a parent loses its last child it becomes a
        # new leaf and is pushed onto the heap. This evicts whole unused suffix
        # chains cheaply while protecting frequently matched prefixes, whose
        # recency is refreshed on every match.
        counter = 0
        heap: List[Tuple[int, int, _Node]] = []
        stack: List[_Node] = [self._root]
        while stack:
            node = stack.pop()
            if node is not self._root and not node.children:
                heapq.heappush(heap, (node.last_access, counter, node))
                counter += 1
            stack.extend(node.children.values())

        while self._size > self.capacity_tokens and heap:
            _, _, victim = heapq.heappop(heap)
            if victim.children:
                continue  # stale entry, gained relevance elsewhere
            parent = victim.parent
            if parent is None:
                continue
            del parent.children[victim.token]
            self._size -= 1
            if parent is not self._root and not parent.children:
                heapq.heappush(heap, (parent.last_access, counter, parent))
                counter += 1

    def stats(self) -> Tuple[int, int]:
        """Return ``(resident_tokens, capacity_tokens)``."""
        return self._size, self.capacity_tokens
