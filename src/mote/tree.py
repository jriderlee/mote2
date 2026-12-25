"""Static draft trees for Gear 2 tree verification.

A tree is a tuple of nodes (parent, rank): node i's token is the drafter's
`rank`-th most likely continuation of its parent (parent -1 = t0, the token
Gear 2 already knows). Parents must precede children. The verify block is
[t0, node0, node1, ...], so block index = node index + 1, and k = 1 + n_nodes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import torch

MAX_NODES = 7          # k = 8 is the multi-vector GEMV's limit


@dataclass(frozen=True)
class TreeSpec:
    nodes: tuple[tuple[int, int], ...]
    name: str = field(default="", compare=False)

    def __post_init__(self):
        if not 1 <= len(self.nodes) <= MAX_NODES:
            raise ValueError(f"tree needs 1..{MAX_NODES} nodes")
        seen = set()
        for i, (p, r) in enumerate(self.nodes):
            if not -1 <= p < i:
                raise ValueError(f"node {i}: parent {p} must be -1 or an earlier node")
            if r < 0 or (p, r) in seen:
                raise ValueError(f"node {i}: rank {r} invalid or duplicated under parent {p}")
            seen.add((p, r))

    @property
    def n(self) -> int:
        return len(self.nodes)

    @cached_property
    def depths(self) -> tuple[int, ...]:
        d: list[int] = []
        for p, _ in self.nodes:
            d.append(1 if p < 0 else d[p] + 1)
        return tuple(d)

    @property
    def block_depths(self) -> tuple[int, ...]:
        return (0,) + self.depths

    @property
    def max_depth(self) -> int:
        return max(self.depths)

    @cached_property
    def children(self) -> dict[int, list[tuple[int, int]]]:
        """block index of parent -> [(node, rank)]; block index 0 is t0."""
        ch: dict[int, list[tuple[int, int]]] = {}
        for i, (p, r) in enumerate(self.nodes):
            ch.setdefault(p + 1, []).append((i, r))
        return ch

    def ancestor_mask(self) -> torch.Tensor:
        """[k, k] bool: block row i may attend block column j (j is i itself or an ancestor)."""
        k = self.n + 1
        m = torch.zeros(k, k, dtype=torch.bool)
        m[:, 0] = True
        m[0, 0] = True
        for i, (p, _) in enumerate(self.nodes):
            row = i + 1
            m[row, row] = True
            a = p
            while a >= 0:
                m[row, a + 1] = True
                a = self.nodes[a][0]
        return m


def chain(m: int) -> TreeSpec:
    return TreeSpec(tuple((i - 1, 0) for i in range(m)), name=f"chain{m}")


PRESETS: dict[str, TreeSpec] = {
    "chain4": chain(4),
    "chain7": chain(7),       # same k=8 budget as the trees, all spent on depth
    # top-2 at depth 1 and under the main depth-1 node; main path 4 deep
    "w2d4": TreeSpec(((-1, 0), (-1, 1), (0, 0), (0, 1), (2, 0), (4, 0), (1, 0)), name="w2d4"),
    # top-3 at depth 1, top-2 under the main node, 3 deep
    "w3d3": TreeSpec(((-1, 0), (-1, 1), (-1, 2), (0, 0), (0, 1), (1, 0), (3, 0)), name="w3d3"),
}


def resolve(tree) -> TreeSpec | None:
    if tree is None or isinstance(tree, TreeSpec):
        return tree
    if tree in PRESETS:
        return PRESETS[tree]
    raise ValueError(f"unknown tree {tree!r}; presets: {list(PRESETS)}")
