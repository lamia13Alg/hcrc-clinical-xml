"""Align a generated tree with its reference tree and label local correctness e(v).

Matching is done top-down. Children of a matched pair are grouped by tag and
matched with the Hungarian algorithm; the cost favours identical local content
(e.g. the same drug code) and breaks ties with subtree similarity. A generated
node with no reference counterpart (hallucination) gets e = 0, and so do all
its descendants. Omissions (reference nodes never generated) do not enter the
risk; they are reported separately as missed weight.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .tree import FlatTree, signature


def _subtree_signatures(el) -> set:
    out = set()
    for d in el.iter():
        out.add(signature(d))
    return out


def _cost(g_el, r_el) -> float:
    local = 0.0 if signature(g_el) == signature(r_el) else 1.0
    sg, sr = _subtree_signatures(g_el), _subtree_signatures(r_el)
    jacc = len(sg & sr) / max(1, len(sg | sr))
    return local + 0.5 * (1.0 - jacc)


def align(gen: FlatTree, ref: FlatTree) -> tuple[np.ndarray, np.ndarray]:
    """Return (e, match) for the generated tree.

    e[i]     : 1 if generated node i matches its reference node locally, else 0
    match[i] : index of the matched reference node, or -1
    """
    n = len(gen)
    e = np.zeros(n)
    match = -np.ones(n, dtype=int)
    if signature(gen.elements[0]) == signature(ref.elements[0]) or gen.tags[0] == ref.tags[0]:
        match[0] = 0
        e[0] = 1.0

    gen_children = defaultdict(list)
    for i in range(1, n):
        gen_children[gen.parent[i]].append(i)
    ref_children = defaultdict(list)
    for j in range(1, len(ref)):
        ref_children[ref.parent[j]].append(j)

    stack = [0] if match[0] >= 0 else []
    while stack:
        g = stack.pop()
        r = match[g]
        by_tag_g, by_tag_r = defaultdict(list), defaultdict(list)
        for i in gen_children[g]:
            by_tag_g[gen.tags[i]].append(i)
        for j in ref_children[r]:
            by_tag_r[ref.tags[j]].append(j)
        for tag, gi in by_tag_g.items():
            rj = by_tag_r.get(tag, [])
            if not rj:
                continue
            C = np.array([[_cost(gen.elements[a], ref.elements[b]) for b in rj] for a in gi])
            rows, cols = linear_sum_assignment(C)
            for a, b in zip(rows, cols):
                i, j = gi[a], rj[b]
                match[i] = j
                e[i] = 1.0 if signature(gen.elements[i]) == signature(ref.elements[j]) else 0.0
                stack.append(i)
    return e, match


def missed_weight(gen: FlatTree, ref: FlatTree, match: np.ndarray, weights_ref: np.ndarray) -> float:
    """Weight of reference nodes that no generated node was matched to."""
    hit = set(int(j) for j in match if j >= 0)
    return float(sum(w for j, w in enumerate(weights_ref) if j not in hit))
