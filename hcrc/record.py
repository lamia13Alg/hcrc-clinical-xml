"""Turn (generated tree, labels, node scores) into a calibration record."""
from __future__ import annotations

import numpy as np

from .align import align, missed_weight
from .tree import FlatTree


def _base(gen: FlatTree, s: np.ndarray, weight_table: dict | None) -> dict:
    s = np.where(gen.scaffold, 1.0, np.asarray(s, dtype=float))
    return {"w": gen.weights(weight_table), "s_flat": s, "s_hier": gen.path_min(s),
            "section": gen.section, "tags": gen.tags}


def make_record(gen: FlatTree, ref: FlatTree | None, s: np.ndarray,
                weight_table: dict | None = None) -> dict:
    """Record from a reference tree (labels obtained by alignment).

    s : raw node scores s(v) in [0, 1]; scaffold nodes are forced to 1.
    ref may be None at deployment time (no labels): c is then left out.
    """
    rec = _base(gen, s, weight_table)
    if ref is not None:
        e, match = align(gen, ref)
        rec["e"] = e
        rec["c"] = gen.path_prod(e)
        rec["missed"] = missed_weight(gen, ref, match, ref.weights(weight_table))
    return rec


def make_record_from_labels(gen: FlatTree, s: np.ndarray, e: np.ndarray,
                            weight_table: dict | None = None) -> dict:
    """Record from node labels e(v) given directly by an annotator.
    Scaffold nodes are forced to e = 1."""
    rec = _base(gen, s, weight_table)
    e = np.where(gen.scaffold, 1.0, np.asarray(e, dtype=float))
    rec["e"] = e
    rec["c"] = gen.path_prod(e)
    return rec
