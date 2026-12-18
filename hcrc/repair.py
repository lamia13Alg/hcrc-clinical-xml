"""Prune a generated tree to its accepted subtree and keep it schema-valid (Section 7).

Rejected optional nodes are removed. Rejected required nodes are kept empty
with nullFlavor="UNK" and listed for clinician review.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from .tree import FlatTree

# Minimal CDA-lite schema: required children per element (minOccurs >= 1).
REQUIRED = {"medication": ["dose"], "allergy": ["reaction"]}


def prune_and_repair(gen: FlatTree, accepted: np.ndarray,
                     required: dict = REQUIRED) -> tuple[ET.Element, list]:
    accepted = np.asarray(accepted, dtype=bool) | gen.scaffold
    index = {id(el): i for i, el in enumerate(gen.elements)}
    review = []

    def copy(el, path):
        new = ET.Element(el.tag, dict(el.attrib))
        new.text = el.text
        need = list(required.get(el.tag, []))
        for child in el:
            i = index[id(child)]
            cpath = f"{path}/{child.tag}[{len(new.findall(child.tag)) + 1}]"
            if accepted[i]:
                new.append(copy(child, cpath))
                if child.tag in need:
                    need.remove(child.tag)
            elif child.tag in need:
                ET.SubElement(new, child.tag, {"nullFlavor": "UNK"})
                need.remove(child.tag)
                review.append(cpath)
        return new

    root = gen.elements[0]
    return copy(root, "/" + root.tag), review


def is_valid(root: ET.Element, required: dict = REQUIRED) -> bool:
    """Every element has its required children (possibly as nullFlavor)."""
    for el in root.iter():
        for tag in required.get(el.tag, []):
            if el.find(tag) is None:
                return False
    return True
