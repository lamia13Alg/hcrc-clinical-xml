"""Flattened representation of a CDA-lite XML tree.

CDA-lite is a logical view of an HL7 CDA document in which every clinical
entry carries its identifying code on the entry element itself, and its
properties (dose, frequency, reaction...) are children of that element.
This makes "path correctness" meaningful: a dose is a child of its drug.
Serialisation to full CDA is a deterministic mapping, done after pruning.

Example
-------
<ClinicalDocument>
  <section code="medications">
    <medication code="metformin">
      <dose value="500" unit="mg"/>
      <frequency value="BID"/>
      <route value="oral"/>
    </medication>
  </section>
  <section code="allergies">
    <allergy code="penicillin">
      <reaction value="rash"/>
      <severity value="moderate"/>
    </allergy>
  </section>
</ClinicalDocument>
"""
from __future__ import annotations

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np

# Template nodes: deterministic, always kept, weight 0, score 1 (Section 5).
SCAFFOLD_TAGS = {"ClinicalDocument", "section"}

# Severity weights w(v) (Section 1). Illustrative; to be fixed with a clinician.
DEFAULT_WEIGHTS = {
    "medication": 5.0, "dose": 4.0, "frequency": 2.0, "route": 1.0,
    "allergy": 5.0, "reaction": 2.0, "severity": 2.0,
}


def signature(el: ET.Element) -> tuple:
    """Local content of a node: tag, attributes and text (children excluded)."""
    attrs = tuple(sorted((k, str(v).strip().lower()) for k, v in el.attrib.items()))
    text = (el.text or "").strip().lower()
    return (el.tag, attrs, text)


@dataclass
class FlatTree:
    """Pre-order flattening of an XML tree.

    Attributes
    ----------
    elements : the ET elements, in pre-order (index 0 = root)
    parent   : parent index of each node (-1 for the root)
    section  : section code of each node ("" above the sections)
    scaffold : True for template nodes
    """
    elements: list
    parent: np.ndarray
    section: list
    scaffold: np.ndarray

    @classmethod
    def from_element(cls, root: ET.Element) -> "FlatTree":
        elements, parent, section, scaffold = [], [], [], []

        def visit(el, par, sec):
            idx = len(elements)
            if el.tag == "section":
                sec = el.attrib.get("code", "")
            elements.append(el)
            parent.append(par)
            section.append(sec)
            scaffold.append(el.tag in SCAFFOLD_TAGS)
            for child in el:
                visit(child, idx, sec)

        visit(root, -1, "")
        return cls(elements, np.array(parent, dtype=int), section,
                   np.array(scaffold, dtype=bool))

    @classmethod
    def from_string(cls, xml: str) -> "FlatTree":
        return cls.from_element(ET.fromstring(xml))

    def __len__(self) -> int:
        return len(self.elements)

    @property
    def tags(self) -> list:
        return [el.tag for el in self.elements]

    def weights(self, table: dict | None = None) -> np.ndarray:
        table = DEFAULT_WEIGHTS if table is None else table
        return np.array([0.0 if sc else table.get(tag, 1.0)
                         for tag, sc in zip(self.tags, self.scaffold)])

    def children(self, i: int) -> list:
        return [j for j in range(len(self)) if self.parent[j] == i]

    def path_min(self, s: np.ndarray) -> np.ndarray:
        """Hierarchical score: minimum of s over the root-to-node path.

        Pre-order guarantees parent[i] < i, so one pass suffices.
        """
        out = np.array(s, dtype=float).copy()
        for i in range(1, len(self)):
            out[i] = min(out[i], out[self.parent[i]])
        return out

    def path_prod(self, e: np.ndarray) -> np.ndarray:
        """Path correctness c(v) = product of e(u) over the path (Section 1)."""
        out = np.array(e, dtype=float).copy()
        for i in range(1, len(self)):
            out[i] = out[i] * out[self.parent[i]]
        return out
