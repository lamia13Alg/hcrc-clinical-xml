"""Export generated trees for annotation, and load the annotations back.

The annotator does not write reference trees: for each generated node, they
only say whether its own content is right given the note (correct = 1 / 0).
Path correctness is then computed automatically, so a right dose under a wrong
drug becomes an error without the annotator having to think about it.
"""
from __future__ import annotations

import csv
import os
import xml.etree.ElementTree as ET

import numpy as np

from .record import make_record_from_labels
from .tree import FlatTree

FIELDS = ["doc_id", "node", "parent", "section", "tag", "code", "value", "unit",
          "self_consistency", "grounding", "correct", "comment"]


def _path(tree: FlatTree, i: int) -> str:
    parts = []
    while i >= 0:
        el = tree.elements[i]
        tag = el.tag + (f"[{el.attrib['code']}]" if "code" in el.attrib else "")
        parts.append(tag)
        i = tree.parent[i]
    return "/".join(reversed(parts))


def export_document(doc_id: str, note: str, gen: FlatTree, feats: np.ndarray,
                    out_dir: str) -> list:
    """Write the note and its XML, return one CSV row per non-scaffold node."""
    os.makedirs(os.path.join(out_dir, "notes"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "xml"), exist_ok=True)
    with open(os.path.join(out_dir, "notes", f"{doc_id}.txt"), "w", encoding="utf-8") as f:
        f.write(note)
    ET.ElementTree(gen.elements[0]).write(os.path.join(out_dir, "xml", f"{doc_id}.xml"),
                                          encoding="utf-8")
    rows = []
    for i, el in enumerate(gen.elements):
        if gen.scaffold[i]:
            continue
        rows.append({
            "doc_id": doc_id, "node": i,
            "parent": _path(gen, int(gen.parent[i])),
            "section": gen.section[i], "tag": el.tag,
            "code": el.attrib.get("code", ""), "value": el.attrib.get("value", ""),
            "unit": el.attrib.get("unit", ""),
            "self_consistency": round(float(feats[i, 0]), 3),
            "grounding": int(feats[i, 2]),
            "correct": "", "comment": ""})
    return rows


def write_sheet(rows: list, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def load_annotated(sheet: str, xml_dir: str, scorer=None) -> list:
    """Read an annotated sheet back into records.

    scorer(feats) -> s : node scores; defaults to the self-consistency feature.
    Rows with an empty 'correct' cell make their document be skipped.
    """
    by_doc = {}
    with open(sheet, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_doc.setdefault(r["doc_id"], []).append(r)
    records = []
    for doc_id, rows in by_doc.items():
        if any(r["correct"].strip() == "" for r in rows):
            continue
        gen = FlatTree.from_element(ET.parse(os.path.join(xml_dir, f"{doc_id}.xml")).getroot())
        e = np.ones(len(gen))
        feats = np.ones((len(gen), 2))
        for r in rows:
            i = int(r["node"])
            e[i] = float(r["correct"].strip() in ("1", "yes", "oui", "true"))
            feats[i] = [float(r["self_consistency"]), float(r["grounding"])]
        s = feats[:, 0] if scorer is None else scorer(feats)
        rec = make_record_from_labels(gen, s, e)
        rec["doc_id"], rec["feats"], rec["gen_tree"] = doc_id, feats, gen
        records.append(rec)
    return records
