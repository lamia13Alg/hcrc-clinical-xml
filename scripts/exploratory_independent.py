"""Exploratory analysis of Appendix E.7: the frozen evaluation restricted to the notes that
name no listed drug or allergen absent from the record (note_check_ind.json). Only the
document filter is added; the frozen code is imported unchanged.

    OMP_NUM_THREADS=1 python scripts/exploratory_independent.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_independent as EI  # noqa: E402

extra = json.load(open(ROOT / "data" / "independent" / "note_check_ind.json"))["extra_listed_mentions"]
_load = EI.load_set


def load_clean(folder, tag):
    recs, truths, notes = _load(folder, tag)
    for m in recs:
        recs[m] = [r for r in recs[m] if not extra.get(r["pid"])]
    return recs, truths, notes


EI.load_set = load_clean
sys.argv = [sys.argv[0], "--out", str(ROOT / "results" / "independent" / "exploratory_no_extra_mentions.json")]
EI.main()
