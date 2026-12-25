"""Per-note statistics of the evidence-linked completeness check (Appendix E.3).

    OMP_NUM_THREADS=1 python scripts/revision7_detector_per_note.py
Writes results/leak_free/revision7_detector_per_note.json: share of sections flagged,
precision (flagged sections that contain an omission) and recall (omitted weight in
flagged sections), each computed once per note, with 95% bootstrap intervals over notes
(2,000 resamples, seed 2028), and by note style and section.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import revision3_analysis as R3  # noqa: E402
import revision6_analysis as W  # noqa: E402
import revision7_analysis as E  # noqa: E402


def summ(sel):
    n = len(sel)
    f = sum(x[2] for x in sel)
    fo = sum(x[2] and x[3] for x in sel)
    ow = sum(x[4] for x in sel)
    owf = sum(x[4] for x in sel if x[2])
    return dict(n_sections=n, flagged=f / n, precision=fo / f if f else float("nan"),
                recall=owf / ow if ow else float("nan"))


def main():
    recs, truth_of, notes = R3.load_records()
    cohort = json.load(open(R3.B / "cohort_v6.json"))
    style = {c["id"]: c["style"] for c in cohort}
    rng = np.random.default_rng(2028)
    out = {}
    for m, R in recs.items():
        W.prepare(R, truth_of, notes, list(E.D3M), list(E.D3A))
        rows = []
        for r in R:
            fl = E.evidence_flags(r, notes[r["pid"]])
            for sec in ("medications", "allergies"):
                rows.append((style[r["pid"]], sec, fl[sec], r["omitted"][sec] > 0, r["omitted"][sec], r["pid"]))
        by_doc = {}
        for x in rows:
            by_doc.setdefault(x[5], []).append(x)
        pids = sorted(by_doc)
        boot = []
        for _ in range(2000):
            sel = [x for d in rng.choice(pids, len(pids)) for x in by_doc[d]]
            s = summ(sel)
            boot.append([s["flagged"], s["precision"], s["recall"]])
        ci = np.nanpercentile(np.array(boot), [2.5, 97.5], axis=0)
        res = {"all": summ(rows),
               "ci95": {"flagged": ci[:, 0].tolist(), "precision": ci[:, 1].tolist(), "recall": ci[:, 2].tolist()}}
        for st in ("A", "C"):
            res["style_" + st] = summ([x for x in rows if x[0] == st])
        for sec in ("medications", "allergies"):
            res[sec] = summ([x for x in rows if x[1] == sec])
        out[m] = res
    path = ROOT / "results" / "leak_free" / "revision7_detector_per_note.json"
    json.dump(out, open(path, "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
