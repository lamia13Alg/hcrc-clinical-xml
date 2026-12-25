"""Locked evaluation on an independent benchmark (protocol in PROTOCOL_INDEPENDENT.md).

Everything below is frozen before the independent notes exist: the fixed name list and
cues of the evidence-linked check (revision7_analysis.evidence_flags), the status features
(revision8_analysis.status_features), both logistic scorers (fitted once on all documents
of the original benchmark), the threshold grid, the levels and the split seed. Nothing is
tuned on the independent set.

    OMP_NUM_THREADS=1 python scripts/evaluate_independent.py --ind data/independent
The folder must hold cohort_ind.json, notes_ind.json and extractions_ind_<model>.json for
Qwen2.5-7B-Instruct and granite-3.3-8b-instruct (outputs of notebooks 4 and 5).
Writes results/independent/independent_results.json.

Reported, per extractor and scorer (baseline; status-aware):
  A. Within the independent set: 100 random calibration/test halves (seed 2029); joint
     loss with full-review fallback (Corollary 2) at alpha = 3, 5, 10%: realised L_J and
     reference-normalised L_J*, released share, critical errors and omissions, share of
     splits that select a threshold; multi-risk (joint 5%, critical omissions 10%,
     critical errors 5/10/20%); review workload.
  B. Detector precision and recall per note, overall and per factorial cell
     (style A/C x traps yes/no).
  C. Realised L_J per factorial cell at the threshold calibrated on the whole set.
  D. Transfer without recalibration: thresholds calibrated on the original benchmark,
     applied to the independent set (no guarantee; measures what a hospital would get
     if it reused another site's calibration).
"""
import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import hcrc.benchmark as HB  # noqa: E402
import revision3_analysis as R3  # noqa: E402
import revision6_analysis as W  # noqa: E402
import revision7_analysis as E  # noqa: E402
import revision8_analysis as S  # noqa: E402
from hcrc.align import align  # noqa: E402
from hcrc.benchmark import _fit_scorer, _rescore  # noqa: E402
from hcrc.calibrate import loss_matrices  # noqa: E402
from hcrc.generate import extract_xml  # noqa: E402
import revision5_analysis as V  # noqa: E402

GRID = R3.GRID
FULL = W.FULL
ALPHAS = (0.03, 0.05, 0.10)
SEED_IND, REPS = 2029, 100
MODELS = ("Qwen2.5-7B-Instruct", "granite-3.3-8b-instruct")
BASE, STATUS = [0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5, 6]


def load_set(folder, tag):
    folder = Path(folder)
    cohort = json.load(open(folder / f"cohort_{tag}.json"))
    notes = json.load(open(folder / f"notes_{tag}.json"))
    cohort = [c for c in cohort if c["id"] in notes]
    truths = {c["id"]: ET.fromstring(c["truth"]) for c in cohort}
    vocab = {"medication": set(), "allergy": set()}         # terminology signal disabled
    loaded = {m: json.load(open(folder / f"extractions_{tag}_{m}.json")) for m in MODELS}
    common = [c for c in cohort if all(c["id"] in ex and extract_xml(ex[c["id"]]["text"]) is not None
                                       for ex in loaded.values())]
    recs = {}
    for m, ex in loaded.items():
        R = []
        for c in common:
            pid = c["id"]
            main = extract_xml(ex[pid]["text"])
            smp = [extract_xml(x) for x in ex[pid]["samples"]]
            r = HB.build_record(truths[pid], main, smp, notes[pid], vocab, scored=ex[pid])
            r["feats"] = r["feats"].copy()
            r["feats"][:, 1] = 1.0
            r["pid"], r["style"] = pid, c["style"]
            r["traps"] = int(bool(c.get("distractors")))
            R.append(r)
        R3.add_static(R)
        recs[m] = R
    return recs, truths, notes


def enrich(R, truths, notes):
    W.prepare(R, truths, notes, list(E.D3M), list(E.D3A))
    for r in R:
        r["ev_flags"] = E.evidence_flags(r, notes[r["pid"]])
        ref = V.ref_flat(truths[r["pid"]])
        _, match = align(r["gen_tree"], ref)
        hit = set(int(j) for j in match if j >= 0)
        wref = ref.weights()
        r["omitted_n"] = {s: sum(1 for j in range(len(ref)) if j not in hit and wref[j] > 0 and ref.section[j] == s)
                          for s in ("medications", "allergies")}
        frac, named = S.status_features(r, notes[r["pid"]])
        r["feats"] = np.column_stack([r["feats"][:, :5], frac, named])


def prep(docs, clf):
    return [W.apply(_rescore(d, clf), d["ev_flags"]) for d in docs]


def policy(Lc, Kc, Oc, alpha, ac=None, ao=None):
    ks = [W.admissible(Lc, alpha)]
    if ac is not None:
        ks += [W.admissible(Kc, ac), W.admissible(np.repeat(Oc[:, None], len(GRID), 1), ao)]
    return FULL if FULL in ks else max(ks)


def realised(T, clf_docs_raw, k, clf):
    M, LJ, LJs, K, O, ne, nec, ns = S.joint_losses(T)
    M0 = loss_matrices([_rescore(d, clf) for d in clf_docs_raw], GRID, "s_hier")
    if k == FULL:
        return {"selected": 0.0, "LJ": 0.0, "LJs": 0.0, "share": 0.0, "crit_err": 0.0, "crit_om": 0.0}
    return {"selected": 1.0, "LJ": float(LJ[:, k].mean()), "LJs": float(LJs[:, k].mean()),
            "share": float(M["AC"][:, k].sum() / max(M0["CM"].sum(), 1e-12)),
            "crit_err": float(K[:, k].mean()), "crit_om": float(O.mean())}


def mean_dicts(xs):
    return {q: float(np.mean([x[q] for x in xs])) for q in xs[0]}


def detector_cells(R):
    cells = {"all": lambda r: True}
    for st in ("A", "C"):
        for tr in (0, 1):
            cells[f"style {st}, traps {'yes' if tr else 'no'}"] = (lambda st, tr: lambda r: r["style"] == st and r["traps"] == tr)(st, tr)
    out = {}
    for name, sel in cells.items():
        rows = [(r["ev_flags"][s], r["omitted"][s]) for r in R if sel(r) for s in ("medications", "allergies")]
        if not rows:
            continue
        f = sum(a for a, _ in rows); fo = sum(a and o > 0 for a, o in rows)
        ow = sum(o for _, o in rows); owf = sum(o for a, o in rows if a)
        out[name] = {"documents": len(rows) // 2, "flagged": f / len(rows), "precision": fo / f if f else None,
                     "recall_weight": owf / ow if ow else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ind", default=str(ROOT / "data" / "independent"))
    ap.add_argument("--tag", default="ind")
    ap.add_argument("--out", default=str(ROOT / "results" / "independent" / "independent_results.json"))
    a = ap.parse_args()
    t0 = time.time()
    orig, otruth, onotes = R3.load_records()
    ind, itruth, inotes = load_set(a.ind, a.tag)
    out = {"n_documents": {m: len(R) for m, R in ind.items()}}
    for m in MODELS:
        R3.add_static(orig[m])
        enrich(orig[m], otruth, onotes)
        enrich(ind[m], itruth, inotes)
        Ro, Ri = orig[m], ind[m]
        res = {"detector": detector_cells(Ri)}
        for sname, cols in (("baseline score", BASE), ("status-aware score", STATUS)):
            clf = _fit_scorer(Ro, cols=cols)                 # frozen: fitted on the original benchmark only
            Pi, Po = prep(Ri, clf), prep(Ro, clf)
            rng = np.random.default_rng(SEED_IND)
            n = len(Pi)
            A = {str(al): [] for al in ALPHAS}
            MR = {str(ac): [] for ac in (0.05, 0.10, 0.20)}
            WL = {str(al): [] for al in ALPHAS}
            cellL = {}
            for _ in range(REPS):
                idx = rng.permutation(n)
                cal, te = idx[: n // 2], idx[n // 2:]
                C, T = [Pi[i] for i in cal], [Pi[i] for i in te]
                _, LJc, _, Kc, Oc, *_ = S.joint_losses(C)
                for al in ALPHAS:
                    k = policy(LJc, Kc, Oc, al)
                    A[str(al)].append(realised(T, [Ri[i] for i in te], k, clf))
                    wl = S.workload(T, k)
                    WL[str(al)].append(dict(zip(("nodes", "entries", "sections", "documents"), map(float, wl))))
                    if al == 0.05 and k != FULL:
                        _, LJt, *_ = S.joint_losses(T)
                        for j, d in enumerate(T):
                            cellL.setdefault(f"style {d['style']}, traps {'yes' if d['traps'] else 'no'}", []).append(LJt[j, k])
                for ac in (0.05, 0.10, 0.20):
                    k = policy(LJc, Kc, Oc, 0.05, ac, 0.10)
                    MR[str(ac)].append(realised(T, [Ri[i] for i in te], k, clf))
            # D. transfer: calibrate on all original documents, test on all independent ones
            _, LJo, _, Ko, Oo, *_ = S.joint_losses(Po)
            transfer = {str(al): realised(Pi, Ri, policy(LJo, Ko, Oo, al), clf) for al in ALPHAS}
            res[sname] = {"within_independent": {al: mean_dicts(v) for al, v in A.items()},
                          "multi_risk_joint5_omission10": {ac: mean_dicts(v) for ac, v in MR.items()},
                          "workload": {al: mean_dicts(v) for al, v in WL.items()},
                          "LJ_by_cell_alpha5": {c: float(np.mean(v)) for c, v in cellL.items()},
                          "transfer_from_original": transfer}
            print(m, sname, {al: (round(100 * v["LJ"], 2), round(100 * v["share"], 1), round(100 * v["selected"]))
                              for al, v in res[sname]["within_independent"].items()}, f"[{time.time() - t0:.0f}s]", flush=True)
        out[m] = res
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
