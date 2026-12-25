"""Round-8 analyses (CPU only), evidence-linked completeness check, shared 100 splits (seed 2028).

    OMP_NUM_THREADS=1 python scripts/revision8_analysis.py
Writes results/leak_free/revision8_results_v6.json.

1. Reference-normalised joint loss
       L_J*(X, lam) = min(1, (E_released(X, lam) + O_silent(X)) / max(W_ref(X), 1)),
   with E_released the severity weight of released wrong nodes, O_silent the reference
   weight omitted in sections not routed to review, and W_ref the reference weight (a
   floor of 1, the weight of a route node, for documents with an empty reference). The
   denominator does not depend on the extraction, so a long wrong extraction cannot
   dilute the loss. L_J* is bounded by 1, non-increasing in lam and 0 under full review,
   so Corollary 2 applies to it unchanged.
   Reported: L_J* and released share when calibrating on L_J* and, for comparison, the
   L_J* realised when calibrating on L_J; plus per-document counts of released wrong
   nodes, released wrong critical nodes and silently omitted nodes.

2. Review workload: per document, weighted nodes, entries, sections and documents that
   need a reviewer (not released, or in a flagged section; full review = everything).

3. Status-aware score: two note-derived features per node of a medication entry, the
   share of the note's sentences naming the entry that carry a stopped or family cue,
   and whether the note names it at all; added to the logistic scorer. The cues are those
   of the strict note check (revision5_analysis._STOP, _FAMILY). Compared with the
   baseline scorer under the joint budget alone and with critical-error budgets.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import revision3_analysis as R3  # noqa: E402
import revision5_analysis as V  # noqa: E402
import revision6_analysis as W  # noqa: E402
import revision7_analysis as E  # noqa: E402
from hcrc.benchmark import _fit_scorer, _rescore  # noqa: E402
from hcrc.calibrate import loss_matrices  # noqa: E402

GRID = R3.GRID
FULL = W.FULL
ALPHAS = (0.03, 0.05, 0.10)
CRIT = {"medication", "dose", "allergy"}


# ------------------------------------------------------------------ status features
def entry_index(t):
    d = R3.depth(t)
    ea = -np.ones(len(t), int)
    for i in range(len(t)):
        ea[i] = i if d[i] == 2 else (ea[t.parent[i]] if d[i] > 2 else -1)
    return ea


def status_features(r, note):
    t = r["gen_tree"]
    low = note.lower()
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", low) if s.strip()]
    ea = entry_index(t)
    frac = np.zeros(len(t))
    named = np.zeros(len(t))
    cache = {}
    for i in range(len(t)):
        e_ = ea[i]
        if e_ < 0 or t.section[e_] != "medications" or t.tags[e_] != "medication":
            continue
        if e_ not in cache:
            toks = [w for w in str(t.elements[e_].attrib.get("code", "")).lower().split() if len(w) >= 4]
            hits = [s for s in sents if any(re.search(r"\b" + re.escape(w) + r"\b", s) for w in toks)]
            if hits:
                cue = sum(bool(V._STOP.search(s) or V._FAMILY.search(s)) for s in hits)
                cache[e_] = (cue / len(hits), 1.0)
            else:
                cache[e_] = (0.0, 0.0)
        frac[i], named[i] = cache[e_]
    return frac, named


# ------------------------------------------------------------------ losses and workload
def joint_losses(docs):
    """L_J (manuscript), L_J* (reference-normalised), critical-error and critical-omission
    indicators, and per-document counts, for every threshold."""
    M, LJ, K, O, sil = W.losses(docs)
    G = len(GRID)
    LJs = np.zeros((len(docs), G))
    n_err, n_err_c = np.zeros((len(docs), G)), np.zeros((len(docs), G))
    n_sil = np.zeros(len(docs))
    for k, d in enumerate(docs):
        acc = (d["s_hier"][:, None] >= GRID[None, :]).astype(float)
        wrong = (d["w"] > 0) & (d["c"] < 1)
        E_rel = (d["w"] * (1 - d["c"])) @ acc
        LJs[k] = np.minimum(1.0, (E_rel + sil[k]) / max(d["ref_weight"], 1.0))
        n_err[k] = wrong.astype(float) @ acc
        n_err_c[k] = (wrong & d["crit"]).astype(float) @ acc
        n_sil[k] = sum(d["omitted_n"][sec] for sec in d["omitted_n"] if not d["fl"][sec])
    return M, LJ, LJs, K, O, n_err, n_err_c, n_sil


def workload(docs, k):
    """Mean per document: weighted nodes, entries and sections needing review, and share
    of documents with any; k = grid index or FULL."""
    out = np.zeros((len(docs), 4))
    for j, d in enumerate(docs):
        t = d["gen_tree"]
        live = (d["w"] > 0) & ~t.scaffold
        held = live.copy() if k == FULL else live & (d["s_hier"] < GRID[k])
        ea = entry_index(t)
        secs = {"medications", "allergies"}
        if k == FULL:
            sec_rev = secs
        else:
            sec_rev = {s for s in secs if d["fl"][s]} | {t.section[i] for i in np.nonzero(held)[0]}
        out[j] = [held.sum(), len({ea[i] for i in np.nonzero(held)[0] if ea[i] >= 0}),
                  len(sec_rev & secs), float(bool(sec_rev & secs))]
    return out.mean(axis=0)


# ------------------------------------------------------------------ main loop
def run(R, splits, key):
    per = {str(a): {q: [] for q in ("cert_J", "LJ", "LJs_under_LJ", "share_J",
                                     "cert_Js", "LJs", "share_Js",
                                     "n_err", "n_err_crit", "n_silent", "crit_err",
                                     "wl_nodes", "wl_entries", "wl_sections", "wl_docs")} for a in ALPHAS}
    multi = {}
    for s_id, (sc, cal, te) in enumerate(splits):
        clf = _fit_scorer([R[i] for i in sc], cols=key)
        C = [W.apply(_rescore(R[i], clf), R[i]["ev_flags"]) for i in cal]
        T = [W.apply(_rescore(R[i], clf), R[i]["ev_flags"]) for i in te]
        _, LJc, LJsc, Kc, Oc, *_ = joint_losses(C)
        Mt, LJt, LJst, Kt, Ot, ne, nec, ns = joint_losses(T)
        M0 = loss_matrices([_rescore(R[i], clf) for i in te], GRID, "s_hier")
        share = lambda k: 0.0 if k == FULL else Mt["AC"][:, k].sum() / max(M0["CM"].sum(), 1e-12)
        for a in ALPHAS:
            v = per[str(a)]
            k = W.admissible(LJc, a)
            ks = W.admissible(LJsc, a)
            v["cert_J"].append(k != FULL); v["cert_Js"].append(ks != FULL)
            v["LJ"].append(0.0 if k == FULL else LJt[:, k].mean())
            v["LJs_under_LJ"].append(0.0 if k == FULL else LJst[:, k].mean())
            v["share_J"].append(share(k))
            v["LJs"].append(0.0 if ks == FULL else LJst[:, ks].mean())
            v["share_Js"].append(share(ks))
            v["n_err"].append(0.0 if k == FULL else ne[:, k].mean())
            v["n_err_crit"].append(0.0 if k == FULL else nec[:, k].mean())
            v["n_silent"].append(0.0 if k == FULL else ns.mean())
            v["crit_err"].append(0.0 if k == FULL else Kt[:, k].mean())
            wl = workload(T, k)
            for q, x in zip(("wl_nodes", "wl_entries", "wl_sections", "wl_docs"), wl):
                v[q].append(x)
        Ocm = np.repeat(Oc[:, None], len(GRID), 1)
        for ac in (0.02, 0.05, 0.10, 0.20):
            g = multi.setdefault(str(ac), {"full": [], "share": [], "crit_err": [], "LJ": []})
            ks_ = [W.admissible(LJc, 0.05), W.admissible(Kc, ac), W.admissible(Ocm, 0.10)]
            if FULL in ks_:
                g["full"].append(1.0); g["share"].append(0.0); g["crit_err"].append(0.0); g["LJ"].append(0.0)
            else:
                kk = max(ks_)
                g["full"].append(0.0); g["share"].append(share(kk))
                g["crit_err"].append(Kt[:, kk].mean()); g["LJ"].append(LJt[:, kk].mean())
    out = {a: {q: float(np.mean(x)) for q, x in v.items()} for a, v in per.items()}
    out["multi_risk_joint5_omission10"] = {ac: {q: float(np.mean(x)) for q, x in g.items()} for ac, g in multi.items()}
    return out


def main():
    t0 = time.time()
    recs, truth_of, notes = R3.load_records()
    for R in recs.values():
        R3.add_static(R)
    n = len(next(iter(recs.values())))
    splits = V.splits_2028(n)
    out = {}
    for m, R in recs.items():
        W.prepare(R, truth_of, notes, list(E.D3M), list(E.D3A))
        for r in R:
            r["ev_flags"] = E.evidence_flags(r, notes[r["pid"]])
            ref = V.ref_flat(truth_of[r["pid"]])
            from hcrc.align import align
            _, match = align(r["gen_tree"], ref)
            hit = set(int(j) for j in match if j >= 0)
            wref = ref.weights()
            r["omitted_n"] = {s: sum(1 for j in range(len(ref)) if j not in hit and wref[j] > 0 and ref.section[j] == s)
                              for s in ("medications", "allergies")}
            frac, named = status_features(r, notes[r["pid"]])
            r["feats"] = np.column_stack([r["feats"][:, :5], frac, named])
        base_cols = [0, 1, 2, 3, 4]
        o = {"baseline score": run(R, splits, base_cols),
             "status-aware score": run(R, splits, base_cols + [5, 6])}
        for k, v in o.items():
            a = v["0.05"]
            print(m, k, {q: round(100 * a[q], 2) if q.startswith(("LJ", "share", "cert", "crit")) else round(a[q], 2) for q in a},
                  {ac: (round(100 * g["share"], 1), round(100 * g["crit_err"], 1), round(100 * g["full"])) for ac, g in v["multi_risk_joint5_omission10"].items()},
                  f"[{time.time() - t0:.0f}s]", flush=True)
        out[m] = o
        json.dump(out, open(R3.OUT / "revision8_results_v6.json", "w"), indent=1)
    print("saved", f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
