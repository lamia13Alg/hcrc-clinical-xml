"""Round-7 analyses (CPU only), shared series of 100 splits (seed 2028).

    python scripts/revision7_analysis.py
Writes results/leak_free/revision7_results_v6.json.

1. Completeness detectors whose vocabulary is fixed before calibration:
   - name      : fixed list of 238 common drug and allergen names (hcrc/synthea.py,
                 LEXICON and COMMON_ALLERGENS, written for the note-faithfulness check and
                 not derived from the records); a section is flagged when the note names an
                 entry of the list that the extraction lacks.
   - evidence  : evidence-linked check with the same list. A mention counts only if its
                 sentence carries no stopped or family cue and no negation precedes it (the
                 cue lists of the strict note check); a mentioned drug that the extraction
                 lacks flags the section, and so does an extracted drug whose mention is
                 followed, in the same list item, by a dose, frequency or route that the
                 extracted entry lacks (attribute omission).
   - scoring   : names in the records of the scoring documents only (never the
                 calibration or test documents), name search.
2. For each detector: joint loss L_J with the full-review fallback at alpha = 1..10%,
   its decomposition into released errors and silent omissions, detector precision and
   recall, critical errors and critical omissions.
3. Multi-risk grid for the evidence-linked detector: joint budget 3/5/10% x critical-error
   budget 2/5/10/20% x critical-omission budget 1/2/5/10% (Proposition 3: the most
   conservative calibrated action keeps every marginal guarantee).
4. Learn-Select-Test for the error share among documents that release content: at most
   five candidate thresholds are selected on the scoring split, then tested on the
   calibration split with Hoeffding-Bentkus p-values and a Bonferroni correction over the
   candidates.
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
from hcrc.benchmark import _fit_scorer, _rescore  # noqa: E402
from hcrc.calibrate import loss_matrices, hb_pvalue  # noqa: E402
from hcrc.synthea import LEXICON, COMMON_ALLERGENS, _key_tokens  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

GRID = R3.GRID
ALPHAS = tuple(round(0.01 * k, 2) for k in range(1, 11))
FULL = W.FULL
_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?|unt|iu|%|meq)\b", re.I)
_NEG = re.compile(r"\bno\b|\bnot\b|\bdenies\b|\bdenied\b|\bwithout\b|\bnegative for\b|\bnkda\b")
_ROUTE_ANY = re.compile("|".join(V._ROUTE_WORDS.values()))
D3M, D3A = sorted(set(LEXICON)), sorted(set(COMMON_ALLERGENS))


def entries(r):
    t = r["gen_tree"]
    out = {"medications": [], "allergies": []}
    for el, sec in zip(t.elements, t.section):
        if el.tag in ("medication", "allergy") and sec in out:
            out[sec].append((set(str(el.attrib.get("code", "")).split()), {c.tag for c in el}))
    return out


def item_window(low, e):
    seg = low[e:e + 70]
    cut = re.search(r"[,;\n]|\.\s|\band\b", seg)
    return seg[:cut.start()] if cut else seg


def evidence_flags(r, note):
    low = note.lower()
    ents = entries(r)
    fl = {"medications": False, "allergies": False}
    for sec, names, kind in (("medications", D3M, "medication"), ("allergies", D3A, "allergy")):
        for nm in names:
            toks = set(_key_tokens(nm))
            for s, e in V.positions(low, nm):
                snt = V.sentence_at(low, s)
                if (kind == "medication") == (V._ALLERGY.search(snt) is not None):
                    continue
                if V._STOP.search(snt) or V._FAMILY.search(snt):
                    continue
                if kind == "medication" and _NEG.search(low[max(0, s - 25):s]):
                    continue
                match = [k for tk, k in ents[sec] if tk & toks]
                if not match:
                    fl[sec] = True
                    break
                if kind == "medication":
                    w = item_window(low, e)
                    kids = set().union(*match)
                    if (_NUM.search(w) and "dose" not in kids) or (V._FREQ_RE.search(w) and "frequency" not in kids) \
                            or (_ROUTE_ANY.search(w) and "route" not in kids):
                        fl[sec] = True
                        break
            if fl[sec]:
                break
    return fl


def detector_stats(T):
    n = f = fo = 0
    ow = owf = 0.0
    for d in T:
        for sec in ("medications", "allergies"):
            n += 1
            f += d["fl"][sec]
            fo += d["fl"][sec] and d["omitted"][sec] > 0
            ow += d["omitted"][sec]
            owf += d["omitted"][sec] if d["fl"][sec] else 0.0
    return n, f, fo, ow, owf


def run_detector(R, splits, flag_fn, multi=False):
    per = {str(a): {"certified": [], "LJ": [], "LJ_errors": [], "LJ_silent": [], "share": [], "crit_err": [], "crit_om": []}
           for a in ALPHAS}
    grid = {}
    st = np.zeros(5)
    for s_id, (sc, cal, te) in enumerate(splits):
        clf = _fit_scorer([R[i] for i in sc])
        C = [W.apply(_rescore(R[i], clf), flag_fn(s_id, sc, R[i])) for i in cal]
        T = [W.apply(_rescore(R[i], clf), flag_fn(s_id, sc, R[i])) for i in te]
        _, LJc, Kc, Oc, _ = W.losses(C)
        Mt, LJt, Kt, Ot, silt = W.losses(T)
        M0 = loss_matrices([_rescore(R[i], clf) for i in te], GRID, "s_hier")
        st += np.array(detector_stats(T), float)
        D = np.array([d["w"].sum() + sum(d["omitted"].values()) for d in T])
        Wt = np.array([d["w"].sum() for d in T])
        share = lambda k: Mt["AC"][:, k].sum() / max(M0["CM"].sum(), 1e-12)
        for a in ALPHAS:
            v = per[str(a)]
            k = W.admissible(LJc, a)
            v["certified"].append(k != FULL)
            if k == FULL:
                for q in ("LJ", "LJ_errors", "LJ_silent", "share", "crit_err", "crit_om"):
                    v[q].append(0.0)
                continue
            v["LJ"].append(LJt[:, k].mean())
            v["LJ_errors"].append(np.mean(np.where(D > 0, Mt["L"][:, k] * Wt / np.maximum(D, 1e-12), 0)))
            v["LJ_silent"].append(np.mean(np.where(D > 0, silt / np.maximum(D, 1e-12), 0)))
            v["share"].append(share(k))
            v["crit_err"].append(Kt[:, k].mean())
            v["crit_om"].append(Ot.mean())
        if multi:
            Ocm = np.repeat(Oc[:, None], len(GRID), 1)
            for aj in (0.03, 0.05, 0.10):
                for ac in (0.02, 0.05, 0.10, 0.20):
                    for ao in (0.01, 0.02, 0.05, 0.10):
                        ks = [W.admissible(LJc, aj), W.admissible(Kc, ac), W.admissible(Ocm, ao)]
                        g = grid.setdefault(f"{aj}|{ac}|{ao}", {"full": [], "LJ": [], "crit_err": [], "crit_om": [], "share": []})
                        if FULL in ks:
                            g["full"].append(1.0)
                            for q in ("LJ", "crit_err", "crit_om", "share"):
                                g[q].append(0.0)
                        else:
                            kk = max(ks)
                            g["full"].append(0.0)
                            g["LJ"].append(LJt[:, kk].mean())
                            g["crit_err"].append(Kt[:, kk].mean())
                            g["crit_om"].append(Ot.mean())
                            g["share"].append(share(kk))
    out = {a: {q: float(np.mean(x)) for q, x in v.items()} for a, v in per.items()}
    n, f, fo, ow, owf = st
    out["detector"] = {"sections_flagged": f / n, "precision": fo / max(f, 1), "recall_weight": owf / max(ow, 1e-12)}
    if multi:
        out["multi_risk"] = {k: {q: float(np.mean(x)) for q, x in g.items()} for k, g in grid.items()}
    return out


def learn_select_test(R, splits, alphas=(0.05, 0.10), deltas=(0.05, 0.10), m=5):
    """Candidates chosen on the scoring split (in-sample scores), tested on calibration."""
    res = {f"{d}|{a}": {"certified": [], "F_given_I": [], "P_I": [], "share": [], "viol": []} for d in deltas for a in alphas}

    def released_any(docs):
        I = np.zeros((len(docs), len(GRID)), bool)
        for k, d in enumerate(docs):
            nz = (d["w"] > 0) & ~d["gen_tree"].scaffold
            if nz.any():
                I[k] = (d["s_hier"][nz][:, None] >= GRID[None, :]).any(axis=0)
        return I
    for sc, cal, te in splits:
        clf = _fit_scorer([R[i] for i in sc])
        S = [_rescore(R[i], clf) for i in sc]
        C = [_rescore(R[i], clf) for i in cal]
        T = [_rescore(R[i], clf) for i in te]
        Ms, Mc, Mt = (loss_matrices(x, GRID, "s_hier") for x in (S, C, T))
        Is, Ic, It = released_any(S), released_any(C), released_any(T)
        for a in alphas:
            Zs = (Is * (Ms["F"] - a) + a).mean(axis=0)
            Zc = (Ic * (Mc["F"] - a) + a).mean(axis=0)
            ok = np.nonzero((Zs <= 0.8 * a) & (Is.mean(axis=0) >= 0.2))[0]   # promising on the scoring split
            cand = ok[np.unique(np.round(np.linspace(0, len(ok) - 1, min(m, len(ok)))).astype(int))] if ok.size else []
            for d in deltas:
                v = res[f"{d}|{a}"]
                cert = [g for g in cand if hb_pvalue(Zc[g], len(C), a) <= d / max(len(cand), 1)]
                if not cert:
                    v["certified"].append(False)
                    continue
                k = int(min(cert))
                rel = It[:, k]
                fi = float(Mt["F"][rel, k].mean()) if rel.any() else 0.0
                v["certified"].append(True)
                v["F_given_I"].append(fi)
                v["P_I"].append(rel.mean())
                v["share"].append(Mt["AC"][:, k].sum() / max(Mt["CM"].sum(), 1e-12))
                v["viol"].append(fi > a)
    return {k: {"certified_share": float(np.mean(v["certified"])),
                **({q: float(np.mean(v[q])) for q in ("F_given_I", "P_I", "share", "viol")} if v["F_given_I"] else {})}
            for k, v in res.items()}


def main():
    t0 = time.time()
    recs, truth_of, notes = R3.load_records()
    for R in recs.values():
        R3.add_static(R)
    cohort = json.load(open(R3.B / "cohort_v6.json"))
    by_id = {c["id"]: c for c in cohort}
    d1m, d1a = V.formulary(cohort)
    med_names = sorted(set(d1m) | set(D3M))
    all_names = sorted(set(d1a) | set(D3A))
    D3 = set(D3M) | set(D3A)
    n = len(next(iter(recs.values())))
    splits = V.splits_2028(n)
    out = {}
    for m, R in recs.items():
        W.prepare(R, truth_of, notes, med_names, all_names)
        for r in R:
            r["ev_flags"] = evidence_flags(r, notes[r["pid"]])
        pids = [r["pid"] for r in R]
        voc_cache = {}

        def scoring_vocab(s_id, sc):
            if s_id not in voc_cache:
                v = set()
                for i in sc:
                    c = by_id[pids[i]]
                    t = ET.fromstring(c["truth"])
                    v |= {x.attrib["code"] for x in t.iter("medication")} | {x.attrib["code"] for x in t.iter("allergy")}
                    v |= {d["name"] for d in c["distractors"]}
                voc_cache[s_id] = v
            return voc_cache[s_id]
        o = {
            "evidence-linked, fixed list": run_detector(R, splits, lambda s, sc, r: r["ev_flags"], multi=True),
            "name, fixed list": run_detector(R, splits, lambda s, sc, r: W.flags_for(r, D3)),
            "name, scoring-split vocabulary": run_detector(R, splits, lambda s, sc, r: W.flags_for(r, scoring_vocab(s, sc))),
            "no check": run_detector(R, splits, lambda s, sc, r: W.flags_for(r, None)),
        }
        for k, v in o.items():
            print(m, k, {a: (round(100 * v[a]["LJ"], 2), round(100 * v[a]["share"], 1), round(100 * v[a]["certified"])) for a in ("0.03", "0.05", "0.1")},
                  {q: round(100 * x, 1) for q, x in v["detector"].items()}, f"[{time.time() - t0:.0f}s]", flush=True)
        o["learn_select_test"] = learn_select_test(R, splits)
        print(m, "LST", o["learn_select_test"], flush=True)
        out[m] = o
        json.dump(out, open(R3.OUT / "revision7_results_v6.json", "w"), indent=1)
    print("saved", f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
