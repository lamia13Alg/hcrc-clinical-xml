"""Round-6 analyses (CPU only): leak-free completeness check, full-review fallback,
critical omissions and detector precision. Shared series of 100 splits (seed 2028).

    python scripts/revision6_analysis.py
Writes results/leak_free/revision6_results_v6.json.

Vocabularies of the completeness detector (searched in the note by distinctive words;
medication names outside sentences about allergies, allergen names inside them):
  D1 oracle    : every name in all records of the cohort, distractors included (as in
                 revision5; it uses records of test documents, so it is an oracle).
  D2 local     : names in the records (and distractor lists) of the scoring and
                 calibration documents of each split only -- what a hospital's own
                 labelled notes give; nothing from the test documents.
  D3 fixed     : a fixed list of 211 common drug names and 29 common allergens written
                 in hcrc/synthea.py for the note-faithfulness check, independent of the
                 records.

Full-review fallback. The joint loss L_J is not 0 when nothing is released, because
silent omissions remain. The action set is therefore the threshold grid plus a final
action, full review, which routes every section to review (L_J = 0). The calibrated
action is the smallest threshold whose bound n/(n+1) mean L_J + 1/(n+1) is <= alpha, and
full review when none is; the proof of Theorem 1 then applies unchanged (Appendix C).
A split is 'certified' when a threshold is admissible.

Critical omissions. L_om(X) = 1 if a medication, dose or allergy node of the reference is
omitted in a section that is not routed to review. It does not depend on lambda and is 0
under full review, so the same rule gives a threshold for it (all thresholds or full
review); combined with the joint loss and the critical-error indicator by taking the most
conservative action, each marginal guarantee holds.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import revision3_analysis as R3  # noqa: E402
import revision5_analysis as V  # noqa: E402
from hcrc.align import align  # noqa: E402
from hcrc.benchmark import _fit_scorer, _rescore  # noqa: E402
from hcrc.calibrate import loss_matrices  # noqa: E402
from hcrc.synthea import LEXICON, COMMON_ALLERGENS, _key_tokens  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

GRID = R3.GRID
ALPHAS = (0.03, 0.05, 0.10)
CRIT = {"medication", "dose", "allergy"}
FULL = -1                                   # index meaning "full review"


def admissible(Lc, alpha, B=1.0):
    """Smallest admissible grid index, or FULL when no threshold is admissible."""
    n = Lc.shape[0]
    ok = np.nonzero(n / (n + 1) * Lc.mean(axis=0) + B / (n + 1) <= alpha)[0]
    return int(ok[0]) if ok.size else FULL


def prepare(R, ref_of, notes, med_names, all_names):
    """Per record: omitted reference weight per section, omitted critical nodes per
    section, and the names found in the note with whether the extraction has them."""
    for r in R:
        ref = V.ref_flat(ref_of[r["pid"]])
        _, match = align(r["gen_tree"], ref)
        hit = set(int(j) for j in match if j >= 0)
        wref = ref.weights()
        om = {"medications": 0.0, "allergies": 0.0}
        omc = {"medications": 0, "allergies": 0}
        for j in range(len(ref)):
            if j not in hit and wref[j] > 0 and ref.section[j] in om:
                om[ref.section[j]] += wref[j]
                omc[ref.section[j]] += ref.tags[j] in CRIT
        r["omitted"], r["omitted_crit"], r["ref_weight"] = om, omc, float(wref.sum())
        gen_tok = {"medications": set(), "allergies": set()}
        for el, sec in zip(r["gen_tree"].elements, r["gen_tree"].section):
            if el.tag in ("medication", "allergy") and sec in gen_tok:
                gen_tok[sec] |= set(str(el.attrib.get("code", "")).split())
        r["found"] = {}
        for sec, names, kind in (("medications", med_names, "medication"), ("allergies", all_names, "allergy")):
            found = V.detect(notes[r["pid"]], names, False, kind)
            r["found"][sec] = {nm: bool(set(_key_tokens(nm)) & gen_tok[sec]) for nm in found}


def flags_for(r, vocab):
    """vocab None = no check; else a set of names: a section is flagged when the note
    names an entry of the vocabulary that the extraction lacks."""
    if vocab is None:
        return {"medications": False, "allergies": False}
    return {sec: any((nm in vocab) and not m for nm, m in f.items()) for sec, f in r["found"].items()}


def apply(r, fl):
    mask = np.array([bool(fl.get(sec, False)) for sec in r["gen_tree"].section]) & ~r["gen_tree"].scaffold
    out = dict(r, fl=fl)
    if mask.any():
        out.update(s_hier=np.where(mask, -1.0, r["s_hier"]), s_flat=np.where(mask, -1.0, r["s_flat"]))
    return out


def losses(docs):
    """L, L_J, critical-error indicator K, critical-omission indicator O (constant)."""
    M = loss_matrices(docs, GRID, "s_hier")
    K = R3.crit_matrix(docs, GRID)
    LJ = np.zeros_like(M["L"])
    O = np.zeros(len(docs))
    sil = np.zeros(len(docs))
    for k, d in enumerate(docs):
        silent = sum(v for sec, v in d["omitted"].items() if not d["fl"][sec])
        W, D = d["w"].sum(), d["w"].sum() + sum(d["omitted"].values())
        LJ[k] = (M["L"][k] * W + silent) / D if D > 0 else 0.0      # W + O = 0: nothing to get wrong
        O[k] = float(any(d["omitted_crit"][sec] > 0 and not d["fl"][sec] for sec in d["omitted"]))
        sil[k] = silent
    return M, LJ, K, O, sil


def evaluate(R, splits, vocab_kind, vocabs, alpha_c=0.20, alpha_o=(0.10, 0.20)):
    """One detector: per alpha, the joint-loss policy with full-review fallback, alone and
    combined with critical-error and critical-omission budgets."""
    res = {str(a): {"certified": [], "LJ": [], "L": [], "share": [], "silent_om": [], "crit_err": [],
                    "crit_om": [], **{f"combined_{ao}": [] for ao in alpha_o}} for a in ALPHAS}
    det = {"flagged": 0, "sections": 0, "flagged_with_om": 0, "om_w": 0.0, "om_w_flagged": 0.0}
    for s_id, (sc, cal, te) in enumerate(splits):
        vocab = vocabs(s_id, sc, cal) if vocab_kind != "none" else None
        clf = _fit_scorer([R[i] for i in sc])
        C = [apply(_rescore(R[i], clf), flags_for(R[i], vocab)) for i in cal]
        T = [apply(_rescore(R[i], clf), flags_for(R[i], vocab)) for i in te]
        _, LJc, Kc, Oc, _ = losses(C)
        Mt, LJt, Kt, Ot, silt = losses(T)
        M0 = loss_matrices([_rescore(R[i], clf) for i in te], GRID, "s_hier")
        ref_w = sum(r["ref_weight"] for r in T)
        for d in T:
            for sec in ("medications", "allergies"):
                det["sections"] += 1
                det["flagged"] += d["fl"][sec]
                det["flagged_with_om"] += d["fl"][sec] and d["omitted"][sec] > 0
                det["om_w"] += d["omitted"][sec]
                det["om_w_flagged"] += d["omitted"][sec] if d["fl"][sec] else 0.0
        for a in ALPHAS:
            v = res[str(a)]
            k = admissible(LJc, a)
            v["certified"].append(k != FULL)
            if k == FULL:                         # full review: nothing released, nothing silent
                v["LJ"].append(0.0); v["L"].append(0.0); v["share"].append(0.0)
                v["silent_om"].append(0.0); v["crit_err"].append(0.0); v["crit_om"].append(0.0)
            else:
                v["LJ"].append(LJt[:, k].mean()); v["L"].append(Mt["L"][:, k].mean())
                v["share"].append(Mt["AC"][:, k].sum() / max(M0["CM"].sum(), 1e-12))
                v["silent_om"].append(silt.sum() / max(ref_w, 1e-12))
                v["crit_err"].append(Kt[:, k].mean()); v["crit_om"].append(Ot.mean())
            for ao in alpha_o:                    # three budgets: most conservative action
                ks = [admissible(LJc, a), admissible(Kc, alpha_c), admissible(np.repeat(Oc[:, None], len(GRID), 1), ao)]
                if FULL in ks:
                    v[f"combined_{ao}"].append({"full": 1.0, "LJ": 0.0, "crit_err": 0.0, "crit_om": 0.0, "share": 0.0})
                else:
                    kk = max(ks)
                    v[f"combined_{ao}"].append({"full": 0.0, "LJ": LJt[:, kk].mean(), "crit_err": Kt[:, kk].mean(),
                                                "crit_om": Ot.mean(),
                                                "share": Mt["AC"][:, kk].sum() / max(M0["CM"].sum(), 1e-12)})
    out = {}
    for a, v in res.items():
        o = {m: float(np.mean(x)) for m, x in v.items() if not m.startswith("combined")}
        for m in v:
            if m.startswith("combined"):
                o[m] = {q: float(np.mean([x[q] for x in v[m]])) for q in v[m][0]}
        out[a] = o
    out["detector"] = {"sections_flagged": det["flagged"] / max(det["sections"], 1),
                       "precision_flagged_with_omission": det["flagged_with_om"] / max(det["flagged"], 1),
                       "recall_omitted_weight_flagged": det["om_w_flagged"] / max(det["om_w"], 1e-12)}
    return out


def main():
    t0 = time.time()
    recs, truth_of, notes = R3.load_records()
    for R in recs.values():
        R3.add_static(R)
    cohort = json.load(open(R3.B / "cohort_v6.json"))
    by_id = {c["id"]: c for c in cohort}
    d1_meds, d1_alls = V.formulary(cohort)
    d3_meds, d3_alls = sorted(set(LEXICON)), sorted(set(COMMON_ALLERGENS))
    med_names = sorted(set(d1_meds) | set(d3_meds))
    all_names = sorted(set(d1_alls) | set(d3_alls))
    D1 = set(d1_meds) | set(d1_alls)
    D3 = set(d3_meds) | set(d3_alls)
    n = len(next(iter(recs.values())))
    splits = V.splits_2028(n)
    out = {"vocabulary_size": {"D1": len(D1), "D3": len(D3)}}
    for m, R in recs.items():
        pids = [r["pid"] for r in R]

        def d2(s_id, sc, cal):
            v = set()
            for i in list(sc) + list(cal):
                c = by_id[pids[i]]
                t = ET.fromstring(c["truth"])
                v |= {x.attrib["code"] for x in t.iter("medication")} | {x.attrib["code"] for x in t.iter("allergy")}
                v |= {d["name"] for d in c["distractors"]}
            return v
        o = {}
        for ref_name, ref_of in (("G_S", truth_of), ("G_N", {p: V.note_faithful(truth_of[p], notes[p])[0] for p in pids})):
            if ref_name == "G_N":
                RR, _, _ = V.relabel(R, truth_of, notes)
                for rr, r in zip(RR, R):
                    rr.update(crit=r["crit"], ha=r["ha"], tagarr=r["tagarr"])
            else:
                RR = R
            prepare(RR, ref_of, notes, med_names, all_names)
            for name, kind, voc in (("no check", "none", None), ("D1 oracle", "fixed", lambda *_: D1),
                                    ("D2 local", "local", d2), ("D3 fixed list", "fixed", lambda *_: D3)):
                if ref_name == "G_N" and name in ("D1 oracle", "D3 fixed list"):
                    continue
                o[f"{ref_name} | {name}"] = evaluate(RR, splits, kind, voc)
                print(m, ref_name, name, json.dumps(o[f"{ref_name} | {name}"]["0.05"]), o[f"{ref_name} | {name}"]["detector"],
                      f"[{time.time() - t0:.0f}s]", flush=True)
        out[m] = o
        json.dump(out, open(R3.OUT / "revision6_results_v6.json", "w"), indent=1)
    print("saved", R3.OUT / "revision6_results_v6.json", f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
