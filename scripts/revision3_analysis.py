"""Round-3 analyses (Section 4.7 of the paper), CPU only, about 5 minutes.

Run from the repository root after adding the four benchmark files to data/benchmark/:
    python scripts/revision3_analysis.py
Writes results/leak_free/revision3_results_v6.json and results/leak_free/split_manifest.csv.

One series of 100 random splits (seed 2028) is shared by both extractors, every release
rule and both aggregators. The terminology signal is disabled (leak-free run).
"""
import copy
import csv
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hcrc.benchmark as HB  # noqa: E402
from hcrc.align import align  # noqa: E402
from hcrc.benchmark import _fit_scorer, _rescore  # noqa: E402
from hcrc.calibrate import default_grid, loss_matrices, released_share, crc_threshold, ltt_threshold  # noqa: E402
from hcrc.generate import extract_xml  # noqa: E402
from hcrc.synthea import normalize  # noqa: E402
from hcrc.tree import FlatTree  # noqa: E402

B = ROOT / "data" / "benchmark"
OUT = ROOT / "results" / "leak_free"
REPS3, SEED3 = 100, 2028
GRID = default_grid()
AL3 = (0.03, 0.05, 0.10)
RULES = ("path-min", "path-product", "whole-entry", "whole-document", "flat+pruning")
KEY = {"path-min": "s_hier", "path-product": "s_prod", "whole-entry": "s_entry", "whole-document": "s_doc"}
# Medications of ISMP high-alert classes (2024 acute-care list), mapped by name regardless of route
HIGH_ALERT = {"heparin", "warfarin", "alteplase", "insulin", "meperidine", "methadone", "oxycodone", "remifentanil",
              "tramadol", "cisplatin", "etoposide", "paclitaxel", "ribociclib", "midazolam", "rocuronium",
              "desflurane", "isoflurane"}
CRIT_TAGS = {"medication", "dose", "allergy"}
TAGS = ["medication", "dose", "frequency", "route", "allergy", "reaction", "severity"]


# ---------------------------------------------------------------- records (leak-free)
def load_records():
    cohort = json.load(open(B / "cohort_v6.json"))
    notes = json.load(open(B / "notes_v6.json"))
    cohort = [c for c in cohort if c["id"] in notes]
    ids = [c["id"] for c in cohort]
    styles = [c["style"] for c in cohort]
    truths = [ET.fromstring(c["truth"]) for c in cohort]
    vocab = {"medication": {m.attrib["code"] for t in truths for m in t.iter("medication")},
             "allergy": {a.attrib["code"] for t in truths for a in t.iter("allergy")}}
    files = {"Qwen2.5-7B-Instruct": B / "extractions_v6_Qwen2.5-7B-Instruct.json",
             "granite-3.3-8b-instruct": B / "extractions_v6_granite-3.3-8b-instruct.json"}
    loaded = {m: json.load(open(f)) for m, f in files.items()}
    common = set(p for p in ids if all(p in ex and extract_xml(ex[p]["text"]) is not None for ex in loaded.values()))
    recs = {}
    for m, ex in loaded.items():
        R = []
        for pid, t, st in zip(ids, truths, styles):
            if pid not in common:
                continue
            main = extract_xml(ex[pid]["text"])
            smp = [extract_xml(x) for x in ex[pid]["samples"]]
            r = HB.build_record(t, main, smp, notes[pid], vocab, scored=ex[pid])
            r["feats"] = r["feats"].copy()
            r["feats"][:, 1] = 1.0          # terminology signal disabled
            r["pid"], r["style"] = pid, st
            R.append(r)
        recs[m] = R
    return recs, dict(zip(ids, truths)), notes


# ---------------------------------------------------------------- helpers
def depth(t):
    d = np.zeros(len(t), int)
    for i in range(1, len(t)):
        d[i] = d[t.parent[i]] + 1
    return d


def entry_code(t):
    d = depth(t)
    code = [None] * len(t)
    for i in range(len(t)):
        if d[i] == 2:
            code[i] = t.elements[i].attrib.get("code")
        elif d[i] > 2:
            code[i] = code[t.parent[i]]
    return code


def add_static(R):
    for r in R:
        t = r["gen_tree"]
        tg = np.array(t.tags)
        r["crit"] = np.isin(tg, list(CRIT_TAGS)) & (r["w"] > 0)
        ec = entry_code(t)
        r["ha"] = np.array([(c in HIGH_ALERT) and tg[i] != "allergy" and t.section[i] == "medications"
                            for i, c in enumerate(ec)]) & (r["w"] > 0)
        r["tagarr"] = tg


def extra_scores(r):
    t, s = r["gen_tree"], r["s_flat"]
    d, n = depth(t), len(t)
    ea = -np.ones(n, int)
    for i in range(n):
        ea[i] = i if d[i] == 2 else (ea[t.parent[i]] if d[i] > 2 else -1)
    s_entry = s.astype(float).copy()
    for e_ in set(ea[ea >= 0].tolist()):
        mk = ea == e_
        s_entry[mk] = s[mk].min()
    s_entry = np.where(t.scaffold, 1.0, s_entry)
    nz = ~t.scaffold
    s_doc = np.where(t.scaffold, 1.0, s[nz].min() if nz.any() else 1.0)
    s_prod = s.astype(float).copy()
    for i in range(1, n):
        s_prod[i] *= s_prod[t.parent[i]]
    return dict(r, s_entry=s_entry, s_doc=s_doc, s_prod=s_prod)


def crit_matrix(docs, grid, key="s_hier"):
    """K[d, g] = 1 if the document releases at least one wrong medication, dose or allergy node."""
    K = np.zeros((len(docs), len(grid)))
    for k, d in enumerate(docs):
        bad = d["crit"] & (d["c"] < 1)
        if bad.any():
            K[k] = (d[key][bad][:, None] >= grid[None, :]).any(axis=0)
    return K


def fit_gbm(R_):
    X = np.vstack([r["feats"][r["w"] > 0] for r in R_])
    y = np.concatenate([r["e"][r["w"] > 0] for r in R_]).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X, y)
    clf.cols_ = None
    return clf


def summarise(v):
    return {"mean": float(np.mean(v)), "q50": float(np.quantile(v, .5)), "q90": float(np.quantile(v, .9)),
            "q95": float(np.quantile(v, .95)), "q99": float(np.quantile(v, .99)), "max": float(np.max(v))}


def mean(d):
    return {k: float(np.mean(v)) for k, v in d.items()}


# ---------------------------------------------------------------- analyses on shared splits
def run_model(R, splits, t0, name):
    fac = {agg: {rule: {str(a): {"risk": [], "share": []} for a in AL3} for rule in RULES} for agg in ("logistic", "gbm")}
    crit = {str(ac): {"crit_rate": [], "risk": [], "share": []} for ac in (0.05, 0.10, 0.20)}
    joint = {str(ac): {"crit_rate": [], "risk": [], "share": []} for ac in (0.10, 0.20)}
    base_crit = {str(a): [] for a in AL3}
    t2 = {f"{d}|{a}": {"fdp": [], "share": [], "viol": []} for d in (0.05, 0.10) for a in (0.05, 0.10, 0.15)}
    grids = {str(g): {"risk": [], "share": [], "lam": []} for g in (51, 101, 201, 1001)}
    rel_err = {tg: 0.0 for tg in TAGS}
    rel_ha, n_test_docs = 0.0, 0
    for s_id, (sc, cal, te) in enumerate(splits):
        clfs = {"logistic": _fit_scorer([R[i] for i in sc]), "gbm": fit_gbm([R[i] for i in sc])}
        for agg, clf in clfs.items():
            C = [extra_scores(_rescore(R[i], clf)) for i in cal]
            T = [extra_scores(_rescore(R[i], clf)) for i in te]
            for rule in RULES:
                if rule == "flat+pruning":   # flat threshold, then pruning = hierarchical set at that threshold
                    Lc, Mt = loss_matrices(C, GRID, "s_flat")["L"], loss_matrices(T, GRID, "s_hier")
                else:
                    Lc, Mt = loss_matrices(C, GRID, KEY[rule])["L"], loss_matrices(T, GRID, KEY[rule])
                for a in AL3:
                    k = crc_threshold(Lc, GRID, a)
                    fac[agg][rule][str(a)]["risk"].append(Mt["L"][:, k].mean())
                    fac[agg][rule][str(a)]["share"].append(released_share(Mt, k))
            if agg != "logistic":
                continue
            Mc, Mt = loss_matrices(C, GRID, "s_hier"), loss_matrices(T, GRID, "s_hier")
            Kc, Kt = crit_matrix(C, GRID), crit_matrix(T, GRID)
            for a in AL3:
                base_crit[str(a)].append(Kt[:, crc_threshold(Mc["L"], GRID, a)].mean())
            for ac in crit:
                k = crc_threshold(Kc, GRID, float(ac))
                crit[ac]["crit_rate"].append(Kt[:, k].mean())
                crit[ac]["risk"].append(Mt["L"][:, k].mean())
                crit[ac]["share"].append(released_share(Mt, k))
            kL = crc_threshold(Mc["L"], GRID, 0.05)
            for ac in joint:                  # both budgets: the larger of the two thresholds
                k = max(kL, crc_threshold(Kc, GRID, float(ac)))
                joint[ac]["crit_rate"].append(Kt[:, k].mean())
                joint[ac]["risk"].append(Mt["L"][:, k].mean())
                joint[ac]["share"].append(released_share(Mt, k))
            for d_ in (0.05, 0.10):
                for a in (0.05, 0.10, 0.15):
                    k = ltt_threshold(Mc["F"], GRID, a, d_)
                    f = Mt["F"][:, k].mean()
                    v = t2[f"{d_}|{a}"]
                    v["fdp"].append(f)
                    v["share"].append(released_share(Mt, k))
                    v["viol"].append(f > a)
            for g in grids:
                G = default_grid(int(g))
                k = crc_threshold(loss_matrices(C, G, "s_hier")["L"], G, 0.05)
                Mg = loss_matrices(T, G, "s_hier")
                grids[g]["risk"].append(Mg["L"][:, k].mean())
                grids[g]["share"].append(released_share(Mg, k))
                grids[g]["lam"].append(G[k])
            lam = GRID[kL]                     # clinical translation at alpha = 5%
            for r in T:
                bad = (r["s_hier"] >= lam) & (r["c"] < 1) & (r["w"] > 0)
                for tg in TAGS:
                    rel_err[tg] += int((bad & (r["tagarr"] == tg)).sum())
                rel_ha += int((bad & r["ha"]).sum())
            n_test_docs += len(T)
        if s_id % 20 == 19:
            print(f"  {name}: {s_id + 1} splits [{time.time() - t0:.0f}s]")
    risk_dist = {str(a): {**summarise(fac["logistic"]["path-min"][str(a)]["risk"]),
                          "share_splits_above": float(np.mean(np.array(fac["logistic"]["path-min"][str(a)]["risk"]) > a))}
                 for a in AL3}
    return {"factorial": {agg: {rule: {a: mean(v) for a, v in d.items()} for rule, d in fr.items()} for agg, fr in fac.items()},
            "risk_distribution_pathmin_logistic": risk_dist,
            "critical_rate_under_L_control": {a: float(np.mean(v)) for a, v in base_crit.items()},
            "critical_loss_control": {a: mean(v) for a, v in crit.items()},
            "joint_L5_and_critical": {a: mean(v) for a, v in joint.items()},
            "theorem2_delta": {k: mean(v) for k, v in t2.items()},
            "grid_size": {g: mean(v) for g, v in grids.items()},
            "released_errors_per_1000_docs_alpha5": {**{tg: 1000 * v / n_test_docs for tg, v in rel_err.items()},
                                                     "high_alert_medication_nodes": 1000 * rel_ha / n_test_docs}}


def omissions(R, truth_of, notes):
    """Reference nodes that no generated node was matched to, by node type; and, for
    omitted allergies, whether the allergen name appears in the note at all."""
    miss = {tg: [0, 0] for tg in TAGS}
    ha = [0, 0]
    in_note = not_in_note = 0
    for r in R:
        ref = FlatTree.from_element(normalize(copy.deepcopy(truth_of[r["pid"]])))
        _, match = align(r["gen_tree"], ref)
        hit = set(int(j) for j in match if j >= 0)
        ec, tg, note = entry_code(ref), ref.tags, notes[r["pid"]].lower()
        for j in range(len(ref)):
            if tg[j] in miss:
                miss[tg[j]][1] += 1
                miss[tg[j]][0] += j not in hit
                if tg[j] == "medication" and ec[j] in HIGH_ALERT:
                    ha[1] += 1
                    ha[0] += j not in hit
                if tg[j] == "allergy" and j not in hit:
                    name = ref.elements[j].attrib.get("code", "").lower()
                    present = bool(name) and re.search(r"\b" + re.escape(name), note) is not None
                    in_note += present
                    not_in_note += not present
    return ({**{t: {"omitted": a, "reference": b, "share": a / max(b, 1)} for t, (a, b) in miss.items()},
             "high_alert_medication": {"omitted": ha[0], "reference": ha[1], "share": ha[0] / max(ha[1], 1)}},
            {"omitted_allergies": in_note + not_in_note, "name_in_note": in_note, "name_not_in_note": not_in_note})


def main():
    t0 = time.time()
    recs, truth_of, notes = load_records()
    for R in recs.values():
        add_static(R)
    R0 = next(iter(recs.values()))
    assert all(a["pid"] == b["pid"] for a, b in zip(*recs.values()))
    n = len(R0)
    rng = np.random.default_rng(SEED3)
    splits = []
    for _ in range(REPS3):
        idx = rng.permutation(n)
        splits.append((idx[:n // 3], idx[n // 3:2 * n // 3], idx[2 * n // 3:]))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "split_manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split_id", "seed", "document_id", "note_style", "partition"])
        for s_id, (sc, cal, te) in enumerate(splits):
            for part, ii in (("scoring", sc), ("calibration", cal), ("test", te)):
                for i in sorted(ii):
                    w.writerow([s_id, SEED3, R0[i]["pid"], R0[i]["style"], part])
    out = {}
    for m, R in recs.items():
        out[m] = run_model(R, splits, t0, m)
        out[m]["omissions_by_type"], out[m]["omitted_allergies_note_check"] = omissions(R, truth_of, notes)
        print(f"{m} done [{time.time() - t0:.0f}s]")
    json.dump(out, open(OUT / "revision3_results_v6.json", "w"), indent=1)
    print("saved", OUT / "revision3_results_v6.json")


if __name__ == "__main__":
    main()
