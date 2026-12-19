"""Trap medications released as current, and two-sided calibration (Section 4.7).

Run from the repository root after the four benchmark files are in data/benchmark/:
    python scripts/traps_and_two_sided.py
Uses the shared splits and threshold grid of scripts/revision3_analysis.py (logistic
path-minimum score) and writes results/leak_free/traps_two_sided_results_v6.json.

Two-sided calibration: besides the error-mass loss L (non-increasing in lambda), the
withheld-content loss U = withheld correct weight / correct weight is non-decreasing in
lambda and is 0 at the lowest threshold. Conformal risk control applied to U from the
other end gives the largest threshold lambda_U with E[U] <= alpha_minus; the two budgets
are compatible when lambda_L <= lambda_U, and lambda_L then satisfies both.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import revision3_analysis as R3  # noqa: E402
from hcrc.benchmark import _fit_scorer, _rescore  # noqa: E402
from hcrc.calibrate import loss_matrices, released_share, crc_threshold  # noqa: E402
from hcrc.synthea import normalize  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

A_PLUS = (0.03, 0.05, 0.10)
A_MINUS = (0.20, 0.30, 0.50)


def crc_upper(U_cal, grid, alpha, B=1.0):
    """Largest threshold index with n/(n+1) mean U + B/(n+1) <= alpha (U non-decreasing);
    -1 if none."""
    n = U_cal.shape[0]
    bound = n / (n + 1) * U_cal.mean(axis=0) + B / (n + 1)
    ok = np.nonzero(bound <= alpha)[0]
    return int(ok[-1]) if ok.size else -1


def trap_names(cohort):
    out = {}
    for c in cohort:
        cur = {normalize(ET.fromstring(f"<medication code='{x['name']}'/>")).attrib["code"].lower()
               for x in c["distractors"]}
        truth = ET.fromstring(c["truth"])
        active = {m.attrib["code"].lower() for m in normalize(truth).iter("medication")}
        out[c["id"]] = cur - active            # a trap that is also a current drug is not a trap
    return out


def main():
    t0 = time.time()
    recs, truth_of, notes = R3.load_records()
    cohort = json.load(open(R3.B / "cohort_v6.json"))
    traps = trap_names(cohort)
    G = R3.GRID
    R0 = next(iter(recs.values()))
    n = len(R0)
    rng = np.random.default_rng(R3.SEED3)
    splits = []
    for _ in range(R3.REPS3):
        idx = rng.permutation(n)
        splits.append((idx[:n // 3], idx[n // 3:2 * n // 3], idx[2 * n // 3:]))
    out = {}
    for m, R in recs.items():
        for r in R:                               # trap medication nodes extracted as current
            t = r["gen_tree"]
            tr = traps.get(r["pid"], set())
            r["trap"] = np.array([tg == "medication" and str(el.attrib.get("code", "")).lower() in tr
                                  for tg, el in zip(t.tags, t.elements)])
        n_traps = sum(len(traps[r["pid"]]) for r in R)
        n_extracted = sum(int(r["trap"].sum()) for r in R)
        rel = {str(a): [] for a in A_PLUS}
        two = {f"{ap}|{am}": {"compatible": [], "L": [], "U": [], "share": []} for ap in A_PLUS for am in A_MINUS}
        for sc, cal, te in splits:
            clf = _fit_scorer([R[i] for i in sc])
            C = [_rescore(R[i], clf) for i in cal]
            T = [_rescore(R[i], clf) for i in te]
            Mc, Mt = loss_matrices(C, G, "s_hier"), loss_matrices(T, G, "s_hier")
            Uc = 1.0 - Mc["P"]
            Ut = 1.0 - Mt["P"]
            for ap in A_PLUS:
                kL = crc_threshold(Mc["L"], G, ap)
                lam = G[kL]
                ext = sum(int(r["trap"].sum()) for r in T)
                released = sum(int((r["trap"] & (r["s_hier"] >= lam)).sum()) for r in T)
                rel[str(ap)].append((released, ext, sum(len(traps[r["pid"]]) for r in T)))
                for am in A_MINUS:
                    kU = crc_upper(Uc, G, am)
                    ok = kU >= 0 and kL <= kU
                    v = two[f"{ap}|{am}"]
                    v["compatible"].append(ok)
                    if ok:
                        v["L"].append(Mt["L"][:, kL].mean())
                        v["U"].append(Ut[:, kL].mean())
                        v["share"].append(released_share(Mt, kL))
        out[m] = {
            "traps_in_documents": n_traps, "traps_extracted_as_current": n_extracted,
            "traps_extracted_share": n_extracted / max(n_traps, 1),
            "traps_released_at_alpha": {a: {"released_over_extracted": sum(x[0] for x in v) / max(sum(x[1] for x in v), 1),
                                            "released_over_all_traps": sum(x[0] for x in v) / max(sum(x[2] for x in v), 1)}
                                        for a, v in rel.items()},
            "two_sided": {k: {"compatible_share": float(np.mean(v["compatible"])),
                              "L_mean_when_compatible": float(np.mean(v["L"])) if v["L"] else None,
                              "U_mean_when_compatible": float(np.mean(v["U"])) if v["U"] else None,
                              "released_share_when_compatible": float(np.mean(v["share"])) if v["share"] else None}
                          for k, v in two.items()}}
        print(m, json.dumps(out[m], indent=1), f"[{time.time() - t0:.0f}s]", flush=True)
    json.dump(out, open(R3.OUT / "traps_two_sided_results_v6.json", "w"), indent=1)


if __name__ == "__main__":
    main()
