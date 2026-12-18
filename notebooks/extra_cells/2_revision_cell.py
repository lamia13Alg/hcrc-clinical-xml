# ===== Revision analyses requested by the reviewers (CPU only) =====
# Paste as the LAST cell of notebook 3, after the clean-subset cell, then Run All.
# Outputs: printed tables + revision_results_v6.json + alignment_audit_sample.csv
import json, time, csv
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from hcrc.benchmark import _fit_scorer, _rescore
from hcrc.calibrate import (default_grid, loss_matrices, released_share, crc_threshold,
                            weighted_crc_threshold)

assert "clean_set" in globals(), "run the clean-subset cell first (it defines clean_set)"
R_REPS, R_SEED = 100, 2026
GRID = default_grid()
ALPHAS_R = (0.02, 0.03, 0.04, 0.05, 0.06)
t0 = time.time()


def _sets(r, lam, key):
    """Accepted mask for one document; for 'prune' = flat threshold then drop orphans."""
    if key == "prune":
        acc = (r["s_flat"] >= lam) | r["gen_tree"].scaffold
        par, ok = r["gen_tree"].parent, acc.copy()
        for i in range(1, len(ok)):
            ok[i] = acc[i] and ok[par[i]]
        return ok
    return (r[key] >= lam) | r["gen_tree"].scaffold


def _metrics(T, lam, key):
    """risk (mean L), released correct share, share of documents released whole and error-free,
    and released correct share by style."""
    risk, ac, cm, full_ok = [], 0.0, 0.0, 0
    by = {"A": [0.0, 0.0], "C": [0.0, 0.0]}
    for r in T:
        ok = _sets(r, lam, key)
        w, c = r["w"], r["c"]
        risk.append((w * (1 - c))[ok].sum() / max(w.sum(), 1e-12))
        ac += (w * c)[ok].sum(); cm += (w * c).sum()
        by[r["style"]][0] += (w * c)[ok].sum(); by[r["style"]][1] += (w * c).sum()
        full_ok += bool(ok[w > 0].all() and (c[w > 0] == 1).all()) if (w > 0).any() else 0
    return {"risk": float(np.mean(risk)), "share": ac / max(cm, 1e-12), "docs_full_ok": full_ok / len(T),
            "share_A": by["A"][0] / max(by["A"][1], 1e-12), "share_C": by["C"][0] / max(by["C"][1], 1e-12)}


def _gbm_scorer(recs):
    X = np.vstack([r["feats"][r["w"] > 0] for r in recs])
    y = np.concatenate([r["e"][r["w"] > 0] for r in recs]).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X, y)
    clf.cols_ = None
    return clf


def _rho(src_notes, tgt_notes, ev_src, ev_tgt, lo, hi):
    vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2), max_features=20000)
    X = vec.fit_transform(list(src_notes) + list(tgt_notes))
    y = np.r_[np.zeros(len(src_notes)), np.ones(len(tgt_notes))]
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
    ratio = len(src_notes) / len(tgt_notes)
    f = lambda nn: np.clip((lambda p: p / (1 - p))(clf.predict_proba(vec.transform(nn))[:, 1]) * ratio, lo, hi)
    return f(ev_src), f(ev_tgt)


def main_comparison(recs):
    """Hierarchical vs flat vs flat-calibrated-then-pruned, on the same splits."""
    rng, n = np.random.default_rng(R_SEED), len(recs)
    out = {m: {a: [] for a in ALPHAS_R} for m in ("hier", "flat", "prune", "hier_gbm")}
    for _ in range(R_REPS):
        idx = rng.permutation(n)
        sc, cal, te = idx[:n // 3], idx[n // 3:2 * n // 3], idx[2 * n // 3:]
        clf = _fit_scorer([recs[i] for i in sc])
        C = [_rescore(recs[i], clf) for i in cal]; T = [_rescore(recs[i], clf) for i in te]
        Lf, Lh = loss_matrices(C, GRID, "s_flat")["L"], loss_matrices(C, GRID, "s_hier")["L"]
        g = _gbm_scorer([recs[i] for i in sc])
        Cg = [_rescore(recs[i], g) for i in cal]; Tg = [_rescore(recs[i], g) for i in te]
        Lg = loss_matrices(Cg, GRID, "s_hier")["L"]
        for a in ALPHAS_R:
            kf, kh, kg = crc_threshold(Lf, GRID, a), crc_threshold(Lh, GRID, a), crc_threshold(Lg, GRID, a)
            out["hier"][a].append(_metrics(T, GRID[kh], "s_hier"))
            out["flat"][a].append(_metrics(T, GRID[kf], "s_flat"))
            out["prune"][a].append(_metrics(T, GRID[kf], "prune"))
            out["hier_gbm"][a].append(_metrics(Tg, GRID[kg], "s_hier"))
    summ = {}
    for m, d in out.items():
        summ[m] = {str(a): {k: float(np.mean([x[k] for x in v])) for k in v[0]} for a, v in d.items()}
    # paired: hierarchical minus flat+pruning, released correct share
    paired = {}
    for a in ALPHAS_R:
        dd = np.array([h["share"] - p["share"] for h, p in zip(out["hier"][a], out["prune"][a])])
        paired[str(a)] = {"mean_gain": float(dd.mean()), "share_ge": float((dd >= -1e-12).mean()),
                          "share_gt": float((dd > 1e-12).mean())}
    return summ, paired


def shift_variants(recs, notes_, styles_):
    """Shift scenario: default (80/20), severe (90/10); clip bounds; effective sample size."""
    configs = [("80/20 clip[0.05,20]", 0.8, 0.2, 0.05, 20.0), ("90/10 clip[0.05,20]", 0.9, 0.1, 0.05, 20.0),
               ("80/20 clip[0.01,100]", 0.8, 0.2, 0.01, 100.0), ("80/20 clip[0.1,10]", 0.8, 0.2, 0.1, 10.0)]
    styles_ = np.array(styles_); n = len(recs); res = {}
    for name, pa, pb, lo, hi in configs:
        rng = np.random.default_rng(R_SEED)
        acc = {a: {"ru": [], "rw": [], "vu": 0, "vw": 0, "pw": []} for a in (0.05, 0.10)}
        neff = []
        for _ in range(R_REPS):
            idx = rng.permutation(n); h1, h2 = idx[:n // 2], idx[n // 2:]

            def draw(pool, pA):
                w = np.where(styles_[pool] == "A", pA, 1 - pA)
                return rng.choice(pool, size=int(len(pool) * 0.6), replace=False, p=w / w.sum())
            src, tgt = draw(h1, pa), draw(h2, pb)
            sc, cal = src[:len(src) // 3], src[len(src) // 3:]
            tu, te = tgt[:len(tgt) // 2], tgt[len(tgt) // 2:]
            clf = _fit_scorer([recs[i] for i in sc])
            C = [_rescore(recs[i], clf) for i in cal]; T = [_rescore(recs[i], clf) for i in te]
            rc, rt = _rho([notes_[i] for i in sc], [notes_[i] for i in tu],
                          [notes_[i] for i in cal], [notes_[i] for i in te], lo, hi)
            neff.append(float(rc.sum() ** 2 / (rc ** 2).sum()))
            Lc = loss_matrices(C, GRID, "s_hier")["L"]; Mt = loss_matrices(T, GRID, "s_hier")
            rows = np.arange(len(T))
            for a in acc:
                k = crc_threshold(Lc, GRID, a); ru = Mt["L"][:, k].mean()
                ks = np.array([weighted_crc_threshold(Lc, rc, r, GRID, a) for r in rt]); rw = Mt["L"][rows, ks].mean()
                acc[a]["ru"].append(ru); acc[a]["rw"].append(rw); acc[a]["pw"].append(released_share(Mt, ks))
                acc[a]["vu"] += ru > a; acc[a]["vw"] += rw > a
        res[name] = {"n_cal": len(cal), "n_eff_mean": float(np.mean(neff)),
                     **{str(a): {"risk_unweighted": float(np.mean(v["ru"])), "risk_weighted": float(np.mean(v["rw"])),
                                 "viol_unweighted": v["vu"] / R_REPS, "viol_weighted": v["vw"] / R_REPS,
                                 "released_weighted": float(np.mean(v["pw"]))} for a, v in acc.items()}}
    return res


def records_with_style(ex, keep):
    r_, n_, s_ = records_for(ex, keep)
    for r, st in zip(r_, s_):
        r["style"] = st
    return r_, n_, s_


revision = {}
for model in by_model:
    for subset_name, keep in (("all", common_set), ("clean", clean_set)):
        rc, nc, sc_ = records_with_style(loaded[model], keep)
        summ, paired = main_comparison(rc)
        sh = shift_variants(rc, nc, sc_) if subset_name == "all" else None
        revision[f"{model}|{subset_name}"] = {"n": len(rc), "summary": summ, "paired_vs_prune": paired, "shift": sh}
        print(f"\n######## {model} | {subset_name} ({len(rc)} documents)  [{time.time() - t0:.0f}s]")
        print("alpha | risk hier/flat/prune | share hier/flat/prune/hierGBM | docs whole+correct hier/prune | hier share A/C")
        for a in ALPHAS_R:
            s = {m: summ[m][str(a)] for m in summ}
            print(f"{a:.2f} | {s['hier']['risk']:.3f}/{s['flat']['risk']:.3f}/{s['prune']['risk']:.3f} | "
                  f"{s['hier']['share']:.3f}/{s['flat']['share']:.3f}/{s['prune']['share']:.3f}/{s['hier_gbm']['share']:.3f} | "
                  f"{s['hier']['docs_full_ok']:.3f}/{s['prune']['docs_full_ok']:.3f} | "
                  f"{s['hier']['share_A']:.3f}/{s['hier']['share_C']:.3f}")
        print("paired hier - (flat+pruning): alpha  mean gain  P(>=)  P(>)")
        for a, v in paired.items():
            print(f"   {float(a):.2f}  {v['mean_gain']:+.3f}  {v['share_ge']:.2f}  {v['share_gt']:.2f}")
        if sh:
            print("shift variants (hierarchical): config | n_cal n_eff | a=0.05 risk u/w, viol u/w | a=0.10 risk u/w, viol u/w")
            for name, v in sh.items():
                a5, a10 = v["0.05"], v["0.1"]
                print(f"  {name:22s} | {v['n_cal']} {v['n_eff_mean']:.0f} | "
                      f"{a5['risk_unweighted']:.3f}/{a5['risk_weighted']:.3f}, {a5['viol_unweighted']:.0%}/{a5['viol_weighted']:.0%} | "
                      f"{a10['risk_unweighted']:.3f}/{a10['risk_weighted']:.3f}, {a10['viol_unweighted']:.0%}/{a10['viol_weighted']:.0%}")

json.dump(revision, open(f"{WORK}/revision_results_v6.json", "w"), indent=1)

# ---- alignment audit sample: 50 erroneous nodes (Qwen, all documents), for manual checking
first = list(by_model)[0]
rc, nc, sc_ = records_with_style(loaded[first], common_set)
pids = [p for p in ids if p in common_set]
rng = np.random.default_rng(R_SEED)
cands = [(d, i) for d, r in enumerate(rc) for i in np.where((r["w"] > 0) & (r["e"] == 0))[0]]
pick = [cands[j] for j in rng.choice(len(cands), size=min(50, len(cands)), replace=False)]
truth_of = dict(zip(ids, truths))
with open(f"{WORK}/alignment_audit_sample.csv", "w", newline="", encoding="utf-8") as fh:
    wr = csv.writer(fh)
    wr.writerow(["pid", "style", "node_tag", "node_attrs", "parent_tag", "parent_attrs", "reference_tree", "note",
                 "error_is_real (1/0)", "comment"])
    for d, i in pick:
        r = rc[d]; el = r["gen_tree"].elements[i]; pi = r["gen_tree"].parent[i]
        pel = r["gen_tree"].elements[pi] if pi >= 0 else None
        wr.writerow([pids[d], sc_[d], el.tag, json.dumps(el.attrib), pel.tag if pel is not None else "",
                     json.dumps(pel.attrib) if pel is not None else "",
                     ET.tostring(truth_of[pids[d]], encoding="unicode"), nc[d], "", ""])
print(f"\nsaved revision_results_v6.json and alignment_audit_sample.csv  [{time.time() - t0:.0f}s]")
