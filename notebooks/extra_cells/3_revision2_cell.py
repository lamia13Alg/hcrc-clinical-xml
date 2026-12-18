# ===== Revision analyses, round 2 (CPU only, ~20-30 min) =====
# Paste as the LAST cell of notebook "HCRC v6 - 3/3", after the clean-subset and revision cells, then Run All.
# Outputs: printed tables + revision2_results_v6.json
import json, time, copy
import numpy as np
import sys as _sys, hcrc.align  # noqa
ALN = _sys.modules["hcrc.align"]
from hcrc.align import missed_weight
align = lambda g, r: ALN.align(g, r)
from hcrc.benchmark import _fit_scorer, _rescore
from hcrc.calibrate import (default_grid, loss_matrices, released_share, crc_threshold,
                            weighted_crc_threshold, ltt_threshold)
from hcrc.synthea import normalize
from hcrc.tree import FlatTree, signature

assert "clean_set" in globals() and "records_with_style" in globals(), "run the clean-subset and revision cells first"
R2_REPS, R2_SEED = 100, 2027
GRID = default_grid()
AL = (0.03, 0.04, 0.05, 0.10)
t0 = time.time()
out2 = {}
truth_of = dict(zip(ids, truths))


def _split(rng, n):
    idx = rng.permutation(n)
    return idx[:n // 3], idx[n // 3:2 * n // 3], idx[2 * n // 3:]


def _depth(tree):
    d = np.zeros(len(tree), int)
    for i in range(1, len(tree)):
        d[i] = d[tree.parent[i]] + 1
    return d


def _extra_scores(r):
    """Comparators: entry-level release, document-level abstention, path-product score."""
    t, s = r["gen_tree"], r["s_flat"]
    d, n = _depth(t), len(t)
    ea = -np.ones(n, int)                         # entry ancestor (root=0, section=1, entry=2, property=3)
    for i in range(n):
        ea[i] = i if d[i] == 2 else (ea[t.parent[i]] if d[i] > 2 else -1)
    s_entry = np.array(s, float).copy()
    for e_ in set(ea[ea >= 0].tolist()):
        m = ea == e_
        s_entry[m] = s[m].min()
    s_entry = np.where(t.scaffold, 1.0, s_entry)
    nz = ~t.scaffold
    s_doc = np.where(t.scaffold, 1.0, s[nz].min() if nz.any() else 1.0)
    s_prod = np.array(s, float).copy()
    for i in range(1, n):
        s_prod[i] = s_prod[i] * s_prod[t.parent[i]]
    return dict(r, s_entry=s_entry, s_doc=s_doc, s_prod=s_prod)


# ---------- 1. ablation of the five signals and 2. other comparators
COLS = {"all five": None, "no self-consistency": [1, 2, 3, 4], "no terminology": [0, 2, 3, 4],
        "no grounding": [0, 1, 3, 4], "no log-probs": [0, 1, 2], "log-probs only": [3, 4],
        "self-consistency only": [0]}


def ablation_and_comparators(recs):
    rng, n = np.random.default_rng(R2_SEED), len(recs)
    abl = {k: {a: [] for a in AL} for k in COLS}
    cmp_ = {k: {a: {"risk": [], "share": []} for a in AL} for k in ("path-min", "entry-level", "document-level", "path-product")}
    for _ in range(R2_REPS):
        sc, cal, te = _split(rng, n)
        for name, cols in COLS.items():
            clf = _fit_scorer([recs[i] for i in sc], cols)
            C = [_rescore(recs[i], clf) for i in cal]; T = [_rescore(recs[i], clf) for i in te]
            Lc, Mt = loss_matrices(C, GRID, "s_hier")["L"], loss_matrices(T, GRID, "s_hier")
            for a in AL:
                abl[name][a].append(released_share(Mt, crc_threshold(Lc, GRID, a)))
            if name == "all five":
                C2 = [_extra_scores(r) for r in C]; T2 = [_extra_scores(r) for r in T]
                for key, lab in (("s_hier", "path-min"), ("s_entry", "entry-level"), ("s_doc", "document-level"), ("s_prod", "path-product")):
                    Lc2, Mt2 = loss_matrices(C2, GRID, key)["L"], loss_matrices(T2, GRID, key)
                    for a in AL:
                        k = crc_threshold(Lc2, GRID, a)
                        cmp_[lab][a]["risk"].append(Mt2["L"][:, k].mean()); cmp_[lab][a]["share"].append(released_share(Mt2, k))
    return ({k: {str(a): float(np.mean(v)) for a, v in d.items()} for k, d in abl.items()},
            {k: {str(a): {m: float(np.mean(x)) for m, x in v.items()} for a, v in d.items()} for k, d in cmp_.items()})


# ---------- 3. omissions (reference content the extractor never produced)
def omissions(recs, pids_, styles_):
    res = {"A": [0.0, 0.0], "C": [0.0, 0.0]}
    for r, pid, st in zip(recs, pids_, styles_):
        ref = FlatTree.from_element(normalize(copy.deepcopy(truth_of[pid])))
        _, match = align(r["gen_tree"], ref)
        wr = ref.weights()
        res[st][0] += missed_weight(r["gen_tree"], ref, match, wr); res[st][1] += wr.sum()
    tot = sum(v[0] for v in res.values()) / max(sum(v[1] for v in res.values()), 1e-12)
    return {"all": tot, **{k: v[0] / max(v[1], 1e-12) for k, v in res.items()}}


# ---------- 4. alignment cost sensitivity (weight of the subtree term: 0, 0.5, 1)
def _relabel(recs, pids_, wj):
    orig = ALN._cost

    def cost(g_el, r_el):
        local = 0.0 if signature(g_el) == signature(r_el) else 1.0
        sg, sr = ALN._subtree_signatures(g_el), ALN._subtree_signatures(r_el)
        return local + wj * (1.0 - len(sg & sr) / max(1, len(sg | sr)))
    ALN._cost = cost
    try:
        new = []
        for r, pid in zip(recs, pids_):
            ref = FlatTree.from_element(normalize(copy.deepcopy(truth_of[pid])))
            e, _ = align(r["gen_tree"], ref)
            e = np.where(r["gen_tree"].scaffold, 1.0, e)
            new.append(dict(r, e=e, c=r["gen_tree"].path_prod(e)))
    finally:
        ALN._cost = orig
    return new


def alignment_sensitivity(recs, pids_):
    res = {}
    for wj in (0.0, 0.5, 1.0):
        rr = _relabel(recs, pids_, wj)
        err = float(np.mean(np.concatenate([1 - r["e"][r["w"] > 0] for r in rr])))
        rng, n = np.random.default_rng(R2_SEED), len(rr)
        sh = {a: [] for a in (0.03, 0.04, 0.05)}; rk = {a: [] for a in sh}
        for _ in range(30):
            sc, cal, te = _split(rng, n)
            clf = _fit_scorer([rr[i] for i in sc])
            C = [_rescore(rr[i], clf) for i in cal]; T = [_rescore(rr[i], clf) for i in te]
            Lc, Mt = loss_matrices(C, GRID, "s_hier")["L"], loss_matrices(T, GRID, "s_hier")
            for a in sh:
                k = crc_threshold(Lc, GRID, a); sh[a].append(released_share(Mt, k)); rk[a].append(Mt["L"][:, k].mean())
        res[str(wj)] = {"node_error": err, **{str(a): {"risk": float(np.mean(rk[a])), "share": float(np.mean(sh[a]))} for a in sh}}
    return res


# ---------- 5. shift: oracle weights, target-domain calibration, released share, paired comparison
def shift_oracle(recs, notes_, styles_):
    styles_ = np.array(styles_); n = len(recs); res = {}
    for name, pa, pb in (("80/20", 0.8, 0.2), ("90/10", 0.9, 0.1)):
        rng = np.random.default_rng(R_SEED)
        keys = ("unweighted", "estimated", "oracle", "target-calibrated")
        acc = {a: {k: {"risk": [], "viol": [], "share": []} for k in keys} for a in (0.05, 0.10)}
        both = {a: {"u_only": 0, "w_only": 0} for a in acc}
        for _ in range(R2_REPS):
            idx = rng.permutation(n); h1, h2 = idx[:n // 2], idx[n // 2:]

            def draw(pool, pA):
                w = np.where(styles_[pool] == "A", pA, 1 - pA)
                return rng.choice(pool, size=int(len(pool) * 0.6), replace=False, p=w / w.sum())
            src, tgt = draw(h1, pa), draw(h2, pb)
            sc, cal = src[:len(src) // 3], src[len(src) // 3:]
            tu, te = tgt[:len(tgt) // 2], tgt[len(tgt) // 2:]
            clf = _fit_scorer([recs[i] for i in sc])
            C = [_rescore(recs[i], clf) for i in cal]; T = [_rescore(recs[i], clf) for i in te]
            U = [_rescore(recs[i], clf) for i in tu]
            rc, rt = _rho([notes_[i] for i in sc], [notes_[i] for i in tu],
                          [notes_[i] for i in cal], [notes_[i] for i in te], 0.05, 20.0)
            orc = lambda ii: np.where(styles_[ii] == "A", pb / pa, (1 - pb) / (1 - pa))
            oc, ot = orc(cal), orc(te)
            Lc = loss_matrices(C, GRID, "s_hier")["L"]; Lu = loss_matrices(U, GRID, "s_hier")["L"]
            Mt = loss_matrices(T, GRID, "s_hier"); rows = np.arange(len(T))
            for a in acc:
                ks = {"unweighted": np.full(len(T), crc_threshold(Lc, GRID, a)),
                      "estimated": np.array([weighted_crc_threshold(Lc, rc, r, GRID, a) for r in rt]),
                      "oracle": np.array([weighted_crc_threshold(Lc, oc, r, GRID, a) for r in ot]),
                      "target-calibrated": np.full(len(T), crc_threshold(Lu, GRID, a))}
                for k, kk in ks.items():
                    risk = Mt["L"][rows, kk].mean()
                    acc[a][k]["risk"].append(risk); acc[a][k]["viol"].append(risk > a)
                    acc[a][k]["share"].append(released_share(Mt, kk))
                vu, vw = acc[a]["unweighted"]["viol"][-1], acc[a]["estimated"]["viol"][-1]
                both[a]["u_only"] += vu and not vw; both[a]["w_only"] += vw and not vu
        from scipy.stats import binomtest
        res[name] = {str(a): {**{k: {m: float(np.mean(x)) for m, x in v.items()} for k, v in d.items()},
                              "splits_only_unweighted_above": both[a]["u_only"], "splits_only_weighted_above": both[a]["w_only"],
                              "sign_test_p": float(binomtest(both[a]["u_only"], max(1, both[a]["u_only"] + both[a]["w_only"]), 0.5).pvalue)}
                     for a, d in acc.items()}
    return res


# ---------- 6. calibration size (Theorem 1 and Theorem 2)
def calibration_size(recs):
    rng, n = np.random.default_rng(R2_SEED), len(recs); res = {}
    sizes = (50, 100, 150, 200)
    acc = {m: {a: {"risk": [], "share": [], "viol": []} for a in (0.05, 0.10)} for m in sizes}
    acc2 = {m: {a: {"fdp": [], "share": [], "viol": []} for a in (0.05, 0.10)} for m in sizes}
    for _ in range(R2_REPS):
        idx = rng.permutation(n)
        sc, rest = idx[:n // 3], idx[n // 3:]
        te = rest[:len(rest) - 200]; calpool = rest[len(rest) - 200:]
        clf = _fit_scorer([recs[i] for i in sc])
        T = [_rescore(recs[i], clf) for i in te]; Mt = loss_matrices(T, GRID, "s_hier")
        for m in sizes:
            C = [_rescore(recs[i], clf) for i in calpool[:m]]; Mc = loss_matrices(C, GRID, "s_hier")
            for a in (0.05, 0.10):
                k = crc_threshold(Mc["L"], GRID, a); r = Mt["L"][:, k].mean()
                acc[m][a]["risk"].append(r); acc[m][a]["share"].append(released_share(Mt, k)); acc[m][a]["viol"].append(r > a)
                k2 = ltt_threshold(Mc["F"], GRID, a, 0.1); f = Mt["F"][:, k2].mean()
                acc2[m][a]["fdp"].append(f); acc2[m][a]["share"].append(released_share(Mt, k2)); acc2[m][a]["viol"].append(f > a)
    for m in sizes:
        res[str(m)] = {"theorem1": {str(a): {k: float(np.mean(v)) for k, v in d.items()} for a, d in acc[m].items()},
                       "theorem2": {str(a): {k: float(np.mean(v)) for k, v in d.items()} for a, d in acc2[m].items()}}
    return res


# ---------- 7. review workload proxy: nodes routed to review per document
def review_load(recs):
    rng, n = np.random.default_rng(R2_SEED), len(recs); res = {a: {"nodes": [], "docs_any": [], "nodes_total": []} for a in AL}
    for _ in range(R2_REPS):
        sc, cal, te = _split(rng, n)
        clf = _fit_scorer([recs[i] for i in sc])
        C = [_rescore(recs[i], clf) for i in cal]; T = [_rescore(recs[i], clf) for i in te]
        Lc = loss_matrices(C, GRID, "s_hier")["L"]
        for a in AL:
            lam = GRID[crc_threshold(Lc, GRID, a)]
            held = [int(((r["s_hier"] < lam) & (r["w"] > 0)).sum()) for r in T]
            res[a]["nodes"].append(np.mean(held)); res[a]["docs_any"].append(np.mean([h > 0 for h in held]))
            res[a]["nodes_total"].append(np.mean([int((r["w"] > 0).sum()) for r in T]))
    return {str(a): {k: float(np.mean(v)) for k, v in d.items()} for a, d in res.items()}



# ---------- 8. frequency excluded from the truth (Synthea has no dosing frequency; it was drawn at random)
def frequency_excluded(recs):
    rr = [dict(r, w=np.where(np.array(r["gen_tree"].tags) == "frequency", 0.0, r["w"])) for r in recs]
    rng, n = np.random.default_rng(R2_SEED), len(rr)
    acc = {a: {"risk": [], "share": [], "prune_share": []} for a in AL}
    for _ in range(R2_REPS):
        sc, cal, te = _split(rng, n)
        clf = _fit_scorer([rr[i] for i in sc])
        C = [_rescore(rr[i], clf) for i in cal]; T = [_rescore(rr[i], clf) for i in te]
        Lh, Lf = loss_matrices(C, GRID, "s_hier")["L"], loss_matrices(C, GRID, "s_flat")["L"]
        Mt = loss_matrices(T, GRID, "s_hier")
        for a in AL:
            kh, kf = crc_threshold(Lh, GRID, a), crc_threshold(Lf, GRID, a)
            acc[a]["risk"].append(Mt["L"][:, kh].mean()); acc[a]["share"].append(released_share(Mt, kh))
            acc[a]["prune_share"].append(released_share(Mt, kf))   # flat threshold then pruning = hierarchical set at kf
    return {str(a): {k: float(np.mean(v)) for k, v in d.items()} for a, d in acc.items()}


for model in by_model:
    for subset_name, keep in (("all", common_set), ("clean", clean_set)):
        rc, nc, sc_ = records_with_style(loaded[model], keep)
        pids_ = [p for p in ids if p in keep]
        key = f"{model}|{subset_name}"
        print(f"\n######## {key} ({len(rc)} documents)  [{time.time() - t0:.0f}s]")
        abl, cmp_ = ablation_and_comparators(rc)
        print("ablation: released share (hierarchical) at alpha", AL)
        for k, v in abl.items():
            print(f"  {k:22s}", "  ".join(f"{v[str(a)]:.3f}" for a in AL))
        print("comparators: risk / released share at alpha", AL)
        for k, v in cmp_.items():
            print(f"  {k:15s}", "  ".join(f"{v[str(a)]['risk']:.3f}/{v[str(a)]['share']:.3f}" for a in AL))
        om = omissions(rc, pids_, sc_)
        print("omitted reference weight:", {k: round(v, 3) for k, v in om.items()})
        out2[key] = {"n": len(rc), "ablation": abl, "comparators": cmp_, "omissions": om}
        if subset_name == "all":
            al = alignment_sensitivity(rc, pids_)
            print("alignment weight on subtree term -> node error, risk/share at 0.03 0.04 0.05")
            for k, v in al.items():
                print(f"  w={k}: err {v['node_error']:.3f} |", "  ".join(f"{v[str(a)]['risk']:.3f}/{v[str(a)]['share']:.3f}" for a in (0.03, 0.04, 0.05)))
            so = shift_oracle(rc, nc, sc_)
            print("shift: method -> mean risk / share of splits above alpha / released share")
            for sname, d in so.items():
                for a, v in d.items():
                    print(f"  {sname} alpha={a}: " + " | ".join(f"{k} {v[k]['risk']:.3f}/{v[k]['viol']:.0%}/{v[k]['share']:.3f}"
                          for k in ("unweighted", "estimated", "oracle", "target-calibrated"))
                          + f" | only-unweighted-above {v['splits_only_unweighted_above']}, only-weighted-above {v['splits_only_weighted_above']}, sign test p={v['sign_test_p']:.1e}")
            cs = calibration_size(rc)
            print("calibration size -> Thm1 risk/share/viol at 0.05 ; Thm2 fdp/share/viol at 0.10")
            for m, v in cs.items():
                t1, t2 = v["theorem1"]["0.05"], v["theorem2"]["0.1"]
                print(f"  n={m}: {t1['risk']:.3f}/{t1['share']:.3f}/{t1['viol']:.0%} ; {t2['fdp']:.3f}/{t2['share']:.3f}/{t2['viol']:.0%}")
            rl = review_load(rc)
            print("review load: weighted nodes withheld per document / share of documents with any withheld node / nodes per document")
            for a, v in rl.items():
                print(f"  alpha={a}: {v['nodes']:.1f} / {v['docs_any']:.0%} / {v['nodes_total']:.1f}")
            fx = frequency_excluded(rc)
            print("frequency weight 0: risk / released share hierarchical / flat+pruning")
            for a, v in fx.items():
                print(f"  alpha={a}: {v['risk']:.3f} / {v['share']:.3f} / {v['prune_share']:.3f}")
            out2[key]["frequency_excluded"] = fx
            out2[key].update({"alignment": al, "shift_oracle": so, "calibration_size": cs, "review_load": rl})
        json.dump(out2, open(f"{WORK}/revision2_results_v6.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

print(f"\nsaved revision2_results_v6.json  [{time.time() - t0:.0f}s]")
