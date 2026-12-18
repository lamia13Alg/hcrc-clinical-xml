"""Automatic benchmark on Synthea: build records and run all experiments."""
from __future__ import annotations

import copy

import numpy as np

from .align import align
from .calibrate import (default_grid, loss_matrices, crc_threshold, weighted_crc_threshold,
                        ltt_threshold, released_share)
from .generate import self_consistency, terminology_check, grounding, logprob_features
from .record import make_record_from_labels
from .synthea import normalize, drop_empty
from .tree import FlatTree


def build_record(truth, gen_raw: FlatTree, samples_raw: list, note: str, vocab: dict,
                 scored: dict | None = None) -> dict:
    """Labels from automatic alignment after normalisation; features from raw text.

    scored: {"text", "piece_lens", "logprobs"} of the greedy extraction, for the
    token log-probability features (optional; filled with -1 when absent).
    Feature columns: self-consistency, terminology, grounding, mean logprob, min logprob.
    """
    gen_raw = FlatTree.from_element(drop_empty(copy.deepcopy(gen_raw.elements[0])))
    samples_raw = [None if s is None else FlatTree.from_element(drop_empty(copy.deepcopy(s.elements[0])))
                   for s in samples_raw]
    gen_n = FlatTree.from_element(normalize(copy.deepcopy(gen_raw.elements[0])))
    ref_n = FlatTree.from_element(normalize(copy.deepcopy(truth)))
    samples_n = [FlatTree.from_element(normalize(copy.deepcopy(s.elements[0])))
                 for s in samples_raw if s is not None]
    e, _ = align(gen_n, ref_n)
    if scored:
        lpf = logprob_features(gen_raw, scored["text"], scored["piece_lens"], scored["logprobs"])
    else:
        lpf = np.full((len(gen_raw), 2), -1.0)
    feats = np.column_stack([self_consistency(gen_n, samples_n),
                             terminology_check(gen_n, vocab),
                             grounding(gen_raw, note), lpf])
    rec = make_record_from_labels(gen_n, feats[:, 0], e)
    rec["feats"], rec["gen_tree"] = feats, gen_n
    return rec


def _fit_scorer(recs, cols=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([r["feats"][r["w"] > 0] for r in recs])
    X = X if cols is None else X[:, cols]
    y = np.concatenate([r["e"][r["w"] > 0] for r in recs]).astype(int)
    if len(set(y)) < 2:
        return None
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
    clf.cols_ = cols
    return clf


def _rescore(rec, clf):
    if clf is not None:
        X = rec["feats"] if clf.cols_ is None else rec["feats"][:, clf.cols_]
        s = clf.predict_proba(X)[:, 1]
    else:
        s = rec["feats"][:, 0]
    s = np.where(rec["gen_tree"].scaffold, 1.0, s)
    return dict(rec, s_flat=s, s_hier=rec["gen_tree"].path_min(s))


def _density_ratio(src_notes, tgt_notes, src_eval, tgt_eval):
    """rho_hat = q/p from a TF-IDF source-vs-target classifier, clipped."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2), max_features=20000)
    X = vec.fit_transform(list(src_notes) + list(tgt_notes))
    y = np.r_[np.zeros(len(src_notes)), np.ones(len(tgt_notes))]
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
    ratio = len(src_notes) / len(tgt_notes)

    def rho(notes):
        p = clf.predict_proba(vec.transform(list(notes)))[:, 1]
        return np.clip(p / (1 - p) * ratio, 0.05, 20.0)
    return rho(src_eval), rho(tgt_eval)


ALPHAS = tuple(float(a) for a in np.round(np.arange(0.01, 0.1001, 0.01), 2))


def _summ(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}


def run_benchmark(recs: list, notes: list, styles: list, reps: int = 100, seed: int = 0,
                  alphas=ALPHAS, ltt_alphas=(0.05, 0.10), delta: float = 0.1,
                  section_levels=None, shift_alphas=(0.05, 0.10), cols=None) -> dict:
    """All experiments. Means and 95% intervals are over `reps` random splits.

    cols: feature columns used by the score aggregator (None = all), for ablations.
    """
    rng = np.random.default_rng(seed)
    grid = default_grid()
    n = len(recs)
    section_levels = section_levels or {"allergies": 0.02, "medications": 0.05}
    out = {"n_documents": n, "feature_cols": cols,
           "node_error_rate": float(np.mean(np.concatenate([1 - r["e"][r["w"] > 0] for r in recs]))),
           "warnings": []}
    n_cal = n // 3
    for a in alphas:
        if 1 / (n_cal + 1) > a:
            out["warnings"].append(f"n_cal={n_cal} too small for alpha={a}")

    # ---- in-distribution: thirds = scorer / calibration / test
    t1 = {f"{m}_{k}": {a: [] for a in alphas} for m in ("flat", "hier") for k in ("risk", "power")}
    t2 = {a: {"fdr": [], "viol": 0, "power": []} for a in ltt_alphas}
    sec = {s: {"risk": [], "power": []} for s in section_levels}
    for _ in range(reps):
        idx = rng.permutation(n)
        sc, cal, te = idx[:n // 3], idx[n // 3: 2 * n // 3], idx[2 * n // 3:]
        clf = _fit_scorer([recs[i] for i in sc], cols)
        C = [_rescore(recs[i], clf) for i in cal]
        T = [_rescore(recs[i], clf) for i in te]
        for m in ("flat", "hier"):
            Lc = loss_matrices(C, grid, f"s_{m}")["L"]
            Mt = loss_matrices(T, grid, f"s_{m}")
            for a in alphas:
                k = crc_threshold(Lc, grid, a)
                t1[f"{m}_risk"][a].append(Mt["L"][:, k].mean())
                t1[f"{m}_power"][a].append(released_share(Mt, k))
        Fc = loss_matrices(C, grid, "s_hier")["F"]
        Mt = loss_matrices(T, grid, "s_hier")
        for a in ltt_alphas:
            k = ltt_threshold(Fc, grid, a, delta)
            r = Mt["F"][:, k].mean()
            t2[a]["fdr"].append(r); t2[a]["viol"] += r > a; t2[a]["power"].append(released_share(Mt, k))
        for s_, a in section_levels.items():
            Lc = loss_matrices(C, grid, "s_hier", section=s_)["L"]
            Ms = loss_matrices(T, grid, "s_hier", section=s_)
            k = crc_threshold(Lc, grid, a)
            sec[s_]["risk"].append(Ms["L"][:, k].mean()); sec[s_]["power"].append(released_share(Ms, k))
    out["theorem1"] = {key: {str(a): float(np.mean(v)) for a, v in d.items()} for key, d in t1.items()}
    out["theorem1_ci95"] = {key: {str(a): _summ(v)["ci95"] for a, v in d.items()} for key, d in t1.items()}
    out["power_gain_hier_minus_flat"] = {
        str(a): _summ(np.array(t1["hier_power"][a]) - np.array(t1["flat_power"][a])) for a in alphas}
    out["theorem2"] = {str(a): {"mean_fdr": float(np.mean(d["fdr"])), "violation_rate": d["viol"] / reps,
                                "power": float(np.mean(d["power"]))} for a, d in t2.items()}
    out["corollary1"] = {s_: {"alpha": section_levels[s_], "risk": _summ(d["risk"]),
                              "power": _summ(d["power"])} for s_, d in sec.items()}

    # ---- shift: hospital 1 writes mostly style A, hospital 2 mostly the other style
    styles = np.array(styles)
    sh = {a: {k: [] for k in ("unweighted_risk", "weighted_risk", "unweighted_power", "weighted_power")}
          for a in shift_alphas}
    viol = {a: {"unweighted": 0, "weighted": 0} for a in shift_alphas}
    for _ in range(reps):
        idx = rng.permutation(n)
        h1, h2 = idx[: n // 2], idx[n // 2:]

        def draw(pool, pA):
            w = np.where(styles[pool] == "A", pA, 1 - pA)
            m = int(len(pool) * 0.6)
            return rng.choice(pool, size=m, replace=False, p=w / w.sum())
        src, tgt = draw(h1, 0.8), draw(h2, 0.2)
        sc, cal = src[: len(src) // 3], src[len(src) // 3:]
        tgt_unlab, te = tgt[: len(tgt) // 2], tgt[len(tgt) // 2:]
        clf = _fit_scorer([recs[i] for i in sc], cols)
        C = [_rescore(recs[i], clf) for i in cal]
        T = [_rescore(recs[i], clf) for i in te]
        rho_c, rho_t = _density_ratio([notes[i] for i in sc], [notes[i] for i in tgt_unlab],
                                      [notes[i] for i in cal], [notes[i] for i in te])
        Lc = loss_matrices(C, grid, "s_hier")["L"]
        Mt = loss_matrices(T, grid, "s_hier")
        rows = np.arange(len(T))
        for a in shift_alphas:
            k = crc_threshold(Lc, grid, a)
            ru = Mt["L"][:, k].mean()
            ks = np.array([weighted_crc_threshold(Lc, rho_c, r, grid, a) for r in rho_t])
            rw = Mt["L"][rows, ks].mean()
            sh[a]["unweighted_risk"].append(ru); sh[a]["unweighted_power"].append(released_share(Mt, k))
            sh[a]["weighted_risk"].append(rw); sh[a]["weighted_power"].append(released_share(Mt, ks))
            viol[a]["unweighted"] += ru > a; viol[a]["weighted"] += rw > a
    out["proposition3"] = {str(a): {**{k: _summ(v) for k, v in sh[a].items()},
                                    "violation_rate_unweighted": viol[a]["unweighted"] / reps,
                                    "violation_rate_weighted": viol[a]["weighted"] / reps}
                           for a in shift_alphas}
    return out


def plot_theorem1(res: dict, path: str, title_suffix: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t1, ci = res["theorem1"], res.get("theorem1_ci95", {})
    alphas = [float(a) for a in t1["hier_risk"]]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for m, lab, col in (("flat", "Flat threshold", "#8a8a8a"), ("hier", "Hierarchical (path-min)", "#1f5aa6")):
        for j, key in enumerate((f"{m}_risk", f"{m}_power")):
            ax[j].plot(alphas, list(t1[key].values()), "o-", ms=4, color=col, label=lab)
            if key in ci:
                lo, hi = zip(*ci[key].values())
                ax[j].fill_between(alphas, lo, hi, color=col, alpha=0.15, lw=0)
    ax[0].plot(alphas, alphas, "k--", lw=1, label="Target α")
    ax[0].set(xlabel="Target risk α", ylabel="Realised risk (test)", title="Risk control" + title_suffix)
    ax[1].set(xlabel="Target risk α", ylabel="Share of correct weight released",
              title="Released content at equal α" + title_suffix, ylim=(0, 1.02))
    for a in ax:
        a.legend(frameon=False); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
