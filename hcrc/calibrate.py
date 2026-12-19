"""Losses, conformal risk control (Theorem 1), Learn-then-Test (Theorem 2)
and weighted risk control under covariate shift (Proposition 3).

Every document is a dict with numpy arrays of equal length over its generated
nodes:  w (severity weight), c (path correctness), s_hier, s_flat (scores),
plus "section" (list of section codes).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom


def default_grid(m: int = 1001) -> np.ndarray:
    """Ascending thresholds; the last one (> 1) accepts nothing (zero loss)."""
    return np.append(np.linspace(0.0, 1.0, m), 1.0 + 1e-9)


def loss_matrices(docs: list, grid: np.ndarray, score_key: str = "s_hier",
                  section: str | None = None) -> dict:
    """Per-document losses for every threshold.

    Returns arrays of shape (n_docs, len(grid)):
      L    : accepted error mass / total weight  (Section 3, monotone)
      F    : weighted false discovery proportion  (Section 4, 0 if nothing accepted)
      P    : accepted correct mass / total correct mass  (power, for reporting)
      full : 1 if every weighted node of the document is accepted (full automation)
    If `section` is given, losses are restricted to that section (Section 5).
    """
    n, G = len(docs), len(grid)
    L, F, P, full, AC = (np.zeros((n, G)) for _ in range(5))
    CM = np.zeros(n)
    for k, d in enumerate(docs):
        w, c, s = d["w"], d["c"], d[score_key]
        if section is not None:
            keep = np.array([sec == section for sec in d["section"]])
            w, c, s = w[keep], c[keep], s[keep]
        if w.sum() == 0:
            full[k] = 1.0
            continue
        acc = (s[:, None] >= grid[None, :]).astype(float)        # nodes x G
        err_mass = (w * (1 - c)) @ acc
        acc_mass = w @ acc
        L[k] = err_mass / w.sum()
        F[k] = np.where(acc_mass > 0, err_mass / np.maximum(acc_mass, 1e-12), 0.0)
        cm = (w * c).sum()
        P[k] = ((w * c) @ acc) / cm if cm > 0 else 1.0
        AC[k], CM[k] = (w * c) @ acc, cm
        full[k] = (acc[w > 0].min(axis=0) if (w > 0).any() else 1.0)
    return {"L": L, "F": F, "P": P, "full": full, "AC": AC, "CM": CM}


def released_share(M: dict, k) -> float:
    """Share of all correct weight in a set of documents that is released at threshold
    index k (an int, or one index per document). Pooled over documents, so documents
    without any correct content do not count as fully released."""
    rows = np.arange(M["AC"].shape[0])
    ac = M["AC"][rows, k] if np.ndim(k) else M["AC"][:, k]
    return float(ac.sum() / max(M["CM"].sum(), 1e-12))


# ---------------------------------------------------------------- Theorem 1
def crc_threshold(L_cal: np.ndarray, grid: np.ndarray, alpha: float, B: float = 1.0) -> int:
    """Conformal risk control: smallest lambda with n/(n+1) R_hat + B/(n+1) <= alpha.

    Requires L non-increasing in lambda and zero at the last grid point.
    Returns an index into `grid`.
    """
    n = L_cal.shape[0]
    bound = n / (n + 1) * L_cal.mean(axis=0) + B / (n + 1)
    ok = np.nonzero(bound <= alpha)[0]
    return int(ok[0]) if ok.size else len(grid) - 1


def weighted_crc_threshold(L_cal: np.ndarray, rho_cal: np.ndarray, rho_test: float,
                           grid: np.ndarray, alpha: float, B: float = 1.0) -> int:
    """Weighted conformal risk control under covariate shift (Proposition 3).

    rho_cal : likelihood ratios dQ/dP at the calibration documents
    rho_test: likelihood ratio at the test document
    With rho == 1 this reduces exactly to `crc_threshold`.
    """
    tot = rho_cal.sum() + rho_test
    p = rho_cal / tot
    bound = p @ L_cal + B * rho_test / tot
    ok = np.nonzero(bound <= alpha)[0]
    return int(ok[0]) if ok.size else len(grid) - 1


# ---------------------------------------------------------------- Theorem 2
def _h1(a: float, b: float) -> float:
    a = min(max(a, 0.0), 1.0)
    if a == 0.0:
        return np.log(1.0 / (1.0 - b))
    if a == 1.0:
        return np.log(1.0 / b)
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def hb_pvalue(r_hat: float, n: int, alpha: float) -> float:
    """Hoeffding-Bentkus p-value for H0: R > alpha, with losses in [0, 1]."""
    hoeff = np.exp(-n * _h1(min(r_hat, alpha), alpha))
    bentkus = np.e * binom.cdf(np.ceil(n * r_hat), n, alpha)
    return float(min(1.0, hoeff, bentkus))


def hoeffding_pvalue(r_hat: float, n: int, alpha: float) -> float:
    return float(np.exp(-2 * n * max(alpha - r_hat, 0.0) ** 2))


def ltt_threshold(F_cal: np.ndarray, grid: np.ndarray, alpha: float, delta: float,
                  pvalue=hb_pvalue) -> int:
    """Learn-then-Test with fixed-sequence testing, strictest threshold first.

    Returns the index of the smallest rejected lambda; the last grid point
    (accept nothing) if no hypothesis is rejected.
    """
    n = F_cal.shape[0]
    r_hat = F_cal.mean(axis=0)
    chosen = len(grid) - 1
    for idx in range(len(grid) - 1, -1, -1):
        if pvalue(r_hat[idx], n, alpha) <= delta:
            chosen = idx
        else:
            break
    return chosen
