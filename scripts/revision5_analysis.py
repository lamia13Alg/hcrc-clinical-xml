"""Round-5 analyses (CPU only), on the shared series of 100 splits (seed 2028) of
scripts/revision3_analysis.py, logistic aggregator, terminology signal disabled.

    python scripts/revision5_analysis.py
Writes results/leak_free/revision5_results_v6.json.

1. Completeness check (omissions). An independent lexicon detector looks for every
   medication and allergen name of the formulary (all names in the cohort, distractors
   included) in the note, optionally skipping sentences that mark a drug as stopped or as
   taken by a relative (ConText-style cues). A section in which the note names an entry
   that the extraction lacks is flagged and routed whole to review. The joint loss
   L_J = (released error mass + omitted reference weight in unflagged sections)
         / (generated weight + omitted reference weight)
   is bounded by 1 and non-increasing in lambda, so Theorem 1 applies to it.
2. Selective risk. Mean weighted false discovery proportion among documents that release
   clinical content, E[F | I = 1], and its certification by Learn-then-Test with a
   Bonferroni correction over a coarse grid: E[F | I] <= alpha  <=>  E[I (F - alpha)] <= 0
   <=>  E[Z] <= alpha with Z = I (F - alpha) + alpha in [0, 1].
3. Note-faithful reference G_N. The Synthea reference G_S is cut down to what the note
   states (drug or allergen named; dose number, frequency, route, reaction, severity found
   near the mention; a frequency stated consistently with another value replaces the
   reference value). Labels are recomputed against G_N, separating note-writer
   discrepancies from extractor errors. Automatic, not a human annotation.
4. Label budget: size of the labelled scoring set, and a score built without any label.
"""
import copy
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import revision3_analysis as R3  # noqa: E402
from hcrc.align import align  # noqa: E402
from hcrc.benchmark import _fit_scorer, _rescore  # noqa: E402
from hcrc.calibrate import loss_matrices, released_share, crc_threshold, hb_pvalue  # noqa: E402
from hcrc.record import make_record_from_labels  # noqa: E402
from hcrc.synthea import normalize, _key_tokens  # noqa: E402
from hcrc.tree import FlatTree  # noqa: E402

GRID = R3.GRID
OUT = R3.OUT
ALPHAS = (0.03, 0.05, 0.10)

_FREQ_RE = re.compile(
    r"\b(?:(?P<BID>bid|twice daily|twice a day|two times a day|q12h)"
    r"|(?P<TID>tid|three times daily|three times a day|q8h)"
    r"|(?P<QID>qid|four times daily|four times a day|q6h)"
    r"|(?P<PRN>prn|as needed)"
    r"|(?P<QD>qd|once daily|once a day|daily|od|q24h))\b")
_STOP = re.compile(r"discontinu|\bstopped\b|\bd/c\b|\bceased\b|\bno longer\b|\bprevious(ly)?\b|\bformer(ly)?\b|\bhistory of taking\b")
_FAMILY = re.compile(r"\bfam(ily)?\b|\brelative\b|\bmother\b|\bfather\b|\bwife\b|\bhusband\b|\bson\b|\bdaughter\b"
                     r"|\bsister\b|\bbrother\b|\bspouse\b|\bparent\b|not the patient")
_ROUTE_WORDS = {"oral": r"\boral(ly)?\b|\bpo\b|by mouth|tablet|capsule",
                "injection": r"inject|\biv\b|\bim\b|\bsc\b|\bsq\b|subcut|intraven|intramusc",
                "topical": r"topical|apply|cream|ointment", "inhaled": r"inhal|\binh\b|nebuli|puff",
                "ophthalmic": r"ophthalm|\beye\b|drop", "transdermal": r"transderm|patch",
                "nasal": r"nasal|intranasal", "sublingual": r"sublingual|under the tongue",
                "vaginal": r"vagin", "rectal": r"rectal", "mucosal": r"mucosal|buccal",
                "intrauterine": r"intrauterine"}


# ---------------------------------------------------------------- shared helpers
def positions(low, name):
    pos = []
    for t in _key_tokens(name):
        pos += [(m.start(), m.end()) for m in re.finditer(rf"\b{re.escape(t)}\b", low)]
    pos.sort()
    out = []
    for s, e in pos:
        if out and s - out[-1][1] < 25:
            out[-1] = (out[-1][0], max(e, out[-1][1]))
        else:
            out.append((s, e))
    return out


def sentence_at(low, s):
    a = max(low.rfind(". ", 0, s), low.rfind("\n", 0, s), low.rfind(";", 0, s)) + 1
    ends = [x for x in (low.find(". ", s), low.find("\n", s), low.find(";", s)) if x >= 0]
    return low[a:min(ends) if ends else len(low)]


def ref_flat(truth):
    return FlatTree.from_element(normalize(copy.deepcopy(truth)))


def splits_2028(n):
    rng = np.random.default_rng(R3.SEED3)
    out = []
    for _ in range(R3.REPS3):
        idx = rng.permutation(n)
        out.append((idx[:n // 3], idx[n // 3:2 * n // 3], idx[2 * n // 3:]))
    return out


def summ(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "q2.5": float(np.percentile(v, 2.5)), "q97.5": float(np.percentile(v, 97.5))}


# ---------------------------------------------------------------- 1. completeness check
def formulary(cohort):
    meds, alls = set(), set()
    for c in cohort:
        t = ET.fromstring(c["truth"])
        meds |= {m.attrib["code"] for m in t.iter("medication")}
        alls |= {a.attrib["code"] for a in t.iter("allergy")}
        meds |= {d["name"] for d in c["distractors"]}
    return sorted(meds), sorted(alls)


_ALLERGY = re.compile(r"allerg|\bintoleran|\breaction|\bnkda\b|\bhypersensitiv|\banaphyla|\brash\b|\bhives\b|\bwheal")


def detect(note, names, context, kind="medication"):
    """Names of the formulary mentioned in the note. A medication name counts outside
    sentences about allergies; an allergen name only inside a sentence about allergies.
    With context=True, sentences that mark a drug as stopped or taken by a relative are
    skipped (ConText-style cues)."""
    low = note.lower()
    found = set()
    for nm in names:
        for s, _ in positions(low, nm):
            snt = sentence_at(low, s)
            allergy_sentence = _ALLERGY.search(snt) is not None
            if (kind == "medication") == allergy_sentence:
                continue
            if context and (_STOP.search(snt) or _FAMILY.search(snt)):
                continue
            found.add(nm)
            break
    return found


def add_completeness(R, truth_of, notes, meds, alls):
    """Per record: omitted reference weight by section, and flags of the detector."""
    for r in R:
        ref = ref_flat(truth_of[r["pid"]])
        _, match = align(r["gen_tree"], ref)
        hit = set(int(j) for j in match if j >= 0)
        wref = ref.weights()
        om = {"medications": 0.0, "allergies": 0.0}
        for j in range(len(ref)):
            if j not in hit and wref[j] > 0 and ref.section[j] in om:
                om[ref.section[j]] += wref[j]
        r["omitted"] = om
        r["ref_weight"] = float(wref.sum())
        gen_tok = {"medications": set(), "allergies": set()}
        for el, sec in zip(r["gen_tree"].elements, r["gen_tree"].section):
            if el.tag in ("medication", "allergy") and sec in gen_tok:
                gen_tok[sec] |= set(str(el.attrib.get("code", "")).split())
        r["flags"] = {}
        for ctx in (False, True):
            fl = {}
            for sec, names, kind in (("medications", meds, "medication"), ("allergies", alls, "allergy")):
                found = detect(notes[r["pid"]], names, ctx, kind)
                fl[sec] = any(not (set(_key_tokens(nm)) & gen_tok[sec]) for nm in found)
            r["flags"][ctx] = fl


def with_flags(r, ctx):
    """Record whose flagged sections are withheld (routed to review) at every threshold."""
    if ctx is None:
        return r
    fl = r["flags"][ctx]
    mask = np.array([bool(fl.get(sec, False)) for sec in r["gen_tree"].section]) & ~r["gen_tree"].scaffold
    if not mask.any():
        return r
    return dict(r, s_hier=np.where(mask, -1.0, r["s_hier"]), s_flat=np.where(mask, -1.0, r["s_flat"]))


def joint_matrix(docs, ctx):
    """L_J[d, g] and its parts for the path-minimum score."""
    M = loss_matrices(docs, GRID, "s_hier")
    LJ, silent, denom = np.zeros_like(M["L"]), np.zeros(len(docs)), np.zeros(len(docs))
    for k, d in enumerate(docs):
        fl = d["flags"][ctx] if ctx is not None else {}
        sil = sum(v for sec, v in d["omitted"].items() if not fl.get(sec, False))
        W = d["w"].sum()
        D = W + sum(d["omitted"].values())
        LJ[k] = (M["L"][k] * W + sil) / max(D, 1e-12)
        silent[k], denom[k] = sil, sum(d["omitted"].values())
    return LJ, M, silent, denom


def completeness_analysis(R, splits):
    cfg = {"no check (calibrated on L)": (None, "L"), "no check (calibrated on L_J)": (None, "J"),
           "check, no context cues": (False, "J"), "check, context cues": (True, "J")}
    res = {k: {str(a): {"LJ": [], "L": [], "silent_om": [], "share": []} for a in ALPHAS} for k in cfg}
    for sc, cal, te in splits:
        clf = _fit_scorer([R[i] for i in sc])
        C0 = [_rescore(R[i], clf) for i in cal]
        T0 = [_rescore(R[i], clf) for i in te]
        for name, (ctx, loss) in cfg.items():
            C = [with_flags(r, ctx) for r in C0]
            T = [with_flags(r, ctx) for r in T0]
            LJc, Mc, _, _ = joint_matrix(C, ctx)
            LJt, Mt, sil, den = joint_matrix(T, ctx)
            M0 = loss_matrices(T0, GRID, "s_hier")        # correct content before flags
            for a in ALPHAS:
                k = crc_threshold(LJc if loss == "J" else Mc["L"], GRID, a)
                v = res[name][str(a)]
                v["LJ"].append(LJt[:, k].mean())
                v["L"].append(Mt["L"][:, k].mean())
                v["silent_om"].append(sil.sum() / max(sum(r["ref_weight"] for r in T), 1e-12))
                v["share"].append(Mt["AC"][:, k].sum() / max(M0["CM"].sum(), 1e-12))
    out = {k: {a: {m: float(np.mean(x)) for m, x in v.items()} for a, v in d.items()} for k, d in res.items()}
    # detector quality (whole corpus): omitted weight that falls in a flagged section, review load
    det = {}
    for ctx in (False, True):
        om_tot = om_fl = 0.0
        n_sec = n_fl = n_fl_false = 0
        for r in R:
            for sec in ("medications", "allergies"):
                f = r["flags"][ctx][sec]
                om_tot += r["omitted"][sec]
                om_fl += r["omitted"][sec] if f else 0.0
                n_sec += 1
                n_fl += f
                n_fl_false += f and r["omitted"][sec] == 0
        det["context cues" if ctx else "no context cues"] = {
            "omitted_weight_flagged_share": om_fl / max(om_tot, 1e-12), "sections_flagged_share": n_fl / n_sec,
            "flagged_sections_without_omission_share": n_fl_false / max(n_fl, 1)}
    om_all = sum(sum(r["omitted"].values()) for r in R) / sum(r["ref_weight"] for r in R)
    return {"by_configuration": out, "detector": det, "omitted_reference_weight_share": om_all}


# ---------------------------------------------------------------- 2. selective risk
def selective_analysis(R, splits, m_coarse=101, deltas=(0.05, 0.10)):
    coarse = np.unique(np.round(np.linspace(0, len(GRID) - 1, m_coarse)).astype(int))
    th1 = {str(a): {"P_I": [], "F_given_I": [], "F_all": []} for a in ALPHAS}
    cert = {f"{d}|{a}": {"certified": [], "F_given_I": [], "P_I": [], "share": [], "viol": []}
            for d in deltas for a in (0.05, 0.10)}
    for sc, cal, te in splits:
        clf = _fit_scorer([R[i] for i in sc])
        C = [_rescore(R[i], clf) for i in cal]
        T = [_rescore(R[i], clf) for i in te]
        Mc, Mt = loss_matrices(C, GRID, "s_hier"), loss_matrices(T, GRID, "s_hier")

        def released_any(docs):
            I = np.zeros((len(docs), len(GRID)), bool)
            for k, d in enumerate(docs):
                nz = (d["w"] > 0) & ~d["gen_tree"].scaffold
                if nz.any():
                    I[k] = (d["s_hier"][nz][:, None] >= GRID[None, :]).any(axis=0)
            return I
        Ic, It = released_any(C), released_any(T)

        def cond(I, F, k):
            return float(F[I[:, k], k].mean()) if I[:, k].any() else 0.0
        for a in ALPHAS:
            k = crc_threshold(Mc["L"], GRID, a)
            v = th1[str(a)]
            v["P_I"].append(It[:, k].mean())
            v["F_given_I"].append(cond(It, Mt["F"], k))
            v["F_all"].append(Mt["F"][:, k].mean())
        n = len(C)
        for d_ in deltas:
            for a in (0.05, 0.10):
                Z = Ic * (Mc["F"] - a) + a
                zbar = Z.mean(axis=0)
                ok = [g for g in coarse if hb_pvalue(zbar[g], n, a) <= d_ / len(coarse)]
                v = cert[f"{d_}|{a}"]
                if ok:
                    k = int(min(ok))                     # most permissive certified threshold
                    fi = cond(It, Mt["F"], k)
                    v["certified"].append(True)
                    v["F_given_I"].append(fi)
                    v["P_I"].append(It[:, k].mean())
                    v["share"].append(released_share(Mt, k))
                    v["viol"].append(fi > a)
                else:
                    v["certified"].append(False)
    return {"theorem1_threshold": {a: {m: summ(x) for m, x in v.items()} for a, v in th1.items()},
            "ltt_bonferroni_certification": {
                k: {"certified_share": float(np.mean(v["certified"])),
                    **({m: float(np.mean(v[m])) for m in ("F_given_I", "P_I", "share", "viol")} if v["F_given_I"] else {})}
                for k, v in cert.items()}}


# ---------------------------------------------------------------- 3. note-faithful reference
def note_faithful(truth, note, keep_route=False):
    """G_N: the Synthea reference restricted to what the note states."""
    low = note.lower()
    t = copy.deepcopy(truth)
    removed = {k: 0 for k in ("medication", "dose", "frequency", "route", "allergy", "reaction", "severity")}
    changed_freq = 0
    for sec in t.iter("section"):
        for m in list(sec.findall("medication")):
            pos = positions(low, m.attrib["code"])
            if not pos:
                sec.remove(m)
                removed["medication"] += 1
                continue
            wins = [low[e:e + 160] for _, e in pos] + [low[max(0, s - 20):s] for s, _ in pos]
            win = " ".join(wins)
            d = m.find("dose")
            if d is not None and not re.search(rf"(?<![\d.]){re.escape(d.attrib['value'])}(?![\d])", win):
                m.remove(d)
                removed["dose"] += 1
            f = m.find("frequency")
            if f is not None:
                vals = []
                for (s, e), w_ in zip(pos, wins):
                    mm = _FREQ_RE.search(w_[:120])
                    if mm:
                        vals.append(next(k for k, v in mm.groupdict().items() if v))
                if not vals:
                    m.remove(f)
                    removed["frequency"] += 1
                elif f.attrib["value"] not in vals:
                    if len(set(vals)) == 1:
                        f.attrib["value"] = vals[0]
                        changed_freq += 1
                    else:
                        m.remove(f)
                        removed["frequency"] += 1
            r_ = m.find("route")
            if r_ is not None and not keep_route:
                pat = _ROUTE_WORDS.get(r_.attrib["value"].lower(), re.escape(r_.attrib["value"].lower()))
                if not re.search(pat, win):
                    m.remove(r_)
                    removed["route"] += 1
        for a in list(sec.findall("allergy")):
            pos = positions(low, a.attrib["code"])
            if not pos:
                sec.remove(a)
                removed["allergy"] += 1
                continue
            snts = " ".join(sentence_at(low, s) + " " + low[s:s + 200] for s, _ in pos)
            rc = a.find("reaction")
            if rc is not None:
                toks = [x for x in re.findall(r"[a-z]+", rc.attrib["value"].lower()) if len(x) >= 5]
                if toks and not any(re.search(rf"\b{x}", low) for x in toks):
                    a.remove(rc)
                    removed["reaction"] += 1
            sv = a.find("severity")
            if sv is not None and sv.attrib.get("value", "").lower() not in snts:
                a.remove(sv)
                removed["severity"] += 1
    return t, removed, changed_freq


def relabel(R, truth_of, notes, keep_route=False):
    RN, rem_tot, ch = [], {}, 0
    for r in R:
        gN, rem, c = note_faithful(truth_of[r["pid"]], notes[r["pid"]], keep_route)
        for k, v in rem.items():
            rem_tot.setdefault(r["style"], {}).setdefault(k, 0)
            rem_tot[r["style"]][k] += v
        ch += c
        e, _ = align(r["gen_tree"], ref_flat(gN))
        rr = make_record_from_labels(r["gen_tree"], r["feats"][:, 0], e)
        rr.update(feats=r["feats"], gen_tree=r["gen_tree"], pid=r["pid"], style=r["style"])
        RN.append(rr)
    return RN, rem_tot, ch


def core_metrics(R, splits):
    """Flat vs path-minimum: realised risk, released share, flat orphan rate."""
    res = {m: {str(a): {"risk": [], "share": []} for a in ALPHAS} for m in ("flat", "hier")}
    orph = {str(a): [] for a in ALPHAS}
    for sc, cal, te in splits:
        clf = _fit_scorer([R[i] for i in sc])
        C = [_rescore(R[i], clf) for i in cal]
        T = [_rescore(R[i], clf) for i in te]
        for m in ("flat", "hier"):
            Lc, Mt = loss_matrices(C, GRID, f"s_{m}")["L"], loss_matrices(T, GRID, f"s_{m}")
            for a in ALPHAS:
                k = crc_threshold(Lc, GRID, a)
                res[m][str(a)]["risk"].append(Mt["L"][:, k].mean())
                res[m][str(a)]["share"].append(released_share(Mt, k))
                if m == "flat":
                    lam, docs = GRID[k], []
                    for r in T:
                        acc = (r["s_flat"] >= lam) | r["gen_tree"].scaffold
                        par = r["gen_tree"].parent
                        if acc[r["w"] > 0].any():
                            docs.append(any(i > 0 and acc[i] and not acc[par[i]] for i in range(len(acc))))
                    orph[str(a)].append(np.mean(docs) if docs else 0.0)
    out = {m: {a: {k: summ(x) for k, x in v.items()} for a, v in d.items()} for m, d in res.items()}
    out["flat_docs_with_orphans"] = {a: float(np.mean(v)) for a, v in orph.items()}
    return out


def node_error(R):
    out = {}
    for st in ("A", "C", "all"):
        rr = [r for r in R if st == "all" or r["style"] == st]
        e = np.concatenate([r["e"][r["w"] > 0] for r in rr])
        out[st] = float(1 - e.mean())
    return out


# ---------------------------------------------------------------- 4. label budget
def unlabelled_score(r):
    f = r["feats"]
    lp = np.exp(np.clip(f[:, 4], -50, 0))
    s = (f[:, 0] + f[:, 2] + lp) / 3.0
    s = np.where(r["gen_tree"].scaffold, 1.0, s)
    return dict(r, s_flat=s, s_hier=r["gen_tree"].path_min(s))


def label_budget(R, splits, sizes=(10, 25, 50, 100, 203)):
    res = {str(m): {str(a): {"risk": [], "share": []} for a in ALPHAS} for m in sizes}
    res["no labels"] = {str(a): {"risk": [], "share": []} for a in ALPHAS}
    for s_id, (sc, cal, te) in enumerate(splits):
        rng = np.random.default_rng(s_id)
        perm = rng.permutation(sc)
        for m in sizes:
            clf = _fit_scorer([R[i] for i in perm[:m]])
            C = [_rescore(R[i], clf) for i in cal]
            T = [_rescore(R[i], clf) for i in te]
            Lc, Mt = loss_matrices(C, GRID, "s_hier")["L"], loss_matrices(T, GRID, "s_hier")
            for a in ALPHAS:
                k = crc_threshold(Lc, GRID, a)
                res[str(m)][str(a)]["risk"].append(Mt["L"][:, k].mean())
                res[str(m)][str(a)]["share"].append(released_share(Mt, k))
        C = [unlabelled_score(R[i]) for i in cal]
        T = [unlabelled_score(R[i]) for i in te]
        Lc, Mt = loss_matrices(C, GRID, "s_hier")["L"], loss_matrices(T, GRID, "s_hier")
        for a in ALPHAS:
            k = crc_threshold(Lc, GRID, a)
            res["no labels"][str(a)]["risk"].append(Mt["L"][:, k].mean())
            res["no labels"][str(a)]["share"].append(released_share(Mt, k))
    return {m: {a: {k: float(np.mean(x)) for k, x in v.items()} for a, v in d.items()} for m, d in res.items()}


# ---------------------------------------------------------------- main
def main(parts=("completeness", "selective", "note_faithful", "label_budget"), out_name="revision5_results_v6.json"):
    t0 = time.time()
    recs, truth_of, notes = R3.load_records()
    cohort = json.load(open(R3.B / "cohort_v6.json"))
    meds, alls = formulary(cohort)
    n = len(next(iter(recs.values())))
    splits = splits_2028(n)
    out = {"formulary_size": {"medications": len(meds), "allergens": len(alls)}}
    for m, R in recs.items():
        o = {}
        if "completeness" in parts:
            add_completeness(R, truth_of, notes, meds, alls)
            o["completeness"] = completeness_analysis(R, splits)
            print(m, "completeness", json.dumps(o["completeness"], indent=1), f"[{time.time() - t0:.0f}s]", flush=True)
        if "selective" in parts:
            o["selective"] = selective_analysis(R, splits)
            print(m, "selective", json.dumps(o["selective"], indent=1), f"[{time.time() - t0:.0f}s]", flush=True)
        if "note_faithful" in parts:
            RN, rem, ch = relabel(R, truth_of, notes)
            RNr, remr, _ = relabel(R, truth_of, notes, keep_route=True)
            o["note_faithful"] = {"removed_reference_nodes_by_style": rem, "frequencies_replaced": ch,
                                  "node_error_G_S": node_error(R), "node_error_G_N": node_error(RN),
                                  "node_error_G_N_routes_kept": node_error(RNr),
                                  "core_G_S": core_metrics(R, splits), "core_G_N": core_metrics(RN, splits),
                                  "core_G_N_routes_kept": core_metrics(RNr, splits)}
            print(m, "note-faithful", json.dumps({k: v for k, v in o["note_faithful"].items() if not k.startswith("core")}, indent=1),
                  f"[{time.time() - t0:.0f}s]", flush=True)
        if "label_budget" in parts:
            o["label_budget"] = label_budget(R, splits)
            print(m, "label budget", json.dumps(o["label_budget"], indent=1), f"[{time.time() - t0:.0f}s]", flush=True)
        out[m] = o
        json.dump(out, open(OUT / out_name, "w"), indent=1, default=float)
    print("saved", OUT / out_name, f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    if len(sys.argv) > 1:          # e.g. completeness,note_faithful revision5b_results_v6.json
        main(tuple(sys.argv[1].split(",")), sys.argv[2])
    else:
        main()
