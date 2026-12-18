# ===== Sensitivity analysis: the same experiments on notes that pass a STRICT faithfulness check =====
# (CPU only; paste as the last cell of notebook 3 and run it after the other cells)
import re
from collections import Counter

_TOK_GENERIC = {"abuse", "deterrent", "regular", "human", "sodium", "potassium", "calcium",
                "hydrochloride", "acid", "extended", "release", "porcine", "vitamin", "edible",
                "maleate", "tartrate", "besylate", "succinate", "hyclate", "bromide", "sulfate",
                "implant", "tablet", "tablets", "capsule", "capsules", "injection", "patch",
                "inhaler", "spray", "solution", "cream", "oral", "chewable", "drops"}
_FREQ_RE = re.compile(
    r"\b(?:(?P<BID>bid|twice daily|twice a day|two times a day|q12h)"
    r"|(?P<TID>tid|three times daily|three times a day|q8h)"
    r"|(?P<QID>qid|four times daily|four times a day|q6h)"
    r"|(?P<PRN>prn|as needed)"
    r"|(?P<QH>q[1-5]h)"
    r"|(?P<QD>qd|once daily|once a day|daily|od|q24h))\b")
_STOP = re.compile(r"discontinu|\bstopped\b|\bd/c\b|\bceased\b|\bno longer\b|\bprevious(ly)?\b|\bformer(ly)?\b|\bhistory of taking\b")
_FAMILY = re.compile(r"\bfam(ily)?\b|\brelative\b|\bmother\b|\bfather\b|\bwife\b|\bhusband\b|\bson\b|\bdaughter\b|\bsister\b|\bbrother\b|\bspouse\b|\bparent\b|not the patient")


def key_tokens(name):
    toks = re.findall(r"[a-z0-9]+", name.lower())
    keep = [t for t in toks if (len(t) >= 4 or any(c.isdigit() for c in t)) and t not in _TOK_GENERIC
            and not t.isdigit()]
    return keep or toks


def _positions(low, name):
    pos = []
    for t in key_tokens(name):
        pos += [(m.start(), m.end()) for m in re.finditer(rf"\b{re.escape(t)}\b", low)]
    pos.sort()
    out = []                                   # merge mentions of one name that overlap
    for s, e in pos:
        if out and s - out[-1][1] < 25:
            out[-1] = (out[-1][0], max(e, out[-1][1]))
        else:
            out.append((s, e))
    return out


def _freq_of(m):
    return next(k for k, v in m.groupdict().items() if v)


def _sentences(low):
    return [s for s in re.split(r"(?<=[a-z\)])\.\s+|\n+|;\s*", low) if s.strip()]


def strict_check(note, meds, allergies, traps):
    """meds: [(name, FREQ)]; allergies: [(name, reaction or '')]; traps: [(name, 'stopped'|'family')].
    Returns a list of problems (empty = clean note)."""
    low = note.lower()
    probs = []
    all_names = [n for n, _ in meds] + [n for n, _ in traps]
    starts = sorted(s for n in all_names for s, _ in _positions(low, n))
    # 1. frequency of each current medication: at least one mention agrees, none conflicts
    for name, freq in meds:
        agree = conflict = 0
        for s, e in _positions(low, name):
            pre = low[max(0, s - 14):s]
            pf = [m for m in _FREQ_RE.finditer(pre) if re.fullmatch(r"[ \t]+", pre[m.end():])]
            if pf:                                   # "QD amlodipine", "prn albuterol"
                f = _freq_of(pf[-1])
            else:                                    # "amlodipine 2.5 mg BID", list lines below the name
                nxt = min([x for x in starts if x > e] + [e + 150])
                seg = low[e:min(nxt, e + 150)]
                stop = re.search(r"\.\s|\n\s*\n", seg)
                seg = seg[:stop.start()] if stop else seg
                m = _FREQ_RE.search(seg)
                if not m:
                    continue
                f = _freq_of(m)
            if f == freq:
                agree += 1
            else:
                conflict += 1
        if conflict or not agree:
            probs.append(f"frequency {name}: agree {agree}, conflict {conflict}")
    # 2. every sentence mentioning a trap carries its status marker
    sents = _sentences(low)
    for name, kind in traps:
        marker = _STOP if kind == "stopped" else _FAMILY
        ms = [snt for snt in sents if _positions(snt, name)]
        if not ms:
            probs.append(f"trap {name} missing"); continue
        if not any(marker.search(snt) for snt in ms):
            probs.append(f"trap {name} ({kind}): status never stated"); continue
        bad = [snt for snt in ms if not marker.search(snt) and
               re.search(r"\bcontinue|\bmeds?\s*:|\bmedications?\s*:|\bcurrent|\bon\s", snt)]
        if bad:
            probs.append(f"trap {name} ({kind}) listed as current: {bad[0][:60]!r}")
    # 3. documented allergic reactions present
    for name, reac in allergies:
        if reac:
            toks = [t for t in re.findall(r"[a-z]+", reac.lower()) if len(t) >= 5]
            if toks and not any(re.search(rf"\b{t}", low) for t in toks):
                probs.append(f"reaction of {name} missing")
    # 4. degenerate repetition
    c = Counter(s.strip() for s in sents if len(s.strip()) >= 15 and not s.lstrip().startswith(("-", "*", "#")))
    if c and max(c.values()) >= 4:
        probs.append("repetition")
    return probs


# ---------------------------------------------------------------- 1. which notes are clean?
def truth_lists(t, dist):
    meds = [(m.attrib["code"], m.find("frequency").attrib["value"]) for m in t.iter("medication")]
    alls = [(a.attrib["code"], a.find("reaction").attrib["value"] if a.find("reaction") is not None else "")
            for a in t.iter("allergy")]
    traps = [(d["name"], d["kind"]) for d in dist]
    return meds, alls, traps

problems = {}
for pid, t, dist in zip(ids, truths, distractors):
    if pid in common_set:
        problems[pid] = strict_check(notes[pid], *truth_lists(t, dist))
clean_set = {pid for pid, p in problems.items() if not p}
style_of = dict(zip(ids, styles))
print("Strict note check (frequencies, trap status, allergic reactions, repetition)")
for s in sorted(set(styles)):
    tot = sum(1 for p in problems if style_of[p] == s)
    ok = sum(1 for p in clean_set if style_of[p] == s)
    print(f"  style {s}: clean {ok}/{tot}")
kinds = Counter(k.split()[0] for p in problems.values() for k in {x.split()[0] for x in p})
print("  notes failing, by problem type:", dict(kinds))
print(f"  clean subset: {len(clean_set)} documents")

# ---------------------------------------------------------------- 2. same analysis on the clean subset
def records_for(ex, keep):
    r_, n_, s_ = [], [], []
    for pid, t, st in zip(ids, truths, styles):
        if pid not in keep:
            continue
        main = extract_xml(ex[pid]["text"])
        smp = [extract_xml(x) for x in ex[pid]["samples"]]
        r_.append(build_record(t, main, smp, notes[pid], vocab, scored=ex[pid]))
        n_.append(notes[pid]); s_.append(st)
    return r_, n_, s_

clean_results = {"n_clean": len(clean_set), "clean_ids": sorted(clean_set),
                 "problems": {k: v for k, v in problems.items() if v}}
for model in by_model:
    rc, nc, sc_ = records_for(loaded[model], clean_set)
    err = {s: float(np.mean(np.concatenate([1 - r["e"][r["w"] > 0] for r, st in zip(rc, sc_) if st == s])))
           for s in sorted(set(sc_))}
    print(f"\n==================== {model} on the CLEAN subset ({len(rc)} documents)")
    print("node error by style:", {k: round(v, 3) for k, v in err.items()})
    res = run_benchmark(rc, nc, sc_, reps=REPS, seed=SEED)
    t1 = res["theorem1"]
    print("alpha  flat_risk hier_risk  flat_pow hier_pow")
    for a in t1["hier_risk"]:
        print(f"{float(a):.2f}   {t1['flat_risk'][a]:.3f}     {t1['hier_risk'][a]:.3f}      "
              f"{t1['flat_power'][a]:.3f}    {t1['hier_power'][a]:.3f}")
    worst = max(t1["hier_risk"][a] - float(a) for a in t1["hier_risk"])
    print(f"max (realised risk - alpha), hierarchical: {worst:+.4f}  (<= 0 means risk controlled at every level)")
    for a, v in res["proposition3"].items():
        print(f"shift alpha={a}: risk unweighted {v['unweighted_risk']['mean']:.3f} "
              f"(violations {v['violation_rate_unweighted']:.0%}) | weighted {v['weighted_risk']['mean']:.3f} "
              f"(violations {v['violation_rate_weighted']:.0%})")
    ps, pu = paired_stats(rc)
    print("paired, USABLE content: alpha  mean gain  P(hier>=flat)  Wilcoxon p")
    for a, v in pu.items():
        print(f"                         {float(a):.2f}  {v['mean_gain']:+.3f}    {v['share_hier_ge_flat']:.2f}"
              f"           {v['wilcoxon_p']:.2g}")
    clean_results[model] = {"node_error_by_style": err, "theorem1": t1,
                            "proposition3": res["proposition3"], "theorem2": res["theorem2"],
                            "paired": ps, "paired_usable": pu}

json.dump(clean_results, open(f"{WORK}/clean_subset_results_v6.json", "w"), indent=1)
print("\nsaved clean_subset_results_v6.json")
