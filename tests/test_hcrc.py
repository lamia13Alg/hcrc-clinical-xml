import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hcrc import (FlatTree, align, default_grid, loss_matrices, crc_threshold,
                  weighted_crc_threshold, ltt_threshold, prune_and_repair, is_valid)
from hcrc.record import make_record
from hcrc.simulate import simulate_corpus

REF = """<ClinicalDocument><section code="medications">
<medication code="metformin"><dose value="500" unit="mg"/><frequency value="BID"/></medication>
<medication code="warfarin"><dose value="5" unit="mg"/><frequency value="QD"/></medication>
</section></ClinicalDocument>"""

# warfarin replaced by aspirin (wrong entity, dose locally right) + a hallucinated entry
GEN = """<ClinicalDocument><section code="medications">
<medication code="aspirin"><dose value="5" unit="mg"/><frequency value="QD"/></medication>
<medication code="metformin"><dose value="500" unit="mg"/><frequency value="BID"/></medication>
<medication code="insulin"><dose value="10" unit="mg"/><frequency value="QD"/></medication>
</section></ClinicalDocument>"""


def test_alignment_and_path_correctness():
    g, r = FlatTree.from_string(GEN), FlatTree.from_string(REF)
    e, _ = align(g, r)
    c = g.path_prod(e)
    tags, codes = g.tags, [el.attrib.get("code") for el in g.elements]
    i_asp = codes.index("aspirin")
    i_met = codes.index("metformin")
    i_ins = codes.index("insulin")
    assert e[i_asp] == 0 and e[i_asp + 1] == 1          # dose locally right...
    assert c[i_asp + 1] == 0                            # ...but wrong by path
    assert c[i_met] == 1 and c[i_met + 1] == 1
    assert e[i_ins] == 0 and c[i_ins + 1] == 0          # hallucination


def test_ancestor_closure_and_monotone_loss():
    docs = simulate_corpus(50, seed=3)
    grid = default_grid(51)
    for d in docs:
        t = d["gen_tree"]
        for lam in grid:
            acc = d["s_hier"] >= lam
            for i in range(1, len(t)):
                if acc[i]:
                    assert acc[t.parent[i]]                 # Proposition 1
    L = loss_matrices(docs, grid)["L"]
    assert np.all(np.diff(L, axis=1) <= 1e-12)            # Lemma 1
    assert np.all(L[:, -1] == 0)


def test_crc_controls_risk():
    docs = simulate_corpus(1200, seed=4)
    grid = default_grid()
    L = loss_matrices(docs, grid)["L"]
    rng = np.random.default_rng(0)
    risks = []
    for _ in range(100):
        idx = rng.permutation(len(docs))
        k = crc_threshold(L[idx[:600]], grid, 0.03)
        risks.append(L[idx[600:], k].mean())
    assert np.mean(risks) <= 0.03 + 0.002


def test_weighted_reduces_to_crc():
    docs = simulate_corpus(300, seed=5)
    grid = default_grid()
    L = loss_matrices(docs, grid)["L"]
    assert weighted_crc_threshold(L, np.ones(len(L)), 1.0, grid, 0.05) == crc_threshold(L, grid, 0.05)


def test_ltt_returns_valid_index():
    docs = simulate_corpus(400, seed=6)
    grid = default_grid()
    F = loss_matrices(docs, grid)["F"]
    k = ltt_threshold(F, grid, 0.1, 0.1)
    assert 0 <= k < len(grid)


def test_repair_keeps_schema_valid():
    g = FlatTree.from_string(GEN)
    accepted = np.zeros(len(g), dtype=bool)
    accepted[[i for i, el in enumerate(g.elements) if el.tag == "medication"]] = True
    rep, review = prune_and_repair(g, accepted)
    assert is_valid(rep) and len(review) == 3
    assert all(d.attrib.get("nullFlavor") == "UNK" for d in rep.iter("dose"))


def test_logprob_features_map_values_to_tokens():
    from hcrc.generate import logprob_features
    text = 'ok <ClinicalDocument><section code="medications"><medication code="metformin"><dose value="500" unit="mg"/></medication></section></ClinicalDocument>'
    pieces = [text[i:i + 3] for i in range(0, len(text), 3)]
    lps = [-0.1] * len(pieces)
    k = text.index('"500"') + 1                      # tokens spelling "500" get a low log-prob
    for j in range(len(pieces)):
        if j * 3 < k + 3 and j * 3 + 3 > k:
            lps[j] = -3.0
    t = FlatTree.from_string(text[3:])
    f = logprob_features(t, text, [len(p) for p in pieces], lps)
    i_dose = t.tags.index("dose")
    i_med = t.tags.index("medication")
    assert f[i_dose, 1] == -3.0 and f[i_med, 1] == -0.1
    assert f[0, 0] == -1.0                           # root has no value


def test_check_note_rejects_invented_drugs():
    import xml.etree.ElementTree as ET
    from hcrc.synthea import check_note, COMMON_DRUGS
    t = ET.fromstring('<ClinicalDocument><section code="medications"><medication code="vitamin b12">'
                      '<dose value="5" unit="mg/ml"/><frequency value="BID"/><route value="injection"/>'
                      '</medication></section><section code="allergies"/></ClinicalDocument>')
    dis = [{"name": "ibuprofen", "dose": "10 mg", "kind": "stopped"}]
    bad = "Pt on metformin 500mg bid. Vb12 5mg/ml bid. Stopped ibuprofen."
    good = "Vitamin B12 5 mg/ml injection bid. Ibuprofen 10 mg was stopped."
    assert any("metformin" in p for p in check_note(bad, t, dis, COMMON_DRUGS))
    assert check_note(good, t, dis, COMMON_DRUGS) == []
