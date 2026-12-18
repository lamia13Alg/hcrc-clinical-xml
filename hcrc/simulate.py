"""Synthetic CDA-lite corpus with realistic error propagation.

Each document has a latent difficulty d in [0, 1] (writing style, length...).
Errors and scores both depend on d, so a change in the distribution of d
between hospitals is a covariate shift (Section 6): the density ratio of d is
known exactly here, which lets us test Proposition 3.

Error types, all scaled by (0.5 + d):
  wrong entity   : the drug / allergen code is replaced (children may still be
                   locally right -> path correctness makes them errors)
  wrong property : a dose, frequency, route, reaction or severity is altered
  hallucination  : an extra entry that is not in the note
  omission       : an entry of the note is not generated (affects power only)
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

import numpy as np
from scipy.stats import beta as beta_dist

from .record import make_record
from .tree import FlatTree

DRUGS = ["metformin", "lisinopril", "atorvastatin", "amlodipine", "omeprazole",
         "levothyroxine", "metoprolol", "furosemide", "warfarin", "insulin glargine",
         "amoxicillin", "paracetamol"]
DOSES = ["5", "10", "20", "25", "40", "50", "100", "250", "500", "1000"]
FREQS = ["QD", "BID", "TID", "QID", "PRN"]
ROUTES = ["oral", "iv", "sc", "inhaled"]
ALLERGENS = ["penicillin", "sulfonamides", "aspirin", "latex", "peanut", "iodine"]
REACTIONS = ["rash", "urticaria", "anaphylaxis", "angioedema", "nausea"]
SEVERITIES = ["mild", "moderate", "severe"]

# Difficulty distributions of two hospitals (site B writes "harder" notes).
SITES = {"A": (2.0, 5.0), "B": (5.0, 2.0)}


def _reference(rng) -> ET.Element:
    root = ET.Element("ClinicalDocument")
    meds = ET.SubElement(root, "section", {"code": "medications"})
    for drug in rng.choice(DRUGS, size=rng.integers(1, 7), replace=False):
        m = ET.SubElement(meds, "medication", {"code": str(drug)})
        ET.SubElement(m, "dose", {"value": str(rng.choice(DOSES)), "unit": "mg"})
        ET.SubElement(m, "frequency", {"value": str(rng.choice(FREQS))})
        ET.SubElement(m, "route", {"value": str(rng.choice(ROUTES))})
    alls = ET.SubElement(root, "section", {"code": "allergies"})
    for a in rng.choice(ALLERGENS, size=rng.integers(0, 4), replace=False):
        el = ET.SubElement(alls, "allergy", {"code": str(a)})
        ET.SubElement(el, "reaction", {"value": str(rng.choice(REACTIONS))})
        ET.SubElement(el, "severity", {"value": str(rng.choice(SEVERITIES))})
    return root


_PROP_VALUES = {"dose": DOSES, "frequency": FREQS, "route": ROUTES,
                "reaction": REACTIONS, "severity": SEVERITIES}


def _corrupt(ref: ET.Element, d: float, rng, p_ent=0.10, p_prop=0.07,
             p_hall=0.15, p_omit=0.05) -> ET.Element:
    gen = copy.deepcopy(ref)
    k = 0.5 + d
    for sec in gen.findall("section"):
        pool = DRUGS if sec.attrib["code"] == "medications" else ALLERGENS
        for entry in list(sec):
            if rng.random() < p_omit * k:
                sec.remove(entry)
                continue
            if rng.random() < p_ent * k:
                others = [x for x in pool if x != entry.attrib["code"]]
                entry.attrib["code"] = str(rng.choice(others))
            for prop in entry:
                if rng.random() < p_prop * k:
                    vals = [v for v in _PROP_VALUES[prop.tag] if v != prop.attrib["value"]]
                    prop.attrib["value"] = str(rng.choice(vals))
        if rng.random() < p_hall * k:
            if sec.attrib["code"] == "medications":
                m = ET.SubElement(sec, "medication", {"code": str(rng.choice(DRUGS))})
                ET.SubElement(m, "dose", {"value": str(rng.choice(DOSES)), "unit": "mg"})
                ET.SubElement(m, "frequency", {"value": str(rng.choice(FREQS))})
                ET.SubElement(m, "route", {"value": str(rng.choice(ROUTES))})
            else:
                a = ET.SubElement(sec, "allergy", {"code": str(rng.choice(ALLERGENS))})
                ET.SubElement(a, "reaction", {"value": str(rng.choice(REACTIONS))})
                ET.SubElement(a, "severity", {"value": str(rng.choice(SEVERITIES))})
    return gen


def _scores(e: np.ndarray, d: float, rng, mu1=1.8, mu0=-0.6, sigma=1.1, gamma=1.0):
    """Imperfect confidence: right nodes score higher, but distributions overlap."""
    logit = np.where(e > 0, mu1, mu0) + sigma * rng.standard_normal(e.shape) - gamma * d
    return 1.0 / (1.0 + np.exp(-logit))


def simulate_corpus(n: int, seed: int = 0, site: str = "A", gamma: float = 1.0) -> list:
    """gamma: how much confidence drops on hard notes. gamma = 0 models an
    overconfident LLM whose scores ignore difficulty (the hard case for shift)."""
    rng = np.random.default_rng(seed)
    a, b = SITES[site]
    records = []
    for _ in range(n):
        d = float(rng.beta(a, b))
        ref = _reference(rng)
        gen = _corrupt(ref, d, rng)
        g, r = FlatTree.from_element(gen), FlatTree.from_element(ref)
        rec = make_record(g, r, np.ones(len(g)))          # labels first
        s = _scores(rec["e"], d, rng, gamma=gamma)
        rec = make_record(g, r, s)
        rec["d"] = d
        rec["gen_tree"] = g
        records.append(rec)
    return records


def density_ratio(d: np.ndarray, source: str = "A", target: str = "B") -> np.ndarray:
    """Exact rho(d) = q(d) / p(d) for the synthetic sites."""
    return beta_dist.pdf(d, *SITES[target]) / beta_dist.pdf(d, *SITES[source])
