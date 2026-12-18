"""LLM generation of CDA-lite XML and node-level confidence signals (Section 8).

Works with any OpenAI-compatible endpoint serving an open model locally,
e.g. Ollama (http://localhost:11434/v1) or vLLM (http://localhost:8000/v1).
Not exercised by the synthetic experiment; use it on real notes.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np
import requests

from .align import align
from .tree import FlatTree

SYSTEM_PROMPT = """You convert clinical notes into CDA-lite XML.
Output ONLY one XML document, no comments, following exactly this structure:

<ClinicalDocument>
  <section code="medications">
    <medication code="DRUG NAME, lowercase generic, as written in the note">
      <dose value="NUMBER" unit="mg|mcg|ml|mg/ml|unt|%"/>
      <frequency value="QD|BID|TID|QID|PRN"/>
      <route value="oral|sublingual|injection|inhaled|topical|transdermal|nasal|ophthalmic|mucosal|vaginal|rectal|intrauterine|implant"/>
    </medication>
  </section>
  <section code="allergies">
    <allergy code="ALLERGEN, lowercase">
      <reaction value="REACTION"/>
      <severity value="mild|moderate|severe"/>
    </allergy>
  </section>
</ClinicalDocument>

Rules: include only CURRENT medications (not discontinued ones) and allergies
stated in the note; omit an optional element when the note does not state it;
never invent medications or allergies. If there are no allergies, leave the
allergies section empty."""


def call_llm(note: str, base_url: str, model: str, temperature: float = 0.0,
             api_key: str = "none", timeout: int = 120) -> str:
    r = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "temperature": temperature,
              "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user", "content": note}]},
        timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def extract_xml(text: str) -> FlatTree | None:
    m = re.search(r"<ClinicalDocument>.*</ClinicalDocument>", text, flags=re.S)
    if not m:
        return None
    try:
        return FlatTree.from_element(ET.fromstring(m.group(0)))
    except ET.ParseError:
        return None


# ------------------------------------------------------------ node signals
def self_consistency(main: FlatTree, samples: list) -> np.ndarray:
    """Share of sampled outputs in which each node of `main` is reproduced."""
    agree = np.zeros(len(main))
    valid = [s for s in samples if s is not None]
    for smp in valid:
        e, _ = align(main, smp)
        agree += main.path_prod(e)
    return agree / max(1, len(valid))


def terminology_check(main: FlatTree, vocab: dict) -> np.ndarray:
    """1 if a coded entry uses a known term. vocab: {"medication": set(...), ...}"""
    out = np.ones(len(main))
    for i, el in enumerate(main.elements):
        if el.tag in vocab:
            out[i] = float(el.attrib.get("code", "").lower() in vocab[el.tag])
    return out


def grounding(main: FlatTree, note: str) -> np.ndarray:
    """1 if every attribute value of the node appears in the note (lexical)."""
    low = note.lower()
    out = np.ones(len(main))
    for i, el in enumerate(main.elements):
        vals = [v for k, v in el.attrib.items() if k in ("code", "value")]
        if vals:
            out[i] = float(all(v.lower() in low for v in vals))
    return out


def token_offsets(piece_lens: list) -> np.ndarray:
    """Character start offset of every generated token."""
    return np.concatenate([[0], np.cumsum(piece_lens)[:-1]]).astype(int) if piece_lens else np.zeros(0, int)


def logprob_features(tree: FlatTree, text: str, piece_lens: list, logprobs: list,
                     missing: float = -1.0) -> np.ndarray:
    """Continuous confidence from the extractor's own token log-probabilities.

    For every node carrying a code or value, find that attribute in the generated
    text (in document order) and return the mean and the minimum log-probability
    of the tokens that spell it. Nodes without such an attribute, or not found,
    get `missing`. Output: (nodes x 2).
    """
    out = np.full((len(tree), 2), missing, dtype=float)
    if not logprobs:
        return out
    from xml.sax.saxutils import escape
    starts = token_offsets(piece_lens)
    ends = starts + np.asarray(piece_lens)
    lp = np.asarray(logprobs, dtype=float)
    cursor = text.find("<ClinicalDocument")
    cursor = max(cursor, 0)
    for i, el in enumerate(tree.elements):
        key = "code" if "code" in el.attrib else ("value" if "value" in el.attrib else None)
        if key is None:
            continue
        val = el.attrib[key]
        pos, span = -1, 0
        for cand in (val, escape(val, {"'": "&apos;", '"': "&quot;"})):
            pat = f'{key}="{cand}"'
            pos = text.find(pat, cursor)
            if pos >= 0:
                a = pos + len(key) + 2
                pos, span = a, len(cand)
                break
        if pos < 0:
            continue
        cursor = pos + span
        b = pos + max(span, 1)
        tok = (starts < b) & (ends > pos)
        if tok.any():
            out[i] = [lp[tok].mean(), lp[tok].min()]
    return out


def node_features(main: FlatTree, samples: list, note: str, vocab: dict) -> np.ndarray:
    """Feature matrix (nodes x 3) fed to the score aggregator."""
    return np.column_stack([self_consistency(main, samples),
                            terminology_check(main, vocab),
                            grounding(main, note)])


def fit_aggregator(X: np.ndarray, e: np.ndarray):
    """Logistic regression s(v) = P(e(v) = 1 | features), fitted on the SCORE split only."""
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=1000).fit(X, e.astype(int))
