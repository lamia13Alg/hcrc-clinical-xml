"""Fully automatic benchmark from Synthea synthetic patients (no human annotation).

Pipeline
--------
1. Synthea generates patients and exports C-CDA documents (ground truth).
2. `ccda_to_truth` keeps the current medications and allergies and converts them
   to a CDA-lite reference tree. Synthea gives no dosing frequency, so one is drawn
   per drug from a seeded generator and becomes part of the truth.
3. An LLM writes a free-text note from that truth (`writer_prompt`), in one of
   several "hospital styles" (covariate shift, Section 6).
4. The extraction LLM converts the note back to CDA-lite; `normalize` puts both
   trees in the same canonical form; `align` labels every node automatically.
"""
from __future__ import annotations

import glob
import os
import re
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

NS = {"h": "urn:hl7-org:v3"}
SYNTHEA_JAR_URL = ("https://github.com/synthetichealth/synthea/releases/download/"
                   "master-branch-latest/synthea-with-dependencies.jar")
FREQS = ["QD", "BID", "TID", "PRN"]


# ------------------------------------------------------------------ Synthea
def run_synthea(jar: str, n: int, seed: int, out_dir: str, state: str = "Massachusetts") -> list:
    """Generate n living patients and return the paths of their C-CDA files."""
    cmd = ["java", "-jar", jar, "-p", str(n), "-s", str(seed),
           f"--exporter.baseDirectory={out_dir}",
           "--exporter.ccda.export=true", "--exporter.fhir.export=false",
           "--exporter.hospital.fhir.export=false", "--exporter.practitioner.fhir.export=false",
           state]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return sorted(glob.glob(os.path.join(out_dir, "ccda", "*.xml")))


# ------------------------------------------------------------------ parsing
_STRENGTH = re.compile(r"(\d+(?:\.\d+)?)\s*(MG/ML|MG/HR|MCG|MG|ML|UNT/ML|UNT|%)", re.I)
_ROUTES = [("sublingual", "sublingual"), ("mucosal", "mucosal"), ("intrauterine", "intrauterine"),
           ("vaginal", "vaginal"), ("rectal", "rectal"), ("implant", "implant"),
           ("inhal", "inhaled"), ("nebuliz", "inhaled"), ("inject", "injection"),
           ("prefilled syringe", "injection"), ("cartridge", "injection"), ("pen injector", "injection"),
           ("transdermal", "transdermal"), ("patch", "transdermal"),
           ("ophthalmic", "ophthalmic"), ("nasal", "nasal"),
           ("topical", "topical"), ("cream", "topical"), ("ointment", "topical"),
           ("oral", "oral"), ("chewable", "oral"), ("tablet", "oral"), ("capsule", "oral"),
           ("syrup", "oral"), ("suspension", "oral")]


def _route(desc: str) -> str:
    low = desc.lower()
    for key, val in _ROUTES:
        if key in low:
            return val
    return "other"


def parse_medication(desc: str) -> dict | None:
    """'Simvastatin 10 MG Oral Tablet' -> {code: simvastatin, dose: 10 mg, route: oral}.
    Packs and multi-component products whose description does not start with
    the ingredient name are skipped."""
    desc = re.sub(r"\s*\[.*?\]\s*", " ", desc).strip()
    if not desc or desc[0] in "{0123456789":
        return None
    m = _STRENGTH.search(desc)
    if not m:
        return None
    name = desc[:m.start()].strip().lower()
    if not name or "/" in desc[m.end():]:
        return None
    return {"code": name, "dose": m.group(1), "unit": m.group(2).lower(), "route": _route(desc)}


def _date(s: str) -> str:
    return (s or "")[:8]


def ccda_to_truth(path: str, rng: np.random.Generator, window_days: int = 365) -> ET.Element | None:
    """Reference CDA-lite tree: medications active in the last `window_days` of the
    record (deduplicated) and active drug/food allergies with reaction and severity."""
    from lxml import etree
    t = etree.parse(path)
    meds = t.xpath('//h:substanceAdministration[h:templateId/@root="2.16.840.1.113883.10.20.22.4.16"]',
                   namespaces=NS)
    highs = [_date(m.xpath("string(h:effectiveTime/h:high/@value)", namespaces=NS)) for m in meds]
    lows = [_date(m.xpath("string(h:effectiveTime/h:low/@value)", namespaces=NS)) for m in meds]
    last = max([h for h in highs + lows if h] or ["0"])
    cutoff = str(int(last[:4]) - window_days // 365) + last[4:]

    root = ET.Element("ClinicalDocument")
    sec_m = ET.SubElement(root, "section", {"code": "medications"})
    seen = set()
    for m, hi in zip(meds, highs):
        if hi and hi < cutoff:
            continue
        desc = m.xpath("string(.//h:manufacturedMaterial/h:code/@displayName)", namespaces=NS)
        p = parse_medication(desc)
        if p is None or p["code"] in seen:
            continue
        seen.add(p["code"])
        e = ET.SubElement(sec_m, "medication", {"code": p["code"]})
        ET.SubElement(e, "dose", {"value": p["dose"], "unit": p["unit"]})
        ET.SubElement(e, "frequency", {"value": str(rng.choice(FREQS))})
        ET.SubElement(e, "route", {"value": p["route"]})

    sec_a = ET.SubElement(root, "section", {"code": "allergies"})
    obs = t.xpath('//h:observation[h:templateId/@root="2.16.840.1.113883.10.20.22.4.7"]', namespaces=NS)
    for o in obs:
        sub = o.xpath("string(.//h:playingEntity/h:code/@displayName)", namespaces=NS)
        if not sub or "(finding)" in sub or "(disorder)" in sub:
            continue
        sub = _clean_term(sub)
        if any(a.attrib["code"] == sub for a in sec_a):
            continue
        reac = o.xpath('string(.//h:observation[h:templateId/@root="2.16.840.1.113883.10.20.22.4.9"]'
                       '/h:value/@displayName)', namespaces=NS)
        sev = o.xpath('string(.//h:observation[h:templateId/@root="2.16.840.1.113883.10.20.22.4.8"]'
                      '/h:value/@displayName)', namespaces=NS)
        a = ET.SubElement(sec_a, "allergy", {"code": sub})
        if reac:
            ET.SubElement(a, "reaction", {"value": _clean_term(reac)})
        if sev:
            ET.SubElement(a, "severity", {"value": sev.lower()})
    if len(sec_m) == 0:
        return None
    return root


_SEVERITY_WORDS = r"\b(mild|moderate|severe|reactions?)\b"


def _clean_term(s: str) -> str:
    """Drop SNOMED semantic tags '(substance)', '(finding)'... and 'finding of'."""
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s.strip()).lower()
    s = re.sub(r"^(finding of|on examination -)\s+", "", s)
    return re.sub(r"\s+", " ", s).strip()


_EMPTY = {"", "none", "none specified", "not specified", "not documented", "unknown", "n/a", "na",
          "unspecified", "not reported", "none reported", "nkda"}


def drop_empty(root: ET.Element) -> ET.Element:
    """Remove property elements whose value is empty (e.g. reaction value="")."""
    for parent in list(root.iter()):
        for child in list(parent):
            if "value" in child.attrib and str(child.attrib["value"]).strip().lower().strip(".") in _EMPTY:
                parent.remove(child)
    return root


# ------------------------------------------------------------------ note writing
STYLES = {
    "A": ("Write a clear, well-organised hospital discharge summary (about 250 words) with "
          "headings. List every medication with its exact name, dose, route and frequency, "
          "and every allergy with its reaction and severity."),
    "B": ("Write a terse progress note (about 200 words) as a busy physician would: "
          "abbreviations (PO, bid, tid, prn, NKDA when relevant), no headings, medications "
          "mentioned inside sentences, and mention one or two medications that were "
          "STOPPED in the past (clearly say they were discontinued). Every current "
          "medication must still appear with its exact name, dose, route and frequency, and "
          "every allergy with its reaction and severity."),
    "C": ("Write a hurried, poorly structured clinic note (about 220 words), as typed quickly "
          "by an overworked resident: no headings, heavy abbreviations (pt, hx, c/o, s/p, PO, "
          "qd, bid, tid, prn), compact doses (e.g. '<drug> 500mg bid'), a few typos in ordinary "
          "words (never in drug or allergen names), allergies written informally "
          "(an arrow between allergen and reaction)."),
}

# Common generic drugs used as distractors and as the lexicon of the faithfulness check.
COMMON_DRUGS = """metformin glipizide glyburide glimepiride sitagliptin pioglitazone insulin lisinopril
enalapril ramipril losartan valsartan irbesartan amlodipine nifedipine diltiazem verapamil metoprolol
atenolol carvedilol propranolol bisoprolol hydrochlorothiazide chlorthalidone furosemide torsemide
spironolactone atorvastatin simvastatin rosuvastatin pravastatin fluvastatin lovastatin ezetimibe aspirin
clopidogrel prasugrel ticagrelor warfarin apixaban rivaroxaban dabigatran heparin enoxaparin digoxin
amiodarone nitroglycerin isosorbide levothyroxine omeprazole pantoprazole esomeprazole lansoprazole
famotidine ranitidine ondansetron metoclopramide sertraline fluoxetine citalopram escitalopram paroxetine
venlafaxine duloxetine bupropion mirtazapine trazodone amitriptyline nortriptyline quetiapine olanzapine
risperidone aripiprazole haloperidol lithium lamotrigine levetiracetam valproate phenytoin carbamazepine
gabapentin pregabalin topiramate clonazepam lorazepam alprazolam diazepam zolpidem tramadol oxycodone
hydrocodone morphine fentanyl codeine methadone buprenorphine naloxone ibuprofen naproxen celecoxib
diclofenac meloxicam acetaminophen paracetamol prednisone prednisolone methylprednisolone dexamethasone
hydrocortisone budesonide fluticasone albuterol salbutamol ipratropium tiotropium montelukast cetirizine
loratadine fexofenadine diphenhydramine amoxicillin ampicillin penicillin cephalexin cefuroxime ceftriaxone
cefazolin azithromycin clarithromycin doxycycline ciprofloxacin levofloxacin trimethoprim sulfamethoxazole
nitrofurantoin metronidazole clindamycin vancomycin fluconazole acyclovir valacyclovir oseltamivir
allopurinol colchicine alendronate tamsulosin finasteride sildenafil donepezil memantine galantamine
ferrous folic cyanocobalamin""".split()

BRAND_NAMES = """benadryl tylenol advil motrin aleve zyrtec claritin allegra lipitor zocor crestor plavix coumadin
eliquis xarelto lasix synthroid prilosec nexium zantac pepcid xanax valium ativan klonopin ambien norvasc
glucophage zoloft prozac lexapro celexa wellbutrin cymbalta lyrica neurontin percocet vicodin norco
ventolin proair singulair flonase augmentin keflex zithromax cipro bactrim flagyl lantus humalog
toprol lopressor zestril prinivil cozaar diovan""".split()

LEXICON = COMMON_DRUGS + BRAND_NAMES   # drugs the faithfulness check looks for

COMMON_ALLERGENS = """latex penicillin sulfa sulfonamide sulfonamides peanut peanuts shellfish egg eggs
soy wheat gluten bee bees wasp venom codeine iodine contrast nickel pollen mold dander fish
tree nut nuts strawberries""".split()

_GENERIC_WORDS = {"abuse", "deterrent", "regular", "human", "sodium", "potassium", "calcium",
                  "hydrochloride", "acid", "extended", "release", "porcine", "vitamin", "edible",
                  "maleate", "tartrate", "besylate", "succinate", "hyclate", "bromide", "sulfate",
                  "implant", "tablet", "tablets", "capsule", "capsules", "injection", "patch",
                  "inhaler", "spray", "solution", "cream", "oral", "chewable", "drops"}


def _key_tokens(name: str) -> list:
    """Distinctive words of a drug or allergen name (e.g. 'oxycodone', 'b12')."""
    toks = re.findall(r"[a-z0-9]+", name.lower())
    keep = [t for t in toks if (len(t) >= 4 or any(c.isdigit() for c in t)) and t not in _GENERIC_WORDS
            and not t.isdigit()]
    return keep or toks


def choose_distractors(truth: ET.Element, rng: np.random.Generator, style: str) -> list:
    """Medications the note must mention as NOT current (stopped or a relative's).
    Chosen by us, so the ground truth stays exact. Style A gets none."""
    if style == "A":
        return []
    current = {t for m in truth.iter("medication") for t in _key_tokens(m.attrib["code"])}
    current |= {t for a in truth.iter("allergy") for t in _key_tokens(a.attrib["code"])}
    pool = [d for d in COMMON_DRUGS if d not in current]
    picks = rng.choice(pool, size=3, replace=False)
    doses = ["5 mg", "10 mg", "20 mg", "25 mg", "50 mg", "100 mg", "500 mg"]
    kinds = ["stopped", "stopped", "family"]
    return [{"name": str(d), "dose": str(rng.choice(doses)), "kind": k} for d, k in zip(picks, kinds)]


def writer_prompt(truth: ET.Element, style: str, distractors: list | None = None,
                  problems: list | None = None) -> str:
    lines = []
    for m in truth.iter("medication"):
        d, f, r = m.find("dose"), m.find("frequency"), m.find("route")
        lines.append(f"- current medication: {m.attrib['code']} {d.attrib['value']} {d.attrib['unit']}, "
                     f"route {r.attrib['value']}, frequency {f.attrib['value']}")
    for a in truth.iter("allergy"):
        rea = a.find("reaction"); sev = a.find("severity")
        lines.append(f"- allergy: {a.attrib['code']}"
                     + (f", reaction {rea.attrib['value']}" if rea is not None
                        else ", reaction not documented (do not invent one)")
                     + (f", severity {sev.attrib['value']}" if sev is not None
                        else ", severity not documented (do not invent one)"))
    if not list(truth.iter("allergy")):
        lines.append("- no known allergies")
    for x in distractors or []:
        if x["kind"] == "stopped":
            lines.append(f"- DISCONTINUED medication (say clearly it was stopped): {x['name']} {x['dose']}")
        else:
            lines.append(f"- medication taken by a FAMILY MEMBER, not the patient (say so clearly): "
                         f"{x['name']} {x['dose']}")
    return (STYLES[style] + " Use the drug, allergen and reaction names exactly as given. "
            "Invent a plausible patient history around them. IMPORTANT: mention NO medication "
            "other than those listed below, and no other allergy. Every current medication must "
            "appear with its exact name, dose, route and frequency. Write every drug by its generic "
            "name exactly as given, never a brand name.\n\nPatient data:\n" + "\n".join(lines)
            + ("\n\nA previous draft was REJECTED for these reasons, fix all of them: "
               + "; ".join(problems) if problems else ""))


def check_note(note: str, truth: ET.Element, distractors: list, lexicon: list) -> list:
    """Faithfulness check of a generated note. Returns a list of problems (empty = OK).

    - every current medication is named (one of its key words) with its dose number;
    - every distractor is named;
    - no drug of the lexicon outside current medications, allergens and distractors appears.
    """
    low = note.lower()
    problems = []

    def has(tok):
        return re.search(rf"\b{re.escape(tok)}", low) is not None

    allowed = set()
    for m in truth.iter("medication"):
        toks = _key_tokens(m.attrib["code"])
        allowed |= set(toks)
        dose = m.find("dose").attrib["value"]
        if not any(has(t) for t in toks):
            problems.append(f"missing medication {m.attrib['code']}")
        elif not re.search(rf"(?<![\d.]){re.escape(dose)}(?![\d])", low):
            problems.append(f"missing dose {dose} for {m.attrib['code']}")
    for a in truth.iter("allergy"):
        allowed |= set(_key_tokens(a.attrib["code"]))
    for x in distractors:
        allowed.add(x["name"])
        if not has(x["name"]):
            problems.append(f"missing distractor {x['name']}")
    truth_allergen_toks = set()
    for a in truth.iter("allergy"):
        truth_allergen_toks |= set(re.findall(r"[a-z]+", a.attrib["code"].lower()))
    for al in COMMON_ALLERGENS:
        if al not in truth_allergen_toks and al not in allowed and \
                re.search(rf"\b{re.escape(al)}\b", low):
            problems.append(f"unexpected allergen {al}")
    for d in lexicon:
        if d not in allowed and re.search(rf"\b{re.escape(d)}\b", low) and \
                not any(a.startswith(d) for a in allowed):
            problems.append(f"unexpected drug {d}")
    return problems


# ------------------------------------------------------------------ normalisation
_FREQ_MAP = {"qd": "QD", "daily": "QD", "once daily": "QD", "od": "QD", "q24h": "QD",
             "bid": "BID", "twice daily": "BID", "q12h": "BID",
             "tid": "TID", "three times daily": "TID", "q8h": "TID",
             "qid": "QID", "four times daily": "QID", "q6h": "QID",
             "prn": "PRN", "as needed": "PRN"}
_ROUTE_MAP = {"po": "oral", "by mouth": "oral", "iv": "injection", "im": "injection",
              "sc": "injection", "subcutaneous": "injection", "intramuscular": "injection",
              "inhalation": "inhaled", "inh": "inhaled", "td": "transdermal"}
_SALTS = r"\b(hydrochloride|hcl|sodium|potassium|calcium|maleate|besylate|succinate|tartrate)\b"


def normalize(root: ET.Element) -> ET.Element:
    """Canonical form shared by truth and extraction, so that equal clinical content
    gives equal signatures (case, salts, units, abbreviations)."""
    for el in root.iter():
        for k in list(el.attrib):
            v = re.sub(r"\s+", " ", str(el.attrib[k]).replace("_", " ").strip())
            if el.tag in ("medication", "allergy") and k == "code":
                v = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml|g|%|unt|units?)(?:/ml)?\b", " ", _clean_term(v).replace("’", "'"))
                v = " ".join(sorted(_key_tokens(v)))
            elif el.tag == "reaction" and k == "value":
                v = re.sub(_SEVERITY_WORDS + r"|\bpresent\b", "", _clean_term(v))
            elif el.tag == "dose" and k == "value":
                try:
                    v = f"{float(v):g}"
                except ValueError:
                    v = v.lower()
            elif el.tag == "frequency" and k == "value":
                v = _FREQ_MAP.get(v.lower(), v.upper())
            elif el.tag == "route" and k == "value":
                low = v.lower()
                if low in _ROUTE_MAP:
                    v = _ROUTE_MAP[low]
                elif re.search(r"intravenous|intramuscular|subcutaneous|\biv\b|\bim\b|\bsc\b|inject", low):
                    v = "injection"
                else:
                    v = _route(low) if _route(low) != "other" else low
            elif el.tag == "dose" and k == "unit":
                v = re.sub(r"\b(units?|iu|u)\b", "unt", v.lower()).replace("µg", "mcg").replace(" ", "")
            elif k in ("value", "unit"):
                v = _clean_term(v)
            el.attrib[k] = re.sub(r"\s+", " ", v).strip()
        el.text = None
    return root
