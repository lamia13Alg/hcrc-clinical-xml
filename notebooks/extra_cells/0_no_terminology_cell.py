# ===== LEAK-FREE RUN: remove the terminology signal from the node score =====
# Paste this as a NEW cell directly BELOW the first code cell of "HCRC v6 - 3/3"
# (the one that starts with "import glob, os, sys, json ..."), then Run All.
# The terminology check used the list of drug/allergen names found in the Synthea reference
# records, which would not be available in deployment. This cell sets that signal to a
# constant (1.0) for every node, so it carries no information; every later cell (main
# analysis, clean subset, revision cells 1 and 2) then runs on the four leak-free signals.
import numpy as np
import hcrc.benchmark as _HB

if not getattr(_HB, "_NO_TERMINOLOGY", False):
    _build_record_original = _HB.build_record

    def _build_record_no_terminology(*args, **kwargs):
        rec = _build_record_original(*args, **kwargs)
        rec["feats"] = rec["feats"].copy()
        rec["feats"][:, 1] = 1.0          # column 1 = terminology check
        return rec

    _HB.build_record = _build_record_no_terminology
    _HB._NO_TERMINOLOGY = True
print("LEAK-FREE RUN: terminology signal disabled (column 1 set to 1.0 for every node)")
