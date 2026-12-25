# Structure-consistent conformal risk control for LLM-generated clinical XML

Code, prompts, results and audit labels for the manuscript

> Kazi Tani L.F. *Structure-Consistent Conformal Risk Control for Selective Release of LLM-Generated Clinical XML.* Manuscript submitted for publication, 2026.

All patients are synthetic (Synthea). No real patient data are used or included.

## Contents

| Folder | What it holds |
| --- | --- |
| `hcrc/` | Python package: CDA-lite trees, alignment and labels, node scores, conformal risk control, Learn-then-Test, weighted calibration, schema repair, Synthea benchmark builder |
| `notebooks/` | The three Kaggle notebooks used for the paper, run in this order |
| `notebooks/extra_cells/` | Cells added to notebook 3 during revision (see below) |
| `data/audit/` | The 50-note audit sample, its labels, and the 50-node alignment review |
| `data/benchmark/` | Place for the benchmark files produced by notebooks 1 and 2 (see that folder's README) |
| `results/leak_free/` | Result files behind every number in the paper |
| `results/with_terminology_signal/` | Results with the terminology signal, for Section 4.6 only (`final_results_v6.json` on the shared splits; the other files are from version 1.2.0) |
| `figures/` | Figure 1 and the script that draws it |
| `scripts/` | Release rules, critical errors, traps and two-sided calibration (`revision3_analysis.py`, `traps_and_two_sided.py`); completeness check, note-faithful reference, selective risk and label budget (`revision5_analysis.py`); leak-free detectors and full-review fallback (`revision6_analysis.py`); evidence-linked completeness check with a fixed list, joint loss at α = 1–10%, multi-risk budgets and Learn-Select-Test (`revision7_analysis.py`) |
| `annotation_kit/` | Protocol (French) and sheets for a two-clinician annotation of 100 notes (not yet carried out); the answer key is withheld from annotators |
| `tests/` | Unit tests for the package |

## Reproducing the results

The experiments were run on Kaggle (notebooks 1 and 2 on 2 × NVIDIA T4 GPUs, notebook 3 on CPU).

1. **Notebook 1, `1_patients_and_notes.ipynb`** (GPU). Generates 800 Synthea patients (master-branch jar, December 2026), builds the reference trees and trap medications, and writes the notes with Phi-4-mini-instruct. Outputs: `cohort_v6.json`, `notes_v6.json`, `audit_sample_v6.csv`.
2. **Notebook 2, `2_extraction.ipynb`** (GPU), run once per extractor by changing `EXTRACTOR_ID` in the parameters cell: `Qwen/Qwen2.5-7B-Instruct` (about 4 h 20 min) and `ibm-granite/granite-3.3-8b-instruct` (about 5 h 40 min). Output: one extraction file per model.
3. **Notebook 3, `3_analysis.ipynb`** (CPU). Add the outputs of notebooks 1 and 2 as inputs, then add the cells of `notebooks/extra_cells/`:
   - `0_no_terminology_cell.py` directly **below the first code cell**. It disables the terminology signal, which used names from the reference records. Every number in the paper comes from runs with this cell.
   - `1_clean_subset_cell.py`, `2_revision_cell.py` and `3_revision2_cell.py` at the end, in this order.

   Then Run All (about 1 h on a two-core CPU; set `OMP_NUM_THREADS=1` if two runs share the machine). Outputs: `final_results_v6.json`, `clean_subset_results_v6.json`, `revision_results_v6.json`, `revision2_results_v6.json`.

4. **Release rules, critical errors, traps** (CPU, about 10 minutes): with the four benchmark files in `data/benchmark/`, run `python scripts/revision3_analysis.py` and then `python scripts/traps_and_two_sided.py` from the repository root. They write `revision3_results_v6.json`, `split_manifest.csv` and `traps_two_sided_results_v6.json` to `results/leak_free/`.

5. **Omissions, note-faithful reference, selective risk, label budget** (CPU, about 10 minutes): run `python scripts/revision5_analysis.py selective,label_budget revision5_results_v6.json` and `python scripts/revision5_analysis.py completeness,note_faithful revision5b_results_v6.json`. Running the script without arguments does all four parts into `revision5_results_v6.json`.

6. **Leak-free completeness check, full-review fallback, critical omissions** (CPU, about 4 minutes): run `python scripts/revision6_analysis.py`. It writes `revision6_results_v6.json` (vocabulary sensitivity rows of Table E.2).
7. **Evidence-linked completeness check, multi-risk budgets, Learn-Select-Test** (CPU, about 10 minutes): run `OMP_NUM_THREADS=1 python scripts/revision7_analysis.py`. It writes `revision7_results_v6.json` (Table 6, Tables E.2–E.4, Appendix E.5).
8. **Per-note detector statistics** (CPU, under a minute): run `OMP_NUM_THREADS=1 python scripts/revision7_detector_per_note.py`. It writes `revision7_detector_per_note.json` (Appendix E.3, per-note precision and recall with bootstrap intervals).
9. **Status-aware score, reference-normalised loss, review workload** (CPU, about 2 minutes): run `OMP_NUM_THREADS=1 python scripts/revision8_analysis.py`. It writes `revision8_results_v6.json` (Appendix E.6, Table E.6, and the status-aware paragraph of Section 4.8).

### Independent benchmark (locked protocol)

`PROTOCOL_INDEPENDENT.md` fixes, before any independent note exists, the data design (new Synthea seed, a different note writer, factorial style × traps, traps outside the fixed list), the frozen check and scorers, and the outcomes. Run `notebooks/4_independent_patients_and_notes.ipynb`, then `notebooks/5_extraction_independent.ipynb` once per extractor on Kaggle (GPU T4 x2), put the outputs in `data/independent/`, and run `OMP_NUM_THREADS=1 python scripts/evaluate_independent.py`.

Every analysis uses a grid of 1,001 thresholds (`hcrc.calibrate.default_grid`).

Model checkpoints were downloaded from Hugging Face at run time; their revision hashes were not recorded. Every analysis uses one series of 100 random splits drawn with seed 2028 (`SEED`, `R_SEED`, `R2_SEED` in the notebook and cells, `SEED3` in the scripts), so all tables compare methods on the same splits; `results/leak_free/split_manifest.csv` lists them. The shift scenario draws its own hospitals from the same seed. Versions up to 1.2.0 used seeds 42, 2026, 2027 and 2028 for different analyses.

## Where each result in the paper comes from

| Paper | File | Key |
| --- | --- | --- |
| Figure 1, Table 1, Table 2, Theorem 2, Corollary 1, weight sensitivity | `results/leak_free/final_results_v6.json` | `theorem1`, `orphans_flat`, `paired`, `paired_usable`, `theorem2`, `corollary1`, `sensitivity` |
| Table 3, by-style shares, gradient boosting, stronger shift and clip bounds | `results/leak_free/revision_results_v6.json` | `summary`, `shift` |
| Table 4, ablation, omissions, oracle weights, calibration size, review load, alignment cost, frequency excluded | `results/leak_free/revision2_results_v6.json` | `comparators`, `ablation`, `omissions`, `shift_oracle`, `calibration_size`, `review_load`, `alignment`, `frequency_excluded` |
| Table 5 | `results/leak_free/final_results_v6.json` | `proposition3` |
| Table E.1 and Section 4.7 (release rules, critical errors, risk per split, δ = 0.05, omissions by type, grid size) | `results/leak_free/revision3_results_v6.json` | `factorial`, `critical_loss_control`, `risk_distribution_pathmin_logistic`, `theorem2_delta`, `omissions_by_type`, `grid_size` |
| Trap medications and two-sided calibration (Section 4.7, Appendix E.2) | `results/leak_free/traps_two_sided_results_v6.json` | `traps_released_at_alpha`, `two_sided` |
| Completeness check and joint loss (Section 4.8, Table 6, Appendix E.3); note-faithful reference (Section 4.9, Appendix E.4) | `results/leak_free/revision5b_results_v6.json` | `completeness`, `note_faithful` |
| Table 6, Tables E.2–E.4, Appendix E.5 (evidence-linked check, name search, joint loss at α = 1–10%, multi-risk grid, Learn-Select-Test) | `results/leak_free/revision7_results_v6.json` | `evidence-linked, fixed list`, `name, fixed list`, `name, scoring-split vocabulary`, `no check`, `multi_risk`, `learn_select_test` |
| Table E.2, vocabulary sensitivity rows (scoring and calibration records; all records) | `results/leak_free/revision6_results_v6.json` | `G_S \| D2 local`, `G_S \| D1 oracle` |
| Selective risk and label budget (Section 4.9, Appendix E.5) | `results/leak_free/revision5_results_v6.json` | `selective`, `label_budget` |
| Membership of the 100 shared splits | `results/leak_free/split_manifest.csv` | one row per split, document and partition |
| Clean-subset results | `results/leak_free/run_log.txt` | sections "on the CLEAN subset" |
| Audit (Section 3.9) | `data/audit/audit_labels.csv` | `faithful`, `how_checked` |

## Audit labels

`data/audit/audit_labels.csv` gives, for each of the 50 audited notes, whether the note is faithful to its reference record and how this was decided. The 30 notes flagged by at least one automatic pass were checked by hand by the first author; the 20 notes that every automatic pass judged faithful were not read by a human. `alignment_audit_50_nodes_llm_assisted.csv` is the LLM-assisted review of 50 erroneous nodes; it was not checked by a human.

## Requirements

Python 3.10 or later and the packages in `requirements.txt`. Notebooks 1 and 2 also need Java 17 (for Synthea) and a GPU.

## Licence

Code: MIT (`LICENSE`). Data and results: CC BY 4.0 (`LICENSE-DATA`).

## Citation

See `CITATION.cff`. Please cite the archived version by its Zenodo DOI.

### Independent benchmark: data and results (v1.4.1)

`data/independent/` holds the independent cohort, notes, note check and both extractions (outputs of notebooks 4 and 5). `results/independent/independent_results.json` is the primary, locked analysis (`python scripts/evaluate_independent.py`); `results/independent/exploratory_no_extra_mentions.json` is the exploratory analysis of the 568 notes that name no listed drug or allergen absent from the record, run with the same frozen code through a wrapper that only filters documents (see Appendix E.7). The protocol and hashes were written before the notes were generated and deposited publicly in v1.4.0, after generation; `sha256sum` on the listed files reproduces the hashes in `PROTOCOL_INDEPENDENT.md`.
