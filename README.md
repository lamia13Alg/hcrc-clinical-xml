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
| `results/with_terminology_signal/` | Earlier results that used the terminology signal, kept for Section 4.6 only |
| `figures/` | Figure 1 and the script that draws it |
| `scripts/` | The analyses of Section 4.7 (release rules, critical errors, omissions, traps, two-sided calibration) |
| `tests/` | Unit tests for the package |

## Reproducing the results

The experiments were run on Kaggle (notebooks 1 and 2 on 2 × NVIDIA T4 GPUs, notebook 3 on CPU).

1. **Notebook 1, `1_patients_and_notes.ipynb`** (GPU). Generates 800 Synthea patients (master-branch jar, December 2026), builds the reference trees and trap medications, and writes the notes with Phi-4-mini-instruct. Outputs: `cohort_v6.json`, `notes_v6.json`, `audit_sample_v6.csv`.
2. **Notebook 2, `2_extraction.ipynb`** (GPU), run once per extractor by changing `EXTRACTOR_ID` in the parameters cell: `Qwen/Qwen2.5-7B-Instruct` (about 4 h 20 min) and `ibm-granite/granite-3.3-8b-instruct` (about 5 h 40 min). Output: one extraction file per model.
3. **Notebook 3, `3_analysis.ipynb`** (CPU). Add the outputs of notebooks 1 and 2 as inputs, then add the cells of `notebooks/extra_cells/`:
   - `0_no_terminology_cell.py` directly **below the first code cell**. It disables the terminology signal, which used names from the reference records. Every number in the paper comes from runs with this cell.
   - `1_clean_subset_cell.py`, `2_revision_cell.py` and `3_revision2_cell.py` at the end, in this order.

   Then Run All (about 1 h on a two-core CPU; set `OMP_NUM_THREADS=1` if two runs share the machine). Outputs: `final_results_v6.json`, `clean_subset_results_v6.json`, `revision_results_v6.json`, `revision2_results_v6.json`.

4. **Section 4.7** (CPU, about 10 minutes): with the four benchmark files in `data/benchmark/`, run `python scripts/revision3_analysis.py` and then `python scripts/traps_and_two_sided.py` from the repository root. They write `revision3_results_v6.json`, `split_manifest.csv` and `traps_two_sided_results_v6.json` to `results/leak_free/`.

Every analysis uses a grid of 1,001 thresholds (`hcrc.calibrate.default_grid`).

Model checkpoints were downloaded from Hugging Face at run time; their revision hashes were not recorded. Seeds are fixed in the notebooks (`SEED = 42` for the main analysis, 2026 and 2027 for the revision cells).

## Where each result in the paper comes from

| Paper | File | Key |
| --- | --- | --- |
| Figure 1, Table 1, Table 2, Theorem 2, Corollary 1, weight sensitivity | `results/leak_free/final_results_v6.json` | `theorem1`, `orphans_flat`, `paired`, `paired_usable`, `theorem2`, `corollary1`, `sensitivity` |
| Table 3, by-style shares, gradient boosting, stronger shift and clip bounds | `results/leak_free/revision_results_v6.json` | `summary`, `shift` |
| Table 4, ablation, omissions, oracle weights, calibration size, review load, alignment cost, frequency excluded | `results/leak_free/revision2_results_v6.json` | `comparators`, `ablation`, `omissions`, `shift_oracle`, `calibration_size`, `review_load`, `alignment`, `frequency_excluded` |
| Table 5 | `results/leak_free/final_results_v6.json` | `proposition3` |
| Table 6 and Section 4.7 (critical errors, risk per split, δ = 0.05, omissions by type, grid size) | `results/leak_free/revision3_results_v6.json` | `factorial`, `critical_loss_control`, `risk_distribution_pathmin_logistic`, `theorem2_delta`, `omissions_by_type`, `grid_size` |
| Trap medications and two-sided calibration (Section 4.7) | `results/leak_free/traps_two_sided_results_v6.json` | `traps_released_at_alpha`, `two_sided` |
| Membership of the 100 shared splits of Section 4.7 | `results/leak_free/split_manifest.csv` | one row per split, document and partition |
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
