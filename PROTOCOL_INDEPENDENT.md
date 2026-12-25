# Locked protocol: independent benchmark

This file is committed to the public repository **before** the independent notes are
generated. The commit date and the SHA-256 hashes below show that the completeness check,
the scorers and the evaluation were frozen before any independent note existed. No
component listed here may be changed after notebook 4 is run; any deviation will be
reported in the paper as a deviation.

## Why

On the original benchmark, the fixed name list, the cues of the completeness check and
the status features were developed on the same 609 notes that are used for calibration
and test. The independent benchmark tests them on notes they have never seen.

## Data (notebooks 4 and 5)

| Item | Original benchmark | Independent benchmark |
| --- | --- | --- |
| Synthea seed | 42 | 2027 |
| Patients simulated | 1,100 | 900 |
| Note writer | microsoft/Phi-4-mini-instruct | allenai/OLMo-2-1124-7B-Instruct |
| Styles | A or C, at random | A or C, at random |
| Traps | style C only (3 per note) | none or 3 per note, assigned independently of style (factorial) |
| Trap pool | 154 generic drugs of the fixed list | 58 drugs, none in the fixed list |
| Faithfulness check | current medications, doses and traps named; notes naming other listed drugs rejected | current medications, doses and traps named; notes naming other listed drugs **kept** and counted |
| Correction rounds | up to 4 | up to 3 |
| Extractors, prompt, sampling | Qwen2.5-7B-Instruct, granite-3.3-8b-instruct, K = 3, T = 0.7, top-p 0.95 | identical |

## Frozen components

- Completeness check: `revision7_analysis.evidence_flags` with the fixed lists `D3M`
  (211 drug names) and `D3A` (29 allergens), and the cues `_STOP`, `_FAMILY`, `_ALLERGY`
  of `revision5_analysis`.
- Status features: `revision8_analysis.status_features`.
- Scorers: L2-regularised logistic regression (scikit-learn defaults, C = 1,
  standardised features), fitted **once on all documents of the original benchmark**;
  baseline features (columns 0–4, terminology disabled) and status-aware features
  (columns 0–6).
- Threshold grid: 1,001 values plus full review; path-minimum release.
- Levels: alpha = 3%, 5%, 10% for the joint loss; multi-risk with a joint budget of 5%,
  critical omissions 10% and critical errors 5%, 10%, 20%.
- Splits: 100 random calibration/test halves of the independent set, seed 2029.
- Primary outcome: mean realised joint loss L_J at alpha = 5% (target: at most 5%), and
  the released share of correct content. Secondary: reference-normalised loss L_J*,
  critical errors and omissions, detector precision and recall per note and per
  factorial cell, review workload, transfer of thresholds calibrated on the original
  benchmark.

## Evaluation

`python scripts/evaluate_independent.py` (writes `results/independent/independent_results.json`).
All results are reported, whatever they show.

## Hashes of the frozen code (SHA-256)

- `scripts/revision3_analysis.py`: `3d25004e7a69e37a6085fe61c541158322fc1f7a518ded43447578e694f50680`
- `scripts/revision5_analysis.py`: `615bfc21a3dbd6371ce41babcdc8a9b1bccfb8ecc6d8e04235e23f990b214d9a`
- `scripts/revision6_analysis.py`: `ca7f126f761820027828ecb4e54a07231af7b3e6a9370bf33ee6a9426103d9a2`
- `scripts/revision7_analysis.py`: `e7fca4c38a434328b995fe01d10eea34e6c7ba3327bffb3ca55ec659716fa00f`
- `scripts/revision8_analysis.py`: `4e7d961a3fc9f54bd12b625c2cf1fc2860a60728b34dcb4b678a54cc2b6069a8`
- `scripts/evaluate_independent.py`: `569482bbea14a71098ccf817ad120248f21fa94ddd01735b52901544acb26028`
- `hcrc/align.py`: `f33ca30babc7eac757d63bac70af9cc887c0db766e8961d770821accdf536a2b`
- `hcrc/benchmark.py`: `05a55980b581c3b13d8e6d5ea075f01488477d4b7250654472421ea83b37d496`
- `hcrc/calibrate.py`: `93d41528ab0d22e41ce0f381f5ec36fb268e94412b3571cf29f43b42bf090bdc`
- `hcrc/generate.py`: `0bfbe1c400dab6891555c435315785fb0e6768635561215b42595df526afaaa9`
- `hcrc/synthea.py`: `d5799d235c73b0509937e7afbbef9e127a0aee3a959a5f2830151ca3b3741110`
- `hcrc/tree.py`: `b47eabe95695e00d06d32a9d677c6a769af6555bc47e06625b4b43b269bb2295`
- `notebooks/4_independent_patients_and_notes.ipynb`: `0fc15c153eda09e7898d06bb45bbd593c166b326fdddb329fcd17bf3f65261ab`
- `notebooks/5_extraction_independent.ipynb`: `2c8494f58497a671f5ff8e29e3373138a7e1170bc5f1fa7ebda0ada4c21d172e`

Check with `sha256sum <file>` on the files of this commit.
