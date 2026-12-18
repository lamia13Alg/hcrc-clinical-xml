# Benchmark files

Files produced on Kaggle for the paper's run:

| File | Produced by | Entries |
| --- | --- | --- |
| `cohort_v6.json` | notebook 1 | 718 synthetic patients with reference trees and trap medications |
| `notes_v6.json` | notebook 1 | 612 notes written by Phi-4-mini-instruct |
| `extractions_v6_Qwen2.5-7B-Instruct.json` | notebook 2 | 612 extractions |
| `extractions_v6_granite-3.3-8b-instruct.json` | notebook 2 | 612 extractions |

609 of the 612 documents have valid XML for both extractors; these are the documents analysed in the paper.
With these files, notebook 3 reproduces every result without a GPU.
