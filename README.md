# Conditional value and evaluation objectives of multimodal protein fitness prediction

Code for the manuscript "Conditional value and evaluation objectives of multimodal protein fitness prediction:
a controlled study in GFP and CreiLOV" (Bioinformatics, Original Paper).

## Repository layout

- `scripts/wp1` — GFP/CreiLOV experiments: 17-column structural builder, 650M+S/T four-configuration runs,
  five-seed and auxiliary-seed checks, sensitivity intervals, LOPO F/A/O/P content identification
  (`run_lopo_faop.py`, Table S30).
- `scripts/wp2` — calibration, coverage-transfer, q-sweep, RMSE normalisation, availability tables,
  n>=30 screening sensitivity (`run_n30_sensitivity.py`).
- `scripts/wp3` — external breadth panel: 12 ProteinGym assays + 6 non-fluorescent multi-mutant assays +
  GB1/P53; five-configuration panel, eight-combination ablation with B-anchored Shapley values, F/A/O/P
  content controls, Q8 (ESM-2 8M masked marginals + 2x64 PCA), external pLDDT, BLAT cross-assay ceiling.
- `scripts/rasp_runner` — Windows-adapted RaSP parsing and inference (OpenMM hydrogens instead of reduce;
  documented deviation). Original RaSP: Blaabjerg et al., eLife 2022 (KULL-Centre/papers,
  2022/ML-ddG-Blaabjerg-et-al, Apache-2.0).
- `scripts/figures` — figure generation (1200 dpi TIFF exports).
- `protocol.json` — frozen feature-group definitions (B/Q8/S/T) for the GFP analyses.
- `evaluation_card_demo.md` — example output of the evaluation-card script.
- `requirements_lpt.txt` / `requirements_rasp.txt` — the two Python environments used
  (main analysis: Python 3.9.25, CatBoost 1.2.10, numpy 2.0.2; RaSP parsing: numpy 1.26.4, OpenMM 8.1.1).

## Data

Source datasets are redistributed per their original licences:
- GFP: Sarkisyan et al. 2016 (Nature); single-background re-analyses: Gonzalez Somermeyer et al. 2022 (eLife).
- CreiLOV and all external DMS assays: ProteinGym v1.3 (Notin et al. 2023; DMS_id list in the manuscript references).
- Structures: PDB and AlphaFold DB entries listed per system in the scripts; GB1 experimental ddG: Nisthal et al. 2019.
- Pretrained weights: ESM-2 8M/650M (Meta), RaSP (KULL-Centre), downloaded from their official sources.

## Computational requirements

Windows workstation, 1x NVIDIA RTX 4090 24 GB, 64 GB RAM. Observed: GFP/CreiLOV eight-combination CatBoost
fits ~6 h; external parity panel ~22 h (3,420 CatBoost fits + Ridge + Shapley); ESM-2 650M embeddings ~4 h
(~300k sequences); ESM-2 8M masked marginals + Q8 ~1 h; RaSP parsing/inference (21 proteins) ~2 h;
calibration/sensitivity/content controls are CPU-minute scale. Peak GPU memory 7.3 GB; <=32 GB RAM per stage;
~40 GPU-hours total to reproduce.

## Reproduction

1. Create the main environment from `requirements_lpt.txt` (Python 3.9); create `env_rasp` from
   `requirements_rasp.txt` for the RaSP parser.
2. Download the data listed above and set the paths in the scripts (see the `META`, `DMS_DIR`, `ESM_PATH`
   constants).
3. Frozen GFP results (stage25, stage19b corrected-Q table, strong-test predictions) are byte-level
   reproducible through the SHA256 manifests recorded in the release directories under
   `D:/proproject/scripts/gfp_modality_experiments/results/`; the manuscript reports the frozen values and
   the extension scripts reproduce them read-only.

## Citation

DOI (Zenodo) to be inserted upon archival.
