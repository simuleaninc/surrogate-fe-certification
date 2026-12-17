# How much FE sign-off can a surrogate take over?

Code and derived data for the paper:

> B. Öner, H. Beytüt, *How much finite-element sign-off can a surrogate take over? Conformal certification of stress checks and the credibility of the FE reference labels* (submitted to Reliability Engineering & System Safety).

The repository contains:
- the FE label audit: an Abaqus re-solve of DeepJEB solver decks, an h/2 refinement study, NACA TN-2566 validation models, and far-field peak extraction;
- the two surrogates: a point-cloud network and gradient boosting;
- the conformal certification analysis: the class-conditional safety factor γ_AI, outcome-conditional and design-level rules, and distribution-shift experiments;
- the derived data and result tables that support every number in the paper.

## Layout

| Folder | Contents |
|---|---|
| `fe/` | `fem2inp.py`: OptiStruct deck → Abaqus input converter (CTETRA10→C3D10, RBE2/RBE3 → couplings, exact h/2 subdivision).<br>`odb_peak.py`: per-load-case nodal von Mises peaks (all nodes / far from couplings).<br>`naca_tn2566_*.py`, `fe_sanity_kirsch.py`: Abaqus/CAE validation scripts.<br>`run_refinement_study.bat`: driver for the 12-design h/2 study. |
| `data_prep/` | `dl.py`, `dl2.py`: dataset download.<br>`field_peaks.py`: far-field peaks from the DeepJEB nodal fields.<br>`prep_points.py`: surface point clouds and geometric descriptors. |
| `surrogates/` | `train_surrogates.py` (raw labels), `train_surrogates_v2.py far6` (far-field labels). |
| `analysis/` | `conformal_analysis.py` (main experiments), `extra_analysis.py` (design-level rules, radius sensitivity, geometry shift, class sizes), table and figure scripts. Also the derived data and results. |

### Derived data (`analysis/`)

| File | Description |
|---|---|
| `field_peaks.csv` | For each DeepJEB design and load case: the peak signed von Mises stress over all nodes (`peak_all`, the dataset label) and over nodes more than 3, 6 and 10 mm from the coupled interface nodes (`peak_far3/6/10`), in MPa. |
| `raw/`, `far6/` | Surrogate predictions (`predictions.csv`: model, seed, set, id, load case, FE label, prediction), descriptors and result summaries for raw and far-field (r > 6 mm) labels. |
| `raw/splits.json` | Design-level train / calibration / test splits. |
| `gci_table.csv`, `refinement_peaks_abaqus.json` | Abaqus peaks (all nodes / > 6 mm from couplings) on the original (L0) and h/2 (L1) meshes for 12 designs. The L1 mesh of design 102_249 was rejected by the pre-processor and has no results. |
| `naca_tn2566_*.json`, `figs/naca_table.csv` | NACA TN-2566 FE results at all mesh levels. |
| `rev/` | Design-level certification, radius sensitivity, geometry-shift and class-size results. |

## Reproducing

1. **Analysis only (no FE, no GPU).**
   ```
   cd analysis
   python conformal_analysis.py far6   # env: ALLOW=250,350,450,587 ALLOW_SHIFT=350 R=300 RS=200
   python conformal_analysis.py raw    # env: R=300 RS=200
   python extra_analysis.py
   python make_tables.py
   python make_figs.py far6/results far6 350
   ```
2. **Full pipeline.**
   - Download DeepJEB (Hugging Face `KAIST-SmartDesignLab/DeepJEB`) and SimJEB (Harvard Dataverse doi:10.7910/DVN/XFUWJG) into `data/` with `data_prep/dl.py` and `dl2.py`.
   - Run `data_prep/prep_points.py deepjeb_par` and `simjeb`.
   - Run `data_prep/field_peaks.py`.
   - Run `surrogates/train_surrogates.py`, then `train_surrogates_v2.py far6`.
   - Scripts resolve paths from the environment variable `A5_ROOT`, or from the current directory, which should be the repository root.
   - The FE scripts need Abaqus 2024 (Standard and CAE).

The raw datasets, solver decks, Abaqus input and output files, and trained network weights are not included because of their size and the dataset licenses. They can be regenerated with the scripts.

## Licenses

Code: MIT (`LICENSE`). Derived data: CC BY 4.0, with ODC-By attribution to DeepJEB (`DATA_LICENSE.md`).
