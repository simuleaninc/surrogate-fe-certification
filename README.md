# Conformal safety factors for machine-learning stress predictions

Code and derived data for the paper:

> B. Öner, H. Beytüt, *Conformal safety factors for machine-learning stress predictions and their dependence on the finite-element mesh* (to be submitted to Reliability Engineering & System Safety).

The repository contains:
- the assessment of the FE labels: an Abaqus re-solve of 20 randomly drawn DeepJEB solver decks, refinement to h/2 and local h/4, the concave angle at each peak, NACA TN-2566 validation models, and far-field peak extraction;
- the surrogates: a point-cloud network, gradient boosting and a linear-regression baseline;
- the conformal analysis: the surrogate safety factor γ_AI per class, label-conditional and design-level rules, and the distribution-shift experiments;
- the derived data and result tables behind the numbers in the paper.

## Layout

| Folder | Contents |
|---|---|
| `fe/` | `fem2inp.py`: OptiStruct deck → Abaqus input (CTETRA10 → C3D10, RBE2/RBE3 → couplings, exact h/2 subdivision; a parent with an inverted child is split along another interior diagonal).<br>`hot_nodes.py`, `fem2inp_l2.py`: choice of the local h/4 zone (share of the far-field peak given as an argument) and the tied h/4 mesh.<br>`odb_peak.py`, `odb_peak2.py`: nodal von Mises peaks per load case, over all nodes and more than 6 mm from the couplings, with location.<br>`at_peak.py`, `growth_at_peak.py`: stress at the h/4 peak location on the dataset and h/2 meshes.<br>`crease_angle.py`: concave angle between the curved surface faces at each peak.<br>`run_*.bat`: drivers. `render_*.py`: Abaqus/CAE scripts of the FE images.<br>`naca_tn2566_*.py`, `fe_sanity_kirsch.py`: validation models. |
| `fe/random_sample/` | Refinement study used in the paper: 20 designs drawn at random (`sample20.json`, with the seed) plus design 10_30. `fem2inp_v6.py` adds every new node on a held or loaded face to its coupling. `run_v6.py` runs the queue, `collect_v6.py` builds the tables, `crease_kink.py` measures the concave angle. |
| `data_prep/` | Dataset download, far-field peaks from the DeepJEB nodal fields, surface point clouds and geometric descriptors. |
| `surrogates/` | `train_surrogates.py` (raw labels), `train_surrogates_v2.py far6` (far-field labels). |
| `analysis/` | `conformal_analysis.py` (main experiments), `extra_analysis.py` (design-level rules, radius sensitivity, geometry shift, class sizes), derived data and results. |
| `figures/` | Scripts of the data plots and of the PowerPoint figure layouts. |

### Derived data (`analysis/`)

| File | Description |
|---|---|
| `field_peaks.csv` | For each DeepJEB design and load case: peak von Mises stress over all nodes (`peak_all`, the dataset label) and over nodes more than 3, 6 and 10 mm from the coupled interface nodes (`peak_far3/6/10`), in MPa. |
| `raw/`, `far6/` | Surrogate predictions (model, seed, set, id, load case, FE label, prediction), descriptors and result summaries for raw and far-field (r > 6 mm) labels. |
| `raw/splits.json` | Design-level train / calibration / test splits. Design 131_561 is left out because its distributed surface mesh could not be read. |
| `random_sample/v6_table.csv`, `growth_v6.csv`, `kink_v6.json` | Peaks of the 20 random designs and of 10_30 on the three meshes, stress at the h/4 peak location, and concave angle at each h/4 peak. Used in the paper. |
| `random_sample/mesh_rule.py`, `.json` | Design-level rule with the mesh factor in the pass threshold. |
| `random_sample/stl_check.py` | Concave edges of the distributed surface files (STL) near each h/4 peak. |
| `random_sample/abaqus_peaks.zip`, `abaqus_at_peak_h2.zip` | Peak files read from the Abaqus results, and stress near the h/4 peak location on the dataset and h/2 meshes. `summary.py` prints the numbers of Section 3.1 from the tables. |
| `checks/` | Fixed calibration/test split, FE counts per surrogate with intervals, exceedance by stress level, lognormal comparison, unseen seed shapes (`checks.py`), and bootstrap intervals of the design-level results (`bootstrap_design.py 1000 120 checks/bootstrap_design.json`). |
| `refinement/refinement_table.csv` | Raw and far-field peaks of 12 designs × 4 load cases on the dataset mesh, at h/2 and at local h/4 with zones at 70% (`far_L2`) and 85% (`far_L2_f085`) of the far-field peak. |
| `refinement/growth_at_peak.csv` | Stress at the h/4 peak location on the three meshes, and the distance to the peak of the coarser meshes. |
| `refinement/crease_angle.json` | Concave angle at each h/4 peak. |
| `refinement/peaks/` | Peak files on the dataset mesh (L0), at h/2 (L1) and at local h/4 (L2, with node, location and zone checks). |
| `gci_table.csv` | Abaqus re-solve against the distributed values. |
| `naca_tn2566_*.json`, `figs/naca_table.csv` | NACA TN-2566 FE results at all mesh levels. |
| `rev/` | Design-level certification (`design_raw.csv.gz`, one row per halving), radius sensitivity, geometry-shift and class-size results. |

### Superseded files

`fe/fem2inp.py`, `fe/fem2inp_l2.py`, `fe/run_*.bat` and `analysis/refinement/` belong to an earlier refinement study of 12 designs. In those models the new nodes that refinement creates on the bolt-hole and pin faces were not added to the couplings, so the peaks at the couplings on the refined meshes are too high. They are kept for the record and are not used in the paper. `fe/random_sample/` replaces them.

## Reproducing

1. **Analysis only (no FE, no GPU).**
   ```
   cd analysis
   python conformal_analysis.py far6   # env: ALLOW=250,350,450,587 ALLOW_SHIFT=350 R=300 RS=200
   python conformal_analysis.py raw    # env: R=300 RS=200
   python extra_analysis.py
   python checks.py
   ```
   Class edges come from the training designs only.
2. **Full pipeline.**
   - Download DeepJEB (Hugging Face `KAIST-SmartDesignLab/DeepJEB`) and SimJEB (Harvard Dataverse doi:10.7910/DVN/XFUWJG) into `data/` with `data_prep/dl.py` and `dl2.py`.
   - Run `data_prep/prep_points.py deepjeb_par` and `simjeb`, then `data_prep/field_peaks.py`.
   - Run `surrogates/train_surrogates.py`, then `train_surrogates_v2.py far6`.
   - The FE scripts need Abaqus 2024 (Standard and CAE). Set the paths at the top of the `.bat` files.

The raw datasets, solver decks, Abaqus input and output files, and trained network weights are not included because of their size and the dataset licenses. They can be regenerated with the scripts.

## Licenses

Code: MIT (`LICENSE`). Derived data: CC BY 4.0, with ODC-By attribution to DeepJEB (`DATA_LICENSE.md`).
