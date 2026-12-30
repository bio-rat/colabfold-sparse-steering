# Unified `Steer v2-Final` Benchmarks (Suites A–D, 6-Model Transfer & v1→v2 Ablations)

All metrics below are verified directly against [`../data/unified_v2final_results.json`](../data/unified_v2final_results.json), [`../data/smoke_gate_scores.json`](../data/smoke_gate_scores.json), and [`../data/stage14_v2_scores.json`](../data/stage14_v2_scores.json).

- **Wrapper & Modes**: [`../code/steer_af3.py`](../code/steer_af3.py) (standard plug-and-play modes, zero per-target hacks, 100% blind `M1`/`B5` medoid clustering).
- **Sampling**: Matched seeds `s50..s55` (`6` seeds × `5` diffusion samples = `30` models per arm).
- **Scorer Verification**: Exact Kabsch alignment (`P @ R + t`), homomer-aware subunit matching, and official PoseBusters (`0.6.5` in the unified rerun; `0.7.1` in the smoke gate). Setting `--dial 0.0` produces **SHA-256 bit-exact parity** (`5/5` identical CIFs on `3PXQ` `s50`) against stock unmodified inference.

---

## 1. Suite A — Conformational Ensembles (Full MSA, Zero Subsampling)

| Target | Arm | Min RMSD_A (Å) | Min RMSD_B (Å) | `TM_ens` | DualMin TM | Mean pLDDT | `<3 Å` (A/B) | Both `<3 Å` | 0-Cα-Clash% |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `serca` | `unsteered` | 7.35 | 6.89 | 0.737 | 0.728 | 85.1 | 0/0 | no | 100.0% |
| `serca` | `conf_d050` | 7.00 | 6.12 | 0.767 | 0.747 | 84.9 | 0/0 | no | 100.0% |
| `serca` | `conf_d085` | 7.84 | 5.65 | 0.759 | 0.712 | 84.6 | 0/0 | no | 100.0% |
| `serca` | `thr50` | 6.88 | 5.28 | 0.785 | 0.748 | 85.3 | 0/0 | no | 100.0% |
| `serca` | `thr75` | 7.25 | 6.24 | 0.756 | 0.734 | 85.1 | 0/0 | no | 100.0% |
| `adk_4ake_1ake` | `unsteered` | 7.09 | 0.76 | 0.775 | 0.567 | 89.7 | 0/30 | no | 100.0% |
| `adk_4ake_1ake` | `conf_d050` | 6.99 | 0.75 | 0.779 | 0.574 | 89.6 | 0/30 | no | 100.0% |
| `adk_4ake_1ake` | `conf_d085` | 6.87 | 0.75 | 0.784 | 0.585 | 89.6 | 0/30 | no | 100.0% |
| `cam_1cll_1prw` | `unsteered` | 3.63 | 2.02 | 0.753 | 0.655 | 76.6 | 0/2 | no | 100.0% |
| `cam_1cll_1prw` | `conf_d050` | 4.00 | 1.96 | 0.779 | 0.697 | 79.2 | 0/3 | no | 100.0% |
| `cam_1cll_1prw` | `conf_d085` | 4.62 | 1.70 | 0.740 | 0.592 | 80.2 | 0/2 | no | 100.0% |
| `gbp_1ggg_1wdn` | `unsteered` | 4.59 | 0.69 | 0.817 | 0.647 | 93.7 | 0/30 | no | 100.0% |
| `gbp_1ggg_1wdn` | `conf_d050` | 4.58 | 0.68 | 0.818 | 0.648 | 93.9 | 0/30 | no | 100.0% |
| `gbp_1ggg_1wdn` | `conf_d085` | 4.64 | 0.67 | 0.815 | 0.643 | 93.8 | 0/30 | no | 100.0% |
| `rbp_1urp_2dri` | `unsteered` | 3.71 | 0.33 | 0.876 | 0.756 | 95.9 | 0/30 | no | 100.0% |
| `rbp_1urp_2dri` | `conf_d050` | 3.69 | 0.35 | 0.876 | 0.756 | 95.9 | 0/30 | no | 100.0% |
| `rbp_1urp_2dri` | `conf_d085` | 3.68 | 0.33 | 0.877 | 0.757 | 95.9 | 0/30 | no | 100.0% |
| `groel_1sx4_1ss8` | `unsteered` | 10.66 | 4.16 | 0.702 | 0.588 | 93.8 | 0/0 | no | 100.0% |
| `groel_1sx4_1ss8` | `conf_d050` | 10.67 | 4.01 | 0.708 | 0.591 | 93.8 | 0/0 | no | 100.0% |
| `groel_1sx4_1ss8` | `conf_d085` | 10.71 | 4.07 | 0.705 | 0.588 | 93.8 | 0/0 | no | 100.0% |
| `abl1_2gqg_1iep` | `unsteered` | 1.14 | 3.56 | 0.943 | 0.913 | 90.6 | 29/0 | no | 100.0% |
| `abl1_2gqg_1iep` | `conf_d050` | **1.11** | **1.72** | **0.963** | **0.953** | 90.7 | **28/1** | **YES** | 100.0% |
| `abl1_2gqg_1iep` | `conf_d085` | 1.14 | 3.69 | 0.941 | 0.910 | 90.8 | 29/0 | no | 100.0% |

*(Note: `serca` `thr75` above evaluates the `s50..s55` `N=30` unified rerun, where `min RMSD_B = 6.24 Å`; the `3.32 Å` E2 pose reported for `c358_live` in [`02_SERCA_MECHANISM_AND_CONTROLS.md`](02_SERCA_MECHANISM_AND_CONTROLS.md) comes from the 12-seed `s50..s61` `N=60` replication.)*

---

## 2. Suite B — Core Small-Molecule, Cryptic, Post-Cutoff & 6-Model Transfer

### B.1 — 12 Core Small-Molecule, Cryptic & Post-Cutoff Targets

| Target | Arm | M1 (Blind, Å) | B5 (Blind, Å) | B30 (Å) | `<2 Å` | Clean `<2 Å` | Clash% | PoseBusters M1 |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| `2BXE` | `unsteered` | 2.026 | 1.068 | 0.55 | 24/30 | 21/30 | 13.3% | N/A |
| `2BXE` | `auto_d050` | **1.068** | 1.068 | 0.81 | 16/30 | 14/30 | 6.7% | N/A |
| `2BXE` | `pocket_r2_d050` | 28.403 | 1.719 | 0.81 | 13/30 | 13/30 | **0.0%** | N/A |
| `2BXG` | `unsteered` | 1.524 | 1.085 | 0.70 | 30/30 | 30/30 | 0.0% | 22/22 |
| `2BXG` | `auto_d050` | 1.504 | 1.504 | 0.70 | 25/30 | 25/30 | 0.0% | 22/22 |
| `2BXG` | `pocket_r2_d050` | 1.729 | 1.729 | 0.87 | 21/30 | 21/30 | 0.0% | 22/22 |
| `1PZO` | `unsteered` | 7.871 | 5.332 | 5.33 | 0/30 | 0/30 | 0.0% | N/A |
| `1PZO` | `auto_d050` | 7.871 | 5.714 | **2.36** | 0/30 | 0/30 | 0.0% | N/A |
| `1PZO` | `pocket_r2_d050` | 9.828 | **4.256** | 2.46 | 0/30 | 0/30 | 0.0% | N/A |
| `3PXQ` | `unsteered` | 1.971 | 1.971 | 1.30 | 14/30 | 14/30 | 0.0% | 22/22 |
| `3PXQ` | `auto_d050` | 2.097 | 2.097 | **1.10** | **16/30** | **16/30** | 0.0% | 22/22 |
| `3PXQ` | `pocket_r2_d050` | 2.151 | 2.151 | 1.49 | 8/30 | 8/30 | 0.0% | 22/22 |
| `4W57` | `unsteered` | 0.335 | 0.314 | 0.12 | 30/30 | 30/30 | 0.0% | N/A |
| `4W57` | `auto_d050` | 0.314 | 0.314 | 0.14 | 30/30 | 30/30 | 0.0% | N/A |
| `4W57` | `pocket_r2_d050` | **0.258** | **0.258** | **0.10** | 28/30 | 28/30 | 0.0% | N/A |
| `1VRT` | `unsteered` | 9.940 | 4.378 | 4.38 | 0/30 | 0/30 | 76.7% | 20/22 |
| `1VRT` | `auto_d050` | **7.955** | **3.291** | **1.81** | **1/30** | **1/30** | 33.3% | 20/22 |
| `1VRT` | `pocket_r2_d050` | 8.430 | 6.536 | 4.30 | 0/30 | 0/30 | **0.0%** | 19/22 |
| `1S9D` | `unsteered` | 10.932 | 1.015 | 0.76 | 8/30 | 4/30 | 63.3% | 21/22 |
| `1S9D` | `auto_d050` | 10.932 | 1.015 | 1.01 | 7/30 | 5/30 | 16.7% | 21/22 |
| `1S9D` | `pocket_r2_d050` | **1.086** | 1.086 | 1.07 | **10/30** | **10/30** | **0.0%** | 21/22 |
| `8TK3` | `unsteered` | 16.880 | 13.882 | 13.88 | 0/30 | 0/30 | 3.3% | N/A |
| `8TK3` | `auto_d050` | 28.773 | **1.525** | **0.88** | **6/30** | **6/30** | 3.3% | N/A |
| `8TK3` | `pocket_r2_d050` | 28.449 | 1.800 | 0.96 | **8/30** | **8/30** | **0.0%** | N/A |
| `9PRE` | `unsteered` | 11.728 | 11.595 | 11.60 | 0/30 | 0/30 | 0.0% | N/A |
| `9PRE` | `auto_d050` | 11.728 | 11.728 | 10.96 | 0/30 | 0/30 | 0.0% | N/A |
| `9PRE` | `pocket_r2_d050` | **8.338** | **4.130** | **4.13** | 0/30 | 0/30 | 0.0% | N/A |
| `9MJU` | `unsteered` | 5.657 | 5.645 | 5.27 | 0/30 | 0/30 | 0.0% | 22/22 |
| `9MJU` | `auto_d050` | 6.159 | 5.910 | 5.91 | 0/30 | 0/30 | 0.0% | 22/22 |
| `9MJU` | `pocket_r2_d050` | 5.715 | 5.715 | 5.70 | 0/30 | 0/30 | 3.3% | 22/22 |
| `9RED` | `unsteered` | 7.613 | 4.047 | 4.05 | 0/30 | 0/30 | 3.3% | 21/22 |
| `9RED` | `auto_d050` | **5.657** | 4.373 | **2.92** | 0/30 | 0/30 | 3.3% | 21/22 |
| `9RED` | `pocket_r2_d050` | 7.985 | 4.195 | 3.70 | 0/30 | 0/30 | **0.0%** | **22/22** |
| `9BT4` | `unsteered` | 1.378 | 0.776 | 0.48 | 30/30 | 30/30 | 0.0% | 22/22 |
| `9BT4` | `auto_d050` | 1.378 | 1.028 | 0.58 | 30/30 | 30/30 | 0.0% | 22/22 |
| `9BT4` | `pocket_r2_d050` | 1.373 | 1.045 | 0.58 | 30/30 | 30/30 | 0.0% | 22/22 |

### B.2 — 6-Model Cross-Architecture Zero-Drift Safety (`9BT4` & `2BXG`)

This panel tests **cross-architecture zero-drift safety**: on rigid `9BT4`, unsteered models are already `30/30` clean `<2 Å`, and `Steer v2-Final` (`auto d=0.5`) preserves `30/30` (`0%` clash) across all 6 checkpoints — eliminating v1's cross-model collapse (`rosettafold3` drifted to `0/30` in `stage14_v2_scores.json`). On `2BXG`, `Steer v2-Final` preserves `25–30/30` clean `<2 Å` across all 6 architectures and sharpens Boltz-2 `M1` (`1.692 → 1.040 Å`, `23→26/30` clean `<2 Å`).

| Target | Checkpoint | Unsteered M1 / B30 (`Clean <2 Å`, `Clash%`) | `Steer v2-Final auto d=0.5` M1 / B30 (`Clean <2 Å`, `Clash%`) |
| :--- | :--- | :---: | :---: |
| `9BT4` | `openbind0` | 1.378 / 0.483 (`30/30`, `0.0%`) | 1.378 / 0.583 (`30/30`, `0.0%`) |
| `9BT4` | `boltz2` | 1.281 / 1.077 (`30/30`, `0.0%`) | 1.557 / 0.818 (`30/30`, `0.0%`) |
| `9BT4` | `rosettafold3` | 0.564 / 0.488 (`30/30`, `0.0%`) | 0.977 / 0.480 (`30/30`, `0.0%`) |
| `9BT4` | `chai1` | 0.954 / 0.781 (`30/30`, `0.0%`) | 0.954 / 0.781 (`30/30`, `0.0%`) |
| `9BT4` | `protenix2` | 1.247 / 0.776 (`30/30`, `0.0%`) | 1.247 / 0.776 (`30/30`, `0.0%`) |
| `9BT4` | `intellifold2` | 1.238 / 0.584 (`30/30`, `0.0%`) | 0.919 / 0.594 (`30/30`, `0.0%`) |
| `2BXG` | `openbind0` | 1.524 / 0.697 (`30/30`, `0.0%`) | 1.504 / 0.699 (`25/30`, `0.0%`) |
| `2BXG` | `boltz2` | 1.692 / 0.998 (`23/30`, `3.3%`) | **1.040** / 0.939 (`26/30`, `0.0%`) |
| `2BXG` | `rosettafold3` | 1.392 / 0.848 (`29/30`, `0.0%`) | 1.392 / 0.848 (`30/30`, `0.0%`) |
| `2BXG` | `chai1` | 1.281 / 0.789 (`29/30`, `0.0%`) | 1.405 / 0.772 (`26/30`, `0.0%`) |
| `2BXG` | `protenix2` | 1.266 / 1.257 (`24/30`, `3.3%`) | 1.284 / 0.947 (`25/30`, `3.3%`) |
| `2BXG` | `intellifold2` | 1.488 / 0.673 (`30/30`, `0.0%`) | 1.665 / 0.819 (`25/30`, `0.0%`) |

*(Rigid single-site false-positive controls — `0/8` FP, `AUROC = 1.000` — are detailed in [`05_HONEST_LIMITATIONS_AND_CONTROLS.md`](05_HONEST_LIMITATIONS_AND_CONTROLS.md).)*

---

## 3. Suite C — Multi-Ligand, Competition, Ab–Ag & KRAS pMHC

### C.1 — Multi-Ligand & Competition

| Target | Arm | M1 (Å) | B5 (Å) | B30 (max s1, s2, Å) | `<2 Å` | Clash% |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: |
| `36JV` | `unsteered` | 2.636 | 2.384 | 1.94 | 1/30 | 10.0% |
| `36JV` | `auto_d050` | **2.392** | 2.305 | **1.40** | **2/30** | 3.3% |
| `36JV` | `multiligand_d050` | 2.738 | **2.302** | 1.89 | 2/30 | **0.0%** |
| `2V0M` | `unsteered` | 4.981 | 3.609 | 2.76 | 0/30 | 26.7% |
| `2V0M` | `auto_d050` | 4.435 | **3.382** | 2.85 | 0/30 | 13.3% |
| `2V0M` | `multiligand_d050` | **4.212** | 4.212 | 3.22 | 0/30 | **3.3%** |
| `9ZL6` | `unsteered` | 9.252 | 6.868 | 5.99 | 0/30 | 63.3% |
| `9ZL6` | `auto_d050` | 8.486 | 7.000 | 6.60 | 0/30 | 26.7% |
| `9ZL6` | `multiligand_d050` | **8.309** | **5.434** | **5.43** | 0/30 | **10.0%** |
| `3K8S` | `unsteered` | 1.659 | 1.659 | 1.51 | 4/30 | 33.3% |
| `3K8S` | `auto_d050` | 7.299 | **1.541** | 1.23 | 3/30 | 16.7% |
| `3K8S` | `multiligand_d050` | 7.931 | 7.278 | **1.22** | 2/30 | **13.3%** |
| `7N9G` | `unsteered` | 11.653 | 3.038 | 2.69 | 0/30 | 3.3% |
| `7N9G` | `auto_d050` | 12.001 | 12.001 | 10.01 | 0/30 | 0.0% |
| `7N9G` | `multiligand_d050` | 25.302 | 20.160 | 10.81 | 0/30 | 0.0% |
| `6LTI_1BYQ` | `unsteered` | 6.588 | 6.088 | 5.84 | 0/30 | 6.7% |
| `6LTI_1BYQ` | `auto_d050` | **6.111** | 6.111 | 5.84 | 0/30 | **0.0%** |
| `6LTI_1BYQ` | `multiligand_d050` | 8.063 | **5.874** | **5.51** | 0/30 | **0.0%** |
| `1U72_2W3M` | `unsteered` | 12.046 | 12.046 | 10.90 | 0/30 | 0.0% |
| `1U72_2W3M` | `auto_d050` | **9.643** | **8.837** | 8.28 | 0/30 | 0.0% |
| `1U72_2W3M` | `multiligand_d050` | 9.920 | 8.883 | **7.76** | 0/30 | 0.0% |

### C.2 — Antibody–Antigen & KRAS pMHC (WT vs G12D)

| Target | Arm | M1 (DockQ or PepRMSD Å) | B5 | B30 |
| :--- | :--- | ---: | ---: | ---: |
| `8be3` (DockQ) | `unsteered` | 0.0090 | 0.0094 | 0.2173 |
| `8be3` (DockQ) | `auto_d050` | 0.0092 | 0.0094 | 0.3952 |
| `8be3` (DockQ) | `interface_d050` | 0.0095 | 0.0106 | **0.6185** |
| `9s9e_1x1` (DockQ) | `unsteered` | 0.8336 | 0.8336 | 0.8411 |
| `9s9e_1x1` (DockQ) | `auto_d050` | 0.8336 | 0.8336 | 0.8411 |
| `9s9e_1x1` (DockQ) | `interface_d050` | **0.8466** | **0.8466** | **0.8466** |
| `9s9e_2x1` (DockQ) | `unsteered` | 0.8069 | 0.8189 | 0.8189 |
| `9s9e_2x1` (DockQ) | `auto_d050` | 0.8069 | 0.8189 | 0.8189 |
| `9s9e_2x1` (DockQ) | `interface_d050` | 0.7840 | **0.8204** | **0.8204** |
| `8up2` (DockQ) | `unsteered` | 0.0192 | 0.0220 | 0.0236 |
| `8up2` (DockQ) | `auto_d050` | 0.0170 | 0.0177 | 0.0310 |
| `8up2` (DockQ) | `interface_d050` | 0.0141 | 0.0209 | 0.0345 |
| `36jm` (DockQ) | `unsteered` | 0.5797 | 0.5936 | 0.6499 |
| `36jm` (DockQ) | `auto_d050` | 0.3749 | **0.6219** | 0.6489 |
| `36jm` (DockQ) | `interface_d050` | 0.4690 | 0.6112 | 0.6381 |
| `tcr7ow6_wt` (PepRMSD) | `unsteered` | 1.837 | 1.689 | 1.264 |
| `tcr7ow6_wt` (PepRMSD) | `auto_d050` | 1.837 | **1.586** | **0.838** |
| `tcr7ow6_wt` (PepRMSD) | `interface_d050` | 1.915 | 1.675 | 1.266 |
| `tcr7ow6_g12d` (PepRMSD) | `unsteered` | 1.882 | 0.299 | 0.299 |
| `tcr7ow6_g12d` (PepRMSD) | `auto_d050` | 1.882 | 0.334 | 0.296 |
| `tcr7ow6_g12d` (PepRMSD) | `interface_d050` | **0.312** | 0.310 | 0.299 |
| `tcr7pb2_wt` (PepRMSD) | `unsteered` | 1.837 | 1.701 | 1.410 |
| `tcr7pb2_wt` (PepRMSD) | `auto_d050` | 2.359 | 1.995 | 1.459 |
| `tcr7pb2_wt` (PepRMSD) | `interface_d050` | 1.869 | 1.842 | **1.353** |
| `tcr7pb2_g12d` (PepRMSD) | `unsteered` | 1.834 | 0.738 | 0.738 |
| `tcr7pb2_g12d` (PepRMSD) | `auto_d050` | **0.966** | 0.781 | **0.643** |
| `tcr7pb2_g12d` (PepRMSD) | `interface_d050` | 1.201 | **0.727** | 0.727 |

---

## 4. Suite D — Generalization & Memorization Rebuttal Panel

| Target | Arm | Key Metric (M1 / B5 / B30 or RMSD_A / RMSD_B) | `<2 Å` or `TM_ens` | Clash% |
| :--- | :--- | :--- | :---: | ---: |
| `8C1E` (Aurora-A T0X) | `unsteered` | M1=22.214 / B5=1.370 / B30=1.37 Å | 2/30 | 3.3% |
| `8C1E` (Aurora-A T0X) | `auto_d050` | M1=22.421 / B5=1.239 / B30=1.15 Å | 2/30 | **0.0%** |
| `8C1E` (Aurora-A T0X) | `pocket_r2_d050` | M1=22.183 / **B5=0.976** / **B30=0.55 Å** | **16/30** | **0.0%** |
| `8C1E_ATP` | `unsteered` | M1=0.607 / B5=0.591 / B30=0.47 Å | 29/30 | 0.0% |
| `8C1E_ATP` | `auto_d050` | M1=1.365 / B5=0.839 / B30=0.54 Å | 20/30 | 0.0% |
| `8C1E_ATP` | `pocket_r2_d050` | M1=2.388 / B5=2.388 / B30=0.57 Å | 17/30 | 0.0% |
| `8TSD` (PI3Kα XUZ) | `unsteered` | M1=24.172 / B5=21.778 / B30=21.78 Å | 0/30 | 73.3% |
| `8TSD` (PI3Kα XUZ) | `auto_d050` | M1=20.166 / B5=17.895 / B30=16.16 Å | 0/30 | 26.7% |
| `8TSD` (PI3Kα XUZ) | `pocket_r2_d050` | M1=21.076 / B5=15.909 / B30=15.79 Å | 0/30 | **3.3%** |
| `8URV` (pro-IL-18) | `unsteered` | minA=20.68 Å / minB=0.93 Å | `TM_ens=0.563` | 0.0% |
| `8URV` (pro-IL-18) | `auto_d050` | minA=20.28 Å / minB=0.94 Å | `TM_ens=0.563` | 0.0% |
| `8JB3` (ISN1) | `unsteered` | M1=0.847 / B5=0.819 / B30=0.41 Å | 27/30 | 3.3% |
| `8JB3` (ISN1) | `auto_d050` | M1=0.847 / B5=0.755 / B30=0.52 Å | 21/30 | **0.0%** |
| `8JB3` (ISN1) | `pocket_r2_d050` | **M1=0.787** / **B5=0.583** / B30=0.51 Å | 15/30 | **0.0%** |
| `8OV7` (c-Met W3W) | `unsteered` | M1=1.742 / B5=1.742 / B30=1.06 Å | 9/30 | 40.0% |
| `8OV7` (c-Met W3W) | `auto_d050` | M1=11.212 / B5=2.526 / B30=1.06 Å | 8/30 | 13.3% |
| `8OV7` (c-Met W3W) | `pocket_r2_d050` | M1=8.695 / B5=8.695 / B30=1.09 Å | 3/30 | **6.7%** |
| `8EXF_MONO` | `unsteered` | minA=15.76 Å / minB=6.36 Å | `TM_ens=0.520` | 0.0% |
| `8EXF_MONO` | `auto_d050` | minA=15.53 Å / minB=6.26 Å | `TM_ens=0.529` | 0.0% |
| `8EXF_COMPLEX` | `unsteered` | DockQ M1=0.0448 / B5=0.0453 / B30=0.0535 | — | — |
| `8EXF_COMPLEX` | `auto_d050` | DockQ M1=0.0309 / B5=0.0425 / B30=0.0425 | — | — |
| `8VL9` (VHL–EloBC–CDO1) | `unsteered` | M1=1.898 / B5=0.997 / B30=1.00 Å | 15/30 | 13.3% |
| `8VL9` (VHL–EloBC–CDO1) | `auto_d050` | **M1=1.136** / **B5=0.740** / **B30=0.57 Å** | **18/30** | **3.3%** |
| `8VL9` (VHL–EloBC–CDO1) | `pocket_r2_d050` | 1.577 / 1.045 / 1.04 Å | 11/30 | **0.0%** |

---

## 5. `Steer v1` → `Steer v2-Final` Clash Annihilation & Chirality Ablations

Replacing flat step-index diffusion cutoffs (`b145`, `σ ≈ 0.22 Å`) with the physical 2-tier `σ` schedule (`mid=8.2 Å` → clean restore at `2.8 Å`), Tweedie `vdW` guidance (`2.35 Å`), top-`4/16` head-cap calibration, and analytical `σ = 4.0 Å` chiral plane reflection eliminates the steric clash wall observed in v1 ([`../data/stage14_v2_scores.json`](../data/stage14_v2_scores.json), [`../data/smoke_gate_scores.json`](../data/smoke_gate_scores.json), [`../data/unified_v2final_results.json`](../data/unified_v2final_results.json)):

| Target | v1 / Unsteered Clash% | `Steer v2-Final` Clash% | PoseBusters / Chirality Verification |
| :--- | ---: | ---: | :--- |
| `36JV` (EGFR) | 56.7% (v1 `surg_aC`) | **0.0%** (`multiligand`) / **3.3%** (`auto`) | `PB(M1) 22/22`, `PB(B30) 22/22` (smoke gate) |
| `3PXQ` (CDK2) | 46.7% (v1 `both145`) | **0.0%** (`auto` & `pocket_r2`) | `PB(M1) 22/22` |
| `9RED` (PKA) | 43.3% (v1 `both145`) | **0.0%** (`pocket_r2`) / **3.3%** (`auto`) | `pocket_r2`: `PB(M1) 22/22, chiral=True`, `PB(B30) 19/22, chiral=False`; `auto`: `PB(M1) 21/22, chiral=True`, `PB(B30) 22/22, chiral=True` (smoke gate `chiral=True` on `M1` & `B30`) |
| `1S9D` (Arf1–Sec7) | 63.3% (`unsteered`) | **0.0%** (`pocket_r2`) / 16.7% (`auto`) | `10/30` clean `<2 Å`, `M1 = 1.086 Å` |
| `8TSD` (PI3Kα) | 73.3% (`unsteered`) | **3.3%** (`pocket_r2`) / 26.7% (`auto`) | `-70 pp` clash reduction |
| `9ZL6` (dual-ligand) | 63.3% (`unsteered`) | **10.0%** (`multiligand`) / 26.7% (`auto`) | `-53 pp` clash reduction |
| `2V0M` (CYP3A4 + HEM) | 26.7% (`unsteered`) | **3.3%** (`multiligand`) / 13.3% (`auto`) | `HEM` auto-protected; Copy 2 `1.18 Å` (smoke gate) |
| `9BT4` (`openbind0` / `boltz2` / `rf3`) | v1 `rf3` drifted to `0/30` | **0.0%** across all 6 models | `30/30 <2 Å`, `PB(M1) 22/22 (chiral=True)` across all arms; `PB(B30) 22/22` (`chiral=False` on `B30` across unsteered & steered) |
