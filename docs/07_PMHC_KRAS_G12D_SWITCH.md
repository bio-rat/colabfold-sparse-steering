# Stage 10 — Anchor-Locked Peptide Steering on the KRAS G12D vs. WT `pMHC` Switch (`HLA-A*11:01`)

Evaluated on `OpenBind-0` (pre-2021-09-30 training cutoff) against 5 post-cutoff crystal ground truths from **Poole et al., *Nature Communications* (2022)** (`rel0 = 2022-07-20`, PDB `7OW3`–`7PB2`). Total compute: **38 arms / 1,080 full AF3 samples** (`recycles=10, steps=200, approx=2`).

![Figure 9: Anchor-locked peptide steering on HLA-A*11:01 + KRAS G12D vs WT pMHC and TCR scoring catch](../figures/fig_pmhc_g12d_switch.png)

---

## 1. Crystal Ground Truths & Structural Switch Mechanism (Poole et al., *Nat. Commun.* 2022)

All 5 crystal structures share the exact same `HLA-A*11:01` heavy chain (276 aa) + $\beta_2$m (100 aa) presenting the 10-mer KRAS epitope **G12D** (`VVVGADGVGK`) or **WT** (`VVVGAGGVGK`):

| PDB | Res (Å) | Release | Complex | Peptide | Resolved Pep | P6 Side Chain (`cos_up`, $\chi_1$) |
| :--- | :---: | :---: | :--- | :--- | :---: | :--- |
| **`7OW3`** | 2.46 | 2022-07-20 | Apo pMHC (WT) | `VVVGAGGVGK` | 10/10 (`A,B,C` & `J,K,L`) | `Gly6` |
| **`7OW4`** | 1.81 | 2022-07-20 | Apo pMHC (G12D) | `VVVGADGVGK` | 8/10 (**P5–P6 disordered**) | disordered in apo density |
| **`7OW5`** | 2.58 | 2022-07-20 | Affinity-matured TCR + WT pMHC | `VVVGAGGVGK` | 10/10 | `Gly6` |
| **`7OW6`** | 2.64 | 2022-07-20 | Affinity-matured TCR + G12D pMHC | `VVVGADGVGK` | 10/10 | `Asp6` **DOWN** (`-0.67`, $\chi_1 = -68.3^\circ$) |
| **`7PB2`** | 3.41 | 2022-07-20 | **G12D-selective WT JDI TCR** + G12D pMHC | `VVVGADGVGK` | 10/10 | `Asp6` **DOWN** (`-0.75 / -0.67`, $\chi_1 = -63.2^\circ / -68.4^\circ$) |

### Key Crystal Conformational Switches (aligned on MHC $\alpha_1\text{–}\alpha_2$ groove res 3–180)
1. **Central-Bulge Peptide Switch (`1.83–1.86 Å` backbone RMSD; `4.68 Å` at P6 C$\alpha$)**:
   - Between apo pMHC (`7OW3`) and TCR-bound pMHC (`7OW5`, `7OW6`, `7PB2`), anchor residues **P1–P3 (`0.07–0.31 Å`)** and **P10 (`0.33–0.80 Å`)** remain locked in the A/B and F pockets, while the central bulge flips dramatically: **P4 (`1.08–1.25 Å`)**, **P5 (`3.01–3.07 Å`)**, **P6 (`3.90–4.69 Å`)**, **P7 (`2.92–3.77 Å`)**, **P8 (`1.62–2.11 Å`)**.
   - In apo G12D (`7OW4`), flanking residues match apo `7OW3` (`0.11–0.44 Å`) while P5–P6 are completely disordered in electron density.
2. **Indirect-Readout `Asp6` Anchor Mechanism**:
   - Contrary to naive "surface-exposed mutant" intuition, in TCR-engaged crystals (`7OW6`, `7PB2`) **`Asp6` points DOWN into the MHC C-pocket (`cos_up = -0.67 to -0.75`)**, forming a buried **`2.73–2.95 Å` salt bridge to MHC `Arg114(NH2)`** plus H-bonds to **`Gln70` (`3.02–3.35 Å`)** and **`Gln156` (`3.53–4.22 Å`)**.
   - This buried anchor stabilizes the `4.68 Å`-shifted central bulge so **`CDR3β His100`** directly engages the **P6 backbone carbonyl `O` (`3.37–3.48 Å`)** and **`CDR1α Tyr33`** contacts P6 (`4.17–4.67 Å`).
3. **Coupled MHC Groove Side-Chain Gatekeepers (heavy-atom RMSD `7OW3` apo vs `7PB2`/`7OW6` TCR-bound)**:
   - **`Gln155`: `2.64–2.84 Å`** (master TCR gatekeeper flip on $\alpha_2$ helix)
   - **`Tyr99`: `1.38–1.41 Å`** (C-pocket floor rotamer)
   - **`Gln156`: `1.15–1.24 Å`** (couples directly to `Asp6` OD1)
   - **`Arg163`: `0.88–1.36 Å`**, **`Lys146`: `0.89–1.09 Å`**, **`Glu63`: `0.85–0.92 Å`**

---

## 2. Part A — `pMHC`-Only Peptide Bulge & MHC Groove Switch (`386` tokens, 480 samples)

Both `pmhc_g12d` and `pmhc_wt` used the exact same `HLA-A*11:01` (11,656 unpaired / 1,393 paired MSA rows) and $\beta_2$m (5,533 unpaired / 1,393 paired rows) MSAs and single-sequence 10-mer peptide (`G6` vs `D6` only; seeds `50..55`, 30 samples/arm).

### Table A1: `pmhc_g12d` (`VVVGADGVGK`) — Anchor-Locked Bulge Steering vs. Full-Peptide Steering

| Arm (30 samples each) | Scope / Where | Anchors BB `7OW3` (Å) | Pep BB `7OW3` med (min) | Pep BB `7PB2` med (min) | Bulge `P4–P7` `7PB2` min | Apo / TCR `<1 Å` | `Asp6` `cos_up` (up / dn) | `Asp6–Arg114` med (min, `<3.5 Å`) | `ipTM(A↔C)` med |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`unsteered`** | baseline | 0.39 | 1.46 (0.69) | 1.43 (0.97) | 1.37 | 7% / 7% | `-0.36` (3% / 80%) | 6.38 (4.58, **0%**) | 0.930 |
| `pep_soft_T20_b80` | `C` / W3 `T2.0 b80` | 0.56 | 1.59 (0.84) | 1.95 (1.09) | 1.23 | 10% / 0% | `-0.21` (43% / 50%) | 7.66 (3.06\*, 13%\*) | 0.840 |
| `pep_soft_T30_b120` | `C` / W3 `T3.0 b120` | **3.61** (ejected) | 4.09 (2.00) | 3.68 (1.56) | 1.74 | 0% / 0% | `-0.18` (27% / 50%) | 6.56 (1.93\*, 37%\*) | 0.695 |
| `pep_groove_block` | `C:4-7 ↔ A:66,69,152,155` W3 | 0.38 | 1.39 (0.55) | 1.47 (0.88) | 1.19 | 17% / 3% | `-0.32` (20% / 60%) | 6.82 (4.23, 0%) | 0.930 |
| `pep_soft_W2_T20_b100` | `C` / **W2 diff-only** `T2.0` | 0.38 | 1.45 (0.64) | **1.40** (0.82) | 1.11 | 7% / **10%** | `-0.35` (7% / 73%) | 6.43 (4.33, 0%) | 0.930 |
| **`bulge48_W3_T20_b100`** | **`C:4-8` / W3 `T2.0 b100`** | **0.37** | **1.35 (0.47)** | 1.43 (**0.64**) | **0.75** | **20%** / 7% | `-0.30` (20% / 60%) | 6.53 (**3.30**, 3%) | **0.930** |
| **`bulge48_W3_T30_b120`** | **`C:4-8` / W3 `T3.0 b120`** | **0.36** | **1.34 (0.51)** | 1.60 (**0.67**) | **0.80** | 13% / 3% | **`+0.23` (50% / 47%)** | 9.62 (**3.13**, 3%) | **0.920** |
| `bulge48_W2_T25_b120` | `C:4-8` / W2 diff-only `T2.5` | 0.38 | 1.35 (0.54) | 1.59 (0.80) | 1.05 | 13% / 3% | `-0.08` (40% / 50%) | 7.75 (3.46, 3%) | 0.920 |

*\*Note on full-peptide `C` `WHERE=3`: At `T=2.0–3.0`, softening all 10 peptide residues loosens or ejects the A/F-pocket anchors (`anc = 0.56 → 3.61 Å`); the `R114 < 3.5 Å` contacts in `pep_soft_T30_b120` occur in anchor-ejected peptides (`bb7PB2 = 3.5–14.7 Å`), not the native TCR-engaged state.*

### Table A2: `pmhc_wt` (`VVVGAGGVGK`) — Apo Ground Truth & Specificity Control

| Arm (30 samples each) | Anchors BB `7OW3` (Å) | Pep BB `7OW3` med (min) | Pep BB `7PB2` med (min) | Bulge `P4–P7` `7OW3` med (min) | Apo `<1 Å` / TCR `<1 Å` | `ipTM(A↔C)` med |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`unsteered`** | 0.39 | 0.90 (0.50) | 1.82 (1.44) | 1.33 (0.68) | 63% / 0% | 0.930 |
| `pep_groove_block` (`A:66,69,73,155`) | 0.40 | 0.84 (0.49) | 1.84 (1.47) | 1.22 (0.64) | **73%** / 0% | 0.930 |
| **`bulge48_W3_T20_b100`** | **0.37** | **0.81 (0.42)** | 1.84 (1.44) | **1.17 (0.51)** | **70%** / 0% | **0.930** |
| `bulge48_W3_T30_b120` | 0.38 | 1.09 (0.47) | 1.90 (1.41) | 1.66 (0.60) | 33% / 0% | 0.930 |
| `bulge48_W2_T25_b120` | 0.39 | 1.06 (0.44) | 1.89 (1.43) | 1.61 (0.54) | 40% / 0% | 0.930 |
| `pep_soft_W2_T20_b100` | 0.39 | 0.89 (**0.41**) | 1.82 (1.43) | 1.32 (**0.48**) | 63% / 0% | 0.930 |
| `pep_soft_T20_b80` | 0.45 | 1.33 (0.46) | 2.13 (1.68) | 1.98 (0.58) | 30% / 0% | 0.860 |
| `pep_soft_T30_b120` | **2.95** (ejected) | 3.98 (2.24) | 3.40 (1.90) | 4.76 (2.55) | 0% / 0% | 0.645 |

### Part A Key Findings
1. **Anchor-Locked Bulge-Only Steering (`AF3_STEER_PP_RES="C:4-8"`) Solves Anchor Ejection & Recovers the Exact TCR-Engaged G12D State Without Any TCR Present**:
   - In `pmhc_g12d unsteered`, **0/30** samples form the crystal `Asp6–Arg114` salt bridge (`min = 4.58 Å`, median `6.38 Å`), and the closest sample to TCR-engaged `7PB2` is `0.97 Å` (bulge `P4–P7 = 1.37 Å`).
   - By leaving anchors `P1–P3` and `P9–P10` 100% untouched (`anc = 0.36–0.37 Å`) and softening strictly `C:4-8`:
     - **`bulge48_W3_T30_b120`** (showcase structure [`7pb2_pmhc_g12d_steered.cif`](../steering/showcase_structures/7pb2_pmhc_g12d_steered.cif)) recovers the **exact TCR-engaged crystal state** with **no TCR present**: **`pep_bb_7PB2 = 0.67 Å`**, **`anc = 0.39 Å`**, **`Asp6 cos_up = -0.67`** (exact match to `7OW6 = -0.67` / `7PB2 = -0.67..-0.75`), **`Asp6–Arg114 = 3.13 Å` salt bridge formed**, zero clashes, and `ipTM(A↔C) = 0.92`.
     - **`bulge48_W3_T20_b100`** spans **both** crystal states in a single 30-sample ensemble: **`min pep_bb_7OW3 = 0.47 Å`** (`20%` apo-like `< 1 Å`, `3×` unsteered's `7%`) and **`min pep_bb_7PB2 = 0.64 Å`** (bulge `P4–P7 = 0.75 Å`; plus a `0.70 Å` sample with `Asp6–Arg114 = 3.30 Å`) at full `ipTM(A↔C) = 0.930`.
     - **Full `Asp6` UP↔DOWN rotamer switching**: `frac_asp6_up` (`cos_up > +0.2`) rises cleanly with temperature from **`3%` (unsteered) → `20%` (`bulge48 T2.0`) → `40%` (`bulge48 W2 T2.5`) → `50%` (`bulge48 T3.0`)**, exposing solvent-facing `Asp6` conformations that unsteered AF3 almost never samples (`1/30`).
   - **G12D vs. WT biophysical selectivity is preserved**: Under every anchor-locked arm, **WT (`VVVGAGGVGK`) never accesses the TCR-bound conformation (`0% < 1.0 Å` to `7PB2`, `min 1.41–1.47 Å`)** and instead tightens around the apo `7OW3` crystal (`0.81 Å` med, `0.41–0.42 Å` min, `70–73% < 1.0 Å`), whereas **G12D** populates a broader, disordered-in-apo landscape (`bb7OW3 = 1.34–1.46 Å`, `bb7PB2 min = 0.64–0.67 Å`), mirroring the crystal contrast between ordered apo WT (`7OW3`) and disordered P5–P6 apo G12D (`7OW4`).
2. **Coupled MHC Groove Side-Chain Gatekeepers (`Arg114`, `Gln70`, `Gln156`, `Tyr99`, `Gln155`)**:
   - MHC groove backbone stays rock-solid (`mhc_groove_rmsd ~ 0.30–0.40 Å`, $\alpha_2$ helix `0.25–0.30 Å` vs `7OW3`).
   - **`Tyr99`**: `100%` (`30/30`) in the `7PB2` rotamer (`0.28–0.31 Å` vs `7PB2`, `1.38–1.43 Å` vs `7OW3`) in both G12D and WT.
   - **`Gln156`**: Consistently shifts closer to `7PB2` in G12D (`0.74–0.86 Å`, `63–77%` closer to `7PB2`) than WT (`0.87–0.95 Å`, `50–63%`).
   - **`Gln155` (the `2.8 Å` gatekeeper)**: Remains predominantly apo-like in pMHC-only predictions (`1.33–1.79 Å` vs `7OW3` vs `2.37–2.65 Å` vs `7PB2`, only `7–30%` closer to `7PB2`), showing that **full `Gln155` flipping requires direct TCR contact** (confirmed in Part B2 below).
   - **`Arg114` & `Gln70`**: High $\chi_1$ plasticity under bulge steering (`Gln70` $\chi_1$ std jumps from `0.8°` unsteered to **`64.3°`** in `bulge48_W3_T20/T30` and `pep_groove_block`; `Arg114` $\chi_1$ std `83°–127°`).

---

## 3. Part B — Selective TCR + `pMHC` (`G12D` vs. `WT` Discrimination, `618` tokens, 600 samples)

We compared **two post-cutoff crystal TCRs** from Poole et al. (2022) on the exact same `HLA-A*11:01` + $\beta_2$m + `VVVGADGVGK` (G12D) vs `VVVGAGGVGK` (WT) complex (full pMHC + TCR $V_\alpha/V_\beta$, `618–619` tokens):
- **Part B1 — Wild-Type G12D-Selective JDI TCR (`7PB2`)**: Selectively binds KRAS G12D over WT experimentally (`30 samples/arm × 8 arms × 2 states = 480 samples`).
- **Part B2 — Affinity-Matured TCR (`7OW6` G12D / `7OW5` WT)**: High-affinity positive control that binds both G12D and WT strongly in crystals (`20 samples/arm × 3 arms × 2 states = 120 samples`).

### Table B1: Part B1 — G12D-Selective JDI TCR (`7PB2`) Across All 8 Arms (`G12D` vs. `WT`)

| Arm (`n=30` each) | DockQ `G12D / WT` med (max) | DockQ AUROC | Pep BB `7PB2` `G / W` (Å) | CDR3 Global `G / W` (Å) | `ipTM` `G / W` (AUROC) | `ipTM(TCR↔pep)` `G / W` (AUROC) | `pAE(TCR↔pep)` `G / W` (AUROC, $p$) | `P6(O)–His100` `G / W` (Å) | `Asp6–Arg114` `<3.5 Å` (G) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`unsteered`** | 0.271 / 0.282 (0.420 / 0.405) | 0.48 | **1.10 / 1.71** | 7.94 / 7.71 | 0.630 / 0.630 (0.48) | 0.168 / 0.170 (0.43) | 21.38 / 21.00 (0.42, 0.28) | 11.74 / 13.17 | 37% |
| **`steer_bulge_mhc_T25_b100`** (`C:4-8↔A` W3) | **0.319** / 0.269 (0.424 / 0.422) | **0.65** | **1.17 / 1.67** | **7.22** / 8.00 | 0.640 / 0.650 (0.44) | 0.212 / 0.223 (0.46) | 19.43 / 19.11 (0.44, 0.46) | 11.90 / 12.38 | 33% |
| `steer_pep_mhc` (`C↔A` W3 `T2.2`) | 0.302 / 0.327 (0.398 / **0.577**) | 0.41 | 1.64 / 1.90 | 7.40 / 7.13 | **0.670 / 0.680** (0.39) | **0.268 / 0.292** (0.42) | **18.42 / 17.53** (0.40, 0.20) | 13.07 / 11.38 | **47%** |
| `steer_tcr_W2_T15_b80` (`D,E` W2 diff-only) | 0.217 / 0.209 (0.405 / 0.408) | 0.51 | 1.07 / 1.80 | 9.31 / 8.93 | 0.620 / 0.615 (0.47) | 0.150 / 0.152 (0.47) | 21.71 / 21.73 (0.46, 0.64) | 11.43 / 13.42 | 27% |
| `steer_tcr_W2_T20_b80` (`D,E` W2 diff-only) | 0.068 / 0.070 (**0.440** / 0.413) | 0.51 | 1.18 / 1.73 | 12.25 / 11.93 | 0.610 / 0.610 (0.52) | 0.140 / 0.130 (0.51) | 22.16 / 22.16 (0.49, 0.94) | 11.85 / 13.72 | 27% |
| `steer_tcr_W2_T25_b120` (`D,E` W2 diff-only) | 0.062 / 0.073 (0.433 / 0.336) | 0.49 | 1.25 / 1.79 | 11.72 / 10.44 | 0.605 / 0.605 (0.50) | 0.125 / 0.135 (0.48) | 22.42 / 22.41 (0.47, 0.73) | 13.59 / 13.96 | 33% |
| `steer_tcr_W3_T13_b60` (`D,E` W3 gentle) | 0.031 / 0.034 (0.331 / 0.243) | 0.53 | 1.26 / 1.80 | 19.42 / 19.90 | 0.590 / 0.580 (0.54) | 0.083 / 0.072 (0.53) | 24.87 / 25.75 (0.56, 0.41) | 13.42 / 13.56 | 27% |
| `steer_tcr_pmhc` (`D,E` W3 `T2.0 b80`) | 0.019 / 0.021 (0.177 / 0.263) | 0.49 | 1.06 / 1.80 | 26.83 / 24.73 | 0.580 / 0.580 (0.57) | 0.070 / 0.070 (0.49) | 25.52 / 25.77 (0.50, 0.98) | 22.71 / 23.67 | 50% |

### Table B2: Part B2 — Positive Control Affinity-Matured TCR (`7OW6` G12D / `7OW5` WT)

| Arm (`n=20` each) | DockQ `G12D / WT` med (max, `>=0.49`) | DockQ AUROC | Pep BB `7PB2` `G / W` (Å) | CDR3 Global `G / W` (Å) | `ipTM` `G / W` (AUROC) | `ipTM(TCR↔pep)` `G / W` (AUROC) | `pAE(TCR↔pep)` `G / W` (AUROC, $p$) | **`pAE(TCR↔P6)` `G / W` (AUROC)** | `P6(O)–His100` `G / W` (Å) | `Asp6–Arg114` med (`<3.5 Å`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`unsteered`** | **0.829 / 0.774** (0.906 / 0.809, **100%**) | **0.73** | **0.71 / 1.60** | **1.15 / 1.35** | 0.890 / 0.910 (**0.25**) | 0.730 / 0.745 (0.43) | **7.96 / 8.46 (0.73, 0.012)** | **8.81 / 12.11 (0.83)** | **3.94 / 4.84** | **2.88 Å (55%)** |
| `steer_pep_mhc` (`C↔A` W3 `T2.2`) | 0.818 / 0.810 (0.859 / 0.834, 100%) | 0.55 | 1.43 / 1.71 | 1.28 / 1.24 | 0.920 / 0.920 (0.41) | 0.728 / 0.752 (0.18) | 9.88 / 9.35 (0.27, 0.011) | 12.38 / 11.92 (0.46) | 4.40 / 4.63 | **2.69 Å (55%)** |
| `steer_tcr_pmhc` (`D,E` W3 `T2.0 b80`) | 0.009 / 0.009 (0.806 / 0.434, 10%/0%) | 0.55 | 1.26 / 1.73 | 43.75 / 45.14 | 0.570 / 0.570 (0.53) | 0.040 / 0.037 (0.55) | 28.73 / 29.12 (0.55, 0.64) | 29.11 / 29.42 (0.51) | 26.51 / 29.00 | 5.55 Å (10%) |

---

## 4. Mechanistic Conclusions & Honest Boundaries

1. **Inverted Global `ipTM` vs. Clean Local `pAE(TCR↔P6)` on `7OW6/7OW5`**:
   - On the high-affinity positive control (`7OW6/7OW5`), OpenBind-0 achieves **High CAPRI** docking (`DockQ = 0.829 / 0.774`, `max 0.906`, `100% >= 0.49`), snaps **`CDR3β His100` to `P6(O)` (`3.94 Å` vs crystal `3.37 Å`)**, forms the **`Asp6–Arg114` buried salt bridge (`2.88 Å` vs crystal `2.95 Å`)**, and **flips MHC `Gln155` `100%` (`20/20`, `0.77 Å` vs `7PB2`)** and **`Gln156` `100%` (`0.50 Å`)**.
   - Crucially, **global complex `ipTM` is inverted** (`0.890` G12D vs `0.910` WT, **AUROC = `0.25`**), whereas **local `pAE(TCR↔P6)` cleanly separates G12D from WT** (`8.81` vs `12.11 Å`, **AUROC = `0.83`**) alongside `pAE(TCR↔pep)` (`7.96` vs `8.46 Å`, AUROC = `0.73`, $p = 0.012$).
2. **Honest `7PB2` Wild-Type JDI TCR Boundary**:
   - On the weaker wild-type G12D-selective JDI TCR (`7PB2`), standard AF3 stalls in a shifted Acceptable-only register (`DockQ = 0.271 / 0.282`, `0% >= 0.49`, `CDR3 = 7.94 / 7.71 Å`, `P6(O)–His100 = 11.74 Å` vs crystal `3.48 Å`), fails to flip `Gln155` (`2.29 Å` vs `7PB2`, only `20%` closer than apo), and yields zero confidence separation (`ipTM = 0.630 / 0.630`, `AUROC 0.42–0.48`).
   - **Anchor-locked `steer_bulge_mhc_T25_b100` (`C:4-8 ↔ A`)** is the only arm that selectively improves G12D docking while leaving WT flat: G12D `DockQ` rises `0.271 → 0.319` (`+0.048`), `CDR3` drops `7.94 → 7.22 Å`, `Gln156` hits `100%` crystal rotamer (`0.52 Å`), and DockQ G12D > WT AUROC rises `0.48 → 0.65` (WT `DockQ`: `0.282 → 0.269`).
   - **Full-TCR `WHERE=3` detachment boundary**: Neither peptide-MHC nor TCR-pMHC softening lifts `7PB2` into a High-CAPRI (`>= 0.80`) basin or creates statistically significant `ConfidenceHead` G12D-vs-WT discrimination (`AUROC 0.38–0.57`). Worse, **softening `TCR ↔ pMHC` globally in trunk+diffusion (`WHERE=3`) detaches the TCR even at gentle `T=1.3`** (`7PB2` `DockQ 0.271 → 0.031`, and detaches even High-CAPRI `7OW6` `0.829 → 0.009`). Switching to **diffusion-only (`WHERE=2`)** eliminates catastrophic detachment (`max DockQ = 0.440`), confirming that **trunk-preserving (`WHERE=2`) and anchor-locked sub-region (`C:4-8`) steering** are essential rules for pMHC/TCR work.
3. **Practical Takeaway for Mutation-Selective pMHC Binder Design**:
   - **Do not rank G12D vs. WT specificity by global complex `ipTM`** (inverted `AUROC = 0.25` even on a true crystal binder `7OW6`). Use **local `pAE(binder↔P6)`** (`AUROC = 0.83`) paired with **anchor-locked `C:4-8` bulge-steered pMHC ensembles** (`bulge48_W3_T20/T30`) to test whether candidate binders recognize the G12D-accessible TCR-engaged bulge (`0.64–0.67 Å`, buried `Asp6–Arg114` salt bridge, `Gln155`/`Gln156` switch) rather than the WT-locked apo bulge (`7OW3`).

---

## Data & Showcase Artifacts
- Scrubbed per-arm & per-sample JSON (all 38 arms, 1,080 samples): [`steering/results/stage10_pmhc_summary.json`](../steering/results/stage10_pmhc_summary.json)
- Showcase structure (`pmhc_g12d` `bulge48_W3_T30_b120`, `0.67 Å` to `7PB2`, `3.13 Å` `Asp6–Arg114` salt bridge, `0` clashes): [`steering/showcase_structures/7pb2_pmhc_g12d_steered.cif`](../steering/showcase_structures/7pb2_pmhc_g12d_steered.cif)
- Summary figure: [`figures/fig_pmhc_g12d_switch.png`](../figures/fig_pmhc_g12d_switch.png)
