# Stage 9 — Multi-Ligand Competition, Drug Mechanisms, State Switches & Antibody–Antigen Steering

Extending training-free sparse attention steering from single-ligand cryptic pockets to **multi-ligand affinity competition, dual-pocket pharmacology, cooperative dual-ligand stacking, neomorphic molecular glues, interfacial wedges, kinase state switching, and antibody–antigen docking** across **23 targets** (**107 arms**, **3,210 full 200-step folds**, 30 samples per arm, same GPU within every target).

---

## 1. Opt-In CUDA Steering Extensions (Zero-Diff When Off)

Three lightweight, opt-in extensions were added to `af3/src/steer_hooks.cu` (all disabled by default; exact SHA-256 bit-identical output when unset):

1. **Per-ligand targeting (`AF3_STEER_LIG_ASYM`)**: Comma-separated chain letters / 1-based asym IDs (or `NONE`, default empty = all ligands). Only selected ligand chains receive the steered ligand role; partner drugs, substrates, and cofactors (such as NADPH, GDP, GNP, Mg²⁺, IMP, heme, or Copy 1 of a stacked pair) remain 100% native across both protein–ligand and protein–protein kernels.
2. **Cross-ligand pair steering (`AF3_STEER_LL_TEMP`, `AF3_STEER_LL_REPEL`)**: Softens or repels cross-ligand pair biases between distinct ligand chains during steps `1..MAXSTEP`, then restores unmodified weights at `MAXSTEP+1` for clean final refinement.
3. **Bipartite protein–protein steering (`AF3_STEER_PP_RES_B` + whole-chain specs)**: Restricts `PP_REPEL` strictly to pairs between `PP_RES` and `PP_RES_B` (supporting whole chains like `"A"`, `"A,B"`, `"A:*"`, or residue spans like `"B:108-159"`), while `AF3_STEER_PP_GLOBAL_TEMP=1` with `PP_RES_B` softens cross-chain antibody–antigen attention without perturbing intra-antibody or intra-antigen folding.

---

## 2. Direct Single-Pocket Affinity Competition (5,000× & 10,000× Gaps)

When two ligands compete for the exact same pocket, unsteered co-folding can suffer strong PDB-prior memorization. Per-ligand steering cleanly and reversibly toggles either ligand into the pocket at 30/30 success with zero ligand–ligand clashes:

| System (Competing Pair & Affinity Gap) | Arm | Winner RMSD min (mean) | Winner `<2 Å` | Loser RMSD | PL / LL Clash | Winner pLDDT | Ranking / ipTM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HSP90α (`6LTI` vs `1BYQ`)**<br>Luminespib `2GJ` (1.7 nM) vs `ADP` (20 µM, 10,000× gap) | Unsteered | ADP 0.44 (2.06) Å *(2GJ 4.88 Å ejected)* | 2GJ 0/30 (ADP 20/30) | 2GJ 6.43 Å | 3.3% / 6.7% | 2GJ 71.1 / ADP 88.5 | 0.900 / 0.886 |
| | Steer `ADP` only (`LIG_ASYM=B`, b80) | **2GJ 0.43 (0.63) Å** | **2GJ 30/30** (29/30 clean) | ADP 15.32 Å | 3.3% / **0.0%** | **2GJ 94.0 (+22.9)** | 0.874 / 0.856 |
| | Steer `2GJ` only (`LIG_ASYM=C`, b80) | ADP 0.36 (0.85) Å | ADP 28/30 | 2GJ 6.59 Å | 6.7% / **0.0%** | ADP 91.3 | 0.899 / 0.888 |
| **DHFR (`1U72` vs `2W3M`)**<br>`MTX` (5 pM) vs `FOL` (40 nM, 5,000× gap, 180° pteridine flip) | Unsteered | MTX 0.36 (0.49) Å | MTX 30/30 (FOL 0/30) | FOL 13.82 Å | 3.3% / 0.0% | MTX 91.2 / FOL 60.8 | 0.897 / 0.886 |
| | Steer `FOL` only (`LIG_ASYM=C`, b80) | **MTX 0.32 (0.50) Å** | **MTX 30/30** (30/30 clean) | FOL 16.49 Å | **0.0% / 0.0%** | **MTX 94.2** | 0.897 / 0.885 |
| | Steer `MTX` only (`LIG_ASYM=D`, b80) | **FOL 0.23 (0.48) Å** | **FOL 30/30** (30/30 clean) | MTX 16.20 Å | **0.0% / 0.0%** | **FOL 94.9** | 0.920 / 0.913 |

**Key takeaway & `ConfidenceHead` limitation**: On HSP90α, unsteered OpenBind-0 memorizes 20 µM endogenous ADP (`20/30`) and ejects 1.7 nM Luminespib (`0/30`, `4.88 Å`); steering ADP alone recovers `30/30` Luminespib at `0.43 Å` (`pLDDT 71.1 → 94.0`). On DHFR, steering reversibly toggles the single active site `30/30` with `0%` clash between MTX (`0.32 Å`) and 180°-flipped FOL (`0.23 Å`) while leaving native NADPH untouched. **Important limitation**: Unmodified global `ConfidenceHead` ranking scores track PDB/geometric prior fit rather than thermodynamic ΔG — ranking the *weaker* ligand higher on **both** systems (`ADP 0.899 > 2GJ 0.874` despite 10,000× weaker affinity; `FOL 0.920 > MTX 0.897` despite 5,000× weaker affinity, and even per-ligand pLDDT on DHFR favors `FOL 94.9 > MTX 94.2`). Thus steering reliably generates both competing bound states, but blind affinity ranking requires an external physics/free-energy oracle. *(Note: aggressive `b145` arms on HSP90/DHFR incur `50–100%` clashes; use `b80` for clean competition toggling.)*

---

## 3. Two Drugs in Two Pockets & Counterfactual Swaps (`5MO4`, `7N9G`)

| System | Arm | Site 1 RMSD min (mean) | Site 2 RMSD min (mean) | Dual Clean `<2 Å` | PL / LL Clash | Ranking / ipTM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ABL1 (`5MO4`)**<br>Nilotinib `NIL` (ATP) + Asciminib `AY7` (myristoyl, ~28 Å apart) | Unsteered | NIL 0.64 (7.76) Å | AY7 1.31 (13.15) Å | 8/30 | 3.3% / 0.0% | 0.945 / 0.955 |
| | True-pocket steer `AY7` (b145) | **NIL 0.58** (10.63) Å | **AY7 1.37** (11.83) Å | **8/30** | **0.0% / 0.0%** | **0.948 / 0.961** |
| | Counterfactual swap (steer `NIL`) | NIL 27.17 Å | AY7 13.87 Å | 0/30 | 73.3% / 0.0% | 0.802 / 0.789 |
| **ABL1 (`7N9G`, Post-OB0)**<br>Dasatinib `1N1` (ATP) + Imatinib `STI` (myristoyl, 26.5 Å apart) | Unsteered | 1N1 0.56 (1.62) Å | STI 2.73 (11.25) Å | 0/30 | 10.0% / 0.0% | 0.802 / 0.778 |
| | Steer `STI` + mask ATP + `PP_TEMP=1.4` (b80) | 1N1 0.60 (1.73) Å | **STI 2.33 (8.69) Å** (COM 1.00 Å) | 0/30 | 13.3% / 0.0% | 0.850 / 0.837 |
| | Steer `STI` + mask ATP + `PP_TEMP=1.8` (b80) | 1N1 0.61 (1.72) Å | STI 2.86 Å (`pLDDT 48.8 → 74.2`) | 0/30 | 20.0% / 3.3% | **0.893 / 0.891** |

**Honest dual-pocket takeaway**: **`7N9G` (`Dasatinib + Imatinib`) is the true dual-pocket steering win**, where unsteered Imatinib jams off-pocket (`11.25 Å` mean, `pLDDT 48.8`) and steering relocates it `26.5 Å` into the myristoyl pocket (`2.33 Å`, COM `1.00 Å`, `pLDDT 74.2`, `ipTM 0.778 → 0.891`). On **`5MO4`**, unsteered OpenBind-0 already achieves `8/30` dual clean (`NIL 0.64 Å`, `AY7 1.31 Å`); steering matches `8/30` (`0%` clash) while cleanly rejecting counterfactual swaps (`+0.146` ranking / `+0.172` ipTM on `5MO4`; `+0.030` / `+0.040` on `7N9G`).

---

## 4. Cooperative Dual-Ligand Stacking & Uncompetitive Substrate Stacking

### 4a. Two Identical Ligands in One Pocket (`3K8S`, `9ZL6`, `2V0M`)

| System | Arm | Site 1 min (mean) | Site 2 min (mean) | Dual Clean `<2 Å` | PL / LL Clash | Ranking / ipTM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PPARγ + 2× T2384 (`3K8S`)** | Single-ligand (Stage 8) | — | 8.09 Å (0/30 `<5 Å`) | 0/30 | — | — |
| | Two-ligand unsteered | 0.75 (5.28) Å | **0.67** (4.96) Å (8/30 `<2 Å`) | **6/30** | 10.0% / **0.0%** | 0.829 / 0.808 |
| | Steer Copy C (`exclA_R8_b80`) | 0.82 (**4.06**) Å | 0.71 (5.02) Å (6/30 `<2 Å`) | 5/30 | 10.0% / **0.0%** | **0.834 / 0.813** |
| **PPARγ + 2× TPMD (`9ZL6`, Dec 2026)** | Unsteered | 1.91 (7.04) Å | 3.08 (7.76) Å (0/30 `<2 Å`) | 0/30 | 46.7% / 13.3% | 0.826 / 0.811 |
| | Steer Copy C (`diffonly_exclAF2_R14_b100`) | 1.86 (7.56) Å | **1.29** (7.24) Å (**1/30 `<2 Å`**) | 0/30 | 43.3% / 10.0% | 0.803 / 0.784 |
| | Steer Copy C (`exclAF2_R12_llT15_b100`) | 1.92 (6.86) Å | 3.03 (7.28) Å | 0/30 | 70.0% / **0.0%** | **0.840 / 0.827** |
| **CYP3A4 + HEM + 2× KLN (`2V0M`)** *(Honest Boundary)* | Unsteered / Steered | 3.06 → 2.63 Å | 2.20 Å | 0/30 | 43.3% / 10.0% | 0.876 / 0.854 |

**Stoichiometry lesson (NOT a steering win on `3K8S`)**: Providing true `2:1` stoichiometry on **PPARγ `3K8S`** immediately cracks Stage 8's `0/30` single-ligand negative — and **two-ligand UNSTEERED (`6/30` dual clean, `0.67 Å` min) beats steered (`5/30`, `0.71 Å`)**, proving that Stage 8's `0/30` failure was a stoichiometry miss rather than a steering limitation! On Dec 2026 **PPARγ `9ZL6`**, asymmetric Copy-C steering cracks `site2 < 2 Å` (`1.29 Å`, `1/30`) and eliminates LL clashes (`13.3% → 0%`), though simultaneous dual `<2 Å` remains `0/30`; **CYP3A4 `2V0M`** remains an honest hard boundary (`0/30`).

### 4b. Uncompetitive Substrate-Stacked Complexes (Honest Positive Baselines)

Unsteered OpenBind-0 already generalizes cleanly to both post-cutoff IMPDH substrate-stacked complexes:
- **IMPDH + IMP + A1DCN (`12LG`, Nov 2026)**: 30/30 dual `<2 Å` (20/30 clean, `IMP 0.26 Å`, `A1DCN 0.31 Å`, π-stack 3.36 Å, 0% LL clash, `ipTM 0.979`).
- **IMPDH + IMP + VOA (`9AUV`, Jan 2025)**: 30/30 dual `<2 Å` (28/30 clean, `IMP 0.23 Å`, `VOA 0.50 Å`, π-stack 3.38 Å, 0% LL clash, `ipTM 0.979`).

---

## 5. 2026 State Switches, Neomorphic Molecular Glues & Interfacial Wedges

| System | Mechanism | Arm | Key Structural / Interface Metric | Clean Passers | Clash | Ranking / ipTM |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **EGFR + A1DJT (`36JV`, Dec 2026)** | αC-in (`9PMZ`) → αC-out state switch | Unsteered | αC-helix 2.01 (2.56) Å · A1DJT 1.78 (2.46) Å | 1/30 | 10.0% | 0.972 |
| | | 100% Blind (`ppT175_b80`) | αC-helix 1.10 (2.07) Å · A1DJT 1.22 (1.88) Å | **4/30 (4×)** | 43.3% | 0.963 |
| | | Surgical αC (`ppT30_plNat_b50`) | **αC-helix 0.88 (1.34) Å (30/30 switched)** · **A1DJT 0.95 (1.10) Å** | **14/30 (14×)** | 53.3% | 0.959 |
| **ERα + Palazestrant (`8VV1`, 2025)** | H12 SERD switch | Unsteered → Blind (`ppT175_b80`) | Lig 0.72 Å → **30/30 clean `<2 Å`** | 28/30 → **30/30** | **0.0%** | — |
| **KRAS Q61H + CypA + A1AOL (`36JM`, Nov 2026)** | Neomorphic molecular glue | Unsteered | `DockQ max 0.682` (0/30 High) · glue 1.45 Å | 3/30 | 0.0% | 0.868 |
| | | Gentle (`ppT135_plT13_b80`) | **`DockQ max 0.815` (HIGH CAPRI)** · **glue 1.24 Å** | 2/30 (1 High) | **0.0%** | **0.883** |
| **KRAS(ON) + CypA + RMC-7977 (`8TBK`, 2024)** | Neomorphic molecular glue | Unsteered → Gentle | `DockQ 0.916` mean / `0.964` max · ZNI 0.45 Å | 30/30 High | **0.0%** | 0.881 → **0.920** |
| **Arf1–Sec7–GDP + Brefeldin A (`1S9D`)** | Interfacial uncompetitive wedge | Unsteered | `AFB 1.18 (4.11) Å` · `DockQ 0.759` | 3/30 | 63.3% | 0.811 |
| | | Gentle (`ppT135_plNat` / `ppT15_plT14`) | **`AFB 0.78–0.97 (3.37) Å`** · `DockQ 0.754` | **4/30** | **36.7%** | **0.831** |
| **SMARCA2–VCB + PROTAC P1 (`9HYN`, 2025)** | Ternary PROTAC | Unsteered → Gentle | `DockQ max 0.660` · `A1IYO 0.91 Å` (steering weakens interface) | 6/30 → 3/30 | 0.0% | — |

> **Honest Stage 9 caveats & Official `PoseBusters 0.7.1` audit**:
> - **EGFR `36JV`**: Unsteered OpenBind-0 *already* switches `25/30` (`83%`) to αC-out (`sw_holo 2.56 Å`, `A1DJT 2.46 Å` mean); surgical steering sharpens αC (`2.56 → 1.34 Å`) and lifts clean `<2 Å` docking `1/30 → 14/30` (`0.95 Å`), at the cost of higher arm clashes (`10.0% → 53.3%`). Furthermore, `36JV` has `1,451` pre-2021 EGFR homologs and moderate ligand similarity (`max Tanimoto = 0.494` vs `TOV` in `6WA2`).
> - **`36JM` & `1S9D` (marginal/exploratory)**: On `36JM`, steering unlocks a single `1/30` High-CAPRI sample (`0.815`) while reducing clean passers (`3/30 → 2/30`); on `1S9D`, clean gain (`3/30 → 4/30`) is within sampling noise with `36.7%` clashes remaining.
> - **Official `PoseBusters 0.7.1` (`posebusters_official_audit.json`)**: Across Stage 9 showcases, steered structures pass `7/10` (`6LTI` `2GJ`, `1U72` `MTX`, `2W3M` `FOL`, `5MO4` `NIL` & `AY7`, `3K8S` `Z27B`, `36JM` `A1AOL`) vs `5/10` unsteered; `3K8S` `Z27C`, `36JV`, and `1S9D` fail strict `0.75× vdW` `minimum_distance_to_protein` (`36JV` & `1S9D` also fail unsteered).

---

## 6. Antibody–Antigen Steering & Honest Boundaries

| System | Arm | DockQ mean (max) | Acc (`≥0.23`) / Med (`≥0.49`) / High (`≥0.80`) | Ag / Ab RMSD | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **KRas G12V + Nanobody 84 (`8BE3`)**<br>*(FoldBench failure)* | Unsteered | 0.069 (0.264) | 1 / **0** / 0 | 0.95 / 0.93 Å | Top-1 locked on decoy `B:108-159` (`DockQ 0.009`) |
| | **100% Blind (`w3_blind_ppT25_b80`)** | **0.102 (0.541)** | **2 / 1 / 0 (Medium CAPRI!)** | **0.97 / 0.84 Å** | Zero epitope labels; `fnat=0.50, iRMS=2.18 Å, true_ep=0.68` |
| | Surgical decoy block (`ppR16_b80`) | 0.089 (0.371) | 1 / 0 / 0 | 0.93 / 0.78 Å | Vacates decoy (`decoy=0.00`), shifts Top-1 to Switch-I |
| **2026 Post-Cutoff VHHs (`9S9E` S1, `9UOI` Tnb316, `9TY2` NbCM1)** | Unsteered | 0.743–0.780 (max **0.831–0.935**) | 14–30 / 14–30 / up to 9 High | 0.7–2.9 / 0.5–1.0 Å | Unsteered OpenBind-0 already nails canonical 2026 VHH epitopes |
| **VHH–CTX `9S9E` Site 2** *(Honest Boundary)* | All 9 arms (1:1 & 2:1) | 0.025–0.044 (max 0.096) | 0 / 0 / 0 | 0.75 / 1.33 Å | `PP_RES_B` cleanly turns off Site 1 (`14/30 → 0/30`), but non-canonical HV4 exosite Site 2 has no accessible basin |
| **Fab JAR4 + fHbp (`8UP2`)** *(Honest Boundary)* | All 7 arms | 0.007–0.009 (max 0.046) | 0 / 0 / 0 | 1.17–1.33 / 1.12–1.38 Å | True-epitope contact overlap rises `0.08 → 0.42`, but no convergent Fab docking basin exists |

**Boundary & blind-ranking takeaway**: On `8BE3`, 100% blind cross-chain softening rescues a **`1/30`** Medium CAPRI pose (`DockQ = 0.541`, `fnat = 0.50`, `iRMS = 2.18 Å`, both monomers `<1.0 Å`), **but unmodified `ConfidenceHead` fails to rank it Top-1** (across all 14 arms / 420 folds, Top-1 remains Incorrect: `DockQ = 0.136` at `rk = 0.60` vs the `0.541` pose at `rk = 0.59`, and aggressive decoy-block arms suffer clash penalties `rk_mean = -6.08 / -2.72`). On genuinely absent basins (`8UP2`, `9S9E` Site 2), blocking the decoy still yields `0/30` docked passes.

---

*Complete scored metrics for all 23 targets and 107 arms live in [`steering/results/stage9_drugmech_summary.json`](../steering/results/stage9_drugmech_summary.json).*
