# Showcase Structures (`Mol*` / `PyMOL` Ready)

Representative top-accuracy `.cif` structures from our sparse-attention conformational unlocking and training-free cross-entity small-molecule steering experiments. Open any file directly in [Mol*](https://molstar.org/viewer/) or PyMOL.

| File | System & Discovery | Key Accuracy Metric | `lDDT-PLI` | Clashes (`<2.0 A`) | Protein `pLDDT` |
|:---|:---|---:|---:|---:|---:|
| `serca_e2_c358_sparse.cif` | **SERCA Ca2+-ATPase (`3B9B` E2)** unlocked via `c358_live` `spSoft` (`FLOOR=70, THR=75`) | `3.32 A` E2 Cα-RMSD | — | — | `84.7` |
| `1pzo_cryptic_opened_diff150.cif` | **TEM-1 + CBT (`1PZO`)** closed-core cryptic H11–H12 opened (`Mode 1b`, `diff150`) | `1.04 A` BiSyRMSD | `0.870` | `0` | `94.2` |
| `1pzo_cryptic_blind_m2.cif` | **TEM-1 + CBT (`1PZO`)** zero-label blind cryptic opening (`Mode 2`, holdout `s56..61`) | `1.72 A` BiSyRMSD | `0.806` | `0` | `94.6` |
| `2bxe_r1_sudlow2.cif` | **HSA + Diflunisal (`2BXE`)** Round 1 unsteered Sudlow Site II | `0.67 A` BiSyRMSD | `0.891` | `0` | `89.8` |
| `2bxe_r2_sudlow1.cif` | **HSA + Diflunisal (`2BXE`)** Blind Round 2 Sudlow Site I (`28.0 A` away) | `0.54 A` BiSyRMSD | `0.879` | `0` | `89.6` |
| `2bxe_r3_fa6.cif` | **HSA + Diflunisal (`2BXE`)** Blind Round 3 Site FA6 (`22.2 A` away) | `0.75 A` BiSyRMSD | `0.876` | `0` | `88.9` |
| `2bxg_r3_fa6.cif` | **HSA + Ibuprofen (`2BXG`)** Site FA6 unlocked (`Mode 1 R3`, holdout `s56..61`) | `0.80 A` BiSyRMSD | `0.872` | `0` | `89.9` |
| `2oty_blind_altC.cif` | **T4L L99A + 1,2-DCB (`2OTY`)** zero-label blind `Cl1/Cl2` dipole flip `altLoc C` (`step 145`) | `0.57 A` BiSyRMSD | `0.856` | `0` | `97.9` |
| `4w57_m3_altA.cif` | **T4L L99A + n-Butylbenzene (`4W57`)** F-helix-gated `altLoc A` (`Mode 3`) | `0.76 A` BiSyRMSD | `0.848` | `0` | `96.3` |
| `1vrt_m3_nnrti.cif` | **HIV-1 RT + Nevirapine (`1VRT`)** cryptic NNRTI pocket (`Mode 3`, `1,003` tokens) | `0.54 A` BiSyRMSD | `0.864` | `0` | `74.7` |
| `3pxq_m3_alloB2.cif` | **CDK2 + ANS (`3PXQ`)** allosteric αC-helix site B2 (`Mode 3`, holdout `s56..61`) | `1.53 A` BiSyRMSD | `0.633` | `10` | `88.3` |
| `8tk3_post2024_allo1.cif` | **VHR + I2X (`8TK3`, Aug 2024)** unseen post-cutoff allosteric Pocket 1 (iterative blocking) | `1.06 A` BiSyRMSD | — | `0` | `94.0` |
| `9hfh_post2025_siteB.cif` | **Human TRF1 + A1ITZ (`9HFH`, Nov 2025)** unseen post-cutoff Site B (`17 A` from Site A) | `0.83 A` BiSyRMSD | — | `0` | `90.2` |
| `9red_post2025_siteA.cif` | **PKA + A1JEV (`9RED`, Dec 2025)** unseen post-cutoff Site A (`~29 A` from Site B) | `3.70 A` BiSyRMSD | — | `0` | `94.9` |
| `9pre_2026_blind_top1.cif` | **E. coli DsbA + A1CJH (`9PRE`, Mar 2026)** 100% blind cryptic flap opening (`Top-1/30`, `ipTM=0.900`) | `1.12 A` BiSyRMSD | `0.821` | `0` | `95.2` |
| `9mju_2026_hinge_097A.cif` | **Human WRN Helicase + A1BL1 (`9MJU`, Jan 2026)** inter-lobe hinge swing (`~12-13 A`, `ipTM=0.980`) | `0.97 A` BiSyRMSD | `0.836` | `0` | `83.2` |
| `6lti_hsp90_2gj_wins_048A.cif` | **HSP90α (`6LTI`/`1BYQ`)** `1.7 nM` Luminespib `2GJ` beats `20 µM` `ADP` (`30/30`, `LIG_ASYM=B`) | `0.48 A` (`2GJ`) | — | `0` | `94.4` (`2GJ`) |
| `1u72_dhfr_mtx_wins_044A.cif` | **DHFR (`1U72`/`2W3M`)** reversible toggle: `5 pM` `MTX` wins (`30/30` clean, native `NADPH`) | `0.44 A` (`MTX`) | — | `0` | `94.8` (`MTX`) |
| `2w3m_dhfr_fol_flip_028A.cif` | **DHFR (`1U72`/`2W3M`)** reversible toggle: `180°`-flipped `40 nM` `FOL` wins (`30/30` clean) | `0.28 A` (`FOL`) | — | `0` | `95.6` (`FOL`) |
| `5mo4_abl1_dual_nil_ay7.cif` | **ABL1 (`5MO4`)** dual-pocket `NIL` (ATP) + `AY7` (myristoyl, `28 A` apart, `ipTM=0.96`) | `1.23 A / 1.37 A` | — | `0` | `85.5` (lig) |
| `3k8s_pparg_2x_t2384_dual.cif` | **PPARγ + 2× T2384 (`3K8S`)** cooperative dual-ligand stacking (`siteA` + `siteB_omega`, `0%` LL clash) | `1.26 A / 1.10 A` | — | `0` | `91.2` |
| `36jv_2026_egfr_acout_098A.cif` | **EGFR + A1DJT (`36JV`, Dec 2026)** `αC-in → αC-out` switch (`0.88 A` αC-helix, `14×` clean boost) | `0.98 A` (`A1DJT`) | — | `0` | `ipTM 0.97` |
| `8be3_kras_nb84_blind_dq054.cif` | **KRas G12V + Nanobody 84 (`8BE3`)** 100% blind Ab–Ag rescue (Medium CAPRI, `iRMS 2.18 A`) | `DockQ 0.541` | — | `0` | `Ag 1.0 A` |
| `36jm_2026_kras_cypa_glue_dq082.cif` | **KRAS Q61H + CypA + A1AOL (`36JM`, Nov 2026)** neomorphic molecular glue (High CAPRI) | `DockQ 0.815` / `1.24 A` | — | `0` | `ipTM 0.91` |
| `1s9d_arf1_sec7_bfa_078A.cif` | **Arf1–Sec7–GDP + Brefeldin A (`1S9D`)** interfacial uncompetitive wedge (`DockQ 0.754`) | `0.78 A` (`AFB`) | — | `0` | `ipTM 0.75` |
| `7pb2_pmhc_g12d_steered.cif` | **HLA-A*11:01 + KRAS G12D pMHC (`7PB2`)** anchor-locked `C:4-8` bulge switch (`3.13 A` `Asp6–Arg114` SB, no TCR) | `0.67 A` pep BB (`7PB2`) | — | `0` | `95.3` (`pep 85.6`) |
