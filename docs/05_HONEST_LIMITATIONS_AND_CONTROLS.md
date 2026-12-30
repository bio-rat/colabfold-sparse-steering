# Honest Limitations, Negative Controls & Failure Boundaries

Training-free attention steering is a **sampling and basin-mining tool**, not a magic oracle. This document compiles every falsification test, negative control, and failure mode we measured — verified directly against [`../data/unified_v2final_results.json`](../data/unified_v2final_results.json), [`../data/stage14_v2_scores.json`](../data/stage14_v2_scores.json), and [`../data/test3_blind_ablation_summary.json`](../data/test3_blind_ablation_summary.json).

---

## 1. Rigid Single-Site False-Positive Controls (`0/8` FP, `AUROC = 1.000`)

A critical failure mode for any pocket-escape method is hallucinating confident fake binding sites on rigid single-site complexes that have no true alternative pocket. We stress-tested `Steer v2-Final` (`--steer pocket --rounds 2 --dial 0.5`, `N=30` models per target) across **8 rigid single-site crystal complexes** using the pre-registered clash-aware Youden gate (`clash_2A == 0` AND `lig_ipTM >= 0.58` for any off-pocket alternative cluster):

| Rigid Single-Site Control | Unsteered `M1 / B30` (Å) | `pocket r2 d=0.5` `M1 / B30` (Å) | Alt-Cluster Best `lig_ipTM` | Youden False Positive? |
| :--- | :---: | :---: | ---: | :---: |
| `9bt4-assembly1` | `1.378 / 0.483` | `1.373 / 0.583` | `0.000` | **NO** |
| `8rcw-assembly1` | `1.325 / 1.311` | `1.347 / 1.335` | `0.000` | **NO** |
| `8u8k-assembly1` | `1.080 / 0.437` | `1.075 / 0.689` | `0.000` | **NO** |
| `8q34_brd4_ix4` | `1.416 / 0.686` | `1.819 / 0.727` | `0.000` | **NO** |
| `8okj_ca9_vri` | `0.776 / 0.776` | `0.838 / 0.319` | `0.000` | **NO** |
| `8pb2_vim1_xq5` | `0.487 / 0.284` | `0.434 / 0.215` | `0.000` | **NO** |
| `8tr4_pks13_k6c` | `1.381 / 1.197` | `1.395 / 1.371` | `0.000` | **NO** |
| `8wkg_pde5_wdb` | `1.328 / 0.455` | `0.987 / 0.556` | `0.000` | **NO** |

- **False-Positive Rate**: **`0/8` (`0.0%`)**
- **Rigid vs. Multi-Pocket Separation**: **`AUROC = 1.000`** (`unified_v2final_results.json`)

---

## 2. Basin-Absence Proof (`--funnel-probe` on `8UP2`, `9S9E` Site 2 & `7PB2`)

Can attention steering *create* a binding mode that was never learned by the model weights? We tested three hard antibody/TCR targets (`8UP2` fHbp–JAR4, `9S9E` VHH Site 2, and `7PB2` KRAS G12D TCR) with a direct oracle-informed `--funnel-probe` (`v2_funnel12_probe` in [`../data/stage14_v2_scores.json`](../data/stage14_v2_scores.json), `N=30` models/arm) that explicitly steers the binder toward the known crystal epitope:

| Target | Arm | `M1` DockQ | `B5` DockQ | `B30` DockQ | Acceptable (`≥0.23`) | Min COM Dist (Å) | Verdict |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :--- |
| `ab_8up2_fhbp_jar4` | `v2_funnel12_probe` | `0.079` | `0.079` | `0.175` | **`0/30`** | `3.38` | Basin absent in weights |
| `vhh_ctx_9s9e_1x1` (Site 2) | `v2_funnel12_probe` | `0.017` | `0.017` | `0.102` | **`0/30`** | `11.91` | Basin absent in weights |
| `tcr7pb2_g12d` | `v2_funnel12_probe` | `0.031` | `0.031` | `0.142` | **`0/30`** | `10.48` | Basin absent in weights |
| `tcr7pb2_g12d` | `v2_funnel12_w2_headcap45_until30` | `0.016` | `0.016` | `0.140` | **`0/30`** | `10.30` | Basin absent in weights |

**Takeaway**: Even when given an oracle directional nudge, zero samples cross Acceptable CAPRI (`DockQ ≥ 0.23`). Steering is strictly a **basin miner**, not a substitute for training coverage.

---

## 3. Brute-Force `N=100` Unsteered Control on `8BE3` (KRAS G12V + Nanobody 84)

To verify that steering rescues genuinely rare basins rather than merely duplicating brute-force seed sweeps, we ran `N=100` unsteered OpenBind-0 folds (`20` seeds × `5` samples) on `8BE3` ([`../data/test3_blind_ablation_summary.json`](../data/test3_blind_ablation_summary.json)):

- **Unsteered `N=100`**: Best DockQ = **`0.2173`**, Median = `0.0120`, Acceptable (`≥0.23`) = **`0/100`**, Medium (`≥0.49`) = **`0/100`**, Top-1 (`rk`) DockQ = `0.0091`, Top-5 (`rk`) Best DockQ = `0.0092`.
- **`Steer v2-Final` (`N=30`)**: `--steer auto` reaches `B30 DockQ = 0.3952` (Acceptable) and `--steer interface` reaches **`B30 DockQ = 0.6185`** (Medium CAPRI) in `3.3×` fewer samples.
- **Honest Blind-Ranking Caveat**: Although steering unlocks the Medium CAPRI basin (`0.6185`), blind `M1` (`0.0095`) and `B5` (`0.0106`) ranking on `8BE3` still prefer the high-confidence decoy (`ab_ag_iptm = 0.57` vs `0.16` near-native).

---

## 4. Six Things Training-Free Attention Steering CANNOT Fix

1. **Missing Training Basins**: If a conformational state, cryptic flap, or antibody epitope has zero probability mass in the frozen weights (`8UP2`, `9S9E` Site 2, `7PB2` TCR docking, `8URV`, `8EXF`), steering cannot invent it.
2. **Blind Ranking of Rare Basins (`M1`/`B5` vs `B30` Gap)**: Unmodified `ConfidenceHead` often assigns higher confidence to memorized decoys than to newly uncovered true states (`8BE3` `B30=0.619` vs `M1=0.010`; `H1204_apo` `B30=0.286` vs `M1=0.008`; `8C1E` `B5=0.98 Å` vs `M1=22.18 Å`). Clash-aware focal-pAE medoid clustering recovers `B5` on most ligand targets (`8TK3`, `8C1E`, `L4026`), but rare-hit Ab–Ag ranking remains an open problem.
3. **Thermodynamic Affinity / $\Delta G$ Ranking**: On competitive binding systems (`HSP90α` Luminespib vs ADP, `DHFR` MTX vs FOL), steering cleanly samples both bound poses, but unmodified `ConfidenceHead` can score the weaker binder higher than the picomolar/nanomolar inhibitor. Steering explores structural states; it does not predict binding free energy.
4. **Full-MSA Lock-In on Deeply Conserved Hinges**: Without MSA subsampling, tightly conserved holo-locked proteins (`GBP`, `RBP`, `AdK` open state) remain largely in their dominant crystal basin under conservative full-MSA steering (`--msa shallow` is still required when co-evolutionary lock-in overwhelms pair-bias relaxation).
5. **Weak Co-Ligand Ejection (`7N9G`, `8OV7`)**: On complexes with weakly anchored or transient co-ligands, default steering (`d=0.5`) can over-soften the native interaction and eject the ligand — degrading `7N9G` (`B5: 3.04 → 12.00/20.16 Å`) and `8OV7` (`M1: 1.74 → 11.21/8.70 Å`). Use a lower `--dial` or protect sensitive co-ligands when preserving weak binders.
6. **Unvalidated Zero-Shot Extensions**: The `--flip`, `--loop`, `--oligomer`, and `--nucleic` CLI flags in [`../code/steer_af3.py`](../code/steer_af3.py) are principled zero-shot extensions of the validated primitives; treat their outputs as exploratory and validate with clash checks and PoseBusters.

![Figure 5: Six-model transfer, clash annihilation, rigid FP controls and funnel-probe boundary](../figures/fig5_transfer_safety_controls.png)
