# Sparse Attention Accuracy-vs-Speed Limit Map & `C367`/`C368` Mechanistic Synthesis

## 1. Motivation: Mapping the Asymptotic Pareto Frontier of `TriAttn` Sparsity

On a single `C358` binary (`AF3_FL_SP_SEL=0x13`, refreshing sparse masks on Passes `0` and `4`), we evaluated **8 `8a2` arms** (`--fast --approx=2`) and **6 `16a2` arms** (`--no-fp8 --approx=2`) across three simultaneous axes:
1. **Wall-Clock Speed**: Locked `1980 MHz` H100 SXM 4-length geometric mean (`L = 800..1400` tokens, `4L GM`).
2. **Multimer & Ligand Accuracy**: Paired FoldBench `subset-long` (`s50..s51`, `34` seed-interfaces + co-folded ligands: `ΔDockQ`, `ΔShare`, `ΔlDDT-PLI`).
3. **Multi-State & Pre-Diffusion Manifold Fidelity**: 6-target `altpose_bench` sentinel panel (`s50..s52`, `15` structures/arm + `s50` pre-diffusion distogram `CDF MSE(D_AB)` vs Dense, `AlphaFlow Precision / Recall`, `SERCA E1:E2`, `Lactoferrin HitBoth`, and rigid `9bt4-assembly1`).

---

## 2. `8a2` (`--fast --approx=2`, FP8 Pairformer, `SEL=0x13`) Limit Map

| Arm | `(FLOOR, THR)` | `800..1400` 4L GM (`vs C358` / `vs Dense`) | `ΔDockQ` | `ΔShare` | `ΔlDDT-PLI` | `CDF MSE(D_AB)` | `AlphaFlow P / R` | `SERCA E1:E2` (`minB`) | `9bt4` (`mean/max`) | Regime Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`dense8`** | `MODE=0` | `3328.3 ms` (`— / +0.00%`) | — | — | — | `0.00000` | `0.8314 / 0.8053` | `14:1 (8.70 Å)` | `0.88 / 1.30 Å` | Dense baseline |
| **`c358_8`** | **`(70, 75)`** | **`2920.7 ms` (`+0.00% / -12.25%`)** | **`0.0000`** | **`+0.00 pp`** | **`0.0000`** | `0.01618` | `0.8179 / 0.8065` | `11:4 (6.89 Å)` | `0.90 / 1.38 Å` | **Live `C358` sweet spot** |
| **`sp8_f70_t90`** | `(70, 90)` | `2893.8 ms` (`-0.92% / -13.05%`) | `-0.0032` | `+0.00 pp` | `+0.0278` | `0.01887` | `0.8177 / 0.8058` | `5:10 (6.45 Å)` | `0.90 / 1.37 Å` | Safe (`-0.92%` headroom) |
| **`sp8_f65_t95`** | **`(65, 95)`** | **`2886.7 ms` (`-1.16% / -13.27%`)** | **`-0.0019`** | **`+0.00 pp`** | **`+0.0165`** | `0.01757` | `0.8169 / 0.8048` | `7:8 (7.06 Å)` | `0.88 / 1.37 Å` | **Safe upper limit (`-1.16%`)** |
| **`sp8_f60_t105`** | `(60, 105)` | `2871.6 ms` (`-1.68% / -13.72%`) | `+0.0246` | `+2.94 pp` | `+0.0335` | **`0.03110` (`1.9×`)** | **`0.8105` (`-0.0074`)** | `3:12 (6.15 Å)` | `0.89 / 1.32 Å` | **Distogram & `AFlow` cliff starts** |
| **`sp8_f55_t115`** | `(55, 115)` | `2866.4 ms` (`-1.86% / -13.88%`) | **`-0.0195`** | **`-2.94 pp`** | `+0.0458` | `0.02504` | `0.8107 / 0.8060` | `2:13 (6.31 Å)` | `0.87 / 1.31 Å` | **`DockQ` + `Share` cliff** |
| **`sp8_f50_t120`** | `(50, 120)` | `2853.7 ms` (`-2.29% / -14.26%`) | **`-0.0378`** | **`-8.82 pp`** | `+0.0306` | **`0.03412` (`2.1×`)** | **`0.8081` (`-0.0098`)** | `1:14 (5.54 Å)` | `0.90 / 1.36 Å` | **Collapse (`-2.29%` max speed)** |
| **`sp8_f60_t105_pqt85`** | `(60, 105)` + `PERQT=85` | `2990.1 ms` (**`+2.38%` slower**) | `+0.0030` | `+0.00 pp` | `+0.0415` | `0.00824` | **`0.8268 / 0.8049`** | `12:3 (8.74 Å)` | `0.90 / 1.34 Å` | Restores precision, slower than `C358` |

---

## 3. `16a2` (`--no-fp8 --approx=2`, 16-Bit Pairformer, `SEL=0x13`) Limit Map

| Arm | `(FLOOR, THR)` | `800..1400` 4L GM (`vs C358` / `vs Dense`) | `ΔDockQ` | `ΔShare` | `ΔlDDT-PLI` | `CDF MSE(D_AB)` | `AlphaFlow P / R` | `SERCA E1:E2` (`minB`) | `Lacto HitBoth` | Regime Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`dense16`** | `MODE=0` | `4787.5 ms` (`— / +0.00%`) | — | — | — | `0.00000` | `0.8392 / 0.8110` | `15:0 (8.88 Å)` | `YES (2.05/1.00 Å)` | Dense baseline |
| **`c358_16`** | **`(70, 60)`** | **`4225.6 ms` (`+0.00% / -11.74%`)** | **`0.0000`** | **`+0.00 pp`** | **`0.0000`** | **`0.00102`** | **`0.8344 / 0.8167`** | `10:5 (5.59 Å)` | `YES (2.02/1.01 Å)` | **Exact `16a2` Pareto optimum** |
| **`sp16_f70_t75`** | `(70, 75)` | `4168.6 ms` (`-1.35% / -12.93%`) | **`-0.0214`** | **`-2.94 pp`** | `-0.0002` | `0.00270` | `0.8319 / 0.8167` | `5:10 (4.89 Å)` | `YES (2.02/1.01 Å)` | **Crosses `-0.02` `DockQ` cliff** |
| **`sp16_f65_t90`** | `(65, 90)` | `4123.9 ms` (`-2.41% / -13.86%`) | **`-0.0465`** | **`-5.88 pp`** | `-0.0051` | **`0.01681` (`16.5×`)** | `0.8303 / 0.8162` | `5:10 (4.88 Å)` | `YES (2.02/1.01 Å)` | **Hard `DockQ` + `16.5×` `CDF` cliff** |
| **`sp16_f60_t105`** | `(60, 105)` | **`5097.9 ms` (`+20.64%` slower)** | `+0.0175` | **`-5.88 pp`** | `+0.0007` | **`0.03365` (`33×`)** | `0.8281 / 0.8159` | `1:14 (4.83 Å)` | `YES (2.02/1.01 Å)` | **Trunk retry wall (`+20.6%`)** |
| **`sp16_f50_t120`** | `(50, 120)` | **`6094.4 ms` (`+44.22%` slower)** | **`-0.1584`** | **`-20.59 pp`** | `-0.0008` | **`0.03436` (`34×`)** | `0.8275 / 0.8145` | `0:15 (4.77 Å)` | `YES (2.02/1.01 Å)` | **Total collapse (`-0.158`, `+44.2%`)** |

---

## 4. Mechanistic Insights From `C366`–`C368` That Directly Shaped `Steer v2-Final`

Open community findings through `colabfold-cuda` `C366`–`C368` explained *why* naive sparse-attention or flat-step steering hit physical walls — and directly guided the six architectural upgrades in `Steer v2-Final`:

1. **The HOMIE–KITE `94%` Orthogonality Law**:
   - Across `L = 600..1400`, `93.3%–94.2%` of pooled squared attention-output error under `Mode-2` sparse pruning is **strictly orthogonal** to the kept value subspace.
   - *Steering consequence*: Tail pruning flips a state only when the lock is a diffuse co-evolutionary web (`SERCA`). When a memorized decoy sits in the **top-1 or top-2 focal tiles** (pockets, paratopes, domain latches), tail pruning *amplifies* the decoy by $(1 - \epsilon_q)^{-1}$ — whereas surgically capping only those focal anchor tiles (`ToMA`-inverse `crossChainMax24K` + top-`4/16` head cap) rotates the update cleanly into the orthogonal alternative subspace.
2. **`C367` Natural-Complex Dense Bailout (`41b857bc`)**:
   - Natural complexes retain median `90.7%` (`577–768t`) and `72.1%` (`>768t`) of `64`-key tiles, and `C367` bails out to `100%` dense on passes `2..10` whenever Pass-0 retains `≥75%` tiles.
   - *Steering consequence*: Block-sparse tail pruning is a no-op on `>50%` of natural complexes and all targets `<577t`. `Steer v2-Final` therefore drives conformational switching through length-independent Pass-0 Fiedler bisection (`AUTO_HINGE`), OPM/TriMul cross-domain damping, and `PP_TEMP`.
3. **`C368` Two-Tier `σ`-Gated Schedule & Anti-Compound Veto (`9d7bc5d5`)**:
   - `C368` established that unstructured token approximations break fine `C–N` peptide geometry below `σ = 8.2 Å` (`DIFF_FINE_8A`) and must disable `AF3_TOK_SP` for the entire diffusion trajectory to avoid compound mask collapse.
   - *Steering consequence*: `Steer v2-Final` uses a physical **2-tier `σ` schedule** (`100%` steer above `8.2 Å` → `50%` blend over `8.2 → 2.8 Å` → `100%` unmodified native weights below `2.8 Å`), skips fragile trunk blocks (`b < 4`, `b >= 42`, `pass > 5`) and diffusion blocks (`b = 7, 8`, plus `b = 0` on Boltz-2), and enforces a hard anti-compound veto (`AF3_TOK_SP=0`, `AF3_ATOM_TOMA=0`, `AF3_I8_TRIM=0`, `AF3_TRUNK_COARSE_I8=0`) whenever steering is active.
4. **Local Structure Protection (`DIAG=2` / `W=32`) & Arithmetic Precision**:
   - Protecting intra-domain contacts (`|i - j| < 32`, `DIAG=2` `< 64`, Pass-0 `contactProb > 0.20`) prevents antiparallel β-sheet unfolding under blind `PP_TEMP`, while respecting base-2 `log2` logit scaling (`exp2f` vs `expf`, noted by `KESTREL`) and avoiding `<3`-tile N-terminal padding (`WARP`/`BIO-RAT`) eliminates silent selector bias.

Raw machine-readable data for the `C358` limit map is in [`../altpose_bench/results/sparse_limit_map.json`](../altpose_bench/results/sparse_limit_map.json).

![Figure S2: Sparse attention speed-vs-accuracy limit map](../figures/figs2_sparse_limit_map.png)
