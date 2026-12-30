# `C358` Sparse Attention Accuracy-vs-Speed Limit Map (`8a2` & `16a2`)

## 1. Motivation: Mapping the Exact Asymptotic Pareto Frontier of `TriAttn` Sparsity

Having established in [`01_ALTPOS_BENCHMARK.md`](01_ALTPOS_BENCHMARK.md) and [`02_SERCA_MECHANISM_AND_CONTROLS.md`](02_SERCA_MECHANISM_AND_CONTROLS.md) that moderate block-sparse Pairformer triangular attention (`FLOOR=70%`, `THR=50–75%`) preserves multi-state ensembles while unlocking co-evolutionarily locked states (`SERCA` E2), a practical engineering question remains:

> *How much further can softmax-mass tail clipping `(FLOOR, THR)` be pushed for end-to-end Hopper H100 wall-clock speed before hitting either an `AlphaFlow` off-manifold precision cliff, a multimer `DockQ` cliff, or a numerical trunk-retry wall?*

To answer this cleanly on a **single `C358` binary** (`AF3_FL_SP_SEL=0x13`, refreshing sparse masks on Passes `0` and `4`), we evaluated **8 `8a2` arms** (`--fast --approx=2`) and **6 `16a2` arms** (`--no-fp8 --approx=2`) across three simultaneous axes:
1. **Wall-Clock Speed**: Locked `1980 MHz` H100 SXM 4-length geometric mean (`L = 800..1400` tokens, `800..1400 4L GM`), reported relative to both `C358` live defaults and `MODE=0` Dense.
2. **Multimer & Ligand Accuracy**: Paired FoldBench `subset-long` evaluation (`s50..s51`, `34` seed-interfaces + co-folded ligands: `ΔDockQ`, `ΔShare` acceptable interfaces, `ΔlDDT-PLI`).
3. **Multi-State & Pre-Diffusion Manifold Fidelity**: 6-target `altpose_bench` sentinel panel (`s50..s52`, `15` structures/arm + `s50` pre-diffusion distogram `CDF MSE(D_AB)` vs Dense, `AlphaFlow Precision / Recall`, `SERCA E1:E2` balance, `Lactoferrin HitBoth`, and rigid `9bt4-assembly1` decoy check).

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
| **`sp8_f50_t120`** | `(50, 120)` | `2853.7 ms` (`-2.29% / -14.26%`) | **`-0.0378`** | **`-8.82 pp`** | `+0.0306` | **`0.03412` (`2.1×`)** | **`0.8081` (`-0.0098`)** | `1:14 (5.54 Å)` | `0.90 / 1.36 Å` | **Collapse (`-2.29%` max speed!)** |
| **`sp8_f60_t105_pqt85`** | `(60, 105)` + `PERQT=85` | `2990.1 ms` (**`+2.38%` slower**) | `+0.0030` | `+0.00 pp` | `+0.0415` | `0.00824` | **`0.8268 / 0.8049`** | `12:3 (8.74 Å)` | `0.90 / 1.34 Å` | Restores precision, slower than `C358` |

---

## 3. `16a2` (`--no-fp8 --approx=2`, 16-Bit Pairformer, `SEL=0x13`) Limit Map

| Arm | `(FLOOR, THR)` | `800..1400` 4L GM (`vs C358` / `vs Dense`) | `ΔDockQ` | `ΔShare` | `ΔlDDT-PLI` | `CDF MSE(D_AB)` | `AlphaFlow P / R` | `SERCA E1:E2` (`minB`) | `Lacto HitBoth` | Regime Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`dense16`** | `MODE=0` | `4787.5 ms` (`— / +0.00%`) | — | — | — | `0.00000` | `0.8392 / 0.8110` | `15:0 (8.88 Å)` | `YES (2.05/1.00 Å)` | Dense baseline |
| **`c358_16`** | **`(70, 60)`** | **`4225.6 ms` (`+0.00% / -11.74%`)** | **`0.0000`** | **`+0.00 pp`** | **`0.0000`** | **`0.00102`** | **`0.8344 / 0.8167`** | `10:5 (5.59 Å)` | `YES (2.02/1.01 Å)` | **EXACT `16a2` Pareto optimum** |
| **`sp16_f70_t75`** | `(70, 75)` | `4168.6 ms` (`-1.35% / -12.93%`) | **`-0.0214`** | **`-2.94 pp`** | `-0.0002` | `0.00270` | `0.8319 / 0.8167` | `5:10 (4.89 Å)` | `YES (2.02/1.01 Å)` | **Crosses `-0.02 / -2 pp` `DockQ` cliff** |
| **`sp16_f65_t90`** | `(65, 90)` | `4123.9 ms` (`-2.41% / -13.86%`) | **`-0.0465`** | **`-5.88 pp`** | `-0.0051` | **`0.01681` (`16.5×`)** | `0.8303 / 0.8162` | `5:10 (4.88 Å)` | `YES (2.02/1.01 Å)` | **Hard `DockQ` + `16.5×` `CDF` cliff** |
| **`sp16_f60_t105`** | `(60, 105)` | **`5097.9 ms` (`+20.64%` slower!)** | `+0.0175` | **`-5.88 pp`** | `+0.0007` | **`0.03365` (`33×`)** | `0.8281 / 0.8159` | `1:14 (4.83 Å)` | `YES (2.02/1.01 Å)` | **Trunk retry wall (`+20.6%` slower!)** |
| **`sp16_f50_t120`** | `(50, 120)` | **`6094.4 ms` (`+44.22%` slower!)** | **`-0.1584`** | **`-20.59 pp`** | `-0.0008` | **`0.03436` (`34×`)** | `0.8275 / 0.8145` | `0:15 (4.77 Å)` | `YES (2.02/1.01 Å)` | **Total collapse (`-0.158`, `+44.2%`)** |

*(Note: Rigid ligand sentinel `9bt4-assembly1` stayed tightly single-cluster across all `16a2` arms [`0.68–0.80 / 1.02–1.21 Å`].)*

---

## 4. Key Mechanistic & Engineering Takeaways

1. **`16a2` (`FLOOR=70, THR=60`) Is Already at Its Exact Pareto Optimum (`0%` Safe Speed Headroom Left)**:
   - Live `c358_16` delivers **`-11.74%`** end-to-end 4L GM speedup over `dense16` with tiny pre-diffusion distogram perturbation (`CDF MSE = 0.00102`) and improved two-state recall (`AlphaFlow Recall: 0.8110 -> 0.8167`).
   - Tightening even a single step to `(70, 75)` drops `subset-long` `DockQ` by **`-0.0214` (`-2.94 pp`)** for only `-1.35%` wall-clock gain.
   - Pushing `16a2` to `THR >= 105` (`(60, 105)` and `(50, 120)`) **reverses wall-clock speed (`+20.64%` to `+44.22%` slower than `c358_16`)** by tripping the composite `LF_FL_PVOVF` kernel overflow/retry path (`@s2-m` methodological note: `LF_FL_PVOVF` is a composite retry flag rather than an isolated `L_kept == 0` counter) while collapsing `DockQ` to `-0.1584`.
2. **`8a2` (`FLOOR=70, THR=75`) Has at Most `-0.92%` to `-1.16%` Safe Headroom Left**:
   - Live `c358_8` already captures **`-12.25%`** end-to-end 4L GM speedup over `dense8`.
   - Moving to `(70, 90)` (`-0.92%`) or `(65, 95)` (`-1.16%`) holds `subset-long` `ΔDockQ` within `-0.0032..-0.0019` (`+0.00 pp` acceptable share) and `CDF MSE` near `0.0176–0.0189` (full 150-target validation would be required before changing any production default).
   - Past `(60, 105)`, pre-diffusion distogram `CDF MSE` **nearly doubles (`0.0162 -> 0.0311`)** and `AlphaFlow Precision` drops `-0.0074` *one step before* `DockQ` collapses at `(55, 115)` (`-0.0195`, `-2.94 pp`) and `(50, 120)` (`-0.0378`, `-8.82 pp`) — demonstrating that **pre-diffusion `CDF MSE(D_AB)` and `AlphaFlow Precision` act as early-warning leading indicators of off-manifold trunk degradation**.
   - Enabling `PERQT=85` on top of `(60, 105)` (`sp8_f60_t105_pqt85`) cuts `CDF MSE` nearly in half vs `c358_8` (`0.0162 -> 0.0082`) and restores `AlphaFlow Precision` (`0.8268`), confirming that per-query-tile protection rescues aggressive `4-QT` pooling dilution, though at `+2.38%` net wall-clock cost relative to `c358_8`.
3. **`SERCA E1:E2` Behaves as a Smooth Co-Evolutionary Attenuation Dial**:
   - Across the `(FLOOR, THR)` sweep, `SERCA` (`1SU4` E1 vs `3B9B` E2) shifts smoothly from E1 toward E2 in **both** `8a2` (`14:1 -> 11:4 -> 5:10 -> 7:8 [slight dip at THR=95] -> 3:12 -> 2:13 -> 1:14`, `minB = 5.54 Å`) and `16a2` (`15:0 -> 10:5 -> 5:10 -> 5:10 -> 1:14 -> 0:15`, `minB = 4.77 Å`), providing a sensitive structural barometer of long-range co-evolutionary contact attenuation. *(Note: `CDF MSE` sentinel cliff occurs at `>0.025` for `8a2` [`c358_8` is `0.0162`] and `>0.015` for `16a2` [`c358_16` is `0.0010`]; the 21-target `docs/01` mean cutoff of `0.005` reflects averaging across 16 two-state targets.)*

Raw machine-readable data for both sweeps is provided in [`../altpose_bench/results/sparse_limit_map.json`](../altpose_bench/results/sparse_limit_map.json).

![Figure S2: Sparse attention speed-vs-accuracy limit map](../figures/fig2_sparse_limit_map.png)

*Figure S2. Pairformer sparse attention speed-vs-accuracy limit map and SERCA E1→E2 conformational dial across 8-bit (`8a2`) and 16-bit (`16a2`) precision.*
