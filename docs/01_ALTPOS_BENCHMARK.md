# `altpose_bench`: Multi-State, Alt-Pose & Sparse-Attention Mode-Collapse Benchmark

## 1. Scientific Question & Experimental Design

Block-sparse Pairformer triangular attention (`AF3_FL_SP_MODE=2`, `AF3_FL_SP_SOFT=1`) accelerates AlphaFold3-architecture inference (`OpenBind-0`) on Hopper `sm_90a` GPUs by:
1. **`4-QT` Query-Quad Pooling (`streamRows_spSoftK`)**: Pooling sampled softmax row distributions across 4 adjacent 64-token query tiles (`256` tokens), with optional per-query-tile `90%` floor protection (`PERQT=1`, `SHORT_NOFULL=1`).
2. **Softmax-Mass Tail-Clipping (`FLOOR=70%`, `THR=40–75%`)**: Retaining key tiles covering the top `70%` pooled softmax mass and dropping remaining tail tiles where `mass * tiles < THR%`.
3. **Early-Recycle Mask Reuse (`SEL=0x03` or `0x13`)**: Computing sparse key-tile masks on early recycles and reusing them on intermediate passes.

**Core Falsifiable Hypothesis**:
> *Does truncating off-diagonal Pairformer `TriAttn` tail mass act like implicit temperature sharpening ($\beta > 1$) on the pair representation $\mathbf{z}$ — appearing neutral on single-reference `Top-1` `DockQ` while silently collapsing secondary conformational states or alternative binding poses?*

To avoid the classic pitfall where approximation noise inflates pairwise RMSD (`Diversity`) while pushing samples off the folded manifold (crashing `Precision`), `altpose_bench` combines:
- **Phase 1 — Retrospective 130-Target Paired Multi-Seed FoldBench Audit (`30` samples/target, `20,000`-draw paired bootstrap)**: Compares `Top-1` (confidence-ranked) against `Best-of-30` (oracle recall) and `Headroom = Best-of-30 - Top-1` (`Runs N' Poses`, Škrinjar et al. 2025) to separate true basin elimination from confidence-ranking noise.
- **Phase 2 — Live Same-Binary 21-Target, 6-Arm Multi-State Benchmark (`3,780` `8a2` structures + `30/30` `seed 50` pre-diffusion `[n, n, 64]` trunk distograms + `16a2` 30-sample ensembles)**: Evaluates every arm on the **exact same binary** against verified two-state crystallographic ground truths `(State_A, State_B)`.

---

## 2. Exact Sparse Activation Boundaries Audited in CUDA Source

Three architectural gates determine whether Hopper block-sparse `TriAttn` executes on a given target:
- **`8a2` (`--fast --approx=2`, FP8 Pairformer)**: Active natively for **`n in [769, 2048]`** (`AF3_FL_SP_MINN=769`), subject to whole-grid `R == n` chaining (`gridChainMax()`). Notably, `8wt6-assembly1` (`n_model = 1,838`) runs chunked dense (`TV = 0.0`) in `8a2` because `gridChainMax` chunks `R < n`, whereas `16a2` (`longChain16`) lifts `chainMax = 2048` and runs whole-grid sparse.
- **`16a2` (`--no-fp8 --approx=2`, 16-bit Pairformer)**: Active natively for **`n in [769, 2048]`** AND **`n in [577, 768]` whenever `((n - 1) % 64) < 48`** (`577..624, 641..688, 705..752`). Thus `7yf2-assembly1` (`596` protein + `32` ligand atom tokens = `628` model tokens, `(628 - 1) % 64 = 51 >= 48`) stays natively dense in `16a2` (`TV = 0.0`) while running sparse (`TV = 0.0581`) in `8a2` when `AF3_FL_SP_MINN=577` is forced.
- **Hopper Minimum Grid Gate (`h90Min() = 256`)**: Even when `AF3_FL_SP_MINN=193` is requested, `adk_ake` (`n = 214 < 256`) remains `0.00000`-TV bit-identical across all `8a2` arms — serving as an exact same-binary negative control — whereas `mad2_dimer` (`374t`) and `kaib_tetramer` (`432t`) with `MINN=257` actively execute Hopper block-sparse `TriAttn`.

This yields a clean **`13 + 1 + 6 + 1 = 21`** target stratification in `altpose_bench/targets_manifest.json`:
- **`13` natively sparse `n >= 769` targets** (`serca_e1_e2`, `serca_e1_e2_shallow16`, `htpg_dimer`, `htpg_dimer_shallow16`, `tm287_288_abc`, `hiv1_rt`, `acrb_monomer`, `kaibc_subcomplex`, `kaibc_subcomplex_shallow16`, `8sao-assembly1`, `hsa_dimer_ibp`, `hiv1_rt_nvp`, `9bt4-assembly1`);
- **`1` `8a2`-chunked / `16a2`-whole-grid boundary target** (`8wt6-assembly1`, `1,856t`);
- **`6` forced-`MINN` canonical `OC23`/fold-switch/ligand controls** (`lactoferrin` `691t`, `7yf2-assembly1` `596t` [`MINN=577`]; `kaib_tetramer` & `shallow16` `432t`, `mad2_dimer` & `shallow16` `374t` [`MINN=257`]);
- **`1` `< 256t` bit-exact hardware-gate control** (`adk_ake` `214t`).

---

## 3. Formal Multi-State Metrics (Pre-Diffusion Distograms & 3D Ensembles)

1. **Pre-Diffusion Trunk Distogram Probes (`--save-distogram`, `[n, n, 64]`, Zero Diffusion Noise)**:
   On state-discriminating pairs $\mathcal{D}_{AB} = \{(i,j) : |i-j| \ge 12,\ |d_A(i,j) - d_B(i,j)| \ge 6.0\text{ Å},\ \min(d_A, d_B) \le 18.0\text{ Å}\}$:
   - **Shannon Entropy**: $H_{\mathcal{D}}(p) = -\frac{1}{|\mathcal{D}_{AB}|}\sum_{(i,j)\in\mathcal{D}_{AB}}\sum_{b=1}^{64} p_{ij,b}\ln p_{ij,b}$
   - **Distogram CDF MSE vs. Dense (`ConforNets`, Lee et al. 2026)**: $\mathcal{L}_{\text{dist}} = \frac{1}{|\mathcal{D}_{AB}|}\sum_{(i,j)\in\mathcal{D}_{AB}}\frac{1}{64}\sum_{b=1}^{64}(\text{CDF}^{\text{arm}}_{ij,b} - \text{CDF}^{\text{dense}}_{ij,b})^2$
   - **Minor-Basin Probability Mass**: $M_{\text{minor}} = \frac{1}{|\mathcal{D}_{AB}|}\sum_{(i,j)\in\mathcal{D}_{AB}} \min\big(P(|d - d_A| \le 2.5\text{ Å}),\ P(|d - d_B| \le 2.5\text{ Å})\big)$
   - **State Log-Odds Polarization**: $|\ln(P_A / P_B)|$ across $\mathcal{D}_{AB}$.
2. **3D Ensemble Metrics (`30` samples/arm = `6` seeds `s50..s55` × `5` diffusion samples, Homodimer Permutation-Invariant)**:
   - **`EigenFold` `TM_ens`** $= \frac{1}{2}[\max_s \text{TM}(y_s, x_A) + \max_s \text{TM}(y_s, x_B)]$ and **`Dual-Min TM`** $= \min(\max_s \text{TM}_A, \max_s \text{TM}_B)$ (Jing et al. 2023).
   - **`AlphaFlow` Pareto Triad (`lDDT_Cα`)**: **Precision** $= \frac{1}{M}\sum_s \max_{c\in\{A,B\}}\text{lDDT}_{\text{C}\alpha}(y_s, x_c)$, **Recall** $= \frac{1}{2}\sum_{c\in\{A,B\}}\max_s \text{lDDT}_{\text{C}\alpha}(y_s, x_c)$, **Diversity** $= \mathbb{E}_{s\neq s'}[1 - \text{lDDT}_{\text{C}\alpha}(y_s, y_{s'})]$, plus **RMSF Pearson $r$** vs $|x_A - x_B|$ (Jing, Berger & Jaakkola 2024).
   - **`BioEmu2` State Log-Population Asymmetry**: $|\ln((n_A + 0.5)/(n_B + 0.5))|$ (Lewis et al. 2025; Gastegger et al. 2026).

---

## 4. Phase 1 Summary — 130-Target Paired Multi-Seed FoldBench Audit

| Comparison | Scope (`N` samples/target) | `Top-1` Delta `[95% CI]` | `Best-of-N` Oracle Delta `[95% CI]` | `Headroom (BestN - Top1)` | Sample Std Delta | Mechanistic Interpretation |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`8a2` vs `stock` (`n < 577` dense ctrl)** | `47` DockQ targets (`30` samp) | `+0.0029 [-0.0054, +0.0107]` | `+0.0068 [-0.0129, +0.0322]` | `0.0916 -> 0.0955` | `-0.0048` | Baseline `8a2` quantization noise floor |
| **`8a2` Sparse vs `stock` (`n >= 769` active)** | `22` DockQ targets / `47` ifaces (`30` samp) | **`+0.0011 [-0.0225, +0.0265]`** | **`-0.0002 [-0.0208, +0.0305]`** | **`0.1087 -> 0.1074 (-0.0013)`** | **`+0.0015`** | **Zero DockQ oracle collapse** (`Best-30` share `57.45% -> 59.57%`) |
| **`8a2` Sparse Ligands (`n >= 769` active)** | `4` ligand targets (`30` samp, `lDDT-PLI`) | **`+0.0097 [-0.0027, +0.0292]`** | **`+0.0348 [-0.0028, +0.0909]`** | **`0.0394 -> 0.0645 (+0.0251)`** | **`+0.0124`** | **Higher ligand oracle recall & pose spread** |
| **`C352` `16a2` `4-QT` vs `stock`** | `12` `subset-long` targets (`30` samp) | `-0.0698 [-0.1386, +0.0185]` | **`-0.0125 [-0.0276, +0.0123]`** | **`0.1323 -> 0.1895 (+0.0572)`** | `+0.0072` | **Ranking/decoy noise, NOT basin collapse** (`Best-30` share `100% -> 100%`) |
| **`PERQT=1` (`90%`) vs `4-QT` (`off`)** | `3` hard multimers (`8bvf, 8g86, 8wt6`, `15` samp) | **`+0.0606 [-0.0013, +0.1279]`** | **`+0.0273 [+0.0125, +0.0373]`** | `0.1612 -> 0.1278` | **`+0.0151`** | **Rescues BOTH `Top-1` ranking AND `Best-15` oracle recall** (`+7.14 pp` over stock) |

---

## 5. Phase 2 Summary — 21-Target, 6-Arm Same-Binary Multi-State Results (`3,780` Structures)

| Arm | Exact Configuration | Disto $H_{\mathcal{D}}$ (`16` 2-state) | Minor Mass $M_{\text{minor}}$ | Disto $|\ln(P_A/P_B)|$ | `CDF MSE` vs Dense ($\mathcal{D}_{AB}$) | `TM_ens` (`EigenFold`) | `Dual-Min TM` | `AlphaFlow` `Prec / Rec / Div` | `BioEmu2` `LogAsym` | Mean/Max RMSD (`cl@4Å`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`og_16a0`** | `--no-fp8 --approx=0`, `MODE=0` | `1.6729` | `0.0511` | `3.963` | — | `0.5927` | `0.5135` | `0.8162 / 0.7658 / 0.0670` | `3.762` | `9.85 / 17.68 Å` (`9.57`) |
| **`dense`** | `--fast --approx=2`, `MODE=0` | `1.7633` | `0.0538` | `3.932` | `0.000000` | `0.6149` | `0.5244` | **`0.8262`** `/ 0.7731 / 0.0804` | `3.845` | `10.66 / 20.10 Å` (`12.24`) |
| **`c354_sparse`** | `MODE=2, SOFT=1, FLOOR=70, THR=50, SEL=0x03` | **`1.7808`** | **`0.0550`** | **`3.905`** | `0.003046` | **`0.6226`** | **`0.5290`** | `0.8240 /` **`0.7740`** `/ 0.0874` | **`3.339`** | `11.79 / 21.84 Å` (`12.90`) |
| **`c354_perqt`** | `C354 + PERQT=1, QT_FLOOR=90, SHORT_NOFULL=1` | **`1.8082`** | **`0.0586`** | **`3.814`** | `0.003602` | **`0.6263`** | **`0.5410`** | `0.8224 /` **`0.7750`** `/ 0.0911` | `3.519` | `11.49 / 21.95 Å` (`12.95`) |
| **`c354_unfreeze`** | `C354 + AF3_FL_SP_SEL=0x3ff` (refresh recycles) | `1.7973` | `0.0556` | `3.899` | **`0.002451`** | `0.6252` | `0.5328` | `0.8229 / 0.7734 / 0.0881` | `3.492` | `11.98 / 21.56 Å` (`13.05`) |
| **`c354_aggr`** | `C354 + FLOOR=50, THR=120` (heavy tail clip) | `1.8320` | `0.0586` | `3.722` | **`0.005228`** | `0.6224` | `0.5367` | **`0.8171 (-0.0091)`** `/ 0.7720 / 0.0987` | `3.431` | `12.93 / 23.74 Å` (`13.48`) |

### Key Target-Level Highlights & Live `C358` (`THR=75, SEL=0x13`) Replay

- **`SERCA` Ca²⁺-ATPase (`1SU4` vs `3B9B`, `994t`) — `N=1` Native Sparse Switch**: `dense` locks into E1 (`29:1` in `8a2`, `30:0` in `16a2`), whereas `c354_sparse` (`21:9` `8a2`, `minRMSD_B = 3.97 Å` `16a2`, `RMSF r = 0.81–0.82`), `c354_perqt` (`Dual-Min TM = 0.751–0.760`, `RMSF r = 0.78–0.84`), and live `c358_live` (`16:14` E1:E2, `minRMSD_B = 3.32 Å`) unlock bimodal E1+E2 sampling. *(Honest scope note: across the 13 natively sparse `n >= 769` targets in `per_target_21_8a2.csv`, SERCA is currently the only protein exhibiting a full conformational state switch under native sparse `TriAttn`, and MSA subsampling alone (`serca_e1_e2_shallow16`) already shifts SERCA `0:30` into E2 under dense `MODE=0` (`minB = 4.65 Å`); multi-protein conformational replication beyond SERCA is needed to generalize this mechanism.)*
- **Metamorphic Fold-Switchers (`mad2_dimer` `374t` & `kaib_tetramer_shallow16` `432t`)**: `c354_perqt` achieves the highest dual-state fold-switch recall on `mad2_dimer` (`Dual-Min TM: 0.536 -> 0.638` deep MSA; `0.532 -> 0.647` shallow-16 MSA).
- **Empirical Bimodal FoldBench Multimers (`8sao-assembly1` `873t` & `7yf2-assembly1` `596t`)**: Both macro-clusters of `8sao-assembly1` (`cl@4Å = 2`, `mean RMSD 2.35–2.67 Å`) and all `18–21` `@4Å` clusters of `7yf2-assembly1` are completely preserved on the same binary.
- **Rigid Co-Folded Complex `9bt4-assembly1` (`1,016t`) Resolved on Live `C358`**: While `C354` `c354_sparse` spawned a minor secondary decoy cluster (`mean/max RMSD 12.59/26.80 Å`), replaying `9bt4-assembly1` on live `C358` (`THR=75, SEL=0x13` and 11-pass `0x7ff`) **completely eliminated the decoy cluster (`mean/max RMSD 0.92/1.50 Å` vs `dense` `0.86/1.44 Å`, `1` cluster)** while preserving `8sao-assembly1`'s two macro-clusters (`tm287_288_abc` and `kaibc_subcomplex` remain unimodal `30:0` and `0:60` across dense and sparse arms).
- **Off-Manifold Phase Transition (`c354_aggr`, `FLOOR=50, THR=120`)**: Crosses the 21-target mean `CDF MSE = 0.0052` (and `0.025` on the 6-target `8a2` sentinel panel in [`docs/03`](03_SPARSE_ATTENTION_LIMIT_MAP.md), or `0.015` on `16a2`) while dropping `AlphaFlow Precision` by `-0.0091`, establishing `CDF MSE(D_AB)` and `Δ AlphaFlow Precision >= -0.004` as quantitative early-warning gates.

Full per-target CSV/JSON outputs and the standalone path-agnostic scorer (`--self-test`) are provided under [`../altpose_bench/`](../altpose_bench/).
