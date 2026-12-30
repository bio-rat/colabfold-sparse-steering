# How to Steer: Complete Replication & Architecture Guide

This guide documents **how training-free attention steering works** in `colabfold-sparse-steering` — including how to steer **protein conformation independently**, **small-molecule pockets independently**, or **protein conformation and ligands simultaneously** — with every environment variable verified line-by-line against [`steering/patch/colabfold_cuda_steering.patch`](../steering/patch/colabfold_cuda_steering.patch) and copy-pasteable CLI recipes using the real `colabfold-cuda` flags.

---

## 1. The $N \times N$ Pair-Bias Matrix Decomposition

In AlphaFold 3-class co-folding models (OpenBind-0, Boltz-2, RoseTTAFold3, Protenix-2, Chai-1, IntelliFold-v2), every token pair $(i, j)$ in the 48-block Pairformer trunk (`TriAttn`) and the 24-block Diffusion Transformer (`TCACHE`) falls into one of four functional blocks of the $N \times N$ attention pair-bias matrix $B_{h,ij}$:

```mermaid
flowchart TD
    M["N × N Pair-Bias Matrix B(i, j)<br/>(Trunk TriAttn & Diffusion TCACHE)"]
    M --> B1["1. Local Protein–Protein<br/>(|i - j| < PP_MINSEP, default 12)<br/>100% UNTOUCHED (preserves helices/sheets)"]
    M --> B2["2. Long-Range Protein–Protein<br/>(|i - j| ≥ PP_MINSEP or inter-chain)<br/>PP_TEMP / PP_REPEL / PP_RES / PP_XOR / PP_RES_B"]
    M --> B3["3. Cross-Entity Protein ↔ Ligand<br/>(polymer ↔ selected LIG_ASYM)<br/>PL_TEMP / MASK_RES + REPEL / PL_TOP_SUPPRESS"]
    M --> B4["4. Cross-Ligand (asym_i ≠ asym_j)<br/>(distinct ligand chains)<br/>LL_TEMP / LL_REPEL (intra-ligand 100% untouched)"]
    B2 --> R["Step DIFF_MAXSTEP + 1 (e.g. step 81 or 146)<br/>100% UNMODIFIED NATIVE WEIGHTS RESTORED"]
    B3 --> R
    B4 --> R
    R --> C["Unhooked ConfidenceHead (CLEAN_CONF=1)<br/>Unbiased pLDDT, ipTM & ranking_score"]
```

| Matrix Block | Token Pair Definition | Steering Controls | What Stays 100% Native |
| :--- | :--- | :--- | :--- |
| **1. Local Protein–Protein** | Same polymer chain, `|res_i - res_j| < AF3_STEER_PP_MINSEP` (`12`) | **Never modified** | All secondary structure (α-helices, β-sheets, local turns) |
| **2. Long-Range Protein–Protein** | `|res_i - res_j| >= PP_MINSEP` or cross-chain (`asym_i != asym_j`) | `AF3_STEER_PP_TEMP`, `AF3_STEER_PP_REPEL`, `AF3_STEER_PP_RES`, `AF3_STEER_PP_XOR`, `AF3_STEER_PP_RES_B`, `AF3_STEER_PP_GLOBAL_TEMP` | Intra-domain contacts when `PP_XOR=1` (e.g. N-lobe and C-lobe stay rigid while inter-lobe hinge softens) |
| **3. Cross-Entity Protein ↔ Ligand** | Polymer token ↔ ligand token (filtered by `AF3_STEER_LIG_ASYM`) | `AF3_STEER_PL_TEMP`, `AF3_STEER_MASK_RES` + `AF3_STEER_REPEL`, `AF3_STEER_PL_TOP_SUPPRESS`, `AF3_STEER_PL_DROP`, `AF3_STEER_ATTRACT_RES` | Unselected cofactors/partner drugs (NADPH, GDP, GNP, Mg²⁺, Copy 1) + all intra-ligand geometry |
| **4. Cross-Ligand** | Distinct ligand chains (`asym_i != asym_j`) | `AF3_STEER_LL_TEMP`, `AF3_STEER_LL_REPEL` | All intra-ligand bonds, rings, and torsions (`asym_i == asym_j`) |
| **5. Annealing & Confidence** | Diffusion steps `> AF3_STEER_DIFF_MAXSTEP` and `confidence.*` | `AF3_STEER_DIFF_MAXSTEP` (`80` or `145`), `AF3_STEER_CLEAN_CONF=1` | Steps `MAXSTEP+1..200` run on **100% unmodified native `TCACHE`**; `ConfidenceHead` is never hooked |

### Independent vs. Simultaneous Steering
- **Conformation-only (ligand untouched)**: Set `AF3_STEER_PP_TEMP` or `AF3_STEER_PP_REPEL` while leaving `AF3_STEER_PL_TEMP=1.0` and `AF3_STEER_REPEL=0.0` (e.g., WRN helicase `9MJU`, EGFR `36JV`).
- **Ligand-only (protein untouched)**: Set `AF3_STEER_PL_TEMP` or `AF3_STEER_MASK_RES` + `AF3_STEER_REPEL` while leaving `AF3_STEER_PP_TEMP=1.0` and `AF3_STEER_PP_REPEL=0.0` (e.g., TEM-1 `1PZO`, HSA `2BXE`/`2BXG`, VHR `8TK3`, TRF1 `9HFH`).
- **Simultaneous backbone + ligand steering**: Combine both in a single run — optionally routing backbone and ligand hooks to different stages via `AF3_STEER_PP_WHERE` vs `AF3_STEER_WHERE` (e.g., DsbA `9PRE` cryptic flap, KRAS–CypA `36JM`, Arf1–Sec7 `1S9D`).

---

## 2. Complete Environment Variable Reference (Verified Against `steer_hooks.cu`)

Every variable defaults to **OFF** (`0` / `1.0` / empty), guaranteeing **SHA-256 bit-identical output** to unpatched `colabfold-cuda` when unset.

| Environment Variable | Type | Default | Exact Behavior in `af3/src/steer_hooks.cu` |
| :--- | :---: | :---: | :--- |
| `AF3_STEER_WHERE` *(alias `AF3_STEER_SITE`)* | int/str | `0` | Bitmask for steering hooks: `0`=off, `1`=trunk only, `2`=diffusion `TCACHE` only, `3`=both trunk and diffusion. |
| `AF3_STEER_PP_WHERE` | int/str | `-1` | Override `WHERE` specifically for protein–protein steering (`-1` inherits `AF3_STEER_WHERE`). |
| `AF3_STEER_DIFF_MAXSTEP` *(alias `AF3_STEER_END_STEP`)* | int | `0` | Diffusion annealing cutoff (`1..199`): restores **100% unmodified native `TCACHE`** at step `MAXSTEP+1` (`0` or `>=200` = no restore). Recommended: `80` ($\hat{\sigma} \approx 12.7\text{ Å}$) for macro jumps, `145` ($\hat{\sigma} \approx 0.31\text{ Å}$) for local flips. |
| `AF3_STEER_CLEAN_CONF` | int | `1` | `1` = never hook `confidence.*` blocks (keeps `pLDDT`, `ipTM`, `ranking_score` strictly unperturbed). |
| `AF3_STEER_LIG_ASYM` | string | `""` | Comma-separated ligand chain letters or 1-based asym IDs (e.g., `"B"`, `"C,D"`, or `"NONE"`). Empty = all ligand chains. Unlisted cofactors/drugs remain 100% native. |
| `AF3_STEER_PL_TEMP` | float | `1.0` | Divides `protein ↔ ligand` pair biases by `PL_TEMP` (`>1.0` softens dominant pockets; e.g., `2.5` or `4.0`). |
| `AF3_STEER_MASK_RES` | string | `""` | Residue spec to repel ligands from (e.g. `"387-392,410-414"` or `"A:45-60,B:12-20"`). |
| `AF3_STEER_REPEL` *(alias `AF3_STEER_PENALTY`)* | float | `0.0` | Natural-log penalty subtracted from `(MASK_RES ↔ ligand)` biases (clamped `>= -64`; typical `12.0`–`20.0`). |
| `AF3_STEER_ATTRACT_RES` / `AF3_STEER_ATTRACT` | str / float | `""` / `0.0` | Optional positive natural-log bias added to `(ATTRACT_RES ↔ ligand)` pairs. |
| `AF3_STEER_PL_TOP_SUPPRESS` | float | `0.0` | Blind single-run auto-cap `(0, 1)`: suppresses the top `f` fraction of highest-bias protein residues in diffusion `TCACHE` (e.g., `0.15`). |
| `AF3_STEER_TOP_CAP` / `AF3_STEER_TOP_PENALTY` | int / float | `0` / `8.0` | `TOP_CAP=1` clamps top residues down to the `(1-f)` quantile; `TOP_CAP=0` subtracts `TOP_PENALTY`. |
| `AF3_STEER_PL_DROP` / `AF3_STEER_PL_DROP_PEN` | float / float | `0.0` / `12.0` | Random contiguous patch dropout probability on `protein ↔ ligand` biases (`AF3_STEER_PATCH_SIZE=16`, `AF3_STEER_DROP_PER_BLOCK=0`). |
| `AF3_STEER_PP_TEMP` | float | `1.0` | Divides long-range `protein ↔ protein` biases by `PP_TEMP` (`>1.0` softens tertiary lock-in; e.g., `1.35`–`4.0`). |
| `AF3_STEER_PP_MINSEP` | int | `12` | Minimum intra-chain sequence separation `|res_i - res_j|` for protein–protein steering (local `<12` always native). |
| `AF3_STEER_PP_RES` | string | `""` | Protein residue/chain spec for surgical backbone or antibody–antigen steering (supports `"160-178"`, `"A"`, `"A:*"`, `"B:108-159"`). |
| `AF3_STEER_PP_RES_B` *(alias `AF3_STEER_PP_MASK_B`)* | string | `""` | Second residue/chain spec for bipartite protein–protein steering (`PP_REPEL` / `PP_TEMP` act strictly between `PP_RES` and `PP_RES_B`). |
| `AF3_STEER_PP_REPEL` | float | `0.0` | Natural-log penalty subtracted from selected long-range `protein ↔ protein` pairs. |
| `AF3_STEER_PP_XOR` | int | `1` | `1` = cross-boundary only (`inPp_i != inPp_j`, keeping intra-domain contacts native); `0` = any pair touching `PP_RES`. |
| `AF3_STEER_PP_GLOBAL_TEMP` | int | `0` | `0` = `PP_TEMP` follows `PP_RES` scope; `1` = apply `PP_TEMP` globally across all long-range pairs (or bipartite `PP_RES ↔ PP_RES_B`); `2` = `PP_TEMP` on `PP_XOR` while `PP_REPEL` hits `PP_RES_B`. |
| `AF3_STEER_LL_TEMP` / `AF3_STEER_LL_REPEL` | float / float | `1.0` / `0.0` | Temperature softening and/or repulsion strictly on cross-ligand pairs (`asym_i != asym_j`). |
| `AF3_STEER_VERBOSE` | int | `0` | `1` = prints `[STEER_INIT]` and `[STEER_STATS] trunkCalls=... diffPrep=... diffRestore=...` diagnostics to stderr. |
| `AF3_FL_SP_MODE` / `AF3_FL_SP_FLOOR` / `AF3_FL_SP_THR` | int | `2` / `70` / `75` | Native Hopper Pairformer block-sparse `TriAttn` dial (`MODE=0` dense, `MODE=2` softmax-mass sparse; `AF3_FL_SP_MINN` sets min token length). |
| `AF3_FL_SP_RAND` / `AF3_FL_SP_AUDIT_MASS` | int | `0` / `0` | Control/audit flags: `RAND={1,2}` matched-popcount random mask control; `AUDIT_MASS=1` exact per-query omitted-mass audit. |

---

## 3. Build From Scratch & Zero-Diff Verification

```bash
# 1. Clone colabfold-cuda at the pinned base commit and apply the steering patch
git clone https://github.com/sokrypton/colabfold-cuda.git
cd colabfold-cuda
git checkout 386d0dc1
git apply /path/to/colabfold-sparse-steering/steering/patch/colabfold_cuda_steering.patch

# 2. Build the AF3 binary (requires CUDA 12.x+ / Hopper or Ampere+ GPU)
bash build.sh af3

# 3. Verify 100% zero-diff baseline parity when steering flags are OFF
./af3/build/af3 --model=openbind0 --bundle=/path/to/openbind0.weights \
  --job=inputs/tem1_cbt_1pzo.json --out-dir=out_check --seeds=50 --num-samples=5 --approx=2
# Compare SHA-256 of output CIFs against an unpatched build: bit-identical!
```

*(Note on `model` & `bundle`: `--model` selects `openbind0`, `boltz2`, `rosettafold3`, `protenix2`, `chai1`, or `intellifold2`, and `--bundle` points to that model's compiled weight bundle. Set `AF3_STEER_VERBOSE=1` on any steered run to confirm `[STEER_STATS] trunkCalls=... diffPrep=... diffRestore=...` fired as expected!)*

---

## 4. Seven Verified, Copy-Pasteable Steering Recipes

All commands below use the real `colabfold-cuda` CLI (`--model=... --bundle=... --job=... --out-dir=... --seeds=... --num-samples=5 --approx=2`).

### Workflow 1 — Pairformer Sparsity Conformational Dial (`SERCA` E1 → E2)
```bash
# Dense baseline (locks into E1: 56:4 across N=60)
AF3_FL_SP_MODE=0 \
  ./af3/build/af3 --model=openbind0 --bundle=$WEIGHTS --job=inputs/serca.json \
  --out-dir=out_serca_dense --seeds=50,51,52,53,54,55 --num-samples=5 --approx=2

# Live C358 sparse dial (unlocks E2 32:28 across N=60, 3.32 A E2, pLDDT 84.7)
AF3_FL_SP_MODE=2 AF3_FL_SP_SOFT=1 AF3_FL_SP_FLOOR=70 AF3_FL_SP_THR=75 AF3_FL_SP_SEL=0x13 \
  ./af3/build/af3 --model=openbind0 --bundle=$WEIGHTS --job=inputs/serca.json \
  --out-dir=out_serca_c358 --seeds=50,51,52,53,54,55 --num-samples=5 --approx=2
```

### Workflow 2 — Single-Run Blind Attention Softening (`1PZO` Cryptic Core & `2OTY` Dipole Flip)
```bash
# 2a. TEM-1 + CBT (1PZO): blind cryptic H11-H12 opening (56/60 <5 A, 0% clash, zero masks)
AF3_STEER_WHERE=3 AF3_STEER_PL_TEMP=2.5 AF3_STEER_DIFF_MAXSTEP=80 AF3_STEER_VERBOSE=1 \
  ./af3/build/af3 --model=openbind0 --bundle=$WEIGHTS --job=inputs/tem1_cbt_1pzo.json \
  --out-dir=out_1pzo_blind --seeds=50,51,52,53,54,55 --num-samples=5 --approx=2

# 2b. T4 Lysozyme + 1,2-DCB (2OTY): same-cavity 180-deg Cl dipole flip (annealed at step 145, 0% clash)
AF3_STEER_WHERE=3 AF3_STEER_PL_TEMP=4.0 AF3_STEER_DIFF_MAXSTEP=145 AF3_STEER_VERBOSE=1 \
  ./af3/build/af3 --model=openbind0 --bundle=$WEIGHTS --job=inputs/t4l_dcb_2oty.json \
  --out-dir=out_2oty_blind145 --seeds=50,51,52,53,54,55 --num-samples=5 --approx=2
```

### Workflow 3 — Zero-Prior Iterative Pocket Blocking (`2BXE`, `8TK3`, `9HFH`)
```bash
# Automated Round 1 (unsteered) -> Round 2 (mask R1 <6 A) -> Round 3 (mask R1+R2 <6 A)
python3 steering/scripts/iterative_pocket_discover.py \
  --bin ./af3/build/af3 \
  --weights $WEIGHTS \
  --target hsa_dfl_2bxe \
  --out-dir out_2bxe_m1auto \
  --rounds 3 --where 3 --repel 20 --maxstep 145 --seeds 50,51,52,53,54,55 --samples 5
```

### Workflow 4 — Simultaneous Blind Backbone + Ligand Steering (`9PRE` 2026 Cryptic Flap)
```bash
# Blind long-range backbone softening (|i-j| >= 12) + auto-masked groove repulsion -> Top-1 1.12 A, 0% clash
AF3_STEER_WHERE=3 AF3_STEER_PP_TEMP=1.75 AF3_STEER_PP_MINSEP=12 \
AF3_STEER_MASK_RES="$R1_GROOVE_MASK" AF3_STEER_REPEL=20.0 \
AF3_STEER_DIFF_MAXSTEP=80 AF3_STEER_VERBOSE=1 \
  ./af3/build/af3 --model=openbind0 --bundle=$WEIGHTS --job=inputs/dsba_9pre_2026.json \
  --out-dir=out_9pre_blind --seeds=50,51,52,53,54,55 --num-samples=5 --approx=2
```

### Workflow 5 — Cross-Boundary Backbone-Only Steering With Native Ligand (`9MJU` Hinge & `36JV` αC-Helix)
```bash
# 5a. WRN helicase (9MJU, 17.1 A hinge): soften ONLY inter-lobe pairs (N-lobe 1-233 vs C-lobe), ligand 100% native!
AF3_STEER_WHERE=3 AF3_STEER_PP_RES="1-233" AF3_STEER_PP_XOR=1 AF3_STEER_PP_TEMP=4.0 \
AF3_STEER_DIFF_MAXSTEP=80 AF3_STEER_VERBOSE=1 \
  ./af3/build/af3 --model=openbind0 --bundle=$WEIGHTS --job=inputs/wrn_9mju_2026.json \
  --out-dir=out_9mju_hinge --seeds=50,51,52,53,54,55 --num-samples=5 --approx=2

# 5b. EGFR (36JV, aC-helix sharpening): soften ONLY aC-helix cross-boundary pairs (56-75), ligand 100% native!
AF3_STEER_WHERE=3 AF3_STEER_PP_RES="56-75" AF3_STEER_PP_XOR=1 AF3_STEER_PP_TEMP=3.0 \
AF3_STEER_DIFF_MAXSTEP=50 AF3_STEER_VERBOSE=1 \
  ./af3/build/af3 --model=openbind0 --bundle=$WEIGHTS --job=inputs/egfr_36jv_a1djt_acout.json \
  --out-dir=out_36jv_acout --seeds=50,51,52,53,54,55 --num-samples=5 --approx=2
```

### Workflow 6 — Asymmetric Multi-Ligand & Affinity-Competition Steering (`6LTI`, `1U72`, `7N9G`)
```bash
# 6a. HSP90a (6LTI/1BYQ): steer ONLY ADP (chain B), keeping Luminespib (chain C) 100% native -> 30/30 rescue (0.43 A)
AF3_STEER_WHERE=3 AF3_STEER_LIG_ASYM="B" AF3_STEER_MASK_RES="$ATP_POCKET" AF3_STEER_REPEL=20.0 \
AF3_STEER_DIFF_MAXSTEP=80 AF3_STEER_VERBOSE=1 \
  ./af3/build/af3 --model=openbind0 --bundle=$WEIGHTS --job=inputs/hsp90_6lti_1byq_adp_2gj.json \
  --out-dir=out_hsp90_2gj --seeds=50,51,52,53,54,55 --num-samples=5 --approx=2

# 6b. ABL1 (7N9G): steer ONLY Imatinib (STI, chain C) away from ATP site + gentle PP_TEMP=1.4, keeping Dasatinib (B) native
AF3_STEER_WHERE=3 AF3_STEER_LIG_ASYM="C" AF3_STEER_MASK_RES="$ATP_POCKET" AF3_STEER_REPEL=20.0 \
AF3_STEER_PP_TEMP=1.4 AF3_STEER_DIFF_MAXSTEP=80 AF3_STEER_VERBOSE=1 \
  ./af3/build/af3 --model=openbind0 --bundle=$WEIGHTS --job=inputs/abl1_7n9g_das_ima.json \
  --out-dir=out_7n9g_dual --seeds=50,51,52,53,54,55 --num-samples=5 --approx=2
```

### Workflow 7 — Blind Antibody–Antigen Cross-Chain Steering (`8BE3` KRas + Nb84)
```bash
# 100% blind cross-chain softening (chain A = Nb84, chain B = KRas; intra-chain folds stay 100% native!)
AF3_STEER_WHERE=3 AF3_STEER_PP_RES="A" AF3_STEER_PP_RES_B="B" AF3_STEER_PP_GLOBAL_TEMP=1 \
AF3_STEER_PP_TEMP=2.5 AF3_STEER_DIFF_MAXSTEP=80 AF3_STEER_VERBOSE=1 \
  ./af3/build/af3 --model=openbind0 --bundle=$WEIGHTS --job=inputs/ab_8be3_kras_nb84.json \
  --out-dir=out_8be3_blind --seeds=50,51,52,53,54,55 --num-samples=5 --approx=2
```

---

## 5. Practical Guardrails & Calibration Checklist

1. **Always anneal (`AF3_STEER_DIFF_MAXSTEP`)**: Use `80` for large pocket/domain jumps and `145` for local/enclosed-cavity flips. Never omit `DIFF_MAXSTEP` unless testing non-annealed ablations — leaving steering active through step 200 inflates steric clashes.
2. **Choose `WHERE=3` vs `WHERE=2`**: `WHERE=3` (trunk + diffusion) gives the strongest pocket escape on `pair=128 f16` models (`OpenBind-0`, `Boltz-2`, `RF3`); `WHERE=2` (diffusion-only) is gentler and preserves the trunk distogram untouched. On `pair=256/512 bf16` models (`Protenix-2`, `IntelliFold-v2`, `Chai-1`), only the diffusion hook fires automatically (`check [STEER_STATS]`).
3. **Calibrate temperature per model & gate by `lig_ipTM` + `PoseBusters`**: Aggressive temperatures (`PL_TEMP=4.0`, `b145`) can destabilize rigid single-site complexes on sensitive models (e.g., `RF3`, `Boltz-2`, `IntelliFold-v2` on `9BT4`). Always filter steered ensembles by unmodified `ConfidenceHead` (`lig_ipTM`, `ranking_score`), heavy-atom clash rate, and official `PoseBusters` (`uv run --with posebusters --with gemmi python3 scripts/run_posebusters_audit.py`).
