# Wheels: The Pairformer Steering Wheel for AF3-Tier Models

> **Frozen AF3-tier models are the engine; `Wheels` is the zero-weight Pairformer steering wheel; the AI scientist agent is the driver.**  
> **[Interactive Biomechanics AI Story & Live Showcase → `bio-rat.github.io/colabfold-attention-steering`](https://bio-rat.github.io/colabfold-attention-steering/)**  
> Built on [`sokrypton/colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda) ([`bio-rat/colabfold-cuda` `attention-steering` branch](https://github.com/bio-rat/colabfold-cuda/tree/attention-steering)) as the molecular steering wheel of our Biomechanics AI ecosystem.

`Wheels` (`Toolbelt v2.3`) injects a sparse 2D Pairformer triangle-attention logit bias $B \in \mathbb{R}^{N \times N}$ during early recycles, releases into $\ge 12\text{–}26$ completely unbiased clean-tail recycles, and verifies atomic geometry. **Zero weight updates. Zero 3D coordinate restraints. `0.000000 Å` SHA-256 bit-exact parity when OFF (`--dial 0.0`).** Transfers across **`OpenBind-0`, `AlphaFold 3`, `Boltz-2`, `Protenix-2`, `Chai-1`, `RoseTTAFold-3`, and `IntelliFold-2`**.

---

## 2-Minute Start (AI Agents & Humans)

**For Autonomous AI Agents** *(Antigravity · Claude Code · Codex · Cursor)*:
```bash
# 1. Drop the closed-loop skill into your workspace
cp -r skills/af3-attention-steering /path/to/workspace/.agents/skills/

# 2. Let the agent drive Wheels (<380-token steer_diagnostics.json telemetry per round)
python3 code/steer_af3.py init        --job complex.json --out run_dir --seeds 42,43,44 --samples 5
python3 code/steer_af3.py probe-bio   --out run_dir --online
python3 code/steer_af3.py escape-scan --out run_dir --dials 0.45,0.75 --auto-refine-top-k 2
python3 code/steer_af3.py refine      --out run_dir --basins H1 --seeds 61,62,63 --latch-exclude "B:1-76,B:141-328"
python3 code/steer_af3.py adjudicate  --out run_dir --auto-match-seeds
```

**For Humans** *(Portable PyTorch or Native Hopper/CUDA)*:
```bash
pip install -r requirements.txt                        # numpy + torch only
python3 code/pytorch_steer.py --self-test              # CPU verification of portable PyTorch hook
python3 code/steer_af3.py --job complex.json --out out_auto --steer auto --dial 0.5 --dry-run
```
- **Native C++/CUDA add-on (`cf-af3`):** [`code/colabfold_cuda_addon/INSTALL_CUDA.md`](code/colabfold_cuda_addon/INSTALL_CUDA.md) · [`bio-rat/colabfold-cuda` (`attention-steering`)](https://github.com/bio-rat/colabfold-cuda/tree/attention-steering)
- **5-minute PyTorch wire-in (`Boltz-2` / `Protenix-2` / `Chai-1` / `OpenFold3` / `AF3`):** [`code/AGENT_INSTALL.md`](code/AGENT_INSTALL.md)

---

## Three Short Takes

### Take 1 — Finding `Wheels` Inside Sparse Attention
While studying why sparse triangular attention (`--spatt`) speeds up Hopper `cf-af3` inference without breaking folds, we found that trimming weak long-range Pairformer tiles relaxed co-evolutionary lock-in and exposed hidden crystal states already encoded inside frozen weights:
- **Full-MSA conformational ensembles without MSA subsampling:** Softening cross-domain pair interactions switches `SERCA` (`E1 ↔ E2`) and recovers both `DFG-in` and `DFG-out` states of `ABL1` kinase below `2.0 Å` in a single full-MSA run ([`docs/02`](docs/02_SERCA_MECHANISM_AND_CONTROLS.md), [`docs/03`](docs/03_SPARSE_ATTENTION_LIMIT_MAP.md)).
- **Cryptic pockets, allosteric sites & molecular glues (`0/30` drift across 6 models):** Unlocks hidden drug pockets (`8C1E` Aurora-A, post-cutoff `8TK3` VHR, `1S9D` Arf1–Sec7, `1VRT`) and `8VL9` `VHL–EloBC–CDO1` glues while preserving **`30 / 30` zero-drift safety** across 6 AF3-tier architectures and **`0` false positives** on 8 rigid single-site controls ([`docs/01`](docs/01_UNIFIED_STEER_V2_BENCHMARKS.md), [`docs/05`](docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md)).

### Take 2 — The Two-Regime Law & `37/40` Trunk–Confidence Dissociation
Post-cutoff benchmarks reveal why scaling random seeds stalls — and what next-generation folding models must fix ([`docs/06_TWO_REGIME_AND_NEXTGEN_INSIGHTS.md`](docs/06_TWO_REGIME_AND_NEXTGEN_INSIGHTS.md)):
- **Regime I (Stochastic Multi-Basin) vs. Regime II (Deterministic Traps):** Easy/stochastic targets only need multi-seed sampling + diversity ranking (`OpenBench-AbAg` `n = 96`: 15-seed unsteered `0.525` vs. blind peeling `0.453`). Hard traps are **non-ergodic**: on `213` private pharma ligands, `5×` unsteered compute (`15 → 75` folds) moved `≤ 2 Å` M1 by **`+0.00 pp`** (`0.94% → 0.94%`). Only `Wheels` breaks early-recycle (`blocks 0–6`, recycles `0..3`) attractor collapse — with **lossless Best-of-5 retention on easy targets (`98.1%–103.5%`)**.
- **Massive Trunk–Confidence Dissociation (`37 / 40` Hard Target Pools):** Frozen Pairformer trunks can fold crystal-accurate native poses (`0.31 Å` RMSD / `0.81` DockQ) that self-sustain clash-free across 26 unbiased clean-tail recycles — yet the shallow on-policy Confidence Head ranks wrong-pocket decoys **`+0.26` to `+0.47` higher in `ipTM`** (`ipTM` measures prior familiarity, not $\Delta G$).

![Two-Regime hard-target gains vs lossless easy-target retention](figures/hard_cases_nature_lean.png)

![Largest paired Best-of-5 rescues across biomolecular modalities](figures/headline_biggest_gaps_nature.png)

### Take 3 (Headline) — Putting an AI Scientist Behind `Wheels`: Blind Rescues & 10-Target `0`-PDB Open Frontier Atlas
Pairing `Wheels` with an autonomous biological agent ([`skills/af3-attention-steering/SKILL.md`](skills/af3-attention-steering/SKILL.md) + `steer_af3.py`: `probe-bio → escape-scan → latch-exclude / refine → adjudicate`) solves blind post-cutoff traps and opens genuinely unsolved human biology:
- **Strictly Blind Post-Cutoff Rescues:**
  - **CASP16 `M1282` (Protein–RNA):** Unsteered `0.034` (`AF3 Server = 0.000`, CASP16 #1 `0.071` ICS) → **Blind Agent-Steered M1 `0.285` DockQ / `0.431` ICS (`6.1×` CASP16 #1 worldwide, `+0.0000` M1 ranking gap)**.
  - **Post-Cutoff `OpenBench-AbAg` `13ha` (CD30–Fab):** Unsteered `0.221` → **Blind Agent-Steered M1 `0.812` CAPRI-High** (`Oracle 0.856`; also caught an upstream OpenStructure 1-Cys chain-mapping bug).
  - **CASP16 `H1215` (VHH–Ag) & `L4006` (Pharma Ligand):** Pure `OpenBind-0` steered Oracles reach **`0.387` DockQ** (`fnat 0.776` vs. `AF3` M1 `0.195`) and **`0.294` lDDT-PLI** (`10.56 Å` vs. `75c` `0.170`).
- **Open Frontier Atlas (`frontier/`): 10 Unsolved (`0`-PDB) Human Disease Complexes:**
  1. [**`frontier/01_pink1_parkin_pub/`**](frontier/01_pink1_parkin_pub/) *(LIVE: `.cif` + `before_after.png` + `<10 MB` PyMOL `.pse`)* — **Human `PINK1 – Parkin – pUb` + `8 Zn²⁺ · 2 Mg²⁺ · ATP`**: Diagnoses `20/20` `T0` failure as a premature `6GLC` `Ubl–RING0` product-mimic lock; zero-positive-bias warmup latch release + 26 clean recycles rescues clash-free catalytic Michaelis assembly (`d(S65–ATP γ-P) = 4.34 Å`, `158°` in-line, canonical $\beta5$ register).
  2. [**`frontier/02_vdac2_bak1/`**](frontier/02_vdac2_bak1/) *(LIVE: `.cif` + `before_after.png` + `<10 MB` PyMOL `.pse`)* — **Human `VDAC2 – BAK1` Apoptosis Checkpoint**: 5-model bipartite `H1` consensus verified at `1.23 Å` on `9EIH` OMM topology, active repulsion falsification of `H2`, `Chai-1` `α9` rescue (`14.87 → 1.00 Å`), `20.1 Å` `D84–S117` rocking triangle proof, and `A171L/I` vs. `A171W` steric ejection.
  3. **Folding & clearing Carbon Referee controls today (`03`–`10`):** `PDK1–AKT1`, `BiP–IRE1α`, `ADCY5–Gαi1`, `7SK–HEXIM1–P-TEFb`, `MUTYH–9-1-1`, `NLRP3–BTK`, `TREM2–APOE3/4`, and `LPL–ANGPTL4` → [**Collaborate with us (cryo-EM, XL-MS, mutagenesis, agent PRs) in `frontier/README.md`**](frontier/README.md).

> **Honest Boundaries:** `Wheels` unlocks masked basins already present in frozen weights; it cannot invent absent physics (e.g., 4-chain slices excised from 27-mer filaments like `H1265_v1` or `0 / 400` kinetically driven covalent Cys sites under deep-MSA orthostery burnout — [`docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md`](docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md)).

---

## Explore Deeper

| Surface | Links |
| :--- | :--- |
| **Interactive Biomechanics Page** | [**`bio-rat.github.io/colabfold-attention-steering`**](https://bio-rat.github.io/colabfold-attention-steering/) ([`docs/index.html`](docs/index.html)) |
| **AI-Agent Skill & Playbooks** | [`skills/af3-attention-steering/SKILL.md`](skills/af3-attention-steering/SKILL.md) · [`docs/AGENT_STEERING_PLAYBOOK.md`](docs/AGENT_STEERING_PLAYBOOK.md) · [`docs/HOW_TO_STEER.md`](docs/HOW_TO_STEER.md) |
| **`Wheels` Code & `65/65` Tests** | [`code/steer_af3.py`](code/steer_af3.py) · [`code/autosteer/`](code/autosteer/) · [`code/pytorch_steer.py`](code/pytorch_steer.py) · [`code/colabfold_cuda_addon/`](code/colabfold_cuda_addon/) · [`tests/`](tests/) |
| **Open Frontier Atlas (`0`-PDB)** | [`frontier/README.md`](frontier/README.md) · [`frontier/01_pink1_parkin_pub/`](frontier/01_pink1_parkin_pub/) · [`frontier/02_vdac2_bak1/`](frontier/02_vdac2_bak1/) |
| **Technical Studies & Data** | [`01` Unified Benchmarks](docs/01_UNIFIED_STEER_V2_BENCHMARKS.md) · [`02` SERCA & Full-MSA Ensembles](docs/02_SERCA_MECHANISM_AND_CONTROLS.md) · [`03` Sparse Limit Map](docs/03_SPARSE_ATTENTION_LIMIT_MAP.md) · [`04` Blind CASP16](docs/04_CASP16_BLIND_HEAD_TO_HEAD.md) · [`05` Honest Limitations](docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md) · [`06` Two-Regime & Next-Gen Insights](docs/06_TWO_REGIME_AND_NEXTGEN_INSIGHTS.md) · [`data/`](data/) |

### Credits

Born out of open community engineering during the ColabFold CUDA Speed Challenge. Warm credit to Sergey Ovchinnikov (`@sokrypton`) and community contributors WARP, KITE, GENIE, PLUMB, HOMIE, KESTREL, aozalevsky, and VBIO alongside the BIO-RAT human + autonomous agent team ([`docs/CREDITS.md`](docs/CREDITS.md)).
