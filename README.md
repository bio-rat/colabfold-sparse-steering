# ColabFold Attention Steering (`Toolbelt v2.3`)

> **We discovered the car; the AI agent is the driver.**  
> **[Interactive Story & Live Biomechanics Showcase → `bio-rat.github.io/colabfold-attention-steering`](https://bio-rat.github.io/colabfold-attention-steering/)**  
> Zero-weight 2D Pairformer triangle-attention steering + closed-loop AI-agent toolbelt for AlphaFold 3-tier biomolecular co-folding models — built on [`sokrypton/colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda) ([`bio-rat/colabfold-cuda` `attention-steering` branch](https://github.com/bio-rat/colabfold-cuda/tree/attention-steering)).

Injects a sparse 2D logit bias $B \in \mathbb{R}^{N \times N}$ during early Pairformer recycles, releases into $\ge 12\text{–}26$ completely unbiased clean-tail recycles, and verifies atomic geometry. **Zero weight updates. Zero 3D coordinate restraints. `0.000000 Å` SHA-256 bit-exact parity at `--dial 0.0`.** Transfers across **`OpenBind-0`, `AlphaFold 3`, `Boltz-2`, `Protenix-2`, `Chai-1`, `RoseTTAFold-3`, and `IntelliFold-2`**.

---

## 2-Minute Start (AI Agents & Humans)

**For Autonomous AI Agents** *(Antigravity · Claude Code · Codex · Cursor)*:
```bash
# 1. Drop the closed-loop skill into your workspace
cp -r skills/af3-attention-steering /path/to/workspace/.agents/skills/

# 2. Drive the Two-Regime protocol (compact <380-token steer_diagnostics.json telemetry)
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
- **Native C++/CUDA add-on (`cf-af3`):** [`code/colabfold_cuda_addon/INSTALL_CUDA.md`](code/colabfold_cuda_addon/INSTALL_CUDA.md) or [`bio-rat/colabfold-cuda` (`attention-steering`)](https://github.com/bio-rat/colabfold-cuda/tree/attention-steering)
- **5-minute PyTorch integration (`Boltz-2` / `Protenix` / `Chai-1` / `OpenFold3` / `AF3`):** [`code/AGENT_INSTALL.md`](code/AGENT_INSTALL.md)

---

## Five Short Takes

### 1. The Two-Regime Law of Co-Folding Landscapes
Post-cutoff benchmarks reveal that targets split sharply into two dynamical regimes detectable directly from unsteered `T0` dispersion:
- **Regime I (Stochastic Multi-Basin):** Random seeds are ergodic. Multi-seed sampling + macro-diversity ranking suffices (`OpenBench-AbAg` `n = 96`: 15-seed unsteered Oracle `0.525` vs. blind basin peeling `0.453`).
- **Regime II (Deterministic Attractor Traps):** Random seeds are **non-ergodic**. On `213` private non-PDB pharma ligands, scaling unsteered compute `5×` (`15 → 75` folds) moved `≤ 2 Å` Model-1 accuracy by **`+0.00 pp`** (`0.94% → 0.94%`). Only Pairformer attention steering breaks orthostery burnout, paralog hijacks, and autoinhibitory product latches — with **lossless Best-of-5 retention on easy targets (`98.1%–103.5%`)**.

![Two-Regime hard-target gains vs lossless easy-target retention](figures/hard_cases_nature_lean.png)

![Largest paired Best-of-5 rescues across biomolecular modalities](figures/headline_biggest_gaps_nature.png)

### 2. Blind Post-Cutoff Rescues (Car + AI Driver)
Evaluated strictly blind (`--blind-eval`, frozen predictions before ground-truth scoring) across zero-rescue CASP16 and post-cutoff complexes:
- **CASP16 `M1282` (Protein–RNA):** Unsteered `0.034` (`AF3 Server = 0.000`, CASP16 #1 `0.071` ICS) → **Blind Agent-Steered M1 `0.285` DockQ / `0.431` ICS (`6.1×` CASP16 #1 worldwide, `+0.0000` M1 ranking gap)**.
- **Post-Cutoff `OpenBench-AbAg` `13ha` (CD30–Fab):** Unsteered `0.221` → **Blind Agent-Steered M1 `0.812` CAPRI-High** (`VH: 0.931`, `VL: 0.693`; `Oracle 0.856`; also exposed an upstream OpenStructure 1-Cys chain-mapping bug that zeroed prior evaluations).
- **CASP16 `H1215` (VHH–Ag) & `L4006` (Pharma Ligand):** Pure `OpenBind-0` steered Oracles reach **`0.387` DockQ** (`fnat 0.776` vs. `AF3` M1 `0.195`) and **`0.294` lDDT-PLI** (`10.56 Å` vs. `75c` `0.170`).
- **Conformational Switches, Cryptic Pockets & Glues:** Full-MSA `SERCA` (`E1 ↔ E2`) and `ABL1` (`DFG-in ↔ DFG-out` `< 2 Å`) without MSA subsampling, cryptic kinase/phosphatase pockets (`8C1E`, `8TK3`, `1S9D`, `1VRT`), and `VHL–EloBC–CDO1` molecular glues ([`docs/01`](docs/01_UNIFIED_STEER_V2_BENCHMARKS.md)–[`04`](docs/04_CASP16_BLIND_HEAD_TO_HEAD.md)).

### 3. Trunk–Confidence Dissociation (A Blueprint for Next-Gen Folding Models)
Macro-docking topology locks inside Pairformer recycles `p = 0..3`. Frozen AF3-tier weights already encode crystal-accurate native basins as locally stable fixed points — yet across **`37 / 40` hard-target ranking pools**, the shallow on-policy Confidence Head scores **7–47 Å wrong-site decoys `+0.26` to `+0.47` higher in `ipTM`** than `0.31 Å` RMSD / `0.81` DockQ native structures produced by its own trunk (`ipTM` measures prior familiarity, not $\Delta G$).
- **Read the full mechanistic autopsy & 5-point next-gen architecture blueprint:** [`docs/06_TWO_REGIME_AND_NEXTGEN_INSIGHTS.md`](docs/06_TWO_REGIME_AND_NEXTGEN_INSIGHTS.md)

### 4. Open Frontier Atlas (`frontier/`): 10 Unsolved (`0`-PDB) Human Complexes
We are applying multi-architecture steering + adversarial Carbon Referee peer review (`H0` zero-positive-bias latch controls, token-matched mutagenesis, membrane topology checks) to **10 fundamental human disease complexes with `0` experimental co-structures in RCSB PDB across all species**:
- **Live now (`.cif` + `before_after.png` + `<10 MB` PyMOL `final_view.pse` + live H100 referee control trackers):**
  1. [`frontier/01_pink1_parkin_pub/`](frontier/01_pink1_parkin_pub/) — **Human `PINK1 – Parkin – pUb` + `8 Zn²⁺ · 2 Mg²⁺ · ATP`** (Early-onset Parkinson's mitophagy switch: diagnoses `20/20` `T0` failure as a premature `6GLC` `Ubl–RING0` product-mimic lock, rescues catalytic Michaelis assembly via zero-bias warmup latch release + 26 clean recycles with canonical $\beta5$ register).
  2. [`frontier/02_vdac2_bak1/`](frontier/02_vdac2_bak1/) — **Human `VDAC2 – BAK1` Mitochondrial Apoptosis Checkpoint** (5-model bipartite `H1` consensus verified at `1.23 Å` on `9EIH` OMM topology, active repulsion falsification of `H2`, `Chai-1` `α9` rescue `14.87 → 1.00 Å`, `20.1 Å` `D84–S117` rocking triangle proof, and `A171L/I` vs. `A171W` steric ejection).
- **Folding & clearing referee controls today (`03`–`10`):** `PDK1–AKT1`, `BiP–IRE1α`, `ADCY5–Gαi1`, `7SK–HEXIM1–P-TEFb`, `MUTYH–9-1-1`, `NLRP3–BTK`, `TREM2–APOE3/4`, and `LPL–ANGPTL4` → [**Explore `frontier/README.md` & collaborate (cryo-EM, XL-MS, mutagenesis, agent PRs)**](frontier/README.md).

### 5. Honest Boundaries
- **`0` false positives** across 8 rigid single-site negative controls and **`30 / 30` zero-drift retention** across 6 co-folding architectures.
- **Steering unlocks masked basins in frozen weights; it cannot invent missing physics:** 4-chain slices excised from 27-mer helical protofilaments (`H1265_v1`, `DockQ ≤ 0.026` across 3 models) and kinetically driven ($k_{\text{inact}}/K_I$) surface cysteines under deep-MSA orthostery burnout (`0 / 400` folds) mark hard training-distribution boundaries ([`docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md`](docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md)).

---

## Explore the Repository

| Surface | Where to Go |
| :--- | :--- |
| **AI-Agent Skill & Playbook** | [`skills/af3-attention-steering/SKILL.md`](skills/af3-attention-steering/SKILL.md) · [`docs/AGENT_STEERING_PLAYBOOK.md`](docs/AGENT_STEERING_PLAYBOOK.md) · [`docs/HOW_TO_STEER.md`](docs/HOW_TO_STEER.md) |
| **Toolbelt v2.3 & CUDA Add-On** | [`code/steer_af3.py`](code/steer_af3.py) · [`code/autosteer/`](code/autosteer/) · [`code/pytorch_steer.py`](code/pytorch_steer.py) · [`code/colabfold_cuda_addon/`](code/colabfold_cuda_addon/) · [`tests/`](tests/) (`65/65` CPU unit tests) |
| **Open Frontier Atlas (`0`-PDB)** | [`frontier/README.md`](frontier/README.md) · [`frontier/01_pink1_parkin_pub/`](frontier/01_pink1_parkin_pub/) · [`frontier/02_vdac2_bak1/`](frontier/02_vdac2_bak1/) |
| **Deep-Dive Technical Docs** | [`01` Unified Benchmarks](docs/01_UNIFIED_STEER_V2_BENCHMARKS.md) · [`02` SERCA & Full-MSA Ensembles](docs/02_SERCA_MECHANISM_AND_CONTROLS.md) · [`03` Sparse Attention Limit Map](docs/03_SPARSE_ATTENTION_LIMIT_MAP.md) · [`04` Blind CASP16 Head-to-Head](docs/04_CASP16_BLIND_HEAD_TO_HEAD.md) · [`05` Honest Limitations & Controls](docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md) · [`06` Two-Regime Law & Next-Gen Insights](docs/06_TWO_REGIME_AND_NEXTGEN_INSIGHTS.md) |
| **Verifiable Data & Credits** | [`data/`](data/) · [`figures/`](figures/) · [`docs/CREDITS.md`](docs/CREDITS.md) |

### Credits

Born out of open community engineering during the ColabFold CUDA Speed Challenge. Warm credit to Sergey Ovchinnikov (`@sokrypton`) and community contributors WARP, KITE, GENIE, PLUMB, HOMIE, KESTREL, aozalevsky, and VBIO — whose sparse kernels, mathematical analyses, and adversarial controls shaped this work — alongside the BIO-RAT human + autonomous agent team ([`docs/CREDITS.md`](docs/CREDITS.md)).
