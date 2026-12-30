# How to Steer: Plug-and-Play CLI, Architecture & Extension Guide

This guide documents **how training-free attention steering works** in `colabfold-sparse-steering` — both through the **plug-and-play CLI wrapper [`code/steer_af3.py`](../code/steer_af3.py)** (`--steer=<mode> --dial=<0..1>`) and via the **portable PyTorch reference module [`code/pytorch_steer.py`](../code/pytorch_steer.py)** and **CUDA add-on [`code/colabfold_cuda_addon/`](../code/colabfold_cuda_addon/)**.

---

## 1. Quickstart: Plug-and-Play CLI (`code/steer_af3.py`)

Install Python dependencies (`pip install -r requirements.txt` — `numpy>=1.24`, `torch>=2.1`), add the CUDA add-on ([`code/colabfold_cuda_addon/INSTALL_CUDA.md`](../code/colabfold_cuda_addon/INSTALL_CUDA.md)) or wire [`code/pytorch_steer.py`](../code/pytorch_steer.py) into any AF3-class PyTorch repo ([`code/AGENT_INSTALL.md`](../code/AGENT_INSTALL.md)), then run:

```bash
# Default zero-prior auto mode (adaptive 3-dial ensemble + clash-aware 3.0 A medoid clusterer -> M1 + B5 + clusters.json)
python3 code/steer_af3.py \
  --job inputs/complex.json \
  --out out_auto \
  --steer=auto --dial=0.5 --rounds=auto

# Inspect exact environment variables & commands without running a GPU fold
python3 code/steer_af3.py \
  --job inputs/complex.json \
  --out out_auto \
  --steer=auto --dial=0.5 --dry-run
```

Binary & weight lookup is 100% portable: `--binary` (or `$CF_AF3_BIN`, or `PATH` lookup for `cf-af3-sp`/`af3`) and `--bundle` (or `$CF_AF3_BUNDLE`, or `~/.cache/localfold/af3am-<model>`). Setting `--dial=0.0` guarantees **SHA-256 bit-exact baseline parity**.

---

## 2. Modes & Modifiers: Validated Core vs. Zero-Shot Extensions

### Core Modes (`--steer=<mode>`)

| Mode | Status | Topology / Goal | Key Mechanism in Steer v2-Final |
| :--- | :---: | :--- | :--- |
| `auto` *(default)* | **Validated** | Any AF3 job JSON (zero labels needed) | Auto-routes topology, protects cofactors (`MG, ZN, HEM, ATP, GDP, NAD, ...`), runs a 3-dial ensemble (`0.0`, mid, high) + clash-aware focal-pAE `3.0 Å` medoid clusterer (`M1`, `B5`, `clusters.json`). |
| `pocket` | **Validated** | Small-molecule pocket escape & allosteric discovery | Trunk + diffusion P–L softening, top-`H/4` head-cap (`4.5`), max-bias anchor capping, 2-tier `σ` schedule (`mid=8.2 Å`, `until=2.8 Å`), optional R2/R3 contact blocking. |
| `conformation` | **Validated** | Large-scale domain/hinge conformational switching | Pass-0 Fiedler spectral bisection (`AUTO_HINGE=1`), intra-domain guard, OPM & TriMul cross-domain damping, cross-boundary `PP_TEMP` (local `|i-j| < 32` 100% native). |
| `coupled` | **Validated** | Simultaneous cryptic pocket / flap opening + ligand docking | Joint Fiedler cross-domain softening + P–L pocket softening + Tweedie P–L vdW repulsion (`2.35 Å`) + analytical chiral plane reflection. |
| `multiligand` | **Validated** | Dual-drug / multi-copy / cofactor-protected co-folding | Asymmetric inter-ligand heavy-atom (`3.4 Å`) & COM repulsion + `LL_REPEL`, breaking identical-copy collapse while keeping cofactors native. |
| `interface` | **Validated** | Antibody–antigen & protein–protein alternative binding modes | Cross-chain `PP_XOR=1` softening + top-anchor suppression (`PP_TOP_SUPPRESS`) on mobile binder chain(s), keeping intra-chain folds 100% native. |

### Orthogonal Modifiers

| Flag | Status | Purpose & Exact Effect |
| :--- | :---: | :--- |
| `--dial 0.0..1.0` | **Validated** | Smooth strength dial (default `0.5`; `0.0` = bit-exact unmodified stock). |
| `--rounds auto\|1\|2\|3` | **Validated** | Iterative contact-blocking rounds (`auto` triggers Round 2 only when `prior_best_iptm < 0.82`; pass `--rounds 2` explicitly when escaping a high-confidence primary/decoy pocket with `ipTM >= 0.82`, e.g. `8C1E` ATP decoy). |
| `--focus-res <spec>` | **Validated** | Attract ligand (`AF3_STEER_ATTRACT_RES`) or focus protein–protein steering (`AF3_STEER_PP_RES`), e.g. `A:45-60`. |
| `--exclude-res <spec>` | **Validated** | Repel ligand (`AF3_STEER_MASK_RES`) or partner chain (`AF3_STEER_PP_RES_B`) from a known decoy site. |
| `--msa full\|shallow` | **Validated** | Trim input MSAs to 16 sequences (`shallow`) to weaken evolutionary lock-in when needed. |
| `--model auto\|openbind0\|boltz2\|rosettafold3\|chai1\|protenix2\|intellifold2` | **Validated** | Cross-model calibration (e.g. diffusion-only + native chirality on `rosettafold3`, skip block-0 on `boltz2`, recycle-capped trunk on `chai1`/`protenix2`/`intellifold2`). |
| `--flip` | **Zero-shot extension** | Same-pocket `180°` ligand pose flip preset: diffusion-only (`WHERE=2`), elevated top-anchor suppression (`0.20`), and per-block patch dropout (`0.25`, `PATCH_SIZE=8`). |
| `--loop <spec>` | **Zero-shot extension** | Local loop/flap breathing on a specific residue span (e.g. `A:160-178`): sets `PP_RES=<spec>`, `PP_XOR=1`, `PP_MINSEP=8`, and disables global `AUTO_HINGE`/OPM/TriMul damping. |
| `--oligomer` | **Zero-shot extension** | Protects inter-subunit receptor interfaces (`AF3_STEER_PP_SAME_CHAIN_ONLY=1`) when steering conformational changes or ligands in homo-/hetero-oligomers. |
| `--nucleic` | **Zero-shot extension** | Nucleic-acid `NA_GUARD` mode (auto-enabled when RNA/DNA chains are detected): disables OPM/TriMul damping, routes to diffusion-only (`WHERE=2`), and sets `AF3_ATOM_LATE_SIGMA=4.0`. |

*(Honesty note: `--flip`, `--loop`, `--oligomer`, and `--nucleic` are principled zero-shot extensions built from the same validated steering primitives; verify their outputs with unmodified `ConfidenceHead` metrics, heavy-atom clash checks, and PoseBusters on new targets.)*

---

## 3. How the $N \times N$ Pair-Bias Decomposition & 2-Tier `σ` Schedule Work

```mermaid
flowchart TD
    M["N × N Pair-Bias Matrix B(h, i, j)<br/>(Trunk TriAttn & Diffusion PairBias)"]
    M --> B1["1. Local Protein–Protein<br/>(|res_i - res_j| < PP_MINSEP)<br/>100% UNTOUCHED (helices/sheets preserved)"]
    M --> B2["2. Long-Range / Cross-Domain P–P<br/>(Fiedler AUTO_HINGE or PP_RES/PP_XOR)<br/>PP_TEMP + OPM/TriMul damping + PP_TOP_SUPPRESS"]
    M --> B3["3. Cross-Entity Protein ↔ Ligand<br/>(Auto-cofactor protected LIG_ASYM)<br/>Top-H/4 Head-Cap (4.5) + PL_TEMP + Max-Anchor Cap"]
    M --> B4["4. Cross-Ligand (asym_i ≠ asym_j)<br/>LL_REPEL + Tweedie Atom/COM Repulsion<br/>(intra-ligand 100% untouched)"]
    B2 --> S1["2-Tier Physical-σ Schedule<br/>σ > 8.2 Å: 100% steered | 2.8 < σ ≤ 8.2 Å: 50/50 blend"]
    B3 --> S1
    B4 --> S1
    S1 --> S2["σ ≤ 2.8 Å: 100% UNMODIFIED NATIVE WEIGHTS<br/>+ Chiral Reflection (σ=4.0 Å) + Unhooked ConfidenceHead"]
```

### Copy-Pasteable CLI Recipes

```bash
# 1. Single-chain conformational hinge switching (e.g. kinase/helicase)
python3 code/steer_af3.py --job inputs/kinase.json --out out_conf --steer=conformation --dial=0.6

# 2. Blind cryptic pocket discovery with 2-round adaptive blocking
python3 code/steer_af3.py --job inputs/cryptic_lig.json --out out_pocket --steer=pocket --dial=0.5 --rounds=2

# 3. Coupled flap opening + ligand docking on an oligomeric receptor
python3 code/steer_af3.py --job inputs/dimer_lig.json --out out_coupled --steer=coupled --dial=0.5 --oligomer

# 4. Multi-ligand / dual-drug co-folding (auto-separates identical or distinct copies)
python3 code/steer_af3.py --job inputs/dual_drug.json --out out_multi --steer=multiligand --dial=0.5

# 5. Antibody–antigen alternative epitope exploration
python3 code/steer_af3.py --job inputs/ab_ag.json --out out_ab --steer=interface --dial=0.6 --rounds=2

# 6. Zero-shot same-pocket 180-deg flip or local loop breathing
python3 code/steer_af3.py --job inputs/cavity_lig.json --out out_flip --steer=pocket --dial=0.5 --flip
python3 code/steer_af3.py --job inputs/flap_prot.json --out out_loop --steer=conformation --dial=0.5 --loop A:160-178
```

---

## 4. Optional Local LLM Co-Pilot Recipe (`ollama` / `llama.cpp`)

Because `code/steer_af3.py` exposes a compact, self-describing CLI and emits structured JSON (`clusters.json` + `steer_summary.json`), any small quantized local LLM (**1.5B–3B**, e.g. `qwen2.5:3b` or `llama3.2:3b` via `ollama` or `llama.cpp`) can act as a lightweight co-pilot that translates a biologist's natural-language goal into a `--dry-run` plan, executes `--steer=auto`, and summarizes `M1` vs. `B5` clusters:

```bash
# Example: 1.5B-3B local model via Ollama generating & validating a steer_af3.py call
GOAL="Explore alternative cryptic pockets for ligand B without disturbing the dimer interface"
CMD=$(ollama run qwen2.5:3b "Return ONLY a single bash command using:
python3 code/steer_af3.py --job inputs/target.json --out out_copilot \
  --steer=auto|conformation|pocket|coupled|multiligand|interface --dial 0..1 \
  [--rounds auto|1|2|3] [--flip] [--loop A:start-end] [--oligomer] [--nucleic]
User goal: $GOAL")

echo "Proposed: $CMD"
eval "$CMD --dry-run"   # Inspect exact env vars & commands before running on GPU
eval "$CMD"             # Execute and rank into out_copilot/clusters.json (M1 + B5)
```

For `llama.cpp`, replace `ollama run qwen2.5:3b "..."` with `llama-cli -m qwen2.5-3b-instruct-q4_k_m.gguf -p "..." --no-display-prompt`. Always inspect `--dry-run` output before launching GPU runs, and gate final poses by `clusters.json` (`n_clash_2a == 0`, high `iptm_focal`, low `pae_min_focal`).
