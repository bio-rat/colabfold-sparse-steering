# Agent & Developer Integration Guide (`AGENT_INSTALL.md`)

This 5-minute spec lets a **human developer or coding agent** (Claude Code, Antigravity, Cursor, Codex) drop **Steer v2-Final** (`pytorch_steer.py` + `steer_af3.py`) onto **any existing AF3-class PyTorch repository** — **Boltz-2**, **Protenix**, **Chai-1**, **RoseTTAFold3**, or **AlphaFold 3** — with **zero retraining** and **bit-exact parity when `dial = 0.0`**.

---

## 1. Copy Two Files Into Your Target Repo

```bash
cp colabfold-sparse-steering/code/pytorch_steer.py <target_repo>/steer/pytorch_steer.py
cp colabfold-sparse-steering/code/steer_af3.py     <target_repo>/steer/steer_af3.py
```

`pytorch_steer.py` depends **only on `torch`** (standard library otherwise). Verify immediately on CPU:

```bash
python3 <target_repo>/steer/pytorch_steer.py --self-test
```

---

## 2. The Exact 4 Hook Points (Shapes & Math)

Wire `SteerConfig.from_mode(mode, dial)` into the following 4 locations in your model's forward pass. Every hook is a **bit-exact no-op** when `cfg.dial == 0.0`.

| Hook | Where in AF3-Class Repo | Input Tensor & Shape | Function to Call | Guard / Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Hook 1: Trunk Pairformer** | Inside `PairformerStack` blocks `4..42`, passes `0..min(5, recycles//2)`, right before `TriangleAttention` softmax | `pair_bias`: `[H, N, N]` (or `[B, H, N, N]`) | `apply_pair_temp_and_headcap(bias, mask_pl, mask_pp, mask_ll, cfg, sigma=None)` | Keep local protein pairs `|res_i - res_j| < 12` (or `< 32` in `conformation`/`coupled`) **100% unmasked**. Skip Hook 1 on **RoseTTAFold3** (`WHERE=2`, diffusion-only). |
| **Hook 2: Pass-0 Auto-Hinge** *(optional, for `conformation`/`coupled`)* | End of recycle pass `0`, from trunk distogram contact probabilities `P(d < 8 Å)` | `contacts`: `[N, N]`, `chain_ids`: `[N]`, `res_idx`: `[N]` | `dom_a, intra_guard = auto_fiedler_hinge_split(contacts, chain_ids, res_idx)` | Set `mask_pp` to cross-domain pairs (`dom_a[:, None] != dom_a[None, :]`) and exclude `intra_guard`. |
| **Hook 3: Diffusion Attention Bias** | Inside `DiffusionTransformer` (`TCACHE` / precomputed pair biases), skipping block 0 on **Boltz-2** and blocks 7–8 everywhere | `diff_bias`: `[H, N, N]`, scalar `sigma` (Å) | `anc, cap = detect_cross_chain_anchors_max(diff_bias, role_prot, role_lig, cfg.top_suppress)` then `apply_pair_temp_and_headcap(..., sigma=sigma, anchor_mask=anc, cap_val=cap)` | **2-Tier Physical-`σ` Schedule**: `two_tier_sigma_scale(sigma, mid=8.2, until=2.8)` returns `1.0` for `σ > 8.2 Å`, `0.5` for `2.8 < σ <= 8.2 Å`, and `0.0` (100% native weights!) for `σ <= 2.8 Å`. |
| **Hook 4: Denoiser Tweedie Coords + Chirality** | Immediately after each denoiser step outputs predicted clean coords `x_0_hat` | `coords`: `[A, 3]` heavy atoms, scalar `sigma` (Å) | `coords = coord_vdw_and_ll_guidance(coords, lig_idx, lig_chain, prot_idx, ...)` while `sigma > 2.8`; `coords = chiral_plane_reflection(coords, centers, ideal_angles, reflect_corners)` once as `sigma` crosses `4.0 Å` | **Skip `chiral_plane_reflection` on RoseTTAFold3** (use native chirality). Leave `ConfidenceHead` unhooked (or neutralize cross-entity pair prior by `conf_alpha = 0.25 - 0.15 * dial`). |

---

## 3. Model-Specific Wiring Map (Where the 4 Hooks Live)

| Codebase | Hook 1 (Trunk `TriAttn`) | Hook 3 (Diffusion `PairBias`) | Hook 4 (Denoiser `x_0_hat`) | Model-Specific Guard |
| :--- | :--- | :--- | :--- | :--- |
| **Boltz-2** | `boltz/model/modules/trunk.py` (`PairformerLayer`) | `boltz/model/modules/diffusion.py` (`DiffusionTransformer`) | `boltz/model/modules/diffusion.py` (`sample` loop) | Skip Diffusion block 0 (`SKIP_DIFF_B0=1`); `ATOM_LATE_SIGMA=4.0`. |
| **Protenix** | `protenix/model/modules/pairformer.py` | `protenix/model/modules/diffusion.py` | `protenix/model/sample_diffusion.py` | Cap trunk passes at `min(5, recycles//2)`; `ATOM_LATE_SIGMA=1.0`. |
| **Chai-1** | `chai_lab/model/trunk.py` | `chai_lab/model/diffusion.py` | `chai_lab/model/sampler.py` | Default `recycles=3`; cap trunk passes at `1`. |
| **RoseTTAFold3** | **Skip** (`WHERE=2`) | `rf3/model/diffusion_module.py` | `rf3/model/sampler.py` | Diffusion-only (`WHERE=2`) + `chiral_fix=False`. |
| **AlphaFold 3** | `alphafold3/model/network/evoformer.py` | `alphafold3/model/network/diffusion_transformer.py` | `alphafold3/model/network/diffusion_head.py` | Standard v2-Final defaults (`mid=8.2, until=2.8`). |

---

## 4. Mandatory Safety Guards (Do Not Skip)

1. **Auto-Cofactor Protection**: Never include common ions or cofactors (`MG, ZN, CA, MN, FE, NA, K, CL, HEM, HEC, ATP, ADP, GTP, GDP, GNP, NAD, NAP, NDP, FAD, FMN`) in `mask_pl` or `lig_idx` when a non-cofactor ligand or multi-polymer interface is present (unless explicitly requested by the user).
2. **Anti-Compound Veto**: When `cfg.dial > 0.0`, disable aggressive token-sparsity or coarse INT8 trunk approximations (`AF3_TOK_SP=0`, `AF3_ATOM_TOMA=0`, `AF3_I8_TRIM=0`, `AF3_TRUNK_COARSE_I8=0`).
3. **2-Tier Annealing (`mid=8.2 Å`, `until=2.8 Å`)**: Never keep pair-bias steering active down to `σ = 0`. Restoring 100% native weights below `2.8 Å` guarantees clean bond lengths, planar rings, and low clash rates.
4. **Clash-Aware Focal-pAE Ranking**: Always rank steered + stock ensembles using `focal_pae_medoid_cluster(records, rmsd_thresh=3.0)` (zero ground-truth leakage) to emit `M1` (consensus top-1) and `B5` (top-5 distinct cluster medoids).

---

## 5. Prompt Template for Coding Agents

Paste this directly into Claude Code, Antigravity, or Cursor inside your target AF3-class repo:

> Read `steer/AGENT_INSTALL.md` and `steer/pytorch_steer.py`. Wire the 4 Steer v2-Final hook points into this repository's Pairformer trunk, Diffusion Transformer pair-bias, and denoiser `x_0_hat` loop, exposing `--steer=auto|conformation|pocket|coupled|multiligand|interface` and `--dial 0.0..1.0`. Verify that `--dial 0.0` is bit-exact against stock output and that `python3 steer/pytorch_steer.py --self-test` passes.
