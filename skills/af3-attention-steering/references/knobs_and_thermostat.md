# Steering Knobs, `mw_cap` Thermostat & Causal Telemetry Reference

## 1. Unified CLI Subcommands (`code/steer_af3.py`)

| Command | Role |
| :--- | :--- |
| `steer_af3.py init --job <j> --out <d>` | Runs unsteered `T0` (`3` seeds × `5` samples), writes `session_state.json` + initial `steer_diagnostics.json`. |
| `steer_af3.py step --out <d> --spec <yaml>` | Compiles `SteerSpec` via `BioPriorCompiler`, runs isolated hypothesis branches, updates `session_state.json` + `steer_diagnostics.json`. |
| `steer_af3.py refine --out <d> --basins <ids>` | Multi-seed gentle (`+3.0`, `ADAPT_RELEASE=1`) unbiased self-refinement on top clash-free basins. |
| `steer_af3.py rank --out <d>` | Universal clash-free trunk-consensus + EVT parsimony + `Rg`-scaled `B5` ranker → `clusters.json` & `steer_summary.json`. |
| `steer_af3.py auto --job <j> --out <d> [--spec <yaml>]` | Blind `auto_peel` (12 rounds), or `guided_peel` when `--spec` pins permanent biological priors. |

Legacy flag mode (`steer_af3.py --job ... --out ... --steer auto --dial 0.5`) remains backwards-compatible.

---

## 2. Exact 2D Pairformer Bias Parameters (`SCALE = 0.5`)

| Primitive / Knob | Raw Value | Effective Logits (`×0.5`) | Invariant & Notes |
| :--- | :---: | :---: | :--- |
| Exclusion (`exclude.weight`) | `-10.0` | `-5.0` | Non-stacking `min(B, weight)`, zeroed intra-component & `\|i-j\|<=4`. |
| Aborted-scout memory | `-6.0` | `-3.0` | Prevents repeating dead scouts without saturating the surface. |
| Standard contact shell | `5.0 Å` | — | Contact-level peeling on PPIs, Ab–Ag, RNA/DNA, flexible pockets. |
| Orthosteric cleft shell | `10.0 Å` | — | Prevents lateral sliding inside deep ATP/thalidomide cavities. |
| Soft surface prior (`attract.peak`) | `+1.5` to `+3.5` | `+0.75` to `+1.75` | Hard-clamped `<= +3.5`, `fence = 0.0`, auto-attenuated by `w_surf = clip((rel_sasa-0.10)/0.20, 0, 1)`. |
| Crosslink / HDX (`distance_band`) | `<= +1.8` | `<= +0.9` | Halo expansion `R = clip((d_max - 8)/2, 3.5, 7.0) Å` on exposed surface; direct 15 Å anchor pull suppressed. |

---

## 3. Capacity-Normalized `mw_cap` Thermostat & `AF3_STEER_DIAG_JSON`

Coarse biological priors (e.g., CDR3 `24` tok × Domain II `81` tok = `1,944` pairs) are **1-of-Many disjunctive**, whereas physical contact capacity is bounded by $C_{\text{cap}} = \max(16, \lceil 5 \cdot n_{\text{minor}} \rceil)$. Both CUDA (`steer_hooks.cu`) and PyTorch (`pytorch_steer.py:AdaptivePlateauThermostat`) compute:

$$m_{w,\text{cap}}(r) = \frac{\sum_{k \in \text{Top-}C_{\text{cap}}(w \cdot P)} w_k P_k(r)}{\sum_{k \in \text{Top-}C_{\text{cap}}(w \cdot P)} w_k}$$

- On coarse regional priors (`|pos| > C_cap`), `mw_cap` prevents false `ABORT_NOISE` dilution.
- On tight smooth Gaussian seeds (`|pos| <= C_cap`), `mw_cap` reduces identically to exact weighted mean `mw`.
- Override via `AF3_STEER_ADAPT_CAP_PAIRS` (`0` = automatic from `AF3_STEER_COMP_SPEC`).

### Zero-Overhead Host Telemetry (`AF3_STEER_DIAG_JSON`)
Setting `AF3_STEER_DIAG_JSON=<dir>/thermostat_trace.json` performs a `<0.2 ms` CPU scan on the Pairformer distogram contact matrix already in host RAM, recording:
- Per-pass `[mw_cap, mw_raw, mw_bar, m_neg_mean, m_neg_max, m_alt_max]`
- Top-8 cross-component pairs `(chain_i, res_i, chain_j, res_j, p, b)` at keyframes `r in {0, p_star, r_stop}`
- Final `stop_reason` (`CONVERGED_PLATEAU`, `SNAPBACK`, `ABORT_NOISE`, `SUSTAINED`, `CAP`)

---

## 4. Complete `why.code` Causal Attribution Table

| `why.code` | Trigger Condition | Recommended Next Action |
| :--- | :--- | :--- |
| `VALIDATED_BY_UNBIASED_TRUNK` | Post-release contacts survived (`CONVERGED_PLATEAU`), clash-free, prior satisfied, strong unbiased confidence | `steer_af3.py refine --basins <id> --seeds 61,62,63` |
| `RECAPTURED_BY_MASKED_TRAP` | `SNAPBACK` with `>=50%` `r_stop` mass back inside excluded trap (or `m_neg_max` rebound) | Set `exclude[0].sustained: true` (pure exclusion, `ADAPT_RELEASE=0`) |
| `LATERAL_CLEFT_SLIDE` | `SNAPBACK` outside `5 Å` mask but `<=10 Å` from `T0` trap | Widen `pocket_of("t0_m1", radius=10.0)` |
| `HIJACKED_BY_UNMASKED_BASIN` | `SNAPBACK` locked onto an unmasked site `>10 Å` away | Promote `why.new_patch` as a fresh scout hypothesis |
| `OVER_MASKED_TIEBREAK` | `ABORT_NOISE` with `masked_surf_frac > 0.35` | Reset cumulative mask; use focused biological prior |
| `BURIED_MOTIF` | `ABORT_NOISE` with mean `rel_sasa < 0.18` on attracted polymer residues | Expand to exposed surface halo or use `distance_band` |
| `RIGID_MSA_LOCK` | `ABORT_NOISE` with `m_alt_max > 0.75` pinned across Stage A | Retry with `msa_max_seqs: 64` (or `32`) |
| `INCOMPATIBLE_CONJUNCTIVE_PRIORS` | `ABORT_NOISE` with multiple simultaneous attract clauses | Split into isolated `hypotheses: [H1, H2]` |
| `DIFFUSION_DRIFT` | `trunk_diff_jaccard < 0.30` or `intra_rmsd > 4.0` or clashes | Re-seed with gentle `+2.5` Gaussian and fresh seeds |
| `WEAK_FORCED_CONTACT` | Contacts held, but unbiased `iptm_f < 0.45` or `pae_f > 10.0` | Reject confirmation bias; try next `unvisited_patches` |
| `PRIOR_VIOLATED` | `excl_violation > 0.25`, `prior_recall < 0.20`, or `distance_band` `> d_max` | Strengthen exclusion or adjust hypothesis selector |
