# Steering Knobs, Thermostat Diagnostics & Refinement Reference

## 1. Exact 2D Pairformer Bias Parameters

Inside the Pairformer triangle-attention kernel, the user-supplied 2D bias
matrix $B \in \mathbb{R}^{N \times N}$ is scaled by
`AF3_STEER_BIAS2D_SCALE = 0.5` before adding to attention logits.

| Parameter | Raw Value | Effective Logits (`×0.5`) | Role & Notes |
| :--- | :---: | :---: | :--- |
| Accepted-basin repulsion (`excl_val`) | `-10.0` | `-5.0` | Applied via non-stacking `np.minimum(B_cum, B_new)` over exact contacting pairs. |
| Aborted-scout memory (`excl_abort_val`) | `-6.0` | `-3.0` | Lighter penalty on dead scouts so subsequent rounds don't re-explore failed directions. |
| Standard contact shell (`d_cut`) | `5.0 Å` | — | Precise contact-level subtraction for multi-basin peeling on PPIs, Ab–Ag, RNA/DNA, and flexible pockets. |
| Pocket-wide cleft shell | `8.5–10.0 Å` | — | Prevents a small molecule from sliding laterally inside a large orthosteric cleft (e.g., kinase ATP or thalidomide pocket). |
| Gentle Gaussian attractor (`seed_peak`) | `+3.0` | `+1.5` | Smooth distance-weighted pull: `peak * exp(-0.5 * ((d - r0) / sigma)^2)` for `d <= rmax` (`r0 = 3.0 Å, sigma = 1.8 Å, rmax = 8.0 Å, d_rep <= 8.5 Å`). |
| Negative fence around attractor (`fence`) | `0.0` | `0.0` | Always keep at `0.0`. Fences hurt local sidechain/loop packing. |

---

## 2. Thermostat Modes & `fold.log` Diagnostics

### Mode A: Adaptive Plateau Release (`ADAPT_RELEASE=1`, `REVERT_SNAP=0`) — Default
Monitors a rolling average of the bias-weighted contact score (`m_w`) during
masked Pairformer passes:
1. **Stage 1 (Biased Lock-In):** Keeps the bias active until `m_w` rises and
   plateaus (or aborts early if `m_w < 0.12` and slope `dm_w <= 0.015`).
2. **Stage 2 (Unmasked Relaxation):** Drops the bias (`B = 0`) and continues
   unmasked Pairformer recycles until coordinates stabilize naturally
   (`m_seed_bar` plateau).

How to read `stop_reason` in `fold.log`:

| `stop_reason` | Meaning | Agent Action |
| :--- | :--- | :--- |
| `CONVERGED_PLATEAU` | New basin survived bias removal and stabilized cleanly in the unbiased trunk. | Keep & score! If single-seed and high `focal_ipTM` / low `pAE`, run **3-seed self-refinement**. |
| `SNAPBACK` | After bias release, the trunk collapsed back toward `T0`. Diffusion is skipped. | `T0` basin is deeper than this candidate. Widen repulsion (`5 → 10 Å`), add biological prior, or switch to Mode B (`ADAPT_RELEASE=0`) if escaping an orthosteric pocket. |
| `ABORT_NOISE` | Masked passes never formed coherent contacts (`m_w < 0.12`). Diffusion is skipped. | Record a soft `-6.0` failed-scout penalty and try a new direction — or reset mask if >35% of the partner surface is already masked. |

### Mode B: Sustained Exclusion (`ADAPT_RELEASE=0`) — For Orthostery Burnout
- Keeps the `-10.0` (`-5.0` logit) exclusion mask active across **all Pairformer
  recycles (`0..10`)** without releasing it.
- Use when `T0` is trapped in an ultra-deep orthosteric cavity (e.g., ATP
  kinase cleft, thalidomide pocket, cofactor site) that immediately recaptures
  the ligand upon mask release.
- **Warning:** Only use `ADAPT_RELEASE=0` for **pure negative exclusion** (not
  for strong positive attraction, which can inflate Confidence Head scores).

---

## 3. Fast Scout → Multi-Seed Self-Refinement Pattern

1. **Explore cheaply (`samples=1`, `recycles=2`):** One diffusion sample per
   masked scout is enough to test whether a new basin exists (`~4×` faster than
   `samples=5`).
2. **Refine survivors (`samples=5`, `ADAPT_RELEASE=1`):** Convert the surviving
   scout's contacts into a smooth `+3.0` Gaussian seed and run adaptive release.
3. **Lock Top-1 via 3–5 Seed Self-Refinement:** Single-seed basins often lose
   Top-1 ranking to a 3-seed `T0` baseline simply because `T0` had more chances
   to hit a lucky diffusion draw. Re-seeding the top 1–3 macro-distinct
   clash-free basins (chosen **blindly** by confidence or biology) across `3–5`
   fresh seeds (`samples=5` each, `+3.0` adaptive release) sharpens interface
   geometry and tests whether AF3 confidence holds up reproducibly.

---

## 4. Secondary Knobs

- **MSA Subsampling (`max_msa = 32 / 64 / 128`):** Useful when full-depth MSA
  co-evolution rigidly pins a homomer, hinged multi-domain protein, or closed
  state in `T0`. Combine subsampled MSA with gentle steering or basin peeling.
- **Early-Stop Controls (`strong_lock`, `non_conv`):** Helpful in batch blind
  peeling to save GPU time on already-solved targets, **but disable them** when
  deliberately steering a hard target whose `T0` trap has misleadingly high
  `ipTM`.
- **Over-Masking Guard (`<35%` surface coverage):** Track what fraction of
  partner residues carry `-10.0`. Above `~40%`, the original trap ties with the
  rest of the protein at `-10.0` and re-emerges. Reset cumulative masks and
  switch to a targeted biological prior instead of blindly stacking masks.
