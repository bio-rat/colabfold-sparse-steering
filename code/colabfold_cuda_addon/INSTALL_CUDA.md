# Installing the CUDA Attention Steering Add-On (`colabfold-cuda`)

This directory contains the self-contained **Unified Attention Steering + Adaptive Plateau Thermostat** CUDA add-on for [`colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda) (pinned base commit `386d0dc1`):

- `steer_hooks.h` — public `extern "C"` hook declarations (including `steer_adaptive_release_*` thermostat hooks)
- `steer_hooks.cu` — self-contained CUDA kernels, `mw_cap` capacity-normalized adaptive plateau thermostat, and zero-overhead `AF3_STEER_DIAG_JSON` (`thermostat_trace.json`) telemetry emitter
- `colabfold_cuda_steer.patch` — minimal unified diff across 8 host call-site files (`af3.cu`, `atom.cuh`, `confidence.cuh`, `diffusion.cuh`, `pairtrack.cuh`, `sampler.cuh`, `scoresfast.cuh`, `trunk.cuh`)

---

## 3-Step Install & Build

```bash
# 1. Clone colabfold-cuda at the pinned base commit
git clone https://github.com/sokrypton/colabfold-cuda.git
cd colabfold-cuda
git checkout 386d0dc1

# 2. Copy the steering module and apply the minimal host hook patch
cp /path/to/colabfold-sparse-steering/code/colabfold_cuda_addon/steer_hooks.{h,cu} af3/src/
git apply /path/to/colabfold-sparse-steering/code/colabfold_cuda_addon/colabfold_cuda_steer.patch

# 3. Build the AF3 binary (build.sh automatically compiles all af3/src/*.cu units)
bash build.sh af3
```

After building, point [`../steer_af3.py`](../steer_af3.py) at the compiled binary via `--binary ./af3/build/af3` or `export CF_AF3_BIN=/path/to/colabfold-cuda/af3/build/af3`.

---

## Key Runtime Features & Clean Baseline Parity

1. **Bit-Exact Baseline Parity (`dial = 0.0` / env vars unset)**:
   Every hook in `steer_hooks.cu` is gated behind `AF3_STEER_*` environment variables that default to OFF. When no steering variable is set, no steering kernels execute and output structures are **SHA-256 bit-identical** to an unpatched `colabfold-cuda` build.
2. **Capacity-Normalized Plateau Thermostat (`AF3_STEER_ADAPT_MODE=universal`, `AF3_STEER_ADAPT_CAP_PAIRS`)**:
   Computes `mw_cap` over the Top-`C_cap` weighted positive pairs (`C_cap = max(16, 5 * n_minor)` auto-derived from `AF3_STEER_COMP_SPEC` or overridden via `AF3_STEER_ADAPT_CAP_PAIRS`), preventing disjunctive dilution on coarse regional biological priors while remaining mathematically identical to weighted mean `mw` on smooth Gaussian seeds.
3. **Zero-Overhead Closed-Loop Telemetry (`AF3_STEER_DIAG_JSON`)**:
   When set to a file path (e.g. `thermostat_trace.json`), performs a `<0.2 ms` host-RAM scan of the Pairformer distogram contact probabilities already copied to CPU, emitting per-recycle `[mw_cap, mw_raw, mw_bar, m_neg_mean, m_neg_max, m_alt_max]` and Top-8 cross-component pairs at keyframes `r in {0, p_star, r_stop}` — even when `SNAPBACK` or `ABORT_NOISE` skips diffusion.
4. **Automatic Anti-Compound Veto & Cross-Model Auto-Presets**:
   Whenever any steering hook is active, the runtime enforces `AF3_TOK_SP=0`, `AF3_ATOM_TOMA=0`, `AF3_I8_TRIM=0`, `AF3_TRUNK_COARSE_I8=0`, and applies architecture-safe defaults across `openbind0`, `boltz2`, `rosettafold3`, `protenix2`, `chai1`, and `intellifold2`.
5. **Verification**:
   Run `python3 ../steer_af3.py auto --job example.json --out out_dir --dry-run` or `python3 ../steer_af3.py --job example.json --out out_dir --steer=auto --dry-run` to inspect resolved routing and environment variables before launching a GPU fold.
