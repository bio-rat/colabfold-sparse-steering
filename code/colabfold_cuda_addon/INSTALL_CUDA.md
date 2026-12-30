# Installing the CUDA Attention Steering Add-On (`colabfold-cuda`)

This directory contains the self-contained **Steer v2-Final** CUDA add-on for [`colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda) (pinned base commit `386d0dc1`):

- `steer_hooks.h` — public `extern "C"` hook declarations
- `steer_hooks.cu` — self-contained CUDA kernels and steering runtime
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

## Clean Baseline Compatibility & Anti-Compound Veto

1. **Bit-Exact Baseline Parity (`dial = 0.0` / env vars unset)**:
   Every hook in `steer_hooks.cu` is gated behind `AF3_STEER_*` environment variables that default to OFF. When no steering variable is set, no steering kernels execute and output structures are **SHA-256 bit-identical** to an unpatched `colabfold-cuda` build.
2. **Automatic Anti-Compound Veto (`steer_apply_env_veto`)**:
   Whenever any steering hook is active, the runtime enforces a hard veto disabling aggressive approximate-inference shortcuts (`AF3_TOK_SP=0`, `AF3_ATOM_TOMA=0`, `AF3_I8_TRIM=0`, `AF3_TRUNK_COARSE_I8=0`) that can compound with pair-bias perturbations and degrade stereochemistry.
3. **Cross-Model Auto-Presets (`steer_apply_model_preset`)**:
   Supported `--model` families (`openbind0`, `boltz2`, `rosettafold3`, `protenix2`, `chai1`, `intellifold2`) automatically receive architecture-safe defaults (e.g., diffusion-only routing on `rosettafold3`, skip block-0 bias perturbation on `boltz2`, and recycle-bounded trunk steering on `chai1`/`protenix2`/`intellifold2`).
4. **Verification**:
   Run with `AF3_STEER_VERBOSE=1` to confirm `[STEER_INIT]` and `[STEER_STATS]` diagnostics on `stderr`, or run `python3 ../steer_af3.py --job example.json --out out_dir --steer=auto --dry-run` to inspect the exact environment variables and command line before launching a GPU fold.
