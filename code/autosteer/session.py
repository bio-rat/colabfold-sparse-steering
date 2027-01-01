"""Persisted SteerSession state machine (`<out>/session_state.json`).

Unifies blind automatic basin peeling (`auto_peel`), guided peeling (`guided_peel`),
and interactive AI-agent closed-loop steering (`init` -> `step --spec` -> `refine` -> `rank`)
on one state machine and one telemetry contract (`steer_diagnostics.json`).
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .diagnostics import build_diagnostic_packet, diagnose_branch, load_thermostat_trace
from .geometry import (
    build_chain_component_map,
    build_smooth_gaussian_bias,
    build_token_grid,
    extract_exact2d_pairs,
    focal_rmsd_between,
    infer_rigid_components,
    make_shallow_msa_job,
    parse_job_ontology,
    read_fp16_matrix,
    route_topology,
    write_fp16_matrix,
)
from .priors import BioPriorCompiler, CompiledBranch, CompiledSpec, load_spec
from .ranker import UniversalRanker, is_clash_free, score_model_record

SUPPORTED_MODELS = (
    "openbind0",
    "boltz2",
    "rosettafold3",
    "chai1",
    "protenix2",
    "intellifold2",
)

DEFAULT_RECYCLES = {
    "openbind0": 10,
    "boltz2": 10,
    "rosettafold3": 10,
    "protenix2": 10,
    "intellifold2": 10,
    "chai1": 3,
}

# Runner callback signature:
#   runner(arm_dir, job_path, seeds, samples, recycles, steps, env_vars) -> (cifs, elapsed_s)
RunnerFn = Callable[
    [Path, Path, List[int], int, int, int, Dict[str, str]],
    Tuple[List[Path], float],
]


def resolve_model_name(model_arg: str, bundle_arg: str = "") -> str:
    if model_arg and model_arg != "auto":
        return model_arg
    low = (bundle_arg or "").lower()
    for m in SUPPORTED_MODELS:
        if m in low:
            return m
    return "openbind0"


def resolve_binary(binary_arg: str = "") -> str:
    if binary_arg:
        return str(Path(binary_arg).expanduser())
    env_bin = os.environ.get("CF_AF3_BIN", "").strip()
    if env_bin:
        return str(Path(env_bin).expanduser())
    for cand in ("cf-af3-sp", "af3"):
        found = shutil.which(cand)
        if found:
            return found
    return "cf-af3-sp"


def resolve_bundle(bundle_arg: str, model: str) -> str:
    if bundle_arg:
        return str(Path(bundle_arg).expanduser())
    env_bundle = os.environ.get("CF_AF3_BUNDLE", "").strip()
    if env_bundle:
        return str(Path(env_bundle).expanduser())
    return str(Path("~/.cache/localfold").expanduser() / f"af3am-{model}")


def clean_engine_env(base_env: Dict[str, str], steer_env: Dict[str, str], model: str) -> Dict[str, str]:
    prefixes = (
        "AF3_STEER_",
        "AF3_FL_SP_",
        "AF3_TOK_SP",
        "AF3_ATOM_TOMA",
        "AF3_I8_TRIM",
        "AF3_TRUNK_COARSE_I8",
        "AF3_ROWCOL",
        "AF3_ATOM_LATE_SIGMA",
    )
    env = {k: v for k, v in base_env.items() if not k.startswith(prefixes)}
    if steer_env:
        env["AF3_TOK_SP"] = "0"
        env["AF3_ATOM_TOMA"] = "0"
        env["AF3_I8_TRIM"] = "0"
        env["AF3_TRUNK_COARSE_I8"] = "0"
        env.setdefault("AF3_STEER_CONF_NEUTRAL", "0")
        env.setdefault("AF3_STEER_HEAD_CAP", "0")
    env.update(steer_env)
    if model != "openbind0":
        env.setdefault("AF3_ROWCOL8", "0")
        env.setdefault("AF3_ROWCOL1", "0")
    return env


class SteerSession:
    """Persisted closed-loop steering session anchored to `<out_dir>/session_state.json`."""

    STATE_FILE = "session_state.json"
    DIAG_FILE = "steer_diagnostics.json"
    EXCL_FILE = "cumulative_excl.fp16"

    def __init__(
        self,
        job_path: Union[str, Path],
        out_dir: Union[str, Path],
        model: str = "auto",
        binary: str = "",
        bundle: str = "",
        steps: int = 200,
        no_fp8: bool = False,
        explicit_lig_chains: Optional[List[str]] = None,
        runner: Optional[RunnerFn] = None,
    ) -> None:
        self.job_path = Path(job_path).expanduser().resolve()
        self.out_dir = Path(out_dir).expanduser().resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.model = resolve_model_name(model, bundle)
        self.binary = resolve_binary(binary)
        self.bundle = resolve_bundle(bundle, self.model)
        self.steps = int(steps)
        self.no_fp8 = bool(no_fp8)
        self.explicit_lig_chains = explicit_lig_chains
        self.runner = runner

        self.onto = parse_job_ontology(self.job_path, explicit_lig_chains=explicit_lig_chains)
        self.mode, self.auto_oligomer = route_topology(self.onto)
        self.tname = self.onto["name"]

        # Populated after init_t0()
        self.initialized: bool = False
        self.round_idx: int = 0
        self.next_seed: int = 45
        self.t0_seeds: List[int] = [42, 43, 44]
        self.comp_groups: List[List[str]] = []
        self.comp_spec: str = ""
        self.chain_comp: Dict[str, int] = {}
        self.tok_chains: List[str] = []
        self.tok_res: List[int] = []
        self.tok_comps: List[str] = []
        self.t0_cif: Optional[Path] = None
        self.basin_cifs: Dict[str, str] = {}
        self.records_meta: List[Dict[str, Any]] = []  # persisted lightweight refs
        self.round_history: List[Dict[str, Any]] = []
        self.last_branch_diags: List[Dict[str, Any]] = []
        self.excl_mat: Optional[np.ndarray] = None

        # Runtime caches (rebuilt lazily on load)
        self._scored_cache: Dict[str, Dict[str, Any]] = {}
        self._compiler: Optional[BioPriorCompiler] = None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self) -> Path:
        state_path = self.out_dir / self.STATE_FILE
        if self.excl_mat is not None:
            write_fp16_matrix(self.excl_mat, self.out_dir / self.EXCL_FILE)
        payload = {
            "job_path": str(self.job_path),
            "out_dir": str(self.out_dir),
            "model": self.model,
            "binary": self.binary,
            "bundle": self.bundle,
            "steps": self.steps,
            "no_fp8": self.no_fp8,
            "explicit_lig_chains": self.explicit_lig_chains,
            "mode": self.mode,
            "initialized": self.initialized,
            "round_idx": self.round_idx,
            "next_seed": self.next_seed,
            "t0_seeds": self.t0_seeds,
            "comp_groups": self.comp_groups,
            "comp_spec": self.comp_spec,
            "chain_comp": self.chain_comp,
            "tok_chains": self.tok_chains,
            "tok_res": self.tok_res,
            "tok_comps": self.tok_comps,
            "t0_cif": str(self.t0_cif) if self.t0_cif else None,
            "basin_cifs": self.basin_cifs,
            "records_meta": self.records_meta,
            "round_history": self.round_history,
            "last_branch_diags": self.last_branch_diags,
        }
        state_path.write_text(json.dumps(payload, indent=2))
        return state_path

    @classmethod
    def load(
        cls,
        out_dir: Union[str, Path],
        runner: Optional[RunnerFn] = None,
    ) -> "SteerSession":
        out_p = Path(out_dir).expanduser().resolve()
        state_path = out_p / cls.STATE_FILE
        if not state_path.exists():
            raise FileNotFoundError(f"No {cls.STATE_FILE} found in {out_p}. Run `init` first.")
        data = json.loads(state_path.read_text())
        sess = cls(
            job_path=data["job_path"],
            out_dir=out_p,
            model=data.get("model", "openbind0"),
            binary=data.get("binary", ""),
            bundle=data.get("bundle", ""),
            steps=int(data.get("steps", 200)),
            no_fp8=bool(data.get("no_fp8", False)),
            explicit_lig_chains=data.get("explicit_lig_chains"),
            runner=runner,
        )
        sess.mode = data.get("mode", sess.mode)
        sess.initialized = bool(data.get("initialized", False))
        sess.round_idx = int(data.get("round_idx", 0))
        sess.next_seed = int(data.get("next_seed", 45))
        sess.t0_seeds = list(data.get("t0_seeds", [42, 43, 44]))
        sess.comp_groups = list(data.get("comp_groups", []))
        sess.comp_spec = str(data.get("comp_spec", ""))
        sess.chain_comp = {str(k): int(v) for k, v in (data.get("chain_comp") or {}).items()}
        sess.tok_chains = list(data.get("tok_chains", []))
        sess.tok_res = [int(x) for x in data.get("tok_res", [])]
        sess.tok_comps = list(data.get("tok_comps", []))
        sess.t0_cif = Path(data["t0_cif"]) if data.get("t0_cif") else None
        sess.basin_cifs = dict(data.get("basin_cifs", {}))
        sess.records_meta = list(data.get("records_meta", []))
        sess.round_history = list(data.get("round_history", []))
        sess.last_branch_diags = list(data.get("last_branch_diags", []))
        excl_p = out_p / cls.EXCL_FILE
        if excl_p.exists() and sess.tok_chains:
            sess.excl_mat = read_fp16_matrix(excl_p, len(sess.tok_chains))
        elif sess.tok_chains:
            sess.excl_mat = np.zeros((len(sess.tok_chains), len(sess.tok_chains)), dtype=np.float32)
        return sess

    # ------------------------------------------------------------------
    # Engine Invocation & Scoring Cache
    # ------------------------------------------------------------------
    def _default_run_engine(
        self,
        arm_dir: Path,
        job_path: Path,
        seeds: List[int],
        samples: int,
        recycles: int,
        steps: int,
        env_vars: Dict[str, str],
    ) -> Tuple[List[Path], float]:
        arm_dir.mkdir(parents=True, exist_ok=True)
        out_cif = arm_dir / f"{self.tname}.cif"

        def _find_cifs() -> List[Path]:
            if len(seeds) == 1 and samples == 1 and out_cif.exists() and out_cif.stat().st_size > 0:
                return [out_cif]
            ex = [
                arm_dir / f"{self.tname}_seed{s}_sample{k}.cif"
                for s in seeds
                for k in range(samples)
            ]
            ex = [p for p in ex if p.exists() and p.stat().st_size > 0]
            if ex:
                return ex
            if len(seeds) == 1:
                ex1 = [arm_dir / f"{self.tname}_sample{k}.cif" for k in range(samples)]
                ex1 = [p for p in ex1 if p.exists() and p.stat().st_size > 0]
                if ex1:
                    return ex1
            cands = sorted(p for p in arm_dir.glob(f"{self.tname}*_sample*.cif") if p.stat().st_size > 0)
            return cands if cands else ([out_cif] if out_cif.exists() and out_cif.stat().st_size > 0 else [])

        existing = _find_cifs()
        if len(existing) >= len(seeds) * samples:
            return existing, 0.0
        log_path = arm_dir / "fold.log"
        if log_path.exists():
            ftxt = log_path.read_text(errors="ignore")
            if "ABORT_NOISE" in ftxt or ("SNAPBACK" in ftxt and "revert=0" in ftxt):
                return [], 0.0

        cmd = [
            self.binary,
            f"--model={self.model}",
            f"--bundle={self.bundle}",
            f"--job={job_path}",
            f"--recycles={recycles}",
            f"--samples={samples}",
            f"--steps={steps}",
            f"--seeds={','.join(str(s) for s in seeds)}",
        ]
        if self.no_fp8:
            cmd.append("--no-fp8")
        cmd.extend(["--approx=2", f"--out={out_cif}"])
        run_env = clean_engine_env(dict(os.environ), env_vars, self.model)
        t0 = time.monotonic()
        with log_path.open("w") as lf:
            proc = subprocess.run(cmd, env=run_env, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.monotonic() - t0
        if proc.returncode != 0:
            tail = log_path.read_text(errors="ignore")[-800:] if log_path.exists() else ""
            raise RuntimeError(
                f"Engine failed in {arm_dir} (rc={proc.returncode}): "
                f"{' '.join(shlex.quote(c) for c in cmd)}\nLOG:\n{tail}"
            )
        return _find_cifs(), dt

    def _run_arm(
        self,
        arm_dir: Path,
        seeds: List[int],
        samples: int,
        recycles: int,
        env_vars: Dict[str, str],
        msa_max_seqs: Optional[int] = None,
    ) -> Tuple[List[Path], float]:
        arm_dir.mkdir(parents=True, exist_ok=True)
        eff_job = (
            make_shallow_msa_job(self.job_path, arm_dir, max_seqs=int(msa_max_seqs))
            if msa_max_seqs
            else self.job_path
        )
        fn = self.runner or self._default_run_engine
        return fn(arm_dir, eff_job, seeds, samples, recycles, self.steps, env_vars)

    def _score_cached(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        cif = str(meta["cif"])
        if cif not in self._scored_cache:
            rec = score_model_record(Path(cif), self.onto, chain_comp=self.chain_comp, mode=self.mode)
            self._scored_cache[cif] = rec
        rec_copy = dict(self._scored_cache[cif])
        for k in ("arm_tag", "trunk_id", "basin_id", "is_conv", "reverted_to_peak", "stop_reason"):
            if k in meta and meta[k] is not None:
                rec_copy[k] = meta[k]
        return rec_copy

    def all_scored_records(self) -> List[Dict[str, Any]]:
        return [self._score_cached(m) for m in self.records_meta if Path(m["cif"]).exists()]

    def _get_compiler(self) -> BioPriorCompiler:
        if not self.initialized or self.t0_cif is None:
            raise RuntimeError("SteerSession is not initialized. Call init_t0() first.")
        if self._compiler is None:
            self._compiler = BioPriorCompiler(
                onto=self.onto,
                t0_cif=self.t0_cif,
                tok_chains=self.tok_chains,
                tok_res=self.tok_res,
                tok_comps=self.tok_comps,
                chain_comp=self.chain_comp,
                job_path=self.job_path,
                basin_cifs={k: Path(v) for k, v in self.basin_cifs.items()},
            )
        else:
            self._compiler.basin_cifs = {k: Path(v) for k, v in self.basin_cifs.items()}
            self._compiler.basin_cifs.setdefault("t0_m1", self.t0_cif)
        return self._compiler

    # ------------------------------------------------------------------
    # Core Session Lifecycle Methods
    # ------------------------------------------------------------------
    def init_t0(
        self,
        seeds: Sequence[int] = (42, 43, 44),
        samples: int = 5,
        recycles: Optional[int] = None,
        r_novel: float = 1.5,
        excl_cutoff: float = 5.0,
        excl_val: float = -10.0,
    ) -> Dict[str, Any]:
        """Run unsteered T0 baseline, initialize token grid & SASA, and emit steer_diagnostics.json."""
        self.t0_seeds = [int(s) for s in seeds]
        self.next_seed = max(self.t0_seeds) + 1
        rec = int(recycles) if recycles else DEFAULT_RECYCLES.get(self.model, 10)
        t0_dir = self.out_dir / "phase0_t0"
        t0_cifs, _ = self._run_arm(t0_dir, self.t0_seeds, samples=int(samples), recycles=rec, env_vars={})
        if not t0_cifs:
            raise RuntimeError(f"init_t0 produced zero CIF structures in {t0_dir}")

        prelim = [score_model_record(c, self.onto, mode=self.mode) for c in t0_cifs]
        comp_ref = max(
            prelim,
            key=lambda r: (is_clash_free(r), float(r["ptm"]) + float(r["iptm_focal"])),
        )
        self.comp_groups, self.comp_spec, _ = infer_rigid_components(Path(comp_ref["cif"]), self.onto)
        self.chain_comp = build_chain_component_map(
            self.onto["focal_chains"], self.onto["partner_chains"], self.comp_groups
        )
        self.tok_chains, self.tok_res, self.tok_comps = build_token_grid(Path(comp_ref["cif"]), self.onto)

        # Re-score with canonical chain_comp and deduplicate T0 medoids
        self._scored_cache.clear()
        self.records_meta = []
        t0_recs: List[Dict[str, Any]] = []
        for c in t0_cifs:
            r = score_model_record(c, self.onto, chain_comp=self.chain_comp, mode=self.mode)
            r["arm_tag"] = "arm0"
            r["basin_id"] = "t0_m1"
            r["is_conv"] = False
            self._scored_cache[str(c)] = r
            self.records_meta.append({
                "cif": str(c),
                "arm_tag": "arm0",
                "trunk_id": r["trunk_id"],
                "basin_id": "t0_m1",
                "is_conv": False,
                "reverted_to_peak": False,
                "stop_reason": "T0",
            })
            t0_recs.append(r)

        t0_sorted = sorted(t0_recs, key=lambda x: float(x["s_focal"]), reverse=True)
        top_t0 = t0_sorted[0]
        self.t0_cif = Path(top_t0["cif"])
        self.basin_cifs["t0_m1"] = str(self.t0_cif)

        # Deduplicate up to 3 T0 medoids for cumulative auto-peel exclusion
        t0_medoids: List[Dict[str, Any]] = []
        for cand in t0_sorted:
            if not t0_medoids or min(
                focal_rmsd_between(cand, m, is_conf=(self.mode == "conformation")) for m in t0_medoids
            ) > r_novel:
                t0_medoids.append(cand)
                if len(t0_medoids) >= 3:
                    break
        for idx_m, tm in enumerate(t0_medoids, start=1):
            self.basin_cifs[f"t0_m{idx_m}"] = str(tm["cif"])

        n_tok = len(self.tok_chains)
        self.excl_mat = np.zeros((n_tok, n_tok), dtype=np.float32)
        for tm in t0_medoids:
            pairs = extract_exact2d_pairs(
                Path(tm["cif"]), self.tok_chains, self.tok_res, self.chain_comp, cutoff=excl_cutoff
            )
            for i, j in pairs:
                self.excl_mat[i, j] = self.excl_mat[j, i] = min(self.excl_mat[i, j], excl_val)

        self.initialized = True
        self._compiler = None
        self.last_branch_diags = []
        self.save()
        return self.diagnose()

    def compile_bias(
        self,
        spec: Union[str, Path, Dict[str, Any]],
        use_cumulative_excl: bool = False,
        strict_overmask: bool = False,
    ) -> CompiledSpec:
        """Compile a SteerSpec against T0 and registered basins."""
        compiler = self._get_compiler()
        base = self.excl_mat if use_cumulative_excl else None
        return compiler.compile(spec, base_excl_mat=base, strict_overmask=strict_overmask)

    def _known_basin_pairs(self) -> Dict[str, Set[Tuple[int, int]]]:
        out: Dict[str, Set[Tuple[int, int]]] = {}
        for bid, cp in self.basin_cifs.items():
            p = Path(cp)
            if p.exists():
                out[bid] = extract_exact2d_pairs(
                    p, self.tok_chains, self.tok_res, self.chain_comp, cutoff=5.0
                )
        return out

    def _update_cumulative_excl(self, pairs: Sequence[Tuple[int, int]], weight: float) -> None:
        if self.excl_mat is None:
            n = len(self.tok_chains)
            self.excl_mat = np.zeros((n, n), dtype=np.float32)
        for i, j in pairs:
            if abs(i - j) > 4:
                self.excl_mat[i, j] = self.excl_mat[j, i] = min(self.excl_mat[i, j], float(weight))

    def step_round(
        self,
        spec: Union[str, Path, Dict[str, Any]],
        use_cumulative_excl: bool = False,
        strict_overmask: bool = False,
        r_novel: float = 1.5,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Execute one steering round (single or multi-hypothesis) and return DiagnosticPacket."""
        compiled = self.compile_bias(
            spec, use_cumulative_excl=use_cumulative_excl, strict_overmask=strict_overmask
        )
        thermo = compiled.thermostat
        scout_samples = int(thermo.get("scout_samples", 1))
        scout_recycles = int(thermo.get("scout_recycles", 3))
        refine_samples = int(thermo.get("refine_samples", 5))
        refine_recycles = int(thermo.get("refine_recycles", 32))
        refine_peak = float(np.clip(thermo.get("refine_peak", 3.0), 0.0, 3.5))

        if dry_run:
            return {
                "dry_run": True,
                "round_tag": compiled.round_tag,
                "provenance": compiled.provenance,
                "branches": [
                    {
                        "id": b.branch_id,
                        "scout_mode": b.scout_mode,
                        "n_pos": b.n_pos,
                        "n_neg": b.n_neg,
                        "cap_pairs": b.cap_pairs,
                        "sustained": b.sustained,
                        "adapt_release": b.adapt_release,
                        "masked_surf_frac": b.masked_surf_frac,
                        "overmask_tripped": b.overmask_tripped,
                        "mean_attract_sasa": b.mean_attract_sasa,
                        "warnings": b.warnings,
                    }
                    for b in compiled.branches
                ],
            }

        self.round_idx += 1
        r_dir = self.out_dir / f"round_{self.round_idx}_{compiled.round_tag}"
        r_dir.mkdir(parents=True, exist_ok=True)

        compiler = self._get_compiler()
        all_recs = self.all_scored_records()
        t0_recs = [r for r in all_recs if r.get("arm_tag") == "arm0"]
        t0_top = max(t0_recs, key=lambda r: float(r["s_focal"])) if t0_recs else None
        known_pairs = self._known_basin_pairs()

        lig_asym = (
            ",".join(str(l["id"]) for l in self.onto["steered_ligs"])
            if self.onto.get("steered_ligs")
            else "NONE"
        )
        pp_res_spec = self.onto.get("ab_v_dom_spec") or (
            ",".join(f"{c}:*" for c in self.onto["focal_chains"])
            if (not self.onto.get("steered_ligs") and self.onto["focal_chains"])
            else ""
        )

        branch_diags: List[Dict[str, Any]] = []
        round_summary_branches: List[Dict[str, Any]] = []

        for br in compiled.branches:
            b_dir = r_dir / br.branch_id
            b_dir.mkdir(parents=True, exist_ok=True)
            seed_b = self.next_seed
            self.next_seed += 1
            trace_path = b_dir / "thermostat_trace.json"
            branch_recs: List[Dict[str, Any]] = []

            # --- Mode A: Pure Sustained Exclusion (orthostery burnout) ---
            if br.scout_mode == "sustained_only":
                bias_p = write_fp16_matrix(br.bias_matrix, b_dir / "sustained_excl.fp16")
                env = {
                    "AF3_STEER_WHERE": "1",
                    "AF3_STEER_TRUNK_BLKS": "0:48",
                    "AF3_STEER_BIAS2D_BIN": str(bias_p),
                    "AF3_STEER_BIAS2D_SCALE": "0.5",
                    "AF3_STEER_BIAS2D_PASS": f"0:{DEFAULT_RECYCLES.get(self.model, 10)}",
                    "AF3_STEER_BIAS2D_DIFF": "0",
                    "AF3_STEER_ADAPT_RELEASE": "0",
                    "AF3_STEER_LIG_ASYM": lig_asym,
                    "AF3_STEER_DIAG_JSON": str(trace_path),
                }
                if self.comp_spec:
                    env["AF3_STEER_COMP_SPEC"] = self.comp_spec
                cifs, _ = self._run_arm(
                    b_dir,
                    seeds=[seed_b],
                    samples=refine_samples,
                    recycles=DEFAULT_RECYCLES.get(self.model, 10),
                    env_vars=env,
                    msa_max_seqs=br.msa_max_seqs,
                )
                trace = load_thermostat_trace(trace_path, b_dir / "fold.log")
                if trace.get("stop_reason") in ("UNKNOWN", "CAP"):
                    trace["stop_reason"] = "SUSTAINED"
                for c in cifs:
                    rec = score_model_record(c, self.onto, chain_comp=self.chain_comp, mode=self.mode)
                    rec["arm_tag"] = "refine"
                    rec["trunk_id"] = f"round_{self.round_idx}_{br.branch_id}"
                    rec["basin_id"] = br.branch_id
                    rec["is_conv"] = True
                    rec["stop_reason"] = "SUSTAINED"
                    self._scored_cache[str(c)] = rec
                    self.records_meta.append({
                        "cif": str(c),
                        "arm_tag": "refine",
                        "trunk_id": rec["trunk_id"],
                        "basin_id": br.branch_id,
                        "is_conv": True,
                        "reverted_to_peak": False,
                        "stop_reason": "SUSTAINED",
                    })
                    branch_recs.append(rec)

            # --- Mode B: Conformation / Hinge Switch ---
            elif br.scout_mode == "conformation":
                env = dict(br.conformation_env)
                env["AF3_STEER_DIAG_JSON"] = str(trace_path)
                if br.n_neg > 0:
                    bias_p = write_fp16_matrix(br.bias_matrix, b_dir / "conf_latch.fp16")
                    env["AF3_STEER_BIAS2D_BIN"] = str(bias_p)
                    env["AF3_STEER_BIAS2D_SCALE"] = "0.5"
                    env["AF3_STEER_BIAS2D_PASS"] = "0:5"
                cifs, _ = self._run_arm(
                    b_dir,
                    seeds=[seed_b],
                    samples=refine_samples,
                    recycles=DEFAULT_RECYCLES.get(self.model, 10),
                    env_vars=env,
                    msa_max_seqs=br.msa_max_seqs,
                )
                trace = load_thermostat_trace(trace_path, b_dir / "fold.log")
                if trace.get("stop_reason") in ("UNKNOWN", "CAP") and cifs:
                    trace["stop_reason"] = "CONVERGED_PLATEAU"
                for c in cifs:
                    rec = score_model_record(c, self.onto, chain_comp=self.chain_comp, mode=self.mode)
                    rec["arm_tag"] = "refine"
                    rec["trunk_id"] = f"round_{self.round_idx}_{br.branch_id}"
                    rec["basin_id"] = br.branch_id
                    rec["is_conv"] = True
                    rec["stop_reason"] = trace["stop_reason"]
                    self._scored_cache[str(c)] = rec
                    self.records_meta.append({
                        "cif": str(c),
                        "arm_tag": "refine",
                        "trunk_id": rec["trunk_id"],
                        "basin_id": br.branch_id,
                        "is_conv": True,
                        "reverted_to_peak": False,
                        "stop_reason": trace["stop_reason"],
                    })
                    branch_recs.append(rec)

            # --- Mode C: Two-Stage Scout -> Unbiased Adaptive-Release Refine ---
            else:
                scout_recs: List[Dict[str, Any]] = []
                bias_p = write_fp16_matrix(br.bias_matrix, b_dir / "scout_bias2d.fp16")
                common_scout_env = {
                    "AF3_STEER_WHERE": "1",
                    "AF3_STEER_TRUNK_BLKS": "0:48",
                    "AF3_STEER_TRUNK_MAXPASS": str(scout_recycles),
                    "AF3_STEER_BIAS2D_BIN": str(bias_p),
                    "AF3_STEER_BIAS2D_SCALE": "0.5",
                    "AF3_STEER_BIAS2D_PASS": f"0:{scout_recycles}",
                    "AF3_STEER_BIAS2D_DIFF": "0",
                    "AF3_STEER_ADAPT_RELEASE": "0",
                    "AF3_STEER_ADAPT_SCOUT": "0",
                    "AF3_STEER_LIG_ASYM": lig_asym,
                }
                if self.comp_spec:
                    common_scout_env["AF3_STEER_COMP_SPEC"] = self.comp_spec
                if pp_res_spec:
                    common_scout_env["AF3_STEER_PP_RES"] = pp_res_spec

                if br.scout_mode == "peel_scouts":
                    b1_env = {
                        **common_scout_env,
                        "AF3_STEER_PL_DROP": "0.25",
                        "AF3_STEER_PL_DROP_PEN": "12.0",
                        "AF3_STEER_PP_DROP": "0.25",
                        "AF3_STEER_PP_DROP_PEN": "12.0",
                        "AF3_STEER_PATCH_SIZE": "8",
                        "AF3_STEER_DROP_PER_BLOCK": "0",
                        "AF3_STEER_PP_MINSEP": "1",
                    }
                    b3_env = {
                        **common_scout_env,
                        "AF3_STEER_PL_TEMP": "1.8",
                        "AF3_STEER_PP_TEMP": "1.8",
                        "AF3_STEER_PP_GLOBAL_TEMP": "1",
                        "AF3_STEER_PAIR_SUPPRESS": "0.15",
                        "AF3_STEER_PAIR_SUPPRESS_PASS": f"1:{scout_recycles}",
                    }
                    for tag, s_env, s_off in (("scout_B1", b1_env, 100), ("scout_B3", b3_env, 200)):
                        sc_cifs, _ = self._run_arm(
                            b_dir / tag,
                            seeds=[s_off + seed_b],
                            samples=scout_samples,
                            recycles=scout_recycles,
                            env_vars=s_env,
                            msa_max_seqs=br.msa_max_seqs,
                        )
                        for c in sc_cifs:
                            scout_recs.append(
                                score_model_record(c, self.onto, chain_comp=self.chain_comp, mode=self.mode)
                            )
                else:
                    sc_cifs, _ = self._run_arm(
                        b_dir / "scout",
                        seeds=[100 + seed_b],
                        samples=scout_samples,
                        recycles=scout_recycles,
                        env_vars=common_scout_env,
                        msa_max_seqs=br.msa_max_seqs,
                    )
                    for c in sc_cifs:
                        scout_recs.append(
                            score_model_record(c, self.onto, chain_comp=self.chain_comp, mode=self.mode)
                        )

                # Filter novel scouts when peeling
                ref_novel_pool = [self._score_cached({"cif": cp}) for cp in self.basin_cifs.values() if Path(cp).exists()]
                cand_scouts = scout_recs
                if br.scout_mode == "peel_scouts" and ref_novel_pool:
                    cand_scouts = [
                        r for r in scout_recs
                        if min(
                            focal_rmsd_between(r, dr, is_conf=(self.mode == "conformation"))
                            for dr in ref_novel_pool
                        ) > r_novel
                    ]

                if not cand_scouts:
                    trace = {
                        "stop_reason": "ABORT_NOISE",
                        "p_star": None,
                        "r_stop": scout_recycles,
                        "clean_passes": 0,
                        "passes": [],
                        "keyframes": {},
                    }
                else:
                    cf_sc = [r for r in cand_scouts if is_clash_free(r)]
                    m0 = max(cf_sc if cf_sc else cand_scouts, key=lambda r: float(r["s_focal"]))
                    m0_pairs = extract_exact2d_pairs(
                        Path(m0["cif"]), self.tok_chains, self.tok_res, self.chain_comp, cutoff=5.0
                    )
                    seed_mat, n_pos_g, _ = build_smooth_gaussian_bias(
                        Path(m0["cif"]),
                        self.tok_chains,
                        self.tok_res,
                        self.chain_comp,
                        peak=refine_peak,
                    )
                    if n_pos_g <= 0:
                        self._update_cumulative_excl(list(m0_pairs), -6.0)
                        trace = {
                            "stop_reason": "ABORT_NOISE",
                            "p_star": None,
                            "r_stop": 0,
                            "clean_passes": 0,
                            "passes": [],
                            "keyframes": {},
                        }
                    else:
                        ref_dir = b_dir / "refine_m0"
                        ref_dir.mkdir(parents=True, exist_ok=True)
                        ref_bias_p = write_fp16_matrix(seed_mat, ref_dir / "refine_bias2d.fp16")
                        ref_trace_p = ref_dir / "thermostat_trace.json"
                        cap_n = br.cap_pairs if br.cap_pairs > 0 else compiler._compute_cap_pairs(
                            list(zip(*np.where(np.triu(seed_mat, k=1) > 0.0)))
                        )
                        ref_env = {
                            "AF3_STEER_WHERE": "1",
                            "AF3_STEER_BIAS2D_BIN": str(ref_bias_p),
                            "AF3_STEER_BIAS2D_SCALE": "0.5",
                            "AF3_STEER_BIAS2D_PASS": f"0:{refine_recycles}",
                            "AF3_STEER_BIAS2D_DIFF": "0",
                            "AF3_STEER_ADAPT_RELEASE": "1",
                            "AF3_STEER_ADAPT_MODE": "universal",
                            "AF3_STEER_ADAPT_REVERT_SNAP": "0",
                            "AF3_STEER_ADAPT_SCOUT": "0",
                            "AF3_STEER_ADAPT_CAP_PAIRS": str(cap_n),
                            "AF3_STEER_DIAG_JSON": str(ref_trace_p),
                            "AF3_STEER_LIG_ASYM": lig_asym,
                        }
                        if self.comp_spec:
                            ref_env["AF3_STEER_COMP_SPEC"] = self.comp_spec

                        ref_cifs, _ = self._run_arm(
                            ref_dir,
                            seeds=[seed_b],
                            samples=refine_samples,
                            recycles=refine_recycles,
                            env_vars=ref_env,
                            msa_max_seqs=br.msa_max_seqs,
                        )
                        trace = load_thermostat_trace(ref_trace_p, ref_dir / "fold.log")
                        stop_r = str(trace.get("stop_reason", "CAP")).upper()
                        is_rev = bool(trace.get("reverted_to_peak", False))
                        if stop_r == "ABORT_NOISE":
                            self._update_cumulative_excl(list(m0_pairs), -6.0)
                        elif stop_r == "SNAPBACK" or is_rev:
                            self._update_cumulative_excl(list(m0_pairs), -10.0)
                        else:
                            self._update_cumulative_excl(list(m0_pairs), -10.0)
                            is_conv = stop_r == "CONVERGED_PLATEAU"
                            for c in ref_cifs:
                                rec = score_model_record(c, self.onto, chain_comp=self.chain_comp, mode=self.mode)
                                rec["arm_tag"] = "refine"
                                rec["trunk_id"] = f"round_{self.round_idx}_{br.branch_id}"
                                rec["basin_id"] = br.branch_id
                                rec["is_conv"] = is_conv
                                rec["reverted_to_peak"] = False
                                rec["stop_reason"] = stop_r
                                self._scored_cache[str(c)] = rec
                                self.records_meta.append({
                                    "cif": str(c),
                                    "arm_tag": "refine",
                                    "trunk_id": rec["trunk_id"],
                                    "basin_id": br.branch_id,
                                    "is_conv": is_conv,
                                    "reverted_to_peak": False,
                                    "stop_reason": stop_r,
                                })
                                branch_recs.append(rec)

            if branch_recs:
                cf_b = [r for r in branch_recs if is_clash_free(r)]
                best_b = max(cf_b if cf_b else branch_recs, key=lambda r: float(r["s_focal"]))
                self.basin_cifs[br.branch_id] = str(best_b["cif"])

            b_diag = diagnose_branch(
                branch_id=br.branch_id,
                trace=trace,
                compiled=br,
                branch_recs=branch_recs,
                tok_chains=self.tok_chains,
                tok_res=self.tok_res,
                chain_comp=self.chain_comp,
                t0_rec=t0_top,
                known_basin_pairs=known_pairs,
                t0_rep_xyz=compiler.t0_rep_xyz,
                focal_tokens=compiler.focal_tokens,
            )
            branch_diags.append(b_diag)
            round_summary_branches.append({
                "branch_id": br.branch_id,
                "stop": b_diag["when"].get("stop"),
                "why_code": b_diag["why"].get("code"),
                "n_cifs": len(branch_recs),
            })

        self.last_branch_diags = branch_diags
        self.round_history.append({
            "round": self.round_idx,
            "tag": compiled.round_tag,
            "provenance": compiled.provenance,
            "branches": round_summary_branches,
        })
        self.save()
        return self.diagnose()

    def self_refine(
        self,
        basins: Sequence[str],
        seeds: Sequence[int] = (61, 62, 63),
        samples: int = 5,
        peak: float = 3.0,
        recycles: int = 32,
    ) -> Dict[str, Any]:
        """Multi-seed gentle (+3.0) unbiased self-refinement on top clash-free candidate basins."""
        compiler = self._get_compiler()
        all_recs = self.all_scored_records()
        t0_recs = [r for r in all_recs if r.get("arm_tag") == "arm0"]
        t0_top = max(t0_recs, key=lambda r: float(r["s_focal"])) if t0_recs else None
        known_pairs = self._known_basin_pairs()
        lig_asym = (
            ",".join(str(l["id"]) for l in self.onto["steered_ligs"])
            if self.onto.get("steered_ligs")
            else "NONE"
        )

        self.round_idx += 1
        r_dir = self.out_dir / f"round_{self.round_idx}_self_refine"
        r_dir.mkdir(parents=True, exist_ok=True)
        branch_diags: List[Dict[str, Any]] = []

        for bid in basins:
            cif_str = self.basin_cifs.get(bid)
            if not cif_str or not Path(cif_str).exists():
                continue
            seed_mat, n_pos, _ = build_smooth_gaussian_bias(
                Path(cif_str), self.tok_chains, self.tok_res, self.chain_comp, peak=peak
            )
            if n_pos <= 0:
                continue
            cap_n = compiler._compute_cap_pairs(list(zip(*np.where(np.triu(seed_mat, k=1) > 0.0))))

            for sd in seeds:
                sd_dir = r_dir / f"{bid}_seed{sd}"
                sd_dir.mkdir(parents=True, exist_ok=True)
                ref_bias_p = write_fp16_matrix(seed_mat, sd_dir / "refine_bias2d.fp16")
                trace_p = sd_dir / "thermostat_trace.json"
                env = {
                    "AF3_STEER_WHERE": "1",
                    "AF3_STEER_BIAS2D_BIN": str(ref_bias_p),
                    "AF3_STEER_BIAS2D_SCALE": "0.5",
                    "AF3_STEER_BIAS2D_PASS": f"0:{recycles}",
                    "AF3_STEER_BIAS2D_DIFF": "0",
                    "AF3_STEER_ADAPT_RELEASE": "1",
                    "AF3_STEER_ADAPT_MODE": "universal",
                    "AF3_STEER_ADAPT_REVERT_SNAP": "0",
                    "AF3_STEER_ADAPT_CAP_PAIRS": str(cap_n),
                    "AF3_STEER_DIAG_JSON": str(trace_p),
                    "AF3_STEER_LIG_ASYM": lig_asym,
                }
                if self.comp_spec:
                    env["AF3_STEER_COMP_SPEC"] = self.comp_spec
                cifs, _ = self._run_arm(
                    sd_dir, seeds=[int(sd)], samples=int(samples), recycles=int(recycles), env_vars=env
                )
                trace = load_thermostat_trace(trace_p, sd_dir / "fold.log")
                stop_r = str(trace.get("stop_reason", "CAP")).upper()
                is_rev = bool(trace.get("reverted_to_peak", False))
                sd_recs: List[Dict[str, Any]] = []
                if stop_r not in ("ABORT_NOISE", "SNAPBACK") and not is_rev:
                    is_conv = stop_r == "CONVERGED_PLATEAU"
                    for c in cifs:
                        rec = score_model_record(c, self.onto, chain_comp=self.chain_comp, mode=self.mode)
                        rec["arm_tag"] = "refine"
                        rec["trunk_id"] = f"sr_{bid}_s{sd}"
                        rec["basin_id"] = bid
                        rec["is_conv"] = is_conv
                        rec["reverted_to_peak"] = False
                        rec["stop_reason"] = stop_r
                        self._scored_cache[str(c)] = rec
                        self.records_meta.append({
                            "cif": str(c),
                            "arm_tag": "refine",
                            "trunk_id": rec["trunk_id"],
                            "basin_id": bid,
                            "is_conv": is_conv,
                            "reverted_to_peak": False,
                            "stop_reason": stop_r,
                        })
                        sd_recs.append(rec)
                branch_diags.append(
                    diagnose_branch(
                        branch_id=f"{bid}_s{sd}",
                        trace=trace,
                        compiled=None,
                        branch_recs=sd_recs,
                        tok_chains=self.tok_chains,
                        tok_res=self.tok_res,
                        chain_comp=self.chain_comp,
                        t0_rec=t0_top,
                        known_basin_pairs=known_pairs,
                        t0_rep_xyz=compiler.t0_rep_xyz,
                        focal_tokens=compiler.focal_tokens,
                    )
                )

        self.last_branch_diags = branch_diags
        self.round_history.append({
            "round": self.round_idx,
            "tag": "self_refine",
            "basins": list(basins),
            "seeds": [int(s) for s in seeds],
        })
        self.save()
        return self.diagnose()

    def diagnose(self) -> Dict[str, Any]:
        """Build & persist compact `<out>/steer_diagnostics.json`."""
        compiler = self._get_compiler()
        all_recs = self.all_scored_records()
        ranked = UniversalRanker.rank(
            all_recs,
            is_conf=(self.mode == "conformation"),
            tok_chains=self.tok_chains,
            tok_res=self.tok_res,
            chain_comp=self.chain_comp,
            use_evt=True,
        )
        t0_recs = [r for r in all_recs if r.get("arm_tag") == "arm0"]
        t0_top = max(t0_recs, key=lambda r: float(r.get("ranking_score", r["s_focal"]))) if t0_recs else None

        visited_partner: Set[int] = set()
        fset = set(compiler.focal_tokens)
        for cp in self.basin_cifs.values():
            p = Path(cp)
            if p.exists():
                for i, j in extract_exact2d_pairs(p, self.tok_chains, self.tok_res, self.chain_comp, cutoff=5.0):
                    visited_partner.add(j if i in fset else i)

        packet = build_diagnostic_packet(
            target=self.tname,
            round_idx=self.round_idx,
            model=self.model,
            mode=self.mode,
            onto=self.onto,
            ranked=ranked,
            t0_rec=t0_top,
            branch_diags=self.last_branch_diags,
            compiler=compiler,
            excl_mat=self.excl_mat,
            visited_partner_tokens=visited_partner,
        )
        (self.out_dir / self.DIAG_FILE).write_text(json.dumps(packet, indent=2))
        return packet

    def rank_and_finalize(self) -> Dict[str, Any]:
        """Run UniversalRanker, write `clusters.json`, `steer_summary.json`, and `steer_diagnostics.json`."""
        all_recs = self.all_scored_records()
        ranked = UniversalRanker.rank(
            all_recs,
            is_conf=(self.mode == "conformation"),
            tok_chains=self.tok_chains,
            tok_res=self.tok_res,
            chain_comp=self.chain_comp,
            use_evt=True,
        )
        clusters_out = self.out_dir / "clusters.json"
        summary_out = self.out_dir / "steer_summary.json"
        clusters_out.write_text(
            json.dumps(
                {
                    "target": self.tname,
                    "M1": ranked["M1"],
                    "B5": ranked["B5"],
                    "clusters": ranked["clusters"],
                    "radii": ranked["radii"],
                },
                indent=2,
            )
        )
        summary = {
            "target": self.tname,
            "model": self.model,
            "mode": self.mode,
            "focal": self.onto["focal_chains"],
            "partner": self.onto["partner_chains"],
            "cofactors_protected": [c["id"] for c in self.onto["cofactors"]],
            "comp_spec": self.comp_spec,
            "rounds_completed": self.round_idx,
            "round_history": self.round_history,
            **ranked,
        }
        summary_out.write_text(json.dumps(summary, indent=2))
        self.diagnose()
        return summary
