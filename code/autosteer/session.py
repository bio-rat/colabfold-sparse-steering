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
    compress_contact_pairs,
    compute_focal_rg,
    extract_exact2d_pairs,
    focal_rmsd_between,
    focal_rmsd_between_symmetric,
    infer_rigid_components,
    make_shallow_msa_job,
    parse_job_ontology,
    read_fp16_matrix,
    route_topology,
    write_fp16_matrix,
)
from .priors import (
    BioPriorCompiler,
    CompiledBranch,
    CompiledSpec,
    _is_default_permanent_selector,
    detect_cdr_residues,
    detect_signal_peptide,
    detect_tm_helices,
    load_spec,
)
from .ranker import UniversalRanker, is_clash_free, score_model_record

SUPPORTED_MODELS = (
    "openbind0",
    "af3",
    "openfold3",
    "boltz2",
    "protenix2",
    "esmfold2",
    "rosettafold3",
    "chai1",
    "intellifold2",
)

DEFAULT_RECYCLES = {
    "openbind0": 10,
    "af3": 10,
    "openfold3": 10,
    "boltz2": 10,
    "protenix2": 10,
    "esmfold2": 10,
    "rosettafold3": 10,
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
    PINNED_EXCL_FILE = "pinned_excl.fp16"
    PHYSICS_CACHE_FILE = "physics_cache.json"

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
        explicit_focal_chains: Optional[List[str]] = None,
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
        self.explicit_focal_chains = explicit_focal_chains
        self.runner = runner

        self.onto = parse_job_ontology(
            self.job_path,
            explicit_lig_chains=explicit_lig_chains,
            explicit_focal_chains=explicit_focal_chains,
            model=self.model,
        )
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
        self.pinned_excl_mat: Optional[np.ndarray] = None
        self.external_records: Dict[str, List[Dict[str, Any]]] = {}
        self.regime_info: Dict[str, Any] = {}
        self.basin_atlas: List[Dict[str, Any]] = []

        # Runtime caches (rebuilt lazily on load)
        self._scored_cache: Dict[str, Dict[str, Any]] = {}
        self._physics_cache: Optional[Dict[str, Any]] = None
        self._compiler: Optional[BioPriorCompiler] = None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self) -> Path:
        state_path = self.out_dir / self.STATE_FILE
        if self.excl_mat is not None:
            write_fp16_matrix(self.excl_mat, self.out_dir / self.EXCL_FILE)
        if self.pinned_excl_mat is not None:
            write_fp16_matrix(self.pinned_excl_mat, self.out_dir / self.PINNED_EXCL_FILE)
        payload = {
            "job_path": str(self.job_path),
            "out_dir": str(self.out_dir),
            "model": self.model,
            "binary": self.binary,
            "bundle": self.bundle,
            "steps": self.steps,
            "no_fp8": self.no_fp8,
            "explicit_lig_chains": self.explicit_lig_chains,
            "explicit_focal_chains": self.explicit_focal_chains,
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
            "external_records": self.external_records,
            "regime_info": self.regime_info,
            "basin_atlas": self.basin_atlas,
        }
        state_path.write_text(json.dumps(payload, indent=2))
        self._flush_physics_cache()
        return state_path

    @staticmethod
    def _rebase_session_path(raw_path: Optional[str], out_p: Path) -> Optional[str]:
        """Rebase a persisted CIF/job path across symlinked HPC mounts (e.g. compute vs login node)."""
        if not raw_path:
            return raw_path
        p = Path(raw_path)
        if p.exists():
            # Prefer lexical path under out_p if raw_path points inside out_p via another mount alias
            out_name = out_p.name
            if out_name and out_name in p.parts:
                idx = max(i for i, seg in enumerate(p.parts) if seg == out_name)
                if idx + 1 < len(p.parts):
                    cand = out_p / Path(*p.parts[idx + 1 :])
                    if cand.exists():
                        return str(cand)
            return str(p)
        out_name = out_p.name
        if out_name and out_name in p.parts:
            idx = max(i for i, seg in enumerate(p.parts) if seg == out_name)
            if idx + 1 < len(p.parts):
                cand = out_p / Path(*p.parts[idx + 1 :])
                if cand.exists():
                    return str(cand)
        return str(p)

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
        raw_jp = str(data["job_path"])
        if not Path(raw_jp).exists():
            cand_jp = out_p.parent / Path(raw_jp).name
            if cand_jp.exists():
                raw_jp = str(cand_jp)
        sess = cls(
            job_path=raw_jp,
            out_dir=out_p,
            model=data.get("model", "openbind0"),
            binary=data.get("binary", ""),
            bundle=data.get("bundle", ""),
            steps=int(data.get("steps", 200)),
            no_fp8=bool(data.get("no_fp8", False)),
            explicit_lig_chains=data.get("explicit_lig_chains"),
            explicit_focal_chains=data.get("explicit_focal_chains"),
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
        rebased_t0 = cls._rebase_session_path(data.get("t0_cif"), out_p)
        sess.t0_cif = Path(rebased_t0) if rebased_t0 else None
        sess.basin_cifs = {
            str(k): (cls._rebase_session_path(str(v), out_p) or str(v))
            for k, v in (data.get("basin_cifs") or {}).items()
        }
        rebased_meta: List[Dict[str, Any]] = []
        for m_it in (data.get("records_meta") or []):
            mc = dict(m_it)
            if mc.get("cif"):
                mc["cif"] = cls._rebase_session_path(str(mc["cif"]), out_p) or str(mc["cif"])
            rebased_meta.append(mc)
        sess.records_meta = rebased_meta
        sess.round_history = list(data.get("round_history", []))
        sess.last_branch_diags = list(data.get("last_branch_diags", []))
        sess.external_records = dict(data.get("external_records") or {})
        sess.regime_info = dict(data.get("regime_info") or {})
        sess.basin_atlas = list(data.get("basin_atlas") or [])
        excl_p = out_p / cls.EXCL_FILE
        if excl_p.exists() and sess.tok_chains:
            sess.excl_mat = read_fp16_matrix(excl_p, len(sess.tok_chains))
        elif sess.tok_chains:
            sess.excl_mat = np.zeros((len(sess.tok_chains), len(sess.tok_chains)), dtype=np.float32)
        pinned_p = out_p / cls.PINNED_EXCL_FILE
        if pinned_p.exists() and sess.tok_chains:
            sess.pinned_excl_mat = read_fp16_matrix(pinned_p, len(sess.tok_chains))
        elif sess.tok_chains:
            sess.pinned_excl_mat = np.zeros((len(sess.tok_chains), len(sess.tok_chains)), dtype=np.float32)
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

    def _pinned_exclude_pairs(self) -> List[Tuple[int, int]]:
        if self.pinned_excl_mat is None or self.pinned_excl_mat.size == 0:
            return []
        iu, ju = np.where(np.triu(self.pinned_excl_mat, k=1) < -0.5)
        return list(zip(iu.tolist(), ju.tolist()))

    def _update_pinned_excl(self, mat: Optional[np.ndarray]) -> None:
        if mat is None or mat.size == 0:
            return
        if not np.any(mat < -0.5):
            return
        if self.pinned_excl_mat is None or self.pinned_excl_mat.shape != mat.shape:
            self.pinned_excl_mat = np.array(mat, dtype=np.float32, copy=True)
        else:
            self.pinned_excl_mat = np.minimum(self.pinned_excl_mat, mat.astype(np.float32))
        self._scored_cache.clear()

    def _apply_pinned_excl(self, seed_mat: np.ndarray) -> np.ndarray:
        """Overlay permanent physical exclusions onto any positive seed bias matrix (exclusions win)."""
        if self.pinned_excl_mat is not None and self.pinned_excl_mat.shape == seed_mat.shape:
            pin_mask = self.pinned_excl_mat < -0.5
            if np.any(pin_mask):
                return np.where(
                    pin_mask,
                    np.minimum(seed_mat, self.pinned_excl_mat),
                    seed_mat,
                ).astype(np.float32)
        return seed_mat

    def _apply_warmup_excl(
        self,
        seed_mat: np.ndarray,
        warmup_excl: Optional[np.ndarray],
    ) -> np.ndarray:
        """Overlay warmup-only exclusions onto a Gaussian seed matrix (masking 8 A spillover)."""
        if warmup_excl is None or warmup_excl.shape != seed_mat.shape:
            return seed_mat
        w_mask = warmup_excl < -0.5
        if not np.any(w_mask):
            return seed_mat
        out = np.where(w_mask, np.minimum(seed_mat, warmup_excl), seed_mat).astype(np.float32)
        # Defensive guard: if user's warmup_excl overlapped 100% of positive seed pairs, retain tight <4.5 A core
        if np.any(np.triu(seed_mat, k=1) > 0.0) and not np.any(np.triu(out, k=1) > 0.0):
            out = np.where(seed_mat >= 2.0, seed_mat, out).astype(np.float32)
        return out

    def _current_pinned_sig(self) -> str:
        pin_pairs = self._pinned_exclude_pairs()
        try:
            from .physics_metrics import physics_cache_signatures  # type: ignore

            _, sig = physics_cache_signatures(
                self.onto,
                pin_pairs or None,
                chain_comp=self.chain_comp,
                n_tokens=len(self.tok_chains),
            )
            return sig
        except Exception:
            return "pinned" if pin_pairs else "none"

    def _get_physics_cache(self) -> Optional[Dict[str, Any]]:
        if self._physics_cache is None:
            try:
                from .physics_metrics import load_physics_cache  # type: ignore

                self._physics_cache = load_physics_cache(self.out_dir / self.PHYSICS_CACHE_FILE)
            except Exception:
                self._physics_cache = {"version": 2, "entries": {}}
        return self._physics_cache

    def _flush_physics_cache(self) -> None:
        if self._physics_cache is not None and self._physics_cache.get("_dirty"):
            try:
                from .physics_metrics import save_physics_cache  # type: ignore

                save_physics_cache(self.out_dir / self.PHYSICS_CACHE_FILE, self._physics_cache)
                self._physics_cache["_dirty"] = False
            except Exception:
                pass

    def _score_cif(
        self,
        cif_path: Path,
        chain_comp: Optional[Dict[str, int]] = None,
        pinned_exclude_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Dict[str, Any]:
        return score_model_record(
            cif_path,
            self.onto,
            chain_comp=(self.chain_comp if chain_comp is None else chain_comp),
            mode=self.mode,
            tok_chains=self.tok_chains or None,
            tok_res=self.tok_res or None,
            pinned_exclude_pairs=pinned_exclude_pairs,
            physics_cache=self._get_physics_cache(),
            physics_cache_root=self.out_dir,
        )

    def _score_cached(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        cif = str(meta["cif"])
        cur_pin_sig = self._current_pinned_sig()
        cached = self._scored_cache.get(cif)
        if cached is None or cached.get("_pinned_sig", "none") != cur_pin_sig:
            rec = self._score_cif(
                Path(cif),
                pinned_exclude_pairs=self._pinned_exclude_pairs() or None,
            )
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
        self.tok_chains, self.tok_res, self.tok_comps = build_token_grid(
            Path(comp_ref["cif"]), self.onto, model=self.model
        )

        # Re-score with canonical chain_comp and deduplicate T0 medoids
        self._scored_cache.clear()
        self.records_meta = []
        t0_recs: List[Dict[str, Any]] = []
        for c in t0_cifs:
            r = self._score_cif(c)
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
        if self.pinned_excl_mat is None or self.pinned_excl_mat.shape != (n_tok, n_tok):
            self.pinned_excl_mat = np.zeros((n_tok, n_tok), dtype=np.float32)
        for tm in t0_medoids:
            pairs = extract_exact2d_pairs(
                Path(tm["cif"]), self.tok_chains, self.tok_res, self.chain_comp, cutoff=excl_cutoff
            )
            for i, j in pairs:
                self.excl_mat[i, j] = self.excl_mat[j, i] = min(self.excl_mat[i, j], excl_val)

        # Lazily classify T0 regime when bio_tools is available
        try:
            from .bio_tools import classify_regime  # type: ignore

            reg = classify_regime(self.onto, t0_recs, None, is_conf=(self.mode == "conformation"))
            if isinstance(reg, dict):
                self.regime_info = reg
            elif isinstance(reg, str):
                self.regime_info = {"regime": reg}
        except Exception:
            pass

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

    def _run_warmup_hold_refine(
        self,
        ref_dir: Path,
        seed_mat: np.ndarray,
        seed_b: int,
        samples: int,
        hold_passes: int,
        refine_recycles: int,
        lig_asym: str,
        msa_max_seqs: Optional[int] = None,
        extra_env: Optional[Dict[str, str]] = None,
    ) -> Tuple[List[Path], Dict[str, Any]]:
        """Run warmup-hold refinement: bias only on passes 0:hold_passes, >=18 clean zero-bias tail recycles."""
        ref_dir.mkdir(parents=True, exist_ok=True)
        eff_hold = max(1, int(hold_passes))
        eff_recycles = max(int(refine_recycles), eff_hold + 18)
        eff_mat = self._apply_pinned_excl(seed_mat)
        ref_bias_p = write_fp16_matrix(eff_mat, ref_dir / "warmup_bias2d.fp16")
        ref_trace_p = ref_dir / "thermostat_trace.json"
        env = {
            "AF3_STEER_WHERE": "1",
            "AF3_STEER_BIAS2D_BIN": str(ref_bias_p),
            "AF3_STEER_BIAS2D_SCALE": "0.5",
            "AF3_STEER_BIAS2D_PASS": f"0:{eff_hold}",
            "AF3_STEER_BIAS2D_DIFF": "0",
            "AF3_STEER_ADAPT_RELEASE": "0",
            "AF3_STEER_ADAPT_REVERT_SNAP": "0",
            "AF3_STEER_ADAPT_SCOUT": "0",
            "AF3_STEER_DIAG_JSON": str(ref_trace_p),
            "AF3_STEER_LIG_ASYM": lig_asym,
        }
        if self.comp_spec:
            env["AF3_STEER_COMP_SPEC"] = self.comp_spec
        if extra_env:
            env.update(extra_env)

        cifs, _ = self._run_arm(
            ref_dir,
            seeds=[int(seed_b)],
            samples=int(samples),
            recycles=eff_recycles,
            env_vars=env,
            msa_max_seqs=msa_max_seqs,
        )
        trace = load_thermostat_trace(ref_trace_p, ref_dir / "fold.log")
        stop_r = str(trace.get("stop_reason", "UNKNOWN")).upper()
        if cifs and stop_r not in ("ABORT_NOISE", "SNAPBACK"):
            trace["stop_reason"] = "WARMUP_CLEAN_TAIL"
            trace.setdefault("p_star", eff_hold)
            trace["r_stop"] = eff_recycles
            trace["clean_passes"] = eff_recycles - eff_hold
        return cifs, trace

    def step_round(
        self,
        spec: Union[str, Path, Dict[str, Any]],
        use_cumulative_excl: bool = False,
        strict_overmask: bool = False,
        r_novel: float = 1.5,
        dry_run: bool = False,
        allow_warmup_fallback: bool = True,
    ) -> Dict[str, Any]:
        """Execute one steering round (single or multi-hypothesis) and return DiagnosticPacket."""
        compiled = self.compile_bias(
            spec, use_cumulative_excl=use_cumulative_excl, strict_overmask=strict_overmask
        )
        thermo = compiled.thermostat
        scout_samples = int(thermo.get("scout_samples", 1))
        is_ab_ag = bool(self.onto.get("ab_chains") and self.onto.get("ag_chains"))
        default_scout_rec = 6 if is_ab_ag else 3
        scout_recycles = int(thermo.get("scout_recycles", default_scout_rec))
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
                        "release_mode": b.release_mode,
                        "hold_passes": b.hold_passes,
                        "n_pos": b.n_pos,
                        "n_neg": b.n_neg,
                        "n_pinned_excl": len(b.pinned_exclude_pairs),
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

        # Persist permanent physical exclusions into session pinned_excl_mat
        for br in compiled.branches:
            if br.pinned_exclude_mat is not None and br.pinned_exclude_pairs:
                self._update_pinned_excl(br.pinned_exclude_mat)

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
            seed_rec_for_diag: Optional[Dict[str, Any]] = None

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
                    rec = self._score_cif(c, pinned_exclude_pairs=self._pinned_exclude_pairs() or None)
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

            # --- Mode B: Conformation / Hinge Switch (clean-tail warmup_hold aware) ---
            elif br.scout_mode == "conformation":
                env = dict(br.conformation_env)
                env["AF3_STEER_DIAG_JSON"] = str(trace_path)
                if self.comp_spec:
                    env["AF3_STEER_COMP_SPEC"] = self.comp_spec
                eff_mat_c = self._apply_pinned_excl(br.bias_matrix)
                has_any_bias = bool(br.n_pos > 0 or br.n_neg > 0 or np.any(np.abs(eff_mat_c) > 1e-6))

                # Whenever a conformation branch carries positive priors, warmup_hold, or runs in a multi-chain complex,
                # enforce warmup-only perturbation (`0:eff_hold`) followed by >= 18 completely unbiased clean-tail recycles!
                use_clean_tail = bool(
                    br.has_positive
                    or br.release_mode == "warmup_hold"
                    or self.mode != "conformation"
                    or ("refine_recycles" in thermo and int(thermo["refine_recycles"]) >= 18)
                )
                if use_clean_tail:
                    eff_hold_c = max(1, int(br.hold_passes))
                    eff_rec_c = max(int(refine_recycles), eff_hold_c + 18)
                    env["AF3_STEER_TRUNK_MAXPASS"] = str(eff_hold_c)
                    if br.has_positive or self.mode != "conformation":
                        # Keep diffusion clean after unbiased trunk convergence on inter-chain complexes
                        env["AF3_STEER_WHERE"] = "1"
                        env.pop("AF3_STEER_UNTIL_SIGMA", None)
                        env.pop("AF3_STEER_MID_SIGMA", None)
                    if has_any_bias:
                        bias_p = write_fp16_matrix(eff_mat_c, b_dir / "conf_warmup_bias2d.fp16")
                        env["AF3_STEER_BIAS2D_BIN"] = str(bias_p)
                        env["AF3_STEER_BIAS2D_SCALE"] = "0.5"
                        env["AF3_STEER_BIAS2D_PASS"] = f"0:{eff_hold_c}"
                        env["AF3_STEER_BIAS2D_DIFF"] = "0"
                        env["AF3_STEER_ADAPT_RELEASE"] = "0"
                else:
                    eff_rec_c = DEFAULT_RECYCLES.get(self.model, 10)
                    eff_hold_c = min(eff_rec_c, max(5, int(br.hold_passes)))
                    if has_any_bias:
                        bias_p = write_fp16_matrix(eff_mat_c, b_dir / "conf_latch.fp16")
                        env["AF3_STEER_BIAS2D_BIN"] = str(bias_p)
                        env["AF3_STEER_BIAS2D_SCALE"] = "0.5"
                        env["AF3_STEER_BIAS2D_PASS"] = f"0:{eff_hold_c}"
                        env["AF3_STEER_BIAS2D_DIFF"] = "0"
                        env["AF3_STEER_ADAPT_RELEASE"] = "0"

                cifs, _ = self._run_arm(
                    b_dir,
                    seeds=[seed_b],
                    samples=refine_samples,
                    recycles=eff_rec_c,
                    env_vars=env,
                    msa_max_seqs=br.msa_max_seqs,
                )
                trace = load_thermostat_trace(trace_path, b_dir / "fold.log")
                stop_c = str(trace.get("stop_reason", "UNKNOWN")).upper()
                if cifs and stop_c not in ("ABORT_NOISE", "SNAPBACK"):
                    if use_clean_tail:
                        trace["stop_reason"] = "WARMUP_CLEAN_TAIL"
                        trace.setdefault("p_star", eff_hold_c)
                        trace["r_stop"] = eff_rec_c
                        trace["clean_passes"] = eff_rec_c - eff_hold_c
                    elif stop_c in ("UNKNOWN", "CAP"):
                        trace["stop_reason"] = "CONVERGED_PLATEAU"
                for c in cifs:
                    rec = self._score_cif(c, pinned_exclude_pairs=self._pinned_exclude_pairs() or None)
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
                direct_seed_mode = bool(
                    br.seed_cif
                    and Path(br.seed_cif).exists()
                    and not br.has_explicit_attract
                )
                m0: Optional[Dict[str, Any]] = None
                m0_pairs: Set[Tuple[int, int]] = set()
                seed_mat: Optional[np.ndarray] = None
                n_pos_g = 0
                skip_refine_reason: Optional[str] = None
                skip_scout_excl_viol: float = 0.0

                if direct_seed_mode:
                    # Skip 3-recycle scout/ phase when explicit seed_cif is provided without attract
                    sc_path = Path(str(br.seed_cif))
                    m0 = self._score_cached({"cif": str(sc_path)})
                    seed_rec_for_diag = m0
                    m0_pairs = extract_exact2d_pairs(
                        sc_path, self.tok_chains, self.tok_res, self.chain_comp, cutoff=5.0
                    )
                    pos_part = np.maximum(br.bias_matrix, 0.0).astype(np.float32)
                    n_pos_g = int(np.sum(np.triu(pos_part, k=1) > 0.0))
                    if n_pos_g > 0:
                        seed_mat = br.bias_matrix.astype(np.float32, copy=True)
                    else:
                        raw_g, n_pos_g, _ = build_smooth_gaussian_bias(
                            sc_path,
                            self.tok_chains,
                            self.tok_res,
                            self.chain_comp,
                            peak=refine_peak,
                        )
                        seed_mat = self._apply_warmup_excl(raw_g, np.minimum(br.bias_matrix, 0.0))
                        n_pos_g = int(np.sum(np.triu(seed_mat, k=1) > 0.0))
                else:
                    scout_recs: List[Dict[str, Any]] = []
                    bias_p = write_fp16_matrix(br.bias_matrix, b_dir / "scout_bias2d.fp16")
                    (b_dir / "scout_bias_meta.json").write_text(
                        json.dumps({"branch_id": br.branch_id, "n_pos": br.n_pos, "n_neg": br.n_neg}, indent=2)
                    )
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
                                scout_recs.append(self._score_cif(c))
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
                            scout_recs.append(self._score_cif(c))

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

                    # Guard against scouts that snapped back into the round's own exclude mask (>0.50 violation)
                    round_excl_set = {(min(int(i), int(j)), max(int(i), int(j))) for i, j in (br.exclude_pairs or [])}
                    if cand_scouts and round_excl_set:
                        clean_scouts: List[Dict[str, Any]] = []
                        min_viol = 1.0
                        for sr in cand_scouts:
                            sp = extract_exact2d_pairs(
                                Path(sr["cif"]), self.tok_chains, self.tok_res, self.chain_comp, cutoff=5.0
                            )
                            ev = (len(sp & round_excl_set) / float(len(sp))) if sp else 0.0
                            if ev < min_viol:
                                min_viol = ev
                            if ev <= 0.50:
                                clean_scouts.append(sr)
                        if clean_scouts:
                            cand_scouts = clean_scouts
                        else:
                            skip_refine_reason = "SCOUT_EXCL_VIOLATION"
                            skip_scout_excl_viol = min_viol
                            br.warnings.append(
                                f"Skipped refine_m0: scout violated round exclude mask (excl_violation={min_viol:.2f} > 0.50)"
                            )
                            cand_scouts = []

                    if cand_scouts:
                        cf_sc = [r for r in cand_scouts if is_clash_free(r)]
                        m0 = max(cf_sc if cf_sc else cand_scouts, key=lambda r: float(r["s_focal"]))
                        seed_rec_for_diag = m0
                        # Zero-loss scout retention: always register clash-free novel scout in basin_cifs
                        if is_clash_free(m0):
                            self.basin_cifs[f"scout_{br.branch_id}"] = str(m0["cif"])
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

                if m0 is None:
                    trace = {
                        "stop_reason": ("SNAPBACK" if skip_refine_reason == "SCOUT_EXCL_VIOLATION" else "ABORT_NOISE"),
                        "p_star": None,
                        "r_stop": scout_recycles,
                        "clean_passes": 0,
                        "passes": [],
                        "keyframes": {},
                    }
                    if skip_refine_reason == "SCOUT_EXCL_VIOLATION":
                        trace["scout_excl_violation"] = round(skip_scout_excl_viol, 3)
                else:
                    if n_pos_g <= 0 or seed_mat is None:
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
                        eff_seed_mat = self._apply_pinned_excl(seed_mat)

                        if br.release_mode == "warmup_hold":
                            ref_cifs, trace = self._run_warmup_hold_refine(
                                ref_dir=ref_dir,
                                seed_mat=eff_seed_mat,
                                seed_b=seed_b,
                                samples=refine_samples,
                                hold_passes=br.hold_passes,
                                refine_recycles=refine_recycles,
                                lig_asym=lig_asym,
                                msa_max_seqs=br.msa_max_seqs,
                            )
                        else:
                            ref_bias_p = write_fp16_matrix(eff_seed_mat, ref_dir / "refine_bias2d.fp16")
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

                            # Zero-loss warmup_hold fallback on ADAPT_RELEASE ABORT_NOISE / SNAPBACK
                            stop_init = str(trace.get("stop_reason", "CAP")).upper()
                            if allow_warmup_fallback and stop_init in ("ABORT_NOISE", "SNAPBACK"):
                                fb_dir = ref_dir / "warmup_fallback"
                                fb_cifs, fb_trace = self._run_warmup_hold_refine(
                                    ref_dir=fb_dir,
                                    seed_mat=eff_seed_mat,
                                    seed_b=seed_b,
                                    samples=refine_samples,
                                    hold_passes=4,
                                    refine_recycles=24,
                                    lig_asym=lig_asym,
                                    msa_max_seqs=br.msa_max_seqs,
                                )
                                fb_stop = str(fb_trace.get("stop_reason", "UNKNOWN")).upper()
                                if fb_cifs and fb_stop not in ("ABORT_NOISE", "SNAPBACK"):
                                    ref_cifs = fb_cifs
                                    trace = fb_trace

                        stop_r = str(trace.get("stop_reason", "CAP")).upper()
                        is_rev = bool(trace.get("reverted_to_peak", False))
                        if stop_r == "ABORT_NOISE":
                            self._update_cumulative_excl(list(m0_pairs), -6.0)
                        elif stop_r == "SNAPBACK" or is_rev:
                            self._update_cumulative_excl(list(m0_pairs), -10.0)
                        else:
                            self._update_cumulative_excl(list(m0_pairs), -10.0)
                            is_conv = stop_r in ("CONVERGED_PLATEAU", "WARMUP_CLEAN_TAIL")
                            pinned_pairs = self._pinned_exclude_pairs() or None
                            for c in ref_cifs:
                                rec = self._score_cif(c, pinned_exclude_pairs=pinned_pairs)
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
                seed_rec=seed_rec_for_diag,
                is_conf=(self.mode == "conformation"),
                onto=self.onto,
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

    @staticmethod
    def _parse_latch_exclude_spec(spec_item: Any) -> Optional[Dict[str, Any]]:
        """Parse an intramolecular/inter-domain latch exclusion spec (e.g. 'B:1-76,B:141-328' or ('B:1-76', 'B:141-328'))."""
        if isinstance(spec_item, dict):
            item = dict(spec_item)
            item["permanent"] = False
            item.setdefault("intra_chain", True)
            return item
        if isinstance(spec_item, (list, tuple)) and len(spec_item) == 2:
            return {
                "between": [str(spec_item[0]).strip(), str(spec_item[1]).strip()],
                "intra_chain": True,
                "permanent": False,
            }
        if isinstance(spec_item, str):
            s = spec_item.strip()
            if not s:
                return None
            for sep in ("↔", "<->", "..", "|"):
                if sep in s:
                    lhs, rhs = s.split(sep, 1)
                    return {"between": [lhs.strip(), rhs.strip()], "intra_chain": True, "permanent": False}
            # Split 'B:1-76,B:141-328' at comma followed by a Chain:span token
            parts = [p.strip() for p in s.split(",") if p.strip()]
            if len(parts) == 2 and ":" in parts[0] and ":" in parts[1]:
                return {"between": [parts[0], parts[1]], "intra_chain": True, "permanent": False}
        return None

    def _compile_warmup_exclude(
        self,
        compiler: BioPriorCompiler,
        exclude: Optional[Sequence[Any]],
        latch_exclude: Optional[Sequence[Any]] = None,
    ) -> Optional[np.ndarray]:
        """Compile optional warmup-only exclusions & intramolecular domain-latch exclusions (auto-zeroed in clean tail)."""
        if not exclude and not latch_exclude:
            return None
        excl_items: List[Dict[str, Any]] = []
        latch_items: List[Dict[str, Any]] = []
        for ex in (exclude or ()):
            if isinstance(ex, str) and ex.strip():
                s_ex = ex.strip()
                parsed_pair = self._parse_latch_exclude_spec(s_ex) if any(sp in s_ex for sp in ("↔", "<->", "..", "|")) else None
                if parsed_pair is not None:
                    latch_items.append(parsed_pair)
                else:
                    excl_items.append({"select": s_ex, "permanent": False})
            elif isinstance(ex, dict):
                item = dict(ex)
                item["permanent"] = False
                if item.get("intra_chain") or ("between" in item):
                    latch_items.append(item)
                else:
                    excl_items.append(item)
        for lex in (latch_exclude or ()):
            parsed_l = self._parse_latch_exclude_spec(lex)
            if parsed_l is not None:
                latch_items.append(parsed_l)

        if not excl_items and not latch_items:
            return None
        w_mat = np.zeros((len(self.tok_chains), len(self.tok_chains)), dtype=np.float32)
        if excl_items:
            compiler._stamp_exclude_list(w_mat, excl_items, pinned_mat=None)
            w_mat, _, _, _ = compiler._apply_overmask_guard(w_mat, strict_overmask=False, allow_overmask=False)
        if latch_items:
            compiler._stamp_exclude_list(w_mat, latch_items, pinned_mat=None)
        return w_mat if np.any(w_mat < -0.5) else None

    def _build_warmup_dial_env(self, dial: float, hold_passes: int) -> Dict[str, str]:
        """Build warmup-only attention temperature env vars (auto-disabled after `hold_passes`)."""
        d = float(np.clip(float(dial), 0.0, 1.0))
        if d <= 1e-6:
            return {}
        eff_h = max(1, int(hold_passes))
        env: Dict[str, str] = {"AF3_STEER_TRUNK_MAXPASS": str(eff_h)}
        if bool(self.onto.get("steered_ligs")):
            env["AF3_STEER_TRUNK_TEMP"] = f"{1.0 + 0.6 * d:.3f}"
            env["AF3_STEER_PL_TOP_SUPPRESS"] = f"{0.15 * d:.3f}"
            env["AF3_STEER_TOP_CAP"] = "1"
            env["AF3_STEER_HEAD_CAP"] = "4.5"
        else:
            env["AF3_STEER_PP_TEMP"] = f"{1.0 + 1.5 * d:.3f}"
        return env

    def _compress_partner_mask_spec(self, pairs: Set[Tuple[int, int]]) -> str:
        """Compress cross-interface contact token pairs into `Chain:start-end` partner residue spans."""
        if not pairs or not self.tok_chains or not self.tok_res:
            return ""
        poly_set = {p["id"] for p in self.onto.get("polymers", [])}
        partner_set = (set(self.onto.get("partner_chains") or []) & poly_set) or poly_set
        focal_set = set(self.onto.get("focal_chains") or [])
        by_ch: Dict[str, Set[int]] = {}
        for a, b in pairs:
            for ti in (a, b):
                if 0 <= ti < len(self.tok_chains):
                    ch = self.tok_chains[ti]
                    if ch in partner_set and (ch not in focal_set or not (partner_set - focal_set)):
                        r = int(self.tok_res[ti])
                        if r > 0:
                            by_ch.setdefault(ch, set()).add(r)
        spans: List[str] = []
        for ch in sorted(by_ch):
            rs = sorted(by_ch[ch])
            if not rs:
                continue
            s = e = rs[0]
            for r in rs[1:]:
                if r <= e + 2:
                    e = r
                else:
                    spans.append(f"{ch}:{s}-{e}" if e > s else f"{ch}:{s}")
                    s = e = r
            spans.append(f"{ch}:{s}-{e}" if e > s else f"{ch}:{s}")
        return ",".join(spans)

    def _build_perturbation_escape_env(
        self,
        dial: float,
        mask_res_spec: str = "",
        bias_bin_path: Optional[Path] = None,
        recycles: int = 10,
    ) -> Dict[str, str]:
        """Build full Steer v2-Final trunk+diffusion perturbation escape env vars."""
        d = float(np.clip(float(dial), 0.05, 1.0))
        env: Dict[str, str] = {
            "AF3_TOK_SP": "0",
            "AF3_ATOM_TOMA": "0",
            "AF3_I8_TRIM": "0",
            "AF3_TRUNK_COARSE_I8": "0",
            "AF3_STEER_UNTIL_SIGMA": "2.8",
            "AF3_STEER_MID_SIGMA": "8.2",
            "AF3_STEER_TRUNK_BLKS": "4:42",
            "AF3_STEER_TRUNK_MAXPASS": "5",
            "AF3_STEER_SKIP_DIFF_B78": "1",
            "AF3_STEER_CHIRAL_FIX": "0" if self.model == "rosettafold3" else "1",
            "AF3_STEER_ATOM_TP": "1",
            "AF3_STEER_COORD_VDW": "1",
            "AF3_STEER_CONF_NEUTRAL": "1",
            "AF3_STEER_CONF_ALPHA": f"{0.25 - 0.15 * d:.3f}",
            "AF3_STEER_HEAD_CAP": "4.5",
            "AF3_STEER_TOP_CAP": "1",
            "AF3_STEER_NONPOLY_CLASH": "1",
        }
        if self.comp_spec:
            env["AF3_STEER_COMP_SPEC"] = self.comp_spec
        if self.onto.get("steered_ligs"):
            env["AF3_STEER_LIG_ASYM"] = ",".join(str(l["id"]) for l in self.onto["steered_ligs"])
        else:
            env["AF3_STEER_LIG_ASYM"] = "NONE"

        if self.mode == "conformation":
            env["AF3_STEER_WHERE"] = "3"
            env["AF3_STEER_AUTO_HINGE"] = "1"
            env["AF3_STEER_PP_XOR"] = "1"
            env["AF3_STEER_PP_MINSEP"] = "32"
            env["AF3_STEER_OPM_GAMMA"] = f"{1.0 - 0.85 * d:.3f}"
            env["AF3_STEER_TRIMUL_GAMMA"] = f"{1.0 - 0.75 * d:.3f}"
            env["AF3_STEER_PP_TEMP"] = f"{1.0 + 2.5 * d:.3f}"
        elif self.mode == "multiligand":
            env["AF3_STEER_COORD_LL"] = "1"
            env["AF3_STEER_COORD_LL_K"] = f"{1.0 + 1.0 * d:.3f}"
            env["AF3_STEER_COORD_LL_R"] = "3.4"
            env["AF3_STEER_LL_REPEL"] = f"{4.0 + 8.0 * d:.2f}"
            if self.onto.get("identical_ligs"):
                env["AF3_STEER_WHERE"] = "2"
                if mask_res_spec:
                    env["AF3_STEER_MASK_RES"] = mask_res_spec
                    env["AF3_STEER_REPEL"] = f"{8.0 + 10.0 * d:.2f}"
            else:
                gd = 0.6 * d
                env["AF3_STEER_WHERE"] = "3"
                env["AF3_STEER_TRUNK_TEMP"] = f"{1.0 + 0.5 * gd:.3f}"
                env["AF3_STEER_DIFF_TEMP"] = f"{1.0 + 2.0 * gd:.3f}"
                env["AF3_STEER_PL_TOP_SUPPRESS"] = f"{0.12 * gd:.3f}"
                if mask_res_spec:
                    env["AF3_STEER_MASK_RES"] = mask_res_spec
                    env["AF3_STEER_REPEL"] = f"{10.0 + 14.0 * d:.2f}"
        elif self.onto.get("steered_ligs"):
            # Single small-molecule ligand pocket / coupled escape
            env["AF3_STEER_WHERE"] = "2" if d <= 0.35 else "3"
            env["AF3_STEER_TRUNK_TEMP"] = f"{1.0 + 0.6 * d:.3f}"
            env["AF3_STEER_DIFF_TEMP"] = f"{1.0 + 2.4 * d:.3f}"
            env["AF3_STEER_PL_TOP_SUPPRESS"] = f"{0.15 * d:.3f}"
            if d >= 0.5 - 1e-9:
                env["AF3_STEER_PL_DROP"] = f"{0.20 * d:.3f}"
            if mask_res_spec:
                env["AF3_STEER_MASK_RES"] = mask_res_spec
                env["AF3_STEER_REPEL"] = f"{10.0 + 14.0 * d:.2f}"
        else:
            # Polymer-polymer / Ab-Ag / protein-NA interface escape
            env["AF3_STEER_WHERE"] = "2" if d <= 0.6 else "3"
            if d > 0.6:
                env["AF3_STEER_TRUNK_TEMP"] = f"{1.0 + 0.35 * d:.3f}"
            env["AF3_STEER_PP_XOR"] = "1"
            env["AF3_STEER_PP_TOP_SUPPRESS"] = f"{0.06 + 0.14 * d:.3f}"
            env["AF3_STEER_PP_TEMP"] = f"{1.0 + 1.8 * d:.3f}"
            pp_res = self.onto.get("ab_v_dom_spec") or ",".join(
                f"{cid}:*" for cid in (self.onto.get("mobile_binders") or self.onto.get("focal_chains") or [])
            )
            if pp_res:
                env["AF3_STEER_PP_RES"] = pp_res
            if mask_res_spec:
                env["AF3_STEER_PP_RES_B"] = mask_res_spec
                env["AF3_STEER_PP_REPEL"] = f"{8.0 + 10.0 * d:.2f}"
                env["AF3_STEER_PP_GLOBAL_TEMP"] = "1"

        if self.onto.get("has_nucleic"):
            env.pop("AF3_STEER_OPM_GAMMA", None)
            env.pop("AF3_STEER_TRIMUL_GAMMA", None)
            env["AF3_STEER_WHERE"] = "2"
            env["AF3_ATOM_LATE_SIGMA"] = "4.0"

        if self.model == "rosettafold3":
            env["AF3_STEER_WHERE"] = "2"
            env["AF3_STEER_CHIRAL_FIX"] = "0"
            env["AF3_ROWCOL8"] = "0"
            env["AF3_ROWCOL1"] = "0"
        elif self.model == "boltz2":
            env["AF3_STEER_SKIP_DIFF_B0"] = "1"
            env.setdefault("AF3_ATOM_LATE_SIGMA", "4.0")
            env["AF3_ROWCOL8"] = "0"
            env["AF3_ROWCOL1"] = "0"
        elif self.model in ("chai1", "protenix2", "intellifold2"):
            env["AF3_STEER_TRUNK_MAXPASS"] = str(min(5, max(1, int(recycles) // 2)))
            env["AF3_ROWCOL8"] = "0"
            env["AF3_ROWCOL1"] = "0"
            if self.model == "protenix2":
                env.setdefault("AF3_ATOM_LATE_SIGMA", "1.0")

        if bias_bin_path is not None and Path(bias_bin_path).exists():
            env["AF3_STEER_BIAS2D_BIN"] = str(bias_bin_path)
            env["AF3_STEER_BIAS2D_SCALE"] = "0.5"
            env["AF3_STEER_BIAS2D_PASS"] = f"0:{recycles}"
            env["AF3_STEER_BIAS2D_DIFF"] = "0"
            env["AF3_STEER_ADAPT_RELEASE"] = "0"
        return env

    def self_refine(
        self,
        basins: Sequence[str],
        seeds: Sequence[int] = (61, 62, 63),
        samples: int = 5,
        peak: float = 3.0,
        recycles: int = 32,
        release_mode: str = "auto",
        hold_passes: int = 6,
        exclude: Optional[Sequence[Any]] = None,
        latch_exclude: Optional[Sequence[Any]] = None,
        dial: float = 0.0,
        allow_warmup_fallback: bool = True,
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

        # Parse release_mode ("auto" | "adaptive" | "warmup_hold" | "warmup_hold:N")
        rmode_raw = str(release_mode or "auto").strip().lower()
        req_hold = int(hold_passes)
        if rmode_raw.startswith("warmup_hold:"):
            req_hold = int(rmode_raw.split(":", 1)[1])
            rmode_raw = "warmup_hold"
        if rmode_raw not in ("auto", "adaptive", "warmup_hold"):
            raise ValueError(f"Unknown release_mode {release_mode!r}; expected auto|adaptive|warmup_hold")

        # Guarantee >= 12 clean zero-bias tail recycles
        max_hold = max(1, int(recycles) - 12)
        eff_hold = int(np.clip(req_hold, 1, max_hold))
        warmup_excl = self._compile_warmup_exclude(compiler, exclude, latch_exclude=latch_exclude)
        dial_env = self._build_warmup_dial_env(dial, eff_hold)

        self.round_idx += 1
        r_dir = self.out_dir / f"round_{self.round_idx}_self_refine"
        r_dir.mkdir(parents=True, exist_ok=True)
        branch_diags: List[Dict[str, Any]] = []
        unknown_basins: List[str] = []
        pinned_pairs = self._pinned_exclude_pairs() or None

        for bid in basins:
            cif_str = self.basin_cifs.get(bid)
            if not cif_str or not Path(cif_str).exists():
                if Path(str(bid)).exists():
                    cif_str = str(bid)
                else:
                    unknown_basins.append(str(bid))
                    branch_diags.append({
                        "id": str(bid),
                        "when": {"stop": "SKIPPED", "p_star": None, "r_stop": 0},
                        "why": {
                            "code": "UNKNOWN_BASIN_ID",
                            "warning": (
                                f"Basin {bid!r} is not registered in session_state.json['basin_cifs'] "
                                f"(available: {sorted(self.basin_cifs.keys())[:12]})"
                            ),
                        },
                    })
                    continue
            seed_rec = self._score_cached({"cif": cif_str})
            seed_mat, n_pos, _ = build_smooth_gaussian_bias(
                Path(cif_str), self.tok_chains, self.tok_res, self.chain_comp, peak=peak
            )
            if n_pos <= 0:
                continue
            eff_rmode = (
                ("warmup_hold" if (n_pos > 150 or float(dial) > 1e-6 or bool(latch_exclude)) else "adaptive")
                if rmode_raw == "auto"
                else rmode_raw
            )
            cap_n = compiler._compute_cap_pairs(list(zip(*np.where(np.triu(seed_mat, k=1) > 0.0))))
            eff_seed_mat = self._apply_warmup_excl(self._apply_pinned_excl(seed_mat), warmup_excl)

            for sd in seeds:
                sd_dir = r_dir / f"{Path(str(bid)).stem}_seed{sd}"
                sd_dir.mkdir(parents=True, exist_ok=True)

                if eff_rmode == "warmup_hold":
                    cifs, trace = self._run_warmup_hold_refine(
                        ref_dir=sd_dir,
                        seed_mat=eff_seed_mat,
                        seed_b=int(sd),
                        samples=int(samples),
                        hold_passes=eff_hold,
                        refine_recycles=max(int(recycles), eff_hold + 12),
                        lig_asym=lig_asym,
                        extra_env=dial_env or None,
                    )
                else:
                    ref_bias_p = write_fp16_matrix(eff_seed_mat, sd_dir / "refine_bias2d.fp16")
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
                        **dial_env,
                    }
                    if self.comp_spec:
                        env["AF3_STEER_COMP_SPEC"] = self.comp_spec
                    cifs, _ = self._run_arm(
                        sd_dir, seeds=[int(sd)], samples=int(samples), recycles=int(recycles), env_vars=env
                    )
                    trace = load_thermostat_trace(trace_p, sd_dir / "fold.log")
                    stop_init = str(trace.get("stop_reason", "CAP")).upper()
                    geom_snapped = False
                    if allow_warmup_fallback and cifs and stop_init not in ("ABORT_NOISE", "SNAPBACK"):
                        probe_recs = [self._score_cif(c, pinned_exclude_pairs=pinned_pairs) for c in cifs]
                        probe_diag = diagnose_branch(
                            branch_id=f"{bid}_s{sd}_probe",
                            trace=trace,
                            compiled=None,
                            branch_recs=probe_recs,
                            tok_chains=self.tok_chains,
                            tok_res=self.tok_res,
                            chain_comp=self.chain_comp,
                            t0_rec=t0_top,
                            known_basin_pairs=known_pairs,
                            t0_rep_xyz=compiler.t0_rep_xyz,
                            focal_tokens=compiler.focal_tokens,
                            seed_rec=seed_rec,
                            is_conf=(self.mode == "conformation"),
                            onto=self.onto,
                        )
                        geom_snapped = probe_diag["why"].get("code") in ("RECAPTURED_BY_T0", "DRIFTED_OFF_SEED")
                    if allow_warmup_fallback and (stop_init in ("ABORT_NOISE", "SNAPBACK") or geom_snapped):
                        fb_cifs, fb_trace = self._run_warmup_hold_refine(
                            ref_dir=sd_dir / "warmup_fallback",
                            seed_mat=eff_seed_mat,
                            seed_b=int(sd),
                            samples=int(samples),
                            hold_passes=eff_hold,
                            refine_recycles=max(24, eff_hold + 18),
                            lig_asym=lig_asym,
                            extra_env=dial_env or None,
                        )
                        fb_stop = str(fb_trace.get("stop_reason", "UNKNOWN")).upper()
                        if fb_cifs and fb_stop not in ("ABORT_NOISE", "SNAPBACK"):
                            if geom_snapped:
                                fb_recs = [self._score_cif(c, pinned_exclude_pairs=pinned_pairs) for c in fb_cifs]
                                fb_diag = diagnose_branch(
                                    branch_id=f"{bid}_s{sd}_fb",
                                    trace=fb_trace,
                                    compiled=None,
                                    branch_recs=fb_recs,
                                    tok_chains=self.tok_chains,
                                    tok_res=self.tok_res,
                                    chain_comp=self.chain_comp,
                                    t0_rec=t0_top,
                                    known_basin_pairs=known_pairs,
                                    t0_rep_xyz=compiler.t0_rep_xyz,
                                    focal_tokens=compiler.focal_tokens,
                                    seed_rec=seed_rec,
                                    is_conf=(self.mode == "conformation"),
                                    onto=self.onto,
                                )
                                if fb_diag["why"].get("code") not in ("RECAPTURED_BY_T0", "DRIFTED_OFF_SEED"):
                                    cifs = fb_cifs
                                    trace = fb_trace
                            else:
                                cifs = fb_cifs
                                trace = fb_trace

                stop_r = str(trace.get("stop_reason", "CAP")).upper()
                is_rev = bool(trace.get("reverted_to_peak", False))
                sd_recs: List[Dict[str, Any]] = []
                if stop_r not in ("ABORT_NOISE", "SNAPBACK") and not is_rev:
                    is_conv = stop_r in ("CONVERGED_PLATEAU", "WARMUP_CLEAN_TAIL")
                    for c in cifs:
                        rec = self._score_cif(c, pinned_exclude_pairs=pinned_pairs)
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
                        seed_rec=seed_rec,
                        is_conf=(self.mode == "conformation"),
                        onto=self.onto,
                    )
                )

        self.last_branch_diags = branch_diags
        hist_entry: Dict[str, Any] = {
            "round": self.round_idx,
            "tag": "self_refine",
            "basins": list(basins),
            "seeds": [int(s) for s in seeds],
            "release_mode": rmode_raw,
            "hold_passes": eff_hold,
            "dial": round(float(dial), 3),
        }
        if unknown_basins:
            hist_entry["unknown_basins"] = unknown_basins
        self.round_history.append(hist_entry)
        self.save()
        return self.diagnose()

    def refine(
        self,
        basins: Sequence[str],
        seeds: Sequence[int] = (61, 62, 63),
        samples: int = 5,
        peak: float = 3.0,
        recycles: int = 32,
        release_mode: str = "auto",
        hold_passes: int = 6,
        exclude: Optional[Sequence[Any]] = None,
        latch_exclude: Optional[Sequence[Any]] = None,
        dial: float = 0.0,
        allow_warmup_fallback: bool = True,
    ) -> Dict[str, Any]:
        """Alias for `self_refine` supporting `--release-mode`, `--hold-passes`, warmup `--exclude`, `--latch-exclude`, and `--dial`."""
        return self.self_refine(
            basins=basins,
            seeds=seeds,
            samples=samples,
            peak=peak,
            recycles=recycles,
            release_mode=release_mode,
            hold_passes=hold_passes,
            exclude=exclude,
            latch_exclude=latch_exclude,
            dial=dial,
            allow_warmup_fallback=allow_warmup_fallback,
        )

    # ------------------------------------------------------------------
    # Active Composable Agent Toolbelt Methods (Toolbelt v2)
    # ------------------------------------------------------------------
    def probe_biology(
        self,
        online: bool = False,
        blind_eval: bool = False,
        exclude_ids: Sequence[str] = (),
        cutoff_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run sequence/structure biophysical & regime probe and persist `biology_dossier.json`."""
        t0_recs = [r for r in self.all_scored_records() if r.get("arm_tag") == "arm0"] if self.initialized else None
        dossier: Dict[str, Any]
        try:
            from .bio_tools import probe_biology as _probe_bio  # type: ignore

            dossier = _probe_bio(
                self.job_path,
                t0_cif=self.t0_cif,
                t0_records=t0_recs,
                online=online,
                blind_eval=blind_eval,
                exclude_ids=tuple(exclude_ids),
                cutoff_date=cutoff_date,
            )
        except Exception:
            # Self-contained offline fallback when sibling bio_tools is unavailable
            chains_info: Dict[str, Any] = {}
            for p in self.onto.get("polymers", []):
                seq = p.get("seq", "")
                cid = p["id"]
                cdr, _ = detect_cdr_residues(seq) if p["kind"] == "protein" else ([], [])
                tm = detect_tm_helices(seq) if p["kind"] == "protein" else []
                sig = detect_signal_peptide(seq) if p["kind"] == "protein" else []
                chains_info[cid] = {
                    "kind": p["kind"],
                    "length": p["length"],
                    "has_msa": bool(p.get("has_msa", False)),
                    "is_antibody": bool(cdr),
                    "tm_helices": tm,
                    "signal_peptide_end": max(sig) if sig else 0,
                }
            # Basic regime classification fallback
            regime_code = "REGIME_II_LOCKED"
            if t0_recs:
                cf_t0 = [r for r in t0_recs if is_clash_free(r)]
                best_t0 = max(cf_t0 or t0_recs, key=lambda r: float(r.get("s_focal", 0.0)))
                iptms = [float(r.get("iptm_focal", 0.0)) for r in t0_recs]
                if float(best_t0.get("iptm_focal", 0.0)) >= 0.80 and float(best_t0.get("pae_min_focal", 99.0)) <= 3.0 and is_clash_free(best_t0):
                    regime_code = "SOLVED"
                elif (max(iptms) - min(iptms)) >= 0.12:
                    regime_code = "REGIME_I_STOCHASTIC"
                elif all(not p.get("has_msa", False) for p in self.onto.get("polymers", []) if p["kind"] == "protein"):
                    regime_code = "LOW_MSA_ORPHAN"
            dossier = {
                "target": self.tname,
                "mode": self.mode,
                "focal_chains": self.onto["focal_chains"],
                "partner_chains": self.onto["partner_chains"],
                "chains": chains_info,
                "regime": {"regime": regime_code},
                "online": bool(online),
                "blind_eval": bool(blind_eval),
            }

        reg = dossier.get("regime_analysis") or dossier.get("regime")
        if isinstance(reg, dict):
            self.regime_info = dict(reg)
        elif isinstance(reg, str):
            self.regime_info = {"regime": reg}
        (self.out_dir / "biology_dossier.json").write_text(json.dumps(dossier, indent=2))
        if self.initialized:
            self.save()
        return dossier

    def search_literature(
        self,
        query: str = "",
        uniprot_ids: Optional[Sequence[str]] = None,
        max_results: int = 10,
        blind_eval: bool = False,
        exclude_ids: Sequence[str] = (),
        cutoff_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Search public literature/annotations and persist `literature_hits.json`."""
        seqs = {p["id"]: p.get("seq", "") for p in self.onto.get("polymers", [])}
        try:
            from .lit_search import search_literature as _search_lit  # type: ignore

            res = _search_lit(
                query=query,
                sequences=seqs,
                uniprot_ids=list(uniprot_ids) if uniprot_ids else None,
                job_path=self.job_path,
                max_results=int(max_results),
                blind_eval=bool(blind_eval),
                exclude_ids=tuple(exclude_ids),
                cutoff_date=cutoff_date,
            )
        except Exception as exc:
            res = {
                "query": query,
                "hits": [],
                "blind_eval": bool(blind_eval),
                "status": f"lit_search_unavailable: {exc}",
            }
        (self.out_dir / "literature_hits.json").write_text(json.dumps(res, indent=2))
        return res

    def expand_t0(
        self,
        seeds: Sequence[int] = (45, 46, 47, 48, 49),
        samples: int = 5,
        recycles: Optional[int] = None,
        r_novel: float = 1.5,
    ) -> Dict[str, Any]:
        """Fast multi-seed unsteered T0 expansion for Regime I stochastic bifurcation targets."""
        if not self.initialized:
            self.init_t0(samples=samples, recycles=recycles)
        seed_list = [int(s) for s in seeds]
        if seed_list:
            self.next_seed = max(self.next_seed, max(seed_list) + 1)
        rec = int(recycles) if recycles else DEFAULT_RECYCLES.get(self.model, 10)
        self.round_idx += 1
        exp_dir = self.out_dir / f"phase0_t0_expand_r{self.round_idx}"
        cifs, _ = self._run_arm(exp_dir, seed_list, samples=int(samples), recycles=rec, env_vars={})

        pinned_pairs = self._pinned_exclude_pairs() or None
        existing_basins = [self._score_cached({"cif": cp}) for cp in self.basin_cifs.values() if Path(cp).exists()]
        new_recs: List[Dict[str, Any]] = []
        for c in cifs:
            r = self._score_cif(c, pinned_exclude_pairs=pinned_pairs)
            bid = f"t0_{r['trunk_id']}"
            r["arm_tag"] = "arm0"
            r["basin_id"] = bid
            r["is_conv"] = False
            r["stop_reason"] = "T0"
            self._scored_cache[str(c)] = r
            self.records_meta.append({
                "cif": str(c),
                "arm_tag": "arm0",
                "trunk_id": r["trunk_id"],
                "basin_id": bid,
                "is_conv": False,
                "reverted_to_peak": False,
                "stop_reason": "T0",
            })
            new_recs.append(r)

        # Register novel clash-free T0 expansion medoids
        for cand in sorted(new_recs, key=lambda x: float(x["s_focal"]), reverse=True):
            if not is_clash_free(cand):
                continue
            if not existing_basins or min(
                focal_rmsd_between(cand, b, is_conf=(self.mode == "conformation")) for b in existing_basins
            ) > r_novel:
                tag = f"t0_exp_{len(self.basin_cifs) + 1}"
                self.basin_cifs[tag] = str(cand["cif"])
                existing_basins.append(cand)

        self.round_history.append({
            "round": self.round_idx,
            "tag": "expand_t0",
            "seeds": seed_list,
            "n_cifs": len(new_recs),
        })
        self.save()
        return self.diagnose()

    def _compute_basin_atlas(self) -> List[Dict[str, Any]]:
        """Summarize discovered basins (well_depth, contacts, rmsd_t0, ipsae, iptm_f)."""
        all_recs = self.all_scored_records()
        if not all_recs:
            return []
        ranked = UniversalRanker.rank(
            all_recs,
            is_conf=(self.mode == "conformation"),
            tok_chains=self.tok_chains,
            tok_res=self.tok_res,
            chain_comp=self.chain_comp,
            use_evt=True,
        )
        t0_recs = [r for r in all_recs if r.get("arm_tag") == "arm0"]
        t0_top = max(t0_recs, key=lambda r: float(r.get("s_focal", 0.0))) if t0_recs else None
        by_cif = {m["cif"]: m for m in ranked.get("models", [])}
        focal = list(self.onto.get("focal_chains", []))

        atlas: List[Dict[str, Any]] = []
        seen_cifs: Set[str] = set()
        for cl in ranked.get("clusters", [])[:8]:
            mcif = cl["medoid_cif"]
            if mcif in seen_cifs or mcif not in by_cif:
                continue
            seen_cifs.add(mcif)
            m = by_cif[mcif]
            p = Path(mcif)
            pairs = (
                extract_exact2d_pairs(p, self.tok_chains, self.tok_res, self.chain_comp, cutoff=5.0)
                if p.exists()
                else set()
            )
            contacts = compress_contact_pairs(pairs, self.tok_chains, self.tok_res, focal, max_groups=2)
            rmsd_t0 = 0.0
            if t0_top is not None and mcif != t0_top["cif"]:
                rmsd_t0 = round(
                    focal_rmsd_between(
                        self._score_cached({"cif": mcif}), t0_top, is_conf=(self.mode == "conformation")
                    ),
                    1,
                )
            entry: Dict[str, Any] = {
                "basin_id": str(m.get("basin_id") or m.get("arm_tag") or f"c{cl['cluster_id']}"),
                "well_depth": round(float(cl["medoid_score"]), 3),
                "iptm_f": round(float(m.get("iptm_focal", 0.0)), 2),
                "rmsd_t0": rmsd_t0,
                "contacts": contacts,
                "size": int(cl["size"]),
            }
            if m.get("ipsae") is not None:
                entry["ipsae"] = round(float(m["ipsae"]), 2)
            atlas.append(entry)
        return atlas

    def escape_scan(
        self,
        dials: Sequence[float] = (0.45, 0.75),
        rounds: int = 2,
        samples: int = 5,
        exclude: Optional[Sequence[Any]] = None,
        auto_refine_top_k: int = 2,
        refine_seeds: Sequence[int] = (61, 62),
        refine_samples: int = 5,
        hold_passes: int = 6,
        msa_max_seqs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """First-class trunk+diffusion perturbation escape scan + 3D pDockQ/enclosure -> unbiased `self_refine`.

        Solves active-perturbation PAE suppression: perturbed escape poses (`arm_tag='scout'`,
        `stop_reason='ACTIVE_PERTURB_SCOUT'`) are ranked across novel macro-basins by 3D coordinate
        packing (`pDockQ` for polymer interfaces, `pocket_enclosure` + contacts for ligands) rather
        than perturbed `ipTM`/`ipSAE`, and the top novel macro-basins are automatically promoted into
        unbiased clean-tail `self_refine` (`>= 18` zero-bias recycles) so genuine basins recover full
        unbiased `ipTM`/`ipSAE`/`iLIS` while decoys melt away.
        """
        if not self.initialized:
            self.init_t0()

        compiler = self._get_compiler()
        warmup_excl = self._compile_warmup_exclude(compiler, exclude)
        pinned_pairs = self._pinned_exclude_pairs() or None
        phys_cache = self._get_physics_cache()
        try:
            from .physics_metrics import score_interface_physics_cached as _phys_fn  # type: ignore
        except Exception:
            _phys_fn = None

        all_recs = self.all_scored_records()
        t0_recs = [r for r in all_recs if r.get("arm_tag") == "arm0"]
        t0_top = max(t0_recs, key=lambda r: float(r.get("s_focal", 0.0))) if t0_recs else None
        rg = float((t0_top or {}).get("focal_rg") or (compute_focal_rg(t0_top) if t0_top else 8.0) or 8.0)
        r_macro = float(np.clip(0.25 * rg, 1.5, 4.0))
        is_conf = self.mode == "conformation"
        has_lig = bool(self.onto.get("steered_ligs"))
        recycles_esc = DEFAULT_RECYCLES.get(self.model, 10)

        # Seed iterative partner contact mask with T0's dominant pocket/interface contacts
        accum_mask_pairs: Set[Tuple[int, int]] = set()
        if t0_top is not None and Path(str(t0_top["cif"])).exists():
            accum_mask_pairs.update(
                extract_exact2d_pairs(
                    Path(str(t0_top["cif"])), self.tok_chains, self.tok_res, self.chain_comp, cutoff=5.0
                )
            )

        self.round_idx += 1
        esc_root = self.out_dir / f"round_{self.round_idx}_escape_scan"
        esc_root.mkdir(parents=True, exist_ok=True)

        # Write combined pinned + non-permanent exclude matrix if any negative exclusions exist
        comb_excl_mat: Optional[np.ndarray] = None
        if self.pinned_excl_mat is not None:
            comb_excl_mat = self.pinned_excl_mat.astype(np.float32, copy=True)
        if warmup_excl is not None:
            comb_excl_mat = (
                warmup_excl.astype(np.float32, copy=True)
                if comb_excl_mat is None
                else np.minimum(comb_excl_mat, warmup_excl)
            )
        bias_bin_p: Optional[Path] = None
        if comb_excl_mat is not None and np.any(comb_excl_mat < -0.5):
            bias_bin_p = write_fp16_matrix(comb_excl_mat, esc_root / "escape_excl.fp16")

        dial_list = [float(np.clip(float(d), 0.05, 1.0)) for d in (dials or (0.45, 0.75))]
        escape_recs: List[Dict[str, Any]] = []
        existing_meta_cifs = {str(m.get("cif", "")) for m in self.records_meta}

        for r_k in range(1, max(1, int(rounds)) + 1):
            # In Round 1 without explicit --exclude, run pure perturbation first (plus mask on Round >= 2)
            mask_spec = self._compress_partner_mask_spec(accum_mask_pairs) if r_k >= 2 else ""
            round_best_cifs: List[Path] = []
            for d_v in dial_list:
                arm_tag_dir = f"r{r_k}_d{d_v:.2f}".replace(".", "p")
                arm_dir = esc_root / arm_tag_dir
                arm_dir.mkdir(parents=True, exist_ok=True)
                seed_e = self.next_seed
                self.next_seed += 1
                env = self._build_perturbation_escape_env(
                    dial=d_v,
                    mask_res_spec=mask_spec,
                    bias_bin_path=bias_bin_p,
                    recycles=recycles_esc,
                )
                cifs, _ = self._run_arm(
                    arm_dir,
                    seeds=[seed_e],
                    samples=int(samples),
                    recycles=recycles_esc,
                    env_vars=env,
                    msa_max_seqs=msa_max_seqs,
                )
                arm_scored: List[Dict[str, Any]] = []
                for c in cifs:
                    rec = self._score_cif(c, pinned_exclude_pairs=pinned_pairs)
                    if _phys_fn is not None and Path(c).exists():
                        try:
                            phys = _phys_fn(
                                c,
                                self.onto,
                                chain_comp=self.chain_comp,
                                tok_chains=self.tok_chains,
                                tok_res=self.tok_res,
                                pinned_exclude_pairs=set(pinned_pairs) if pinned_pairs else None,
                                cache=phys_cache,
                                cache_root=self.out_dir,
                            )
                            for pk in (
                                "ipsae", "ilis", "pdockq", "pdockq2", "pb_lite_valid",
                                "pb_lite_minor_pinch", "excl_violation", "pocket_enclosure",
                                "pae_source", "flags",
                            ):
                                if pk in phys:
                                    rec[pk] = phys[pk]
                        except Exception:
                            pass
                    bid_e = f"escape_r{self.round_idx}_{arm_tag_dir}"
                    rec["arm_tag"] = "scout"
                    rec["trunk_id"] = f"esc_r{self.round_idx}_{arm_tag_dir}_s{seed_e}"
                    rec["basin_id"] = bid_e
                    rec["is_conv"] = False
                    rec["reverted_to_peak"] = False
                    rec["stop_reason"] = "ACTIVE_PERTURB_SCOUT"
                    rec["_escape_dial"] = d_v
                    self._scored_cache[str(c)] = rec
                    if str(c) not in existing_meta_cifs:
                        self.records_meta.append({
                            "cif": str(c),
                            "arm_tag": "scout",
                            "trunk_id": rec["trunk_id"],
                            "basin_id": bid_e,
                            "is_conv": False,
                            "reverted_to_peak": False,
                            "stop_reason": "ACTIVE_PERTURB_SCOUT",
                        })
                        existing_meta_cifs.add(str(c))
                    arm_scored.append(rec)
                    escape_recs.append(rec)
                cf_arm = [r for r in arm_scored if is_clash_free(r)]
                if cf_arm:
                    top_arm = max(cf_arm, key=lambda r: float(r.get("pdockq", 0.0) or 0.0) + float(r.get("s_focal", 0.0)))
                    round_best_cifs.append(Path(str(top_arm["cif"])))

            for bp in round_best_cifs:
                if bp.exists():
                    accum_mask_pairs.update(
                        extract_exact2d_pairs(bp, self.tok_chains, self.tok_res, self.chain_comp, cutoff=5.0)
                    )

        self._flush_physics_cache()

        # Rank novel clash-free escape candidates by PAE-suppression-immune 3D coordinate packing
        def _geom_escape_score(r: Dict[str, Any]) -> float:
            sf = float(np.clip(float(r.get("s_focal", 0.0) or 0.0), 0.0, 1.0))
            if is_conf:
                return sf
            if has_lig:
                encl = float(r.get("pocket_enclosure", 0.0) or 0.0)
                c_norm = min(1.0, float(r.get("c45", 0) or 0) / 25.0)
                return 0.45 * encl + 0.30 * c_norm + 0.25 * sf
            pdq = max(float(r.get("pdockq", 0.0) or 0.0), float(r.get("pdockq2", 0.0) or 0.0))
            c_norm = min(1.0, float(r.get("c45", 0) or 0) / 40.0)
            return 0.55 * pdq + 0.20 * c_norm + 0.25 * sf

        valid_esc = [
            r for r in escape_recs
            if is_clash_free(r)
            and r.get("pb_lite_valid") is not False
            and float(r.get("excl_violation", 0.0) or 0.0) <= 0.20
            and (
                t0_top is None
                or focal_rmsd_between_symmetric(r, t0_top, onto=self.onto, is_conf=is_conf) >= r_macro
            )
        ]
        valid_esc.sort(key=_geom_escape_score, reverse=True)

        novel_escape_basins: List[Dict[str, Any]] = []
        chosen_esc_recs: List[Dict[str, Any]] = []
        for r in valid_esc:
            if any(
                focal_rmsd_between_symmetric(r, prev, onto=self.onto, is_conf=is_conf) < r_macro
                for prev in chosen_esc_recs
            ):
                continue
            chosen_esc_recs.append(r)
            b_idx = len(novel_escape_basins) + 1
            bid_reg = f"escape_b{b_idx}_r{self.round_idx}"
            self.basin_cifs[bid_reg] = str(r["cif"])
            rmsd_t0 = (
                round(focal_rmsd_between_symmetric(r, t0_top, onto=self.onto, is_conf=is_conf), 2)
                if t0_top is not None
                else 0.0
            )
            novel_escape_basins.append({
                "basin_id": bid_reg,
                "cif": str(r["cif"]),
                "geom_escape_score": round(_geom_escape_score(r), 4),
                "pdockq": round(float(r.get("pdockq", 0.0) or 0.0), 4),
                "pocket_enclosure": round(float(r.get("pocket_enclosure", 0.0) or 0.0), 4),
                "s_focal_perturbed": round(float(r.get("s_focal", 0.0) or 0.0), 4),
                "rmsd_t0": rmsd_t0,
                "dial": r.get("_escape_dial", 0.0),
            })
            if len(novel_escape_basins) >= 6:
                break

        self.round_history.append({
            "round": self.round_idx,
            "tag": "escape_scan",
            "dials": dial_list,
            "rounds": int(rounds),
            "n_cifs": len(escape_recs),
            "n_novel_basins": len(novel_escape_basins),
        })
        self.save()

        # Automatically promote top-k novel high-pDockQ/enclosure basins into unbiased clean-tail self_refine!
        promoted_basins = [b["basin_id"] for b in novel_escape_basins[: max(0, int(auto_refine_top_k))]]
        if promoted_basins:
            self.self_refine(
                basins=promoted_basins,
                seeds=refine_seeds,
                samples=int(refine_samples),
                peak=3.0,
                recycles=max(24, int(hold_passes) + 18),
                release_mode="warmup_hold",
                hold_passes=int(hold_passes),
                exclude=exclude,
            )

        self.basin_atlas = self._compute_basin_atlas()
        self.save()
        diag = self.diagnose()
        return {
            "mode": "escape_scan",
            "n_escape_cifs": len(escape_recs),
            "novel_escape_basins": novel_escape_basins,
            "promoted_to_self_refine": promoted_basins,
            "basin_atlas": self.basin_atlas,
            "diagnostics": diag,
        }

    def scan_basins(
        self,
        rounds: int = 3,
        exclude: Optional[Sequence[Any]] = None,
        surface_scan: str = "none",
        msa_max_seqs: Optional[int] = None,
        hold_passes: int = 4,
        scout_samples: int = 1,
        refine_samples: int = 5,
        refine_recycles: int = 24,
        dial: float = 0.0,
        permanent_exclude: bool = False,
        auto_full_msa_validate: bool = True,
    ) -> Dict[str, Any]:
        """Active basin & gravity-well mapper (scoped peeling, PCA octants, or `--dial > 0` escape scan)."""
        if not self.initialized:
            self.init_t0()

        scan_mode = str(surface_scan or "none").strip().lower()
        if float(dial) > 1e-6 and scan_mode == "none":
            esc_res = self.escape_scan(
                dials=(float(dial),),
                rounds=max(1, int(rounds)),
                samples=max(1, int(refine_samples)),
                exclude=exclude,
                auto_refine_top_k=2,
                refine_samples=max(1, int(refine_samples)),
                hold_passes=max(4, int(hold_passes)),
                msa_max_seqs=msa_max_seqs,
            )
            if permanent_exclude and exclude:
                compiler = self._get_compiler()
                p_items = [
                    {"select": ex, "permanent": True}
                    if isinstance(ex, str)
                    else {**dict(ex), "permanent": True}
                    for ex in exclude
                ]
                p_mat = np.zeros((len(self.tok_chains), len(self.tok_chains)), dtype=np.float32)
                compiler._stamp_exclude_list(p_mat, p_items, pinned_mat=None)
                if np.any(p_mat < -0.5):
                    self._update_pinned_excl(p_mat)
                    self.save()
            return esc_res

        # Non-permanent by default for exploratory residue/pocket exclusions unless default-permanent or explicit
        excl_items: List[Dict[str, Any]] = []
        for ex in (exclude or []):
            if isinstance(ex, str):
                excl_items.append({
                    "select": ex,
                    "permanent": bool(permanent_exclude or _is_default_permanent_selector(ex)),
                })
            elif isinstance(ex, dict):
                item = dict(ex)
                if "permanent" not in item:
                    item["permanent"] = bool(
                        permanent_exclude or _is_default_permanent_selector(item.get("select", ""))
                    )
                excl_items.append(item)

        pre_cifs = {str(m.get("cif", "")) for m in self.records_meta}

        if scan_mode == "pca_octants":
            partner_ch = (self.onto.get("partner_chains") or self.onto.get("focal_chains") or ["A"])[0]
            focal_ch = (self.onto.get("focal_chains") or ["A"])[0]
            poly_ids = {p["id"] for p in self.onto.get("polymers", [])}
            is_homomer = (
                focal_ch in poly_ids
                and partner_ch in poly_ids
                and focal_ch != partner_ch
                and self.onto.get("poly_seq_map", {}).get(focal_ch) == self.onto.get("poly_seq_map", {}).get(partner_ch)
            )
            patch_labels = [
                "pc0_pos", "pc0_neg", "pc1_pos", "pc1_neg",
                "oct_ppp", "oct_nnn", "oct_pnp", "oct_npn",
            ]
            opp_map = {
                "pc0_pos": "pc0_neg", "pc0_neg": "pc0_pos",
                "pc1_pos": "pc1_neg", "pc1_neg": "pc1_pos",
                "oct_ppp": "oct_nnn", "oct_nnn": "oct_ppp",
                "oct_pnp": "oct_npn", "oct_npn": "oct_pnp",
            }
            n_hyps = max(2, min(len(patch_labels), int(rounds) * 2))
            hyps: List[Dict[str, Any]] = []
            for idx_p, lbl in enumerate(patch_labels[:n_hyps]):
                if is_homomer:
                    # Alternate symmetric C2 (same patch) and antiparallel (opposite patch)
                    f_lbl = lbl if (idx_p % 2 == 0) else opp_map[lbl]
                    sym_tag = "c2" if (idx_p % 2 == 0) else "anti"
                    hyps.append({
                        "id": f"pca_{sym_tag}_{lbl}",
                        "release_mode": "warmup_hold",
                        "hold_passes": int(hold_passes),
                        "attract": [{
                            "between": [f'pca_patch("{focal_ch}", "{f_lbl}")', f'pca_patch("{partner_ch}", "{lbl}")'],
                            "peak": 2.6,
                        }],
                    })
                else:
                    hyps.append({
                        "id": f"pca_{lbl}",
                        "release_mode": "warmup_hold",
                        "hold_passes": int(hold_passes),
                        "attract": [{
                            "between": ["focal", f'pca_patch("{partner_ch}", "{lbl}")'],
                            "peak": 2.6,
                        }],
                    })
            spec = {
                "round_tag": "scan_pca_octants",
                "provenance": "PCA octant surface basin scan",
                "exclude": excl_items,
                "hypotheses": hyps,
                "msa_max_seqs": msa_max_seqs,
                "thermostat": {
                    "scout_samples": int(scout_samples),
                    "scout_recycles": 3,
                    "refine_samples": int(refine_samples),
                    "refine_recycles": max(int(refine_recycles), int(hold_passes) + 18),
                    "hold_passes": int(hold_passes),
                },
            }
            self.step_round(spec, use_cumulative_excl=bool(excl_items))
        else:
            for r_i in range(1, max(1, int(rounds)) + 1):
                peel_spec = {
                    "round_tag": f"scan_peel_{r_i}",
                    "provenance": "scoped basin peel scan",
                    "exclude": excl_items,
                    "scout_mode": "peel_scouts",
                    "msa_max_seqs": msa_max_seqs,
                    "thermostat": {
                        "scout_samples": int(scout_samples),
                        "scout_recycles": 2,
                        "refine_samples": int(refine_samples),
                        "refine_recycles": int(refine_recycles),
                        "hold_passes": int(hold_passes),
                    },
                }
                self.step_round(peel_spec, use_cumulative_excl=True)

        # Automatic full-MSA re-validation of top novel shallow-MSA discoveries (eliminates shallow-MSA pTM handicap)
        full_msa_validated_basins: List[str] = []
        if auto_full_msa_validate and msa_max_seqs is not None and int(msa_max_seqs) > 0:
            all_recs = self.all_scored_records()
            t0_recs = [r for r in all_recs if r.get("arm_tag") == "arm0"]
            t0_top = max(t0_recs, key=lambda r: float(r.get("s_focal", 0.0))) if t0_recs else None
            t0_ptm = float(t0_top.get("ptm", 0.0)) if t0_top else 0.0
            rg = float((t0_top or {}).get("focal_rg") or (compute_focal_rg(t0_top) if t0_top else 8.0) or 8.0)
            r_macro = float(np.clip(0.25 * rg, 1.5, 4.0))
            is_conf = self.mode == "conformation"

            new_recs = [
                r for r in all_recs
                if str(r.get("cif", "")) not in pre_cifs
                and is_clash_free(r)
                and (
                    float(r.get("ptm", 0.0) or 0.0) >= 0.70
                    or (t0_ptm > 0.0 and float(r.get("ptm", 0.0) or 0.0) >= 0.85 * t0_ptm)
                )
                and (
                    t0_top is None
                    or focal_rmsd_between_symmetric(r, t0_top, onto=self.onto, is_conf=is_conf) >= r_macro
                )
            ]
            new_recs.sort(
                key=lambda r: float(r.get("s_focal", 0.0) or 0.0) + 0.15 * float(r.get("pdockq", 0.0) or 0.0),
                reverse=True,
            )
            chosen_shallow: List[Dict[str, Any]] = []
            for r in new_recs:
                if any(
                    focal_rmsd_between_symmetric(r, prev, onto=self.onto, is_conf=is_conf) < r_macro
                    for prev in chosen_shallow
                ):
                    continue
                chosen_shallow.append(r)
                if len(chosen_shallow) >= 2:
                    break

            if chosen_shallow:
                compiler = self._get_compiler()
                non_perm_excl = [it for it in excl_items if not bool(it.get("permanent", False))]
                warmup_excl = self._compile_warmup_exclude(compiler, non_perm_excl or None)
                lig_asym = (
                    ",".join(str(l["id"]) for l in self.onto["steered_ligs"])
                    if self.onto.get("steered_ligs")
                    else "NONE"
                )
                pinned_pairs = self._pinned_exclude_pairs() or None
                existing_meta_cifs = {str(m.get("cif", "")) for m in self.records_meta}
                val_root = self.out_dir / f"round_{self.round_idx}_scan_fullmsa_val"
                val_root.mkdir(parents=True, exist_ok=True)
                eff_h = max(4, int(hold_passes))
                for idx_v, sr in enumerate(chosen_shallow, start=1):
                    orig_bid = str(sr.get("basin_id") or f"shallow_b{idx_v}")
                    val_bid = f"{orig_bid}_fullmsa"
                    s_mat, n_pos_v, _ = build_smooth_gaussian_bias(
                        Path(str(sr["cif"])), self.tok_chains, self.tok_res, self.chain_comp, peak=3.0
                    )
                    eff_mat = self._apply_warmup_excl(self._apply_pinned_excl(s_mat), warmup_excl)
                    if int(np.sum(np.triu(eff_mat, k=1) > 0.0)) <= 0 and n_pos_v <= 0:
                        continue
                    v_seed = self.next_seed
                    self.next_seed += 1
                    v_cifs, v_trace = self._run_warmup_hold_refine(
                        ref_dir=val_root / val_bid,
                        seed_mat=eff_mat,
                        seed_b=v_seed,
                        samples=max(1, min(int(refine_samples), 3)),
                        hold_passes=eff_h,
                        refine_recycles=max(24, eff_h + 18),
                        lig_asym=lig_asym,
                        msa_max_seqs=None,
                    )
                    v_recs: List[Dict[str, Any]] = []
                    v_stop = str(v_trace.get("stop_reason", "WARMUP_CLEAN_TAIL"))
                    for vc in v_cifs:
                        vrec = self._score_cif(vc, pinned_exclude_pairs=pinned_pairs)
                        vrec["arm_tag"] = "refine"
                        vrec["trunk_id"] = f"round_{self.round_idx}_{val_bid}_s{v_seed}"
                        vrec["basin_id"] = val_bid
                        vrec["is_conv"] = True
                        vrec["reverted_to_peak"] = False
                        vrec["stop_reason"] = v_stop
                        self._scored_cache[str(vc)] = vrec
                        if str(vc) not in existing_meta_cifs:
                            self.records_meta.append({
                                "cif": str(vc),
                                "arm_tag": "refine",
                                "trunk_id": vrec["trunk_id"],
                                "basin_id": val_bid,
                                "is_conv": True,
                                "reverted_to_peak": False,
                                "stop_reason": v_stop,
                            })
                            existing_meta_cifs.add(str(vc))
                        v_recs.append(vrec)
                    if v_recs:
                        cf_vr = [vr for vr in v_recs if is_clash_free(vr)]
                        best_vr = max(cf_vr or v_recs, key=lambda vr: float(vr["s_focal"]))
                        self.basin_cifs[val_bid] = str(best_vr["cif"])
                        full_msa_validated_basins.append(val_bid)

        self.basin_atlas = self._compute_basin_atlas()
        self.save()
        diag = self.diagnose()
        return {
            "surface_scan": scan_mode,
            "full_msa_validated_basins": full_msa_validated_basins,
            "basin_atlas": self.basin_atlas,
            "diagnostics": diag,
        }

    def scan_knobs(
        self,
        spec_or_basin: Union[str, Path, Dict[str, Any]],
        msa_depths: Sequence[Optional[int]] = (None, 64, 32),
        release_modes: Sequence[str] = ("adaptive", "warmup_hold:4", "warmup_hold:8"),
        dials: Sequence[float] = (0.0, 0.5),
        peaks: Sequence[float] = (2.2, 3.0),
        samples: int = 1,
        exclude: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        """Run fast OFAT micro-probes over knobs, validate shallow-MSA winners on full MSA, emit <250-tok summary."""
        if not self.initialized:
            self.init_t0()

        compiler = self._get_compiler()
        all_recs = self.all_scored_records()
        t0_recs = [r for r in all_recs if r.get("arm_tag") == "arm0"]
        t0_top = max(t0_recs, key=lambda r: float(r.get("s_focal", 0.0))) if t0_recs else None
        t0_ptm = float(t0_top.get("ptm", 0.0)) if t0_top else 0.0
        has_ligand = bool(self.onto.get("steered_ligs"))
        lig_asym = (
            ",".join(str(l["id"]) for l in self.onto["steered_ligs"])
            if has_ligand
            else "NONE"
        )
        warmup_excl = self._compile_warmup_exclude(compiler, exclude)

        # Resolve base spec or basin CIF
        base_spec: Dict[str, Any]
        if isinstance(spec_or_basin, dict):
            base_spec = dict(spec_or_basin)
        elif str(spec_or_basin) in self.basin_cifs:
            base_spec = {"round_tag": f"knob_{spec_or_basin}", "seed_cif": self.basin_cifs[str(spec_or_basin)]}
        else:
            p = Path(str(spec_or_basin))
            if p.suffix.lower() == ".cif" and p.exists():
                base_spec = {"round_tag": f"knob_{p.stem}", "seed_cif": str(p)}
            else:
                base_spec = load_spec(p)

        msa_list = list(msa_depths) if msa_depths else [None]
        rm_list = list(release_modes) if release_modes else ["adaptive"]
        dial_list = [float(d) for d in (dials if dials else [0.0])]
        peak_list = [float(p) for p in (peaks if peaks else [3.0])]

        # One-factor-at-a-time (OFAT) probe plan around default anchor (avoiding Cartesian blowup)
        m0, r0, d0, p0 = msa_list[0], rm_list[0], dial_list[0], peak_list[-1]
        probe_tuples: List[Tuple[Optional[int], str, float, float]] = [(m0, r0, d0, p0)]
        for m in msa_list:
            probe_tuples.append((m, r0, d0, p0))
        for rm in rm_list:
            probe_tuples.append((m0, rm, d0, p0))
        for dl in dial_list:
            probe_tuples.append((m0, r0, dl, p0))
        for pk in peak_list:
            probe_tuples.append((m0, r0, d0, pk))
        probe_tuples = list(dict.fromkeys(probe_tuples))

        self.round_idx += 1
        scan_dir = self.out_dir / f"round_{self.round_idx}_knob_scan"
        scan_dir.mkdir(parents=True, exist_ok=True)
        pinned_pairs = self._pinned_exclude_pairs() or None

        probe_results: List[Dict[str, Any]] = []
        full_msa_probe_records: Dict[str, Tuple[List[Dict[str, Any]], Dict[str, Any], str]] = {}
        for idx_p, (msa_d, rmode, dial_v, peak_v) in enumerate(probe_tuples):
            p_tag = f"p{idx_p}_m{'full' if msa_d is None else msa_d}_{rmode.replace(':', '')}_d{dial_v:.1f}_k{peak_v:.1f}"
            p_dir = scan_dir / p_tag
            p_dir.mkdir(parents=True, exist_ok=True)

            # Build probe spec
            pspec = json.loads(json.dumps(base_spec))
            pspec["round_tag"] = p_tag
            pspec["release_mode"] = rmode
            pspec["msa_max_seqs"] = msa_d
            if pspec.get("seed_cif"):
                pspec["seed_peak"] = peak_v
            for a_it in (pspec.get("attract") or []):
                a_it["peak"] = peak_v

            compiled = compiler.compile(pspec, base_excl_mat=None, strict_overmask=False)
            br = compiled.branches[0]
            seed_p = self.next_seed
            self.next_seed += 1
            eff_mat = self._apply_warmup_excl(self._apply_pinned_excl(br.bias_matrix), warmup_excl)
            extra_env: Dict[str, str] = {}
            if dial_v > 1e-6:
                if has_ligand:
                    extra_env["AF3_STEER_WHERE"] = "3"
                    extra_env["AF3_STEER_UNTIL_SIGMA"] = "2.8"
                    extra_env["AF3_STEER_MID_SIGMA"] = "8.2"
                    extra_env["AF3_STEER_TRUNK_TEMP"] = f"{1.0 + 0.6 * dial_v:.3f}"
                    extra_env["AF3_STEER_DIFF_TEMP"] = f"{1.0 + 2.4 * dial_v:.3f}"
                    extra_env["AF3_STEER_PL_TOP_SUPPRESS"] = f"{0.15 * dial_v:.3f}"
                    extra_env["AF3_STEER_TOP_CAP"] = "1"
                    extra_env["AF3_STEER_HEAD_CAP"] = "4.5"
                    if dial_v >= 0.5 - 1e-9:
                        extra_env["AF3_STEER_PL_DROP"] = f"{0.20 * dial_v:.3f}"
                    extra_env["AF3_STEER_TRUNK_MAXPASS"] = str(
                        max(1, br.hold_passes if br.release_mode == "warmup_hold" else 5)
                    )
                    if self.model == "rosettafold3":
                        extra_env["AF3_STEER_CHIRAL_FIX"] = "0"
                else:
                    extra_env["AF3_STEER_PP_TEMP"] = f"{1.0 + 1.5 * dial_v:.3f}"

            if br.release_mode == "warmup_hold":
                cifs, trace = self._run_warmup_hold_refine(
                    ref_dir=p_dir,
                    seed_mat=eff_mat,
                    seed_b=seed_p,
                    samples=int(samples),
                    hold_passes=br.hold_passes,
                    refine_recycles=24,
                    lig_asym=lig_asym,
                    msa_max_seqs=msa_d,
                    extra_env=extra_env,
                )
            else:
                bias_p = write_fp16_matrix(eff_mat, p_dir / "probe_bias2d.fp16")
                trace_p = p_dir / "thermostat_trace.json"
                cap_n = br.cap_pairs if br.cap_pairs > 0 else 16
                env = {
                    "AF3_STEER_WHERE": "1",
                    "AF3_STEER_BIAS2D_BIN": str(bias_p),
                    "AF3_STEER_BIAS2D_SCALE": "0.5",
                    "AF3_STEER_BIAS2D_PASS": "0:24",
                    "AF3_STEER_BIAS2D_DIFF": "0",
                    "AF3_STEER_ADAPT_RELEASE": "1" if br.has_positive else "0",
                    "AF3_STEER_ADAPT_MODE": "universal",
                    "AF3_STEER_ADAPT_REVERT_SNAP": "0",
                    "AF3_STEER_ADAPT_CAP_PAIRS": str(cap_n),
                    "AF3_STEER_DIAG_JSON": str(trace_p),
                    "AF3_STEER_LIG_ASYM": lig_asym,
                    **extra_env,
                }
                if self.comp_spec:
                    env["AF3_STEER_COMP_SPEC"] = self.comp_spec
                cifs, _ = self._run_arm(
                    p_dir,
                    seeds=[seed_p],
                    samples=int(samples),
                    recycles=24,
                    env_vars=env,
                    msa_max_seqs=msa_d,
                )
                trace = load_thermostat_trace(trace_p, p_dir / "fold.log")

            stop_r = str(trace.get("stop_reason", "CAP")).upper()
            scored: List[Dict[str, Any]] = []
            best_rec = None
            if cifs and stop_r not in ("ABORT_NOISE", "SNAPBACK"):
                scored = [self._score_cif(c, pinned_exclude_pairs=pinned_pairs) for c in cifs]
                cf_s = [r for r in scored if is_clash_free(r)]
                best_rec = max(cf_s or scored, key=lambda r: float(r["s_focal"]))
                if msa_d is None and best_rec is not None and is_clash_free(best_rec):
                    full_msa_probe_records[p_tag] = (scored, best_rec, stop_r)

            rmsd_t0 = 0.0
            if best_rec is not None and t0_top is not None:
                rmsd_t0 = round(focal_rmsd_between(best_rec, t0_top, is_conf=(self.mode == "conformation")), 2)

            rec_ptm = float(best_rec.get("ptm", 0.0)) if best_rec else 0.0
            monomer_intact = True
            if best_rec is not None and msa_d is not None and int(msa_d) > 0:
                monomer_intact = bool(
                    rec_ptm >= 0.70 or (t0_ptm > 0.0 and rec_ptm >= 0.85 * t0_ptm)
                )

            probe_results.append({
                "probe": p_tag,
                "msa_depth": msa_d,
                "release_mode": rmode,
                "dial": dial_v,
                "peak": peak_v,
                "stop": stop_r,
                "s_focal": round(float(best_rec["s_focal"]), 4) if best_rec else -99.0,
                "iptm_f": round(float(best_rec["iptm_focal"]), 3) if best_rec else 0.0,
                "pae_f": round(float(best_rec["pae_min_focal"]), 2) if best_rec else 31.75,
                "ptm": round(rec_ptm, 3),
                "monomer_intact": bool(monomer_intact),
                "rmsd_t0": rmsd_t0,
                "clash": (0 if (best_rec and is_clash_free(best_rec)) else 1),
                "cif": str(best_rec["cif"]) if best_rec else None,
            })

        valid_probes = [
            p for p in probe_results
            if p["cif"] and p["clash"] == 0 and p.get("monomer_intact", True)
        ]
        best_p = max(valid_probes, key=lambda x: x["s_focal"]) if valid_probes else (probe_results[0] if probe_results else None)

        # Always register top clash-free novel FULL-MSA winners into basin_cifs AND ranked models
        existing_meta_cifs = {str(m.get("cif", "")) for m in self.records_meta}
        full_valid = sorted(
            [p for p in valid_probes if p["msa_depth"] is None and p["probe"] in full_msa_probe_records],
            key=lambda x: x["s_focal"],
            reverse=True,
        )
        registered_full_recs: List[Dict[str, Any]] = []
        registered_full_basins: List[str] = []
        for idx_f, fp in enumerate(full_valid):
            f_scored, f_best, f_stop = full_msa_probe_records[fp["probe"]]
            is_top_full = (idx_f == 0)
            is_novel_full = (
                fp["rmsd_t0"] > 1.5
                and (
                    not registered_full_recs
                    or min(
                        focal_rmsd_between(f_best, rr, is_conf=(self.mode == "conformation"))
                        for rr in registered_full_recs
                    ) > 1.5
                )
            )
            if not (is_top_full or (is_novel_full and len(registered_full_basins) < 3)):
                continue
            bid_f = f"knob_full_r{self.round_idx}_{fp['probe']}"
            is_conv_f = f_stop in ("CONVERGED_PLATEAU", "WARMUP_CLEAN_TAIL")
            for rec in f_scored:
                rec_cif = str(rec["cif"])
                rec["arm_tag"] = "refine"
                rec["trunk_id"] = f"round_{self.round_idx}_{fp['probe']}"
                rec["basin_id"] = bid_f
                rec["is_conv"] = is_conv_f
                rec["reverted_to_peak"] = False
                rec["stop_reason"] = f_stop
                self._scored_cache[rec_cif] = rec
                if rec_cif not in existing_meta_cifs:
                    self.records_meta.append({
                        "cif": rec_cif,
                        "arm_tag": "refine",
                        "trunk_id": rec["trunk_id"],
                        "basin_id": bid_f,
                        "is_conv": is_conv_f,
                        "reverted_to_peak": False,
                        "stop_reason": f_stop,
                    })
                    existing_meta_cifs.add(rec_cif)
            self.basin_cifs[bid_f] = str(f_best["cif"])
            if is_top_full:
                self.basin_cifs[f"knob_best_r{self.round_idx}"] = str(f_best["cif"])
            registered_full_recs.append(f_best)
            registered_full_basins.append(bid_f)

        # Auto-refine any novel shallow-MSA winner on FULL MSA so rankings stay calibrated
        full_msa_val: Optional[Dict[str, Any]] = None
        t0_sf = float(t0_top["s_focal"]) if t0_top else 0.0
        if (
            best_p is not None
            and best_p["cif"]
            and best_p["clash"] == 0
            and best_p.get("monomer_intact", True)
            and best_p["msa_depth"] is not None
            and (best_p["rmsd_t0"] > 1.5 or best_p["s_focal"] > t0_sf)
        ):
            seed_mat_w, n_pos_w, _ = build_smooth_gaussian_bias(
                Path(best_p["cif"]), self.tok_chains, self.tok_res, self.chain_comp, peak=3.0
            )
            seed_mat_w = self._apply_warmup_excl(self._apply_pinned_excl(seed_mat_w), warmup_excl)
            n_pos_w = int(np.sum(np.triu(seed_mat_w, k=1) > 0.0))
            if n_pos_w > 0:
                val_dir = scan_dir / "full_msa_validation"
                val_seed = self.next_seed
                self.next_seed += 1
                val_cifs, val_trace = self._run_warmup_hold_refine(
                    ref_dir=val_dir,
                    seed_mat=seed_mat_w,
                    seed_b=val_seed,
                    samples=max(int(samples), 2),
                    hold_passes=4,
                    refine_recycles=24,
                    lig_asym=lig_asym,
                    msa_max_seqs=None,
                )
                val_recs = []
                for c in val_cifs:
                    rec = self._score_cif(c, pinned_exclude_pairs=pinned_pairs)
                    rec["arm_tag"] = "refine"
                    rec["trunk_id"] = f"round_{self.round_idx}_knob_fullmsa"
                    rec["basin_id"] = f"knob_fullmsa_r{self.round_idx}"
                    rec["is_conv"] = True
                    rec["reverted_to_peak"] = False
                    rec["stop_reason"] = str(val_trace.get("stop_reason", "WARMUP_CLEAN_TAIL"))
                    self._scored_cache[str(c)] = rec
                    if str(c) not in existing_meta_cifs:
                        self.records_meta.append({
                            "cif": str(c),
                            "arm_tag": "refine",
                            "trunk_id": rec["trunk_id"],
                            "basin_id": rec["basin_id"],
                            "is_conv": True,
                            "reverted_to_peak": False,
                            "stop_reason": rec["stop_reason"],
                        })
                        existing_meta_cifs.add(str(c))
                    val_recs.append(rec)
                if val_recs:
                    cf_v = [r for r in val_recs if is_clash_free(r)]
                    top_v = max(cf_v or val_recs, key=lambda r: float(r["s_focal"]))
                    self.basin_cifs[f"knob_fullmsa_r{self.round_idx}"] = str(top_v["cif"])
                    full_msa_val = {
                        "basin_id": f"knob_fullmsa_r{self.round_idx}",
                        "s_focal": round(float(top_v["s_focal"]), 4),
                        "iptm_f": round(float(top_v["iptm_focal"]), 3),
                        "cif": str(top_v["cif"]),
                    }
        elif best_p is not None and best_p["cif"] and best_p["clash"] == 0 and best_p["msa_depth"] is None:
            top_bid = registered_full_basins[0] if registered_full_basins else f"knob_best_r{self.round_idx}"
            self.basin_cifs.setdefault(top_bid, str(best_p["cif"]))
            full_msa_val = {
                "basin_id": top_bid,
                "s_focal": best_p["s_focal"],
                "iptm_f": best_p["iptm_f"],
                "cif": str(best_p["cif"]),
                "direct_full_msa": True,
            }

        full_report = {
            "round": self.round_idx,
            "n_probes": len(probe_results),
            "probes": probe_results,
            "best_probe": best_p,
            "full_msa_validation": full_msa_val,
        }
        (self.out_dir / "knob_scan.json").write_text(json.dumps(full_report, indent=2))
        self.round_history.append({
            "round": self.round_idx,
            "tag": "scan_knobs",
            "n_probes": len(probe_results),
            "full_msa_validated": bool(full_msa_val),
        })
        self.save()

        # Return compact (<250-token) sensitivity summary
        summary = {
            "n_probes": len(probe_results),
            "best": (
                {
                    "msa": best_p["msa_depth"] or "full",
                    "release": best_p["release_mode"],
                    "dial": best_p["dial"],
                    "peak": best_p["peak"],
                    "iptm_f": best_p["iptm_f"],
                    "s_focal": best_p["s_focal"],
                    "rmsd_t0": best_p["rmsd_t0"],
                }
                if best_p
                else None
            ),
            "full_msa_validated": bool(full_msa_val),
            "full_msa_basin": full_msa_val["basin_id"] if full_msa_val else None,
            "n_valid": len(valid_probes),
        }
        return summary

    def steer_hypotheses(
        self,
        spec_or_hypotheses: Union[str, Path, Dict[str, Any], Sequence[Dict[str, Any]]],
        exclude: Optional[Sequence[Any]] = None,
        provenance: str = "",
        thermostat: Optional[Dict[str, Any]] = None,
        use_cumulative_excl: bool = False,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Clean wrapper over `step_round` accepting a SteerSpec or list of hypothesis dicts."""
        if isinstance(spec_or_hypotheses, (list, tuple)):
            spec: Union[str, Path, Dict[str, Any]] = {
                "round_tag": f"hyp_r{self.round_idx + 1}",
                "provenance": provenance,
                "exclude": list(exclude or []),
                "hypotheses": list(spec_or_hypotheses),
                "thermostat": dict(thermostat or {}),
            }
        else:
            spec = load_spec(spec_or_hypotheses)
            if exclude:
                spec["exclude"] = list(spec.get("exclude") or []) + list(exclude)
            if provenance and not spec.get("provenance"):
                spec["provenance"] = provenance
            if thermostat:
                merged_t = dict(spec.get("thermostat") or {})
                merged_t.update(thermostat)
                spec["thermostat"] = merged_t
        return self.step_round(spec, use_cumulative_excl=use_cumulative_excl, dry_run=dry_run)

    def exclude_region(
        self,
        select: Union[str, Sequence[str]],
        weight: float = -10.0,
        sustained: bool = False,
        permanent: bool = True,
        round_tag: str = "excl_step",
        use_cumulative_excl: bool = True,
    ) -> Dict[str, Any]:
        """Exclude a physical or trap region (pinning into `pinned_excl_mat` if permanent) and step one round."""
        if not self.initialized:
            self.init_t0()
        spec = {
            "round_tag": round_tag,
            "provenance": f"exclude_region({select})",
            "exclude": [
                {
                    "select": select,
                    "weight": float(weight),
                    "sustained": bool(sustained),
                    "permanent": bool(permanent),
                }
            ],
        }
        return self.step_round(spec, use_cumulative_excl=use_cumulative_excl)

    def steer_conformation(
        self,
        dial: float = 0.6,
        domains: Optional[Sequence[str]] = None,
        hinge_loop: str = "",
        latch_exclude: float = -8.0,
        round_tag: str = "conf_step",
    ) -> Dict[str, Any]:
        """Step one conformational / hinge-switching round."""
        if not self.initialized:
            self.init_t0()
        conf_cfg: Dict[str, Any] = {
            "dial": float(dial),
            "latch_exclude": float(latch_exclude),
        }
        if domains:
            conf_cfg["domains"] = list(domains)
        if hinge_loop:
            conf_cfg["hinge_loop"] = str(hinge_loop)
        spec = {
            "round_tag": round_tag,
            "provenance": f"steer_conformation(dial={dial})",
            "conformation": conf_cfg,
        }
        return self.step_round(spec, use_cumulative_excl=False)

    def import_cross_model(
        self,
        model_name: str,
        pred_path: Union[str, Path],
    ) -> Dict[str, Any]:
        """Import external model predictions (Boltz-2, OpenFold3, Protenix, etc.) into session."""
        if not self.initialized:
            self.init_t0()
        p = Path(pred_path).expanduser().resolve()
        try:
            from .cross_model import import_external_predictions  # type: ignore

            recs = import_external_predictions(
                p, self.onto, model_name=model_name, chain_comp=self.chain_comp
            )
        except Exception:
            cifs = [p] if p.is_file() else sorted(p.rglob("*.cif"))
            recs = []
            for cp in cifs:
                r = self._score_cif(cp, pinned_exclude_pairs=self._pinned_exclude_pairs() or None)
                r["model"] = model_name
                r["arm_tag"] = f"xmodel_{model_name}"
                r["basin_id"] = f"xmodel_{model_name}"
                recs.append(r)

        stripped = [{k: v for k, v in r.items() if not k.startswith("_")} for r in recs]
        self.external_records[model_name] = stripped
        if stripped:
            cf = [r for r in stripped if is_clash_free(r)]
            best = max(cf or stripped, key=lambda r: float(r.get("s_focal", r.get("conf_score", 0.0))))
            self.basin_cifs[f"xmodel_{model_name}"] = str(best["cif"])
        self.save()
        return {
            "model": model_name,
            "n_imported": len(stripped),
            "best_cif": self.basin_cifs.get(f"xmodel_{model_name}"),
        }

    def cross_model_consensus(self) -> Dict[str, Any]:
        """Compute cross-model structural consensus & propose orthogonal `seed_cif` hypotheses."""
        if not self.initialized:
            self.init_t0()
        primary_recs = self.all_scored_records()
        records_by_model: Dict[str, List[Dict[str, Any]]] = {self.model: primary_recs}
        for mname, ext_list in self.external_records.items():
            rehydrated: List[Dict[str, Any]] = []
            for r in ext_list:
                cp = Path(str(r.get("cif", "")))
                if cp.exists():
                    sc = self._score_cached({"cif": str(cp), "arm_tag": f"xmodel_{mname}", "basin_id": f"xmodel_{mname}"})
                    sc["model"] = mname
                    rehydrated.append(sc)
                else:
                    rehydrated.append(dict(r))
            records_by_model[mname] = rehydrated

        try:
            from .cross_model import cross_model_consensus as _xm_cons  # type: ignore

            cons = _xm_cons(
                records_by_model,
                self.onto,
                tok_chains=self.tok_chains,
                tok_res=self.tok_res,
                chain_comp=self.chain_comp,
                is_conf=(self.mode == "conformation"),
                primary_model=self.model,
            )
        except Exception:
            # Pure-geometry fallback consensus across models
            flat: List[Tuple[str, Dict[str, Any]]] = [
                (m, r) for m, rlist in records_by_model.items() for r in rlist if is_clash_free(r)
            ]
            cif_support: Dict[str, Dict[str, Any]] = {}
            seed_hyps: List[Dict[str, Any]] = []
            prim_top = max(primary_recs, key=lambda r: float(r.get("s_focal", 0.0))) if primary_recs else None
            for i, (mi, ri) in enumerate(flat):
                sup_models = {mi}
                for j, (mj, rj) in enumerate(flat):
                    if i == j or mj == mi:
                        continue
                    if focal_rmsd_between(ri, rj, is_conf=(self.mode == "conformation")) <= 3.5:
                        sup_models.add(mj)
                if len(sup_models) >= 2:
                    cif_support[str(ri["cif"])] = {
                        "n_models": len(sup_models),
                        "models": sorted(sup_models),
                        "bonus": round(0.04 * min(len(sup_models) - 1, 3), 4),
                    }
            for mname, rlist in records_by_model.items():
                if mname == self.model or not rlist:
                    continue
                best_e = max(rlist, key=lambda r: float(r.get("s_focal", 0.0)))
                if prim_top is None or focal_rmsd_between(best_e, prim_top, is_conf=(self.mode == "conformation")) > 3.0:
                    seed_hyps.append({
                        "id": f"seed_from_{mname}",
                        "seed_cif": str(best_e["cif"]),
                        "release_mode": "warmup_hold",
                        "hold_passes": 4,
                    })
            cons = {
                "models": sorted(records_by_model.keys()),
                "cif_support": cif_support,
                "seed_hypotheses": seed_hyps,
            }

        # Automatically register ALL discovered orthogonal hypotheses (`xmod_*`) into basin_cifs
        # so users/agents can invoke `refine --basins xmod_<model>_b<k>` on any hypothesis directly!
        newly_registered = False
        for h in list(cons.get("orthogonal_hypotheses") or cons.get("seed_hypotheses") or []):
            hid = str(h.get("id") or "")
            scif = str(h.get("seed_cif") or "")
            if hid and scif and Path(scif).exists() and self.basin_cifs.get(hid) != scif:
                self.basin_cifs[hid] = scif
                newly_registered = True
        if newly_registered and self.initialized:
            self.save()

        (self.out_dir / "cross_model_consensus.json").write_text(json.dumps(cons, indent=2))
        return cons

    def refine_orthogonal_models(
        self,
        top_k: int = 3,
        seeds: Sequence[int] = (61, 62),
        samples: int = 3,
        hold_passes: int = 6,
    ) -> Dict[str, Any]:
        """Register and run unbiased clean-tail `self_refine` on top orthogonal external-model basins."""
        cons = self.cross_model_consensus()
        orth = list(cons.get("orthogonal_hypotheses") or cons.get("seed_hypotheses") or [])
        to_refine: List[str] = []
        for idx, h in enumerate(orth[: max(0, int(top_k))], start=1):
            scif = str(h.get("seed_cif", ""))
            if not scif or not Path(scif).exists():
                continue
            bid = str(h.get("id") or f"xmod_orth_{idx}")
            self.basin_cifs[bid] = scif
            to_refine.append(bid)
        if to_refine:
            self.self_refine(
                basins=to_refine,
                seeds=seeds,
                samples=int(samples),
                peak=3.0,
                recycles=max(24, int(hold_passes) + 18),
                release_mode="warmup_hold",
                hold_passes=int(hold_passes),
            )
        return {
            "refined_orthogonal_basins": to_refine,
            "consensus": self.cross_model_consensus(),
        }

    def adjudicate(
        self,
        auto_match_seeds: bool = False,
        refine_seeds: Sequence[int] = (71, 72),
    ) -> Dict[str, Any]:
        """Final biophysical + physics + multi-seed adjudication of competing basins."""
        if not self.initialized:
            self.init_t0()

        xm_support = self.cross_model_consensus() if self.external_records else None
        pinned_pairs = self._pinned_exclude_pairs() or None
        phys_cache = self._get_physics_cache()
        all_recs = self.all_scored_records()
        adj = UniversalRanker.adjudicate(
            all_recs,
            self.onto,
            tok_chains=self.tok_chains,
            tok_res=self.tok_res,
            chain_comp=self.chain_comp,
            pinned_exclude_pairs=pinned_pairs,
            cross_model_support=xm_support,
            is_conf=(self.mode == "conformation"),
            physics_cache=phys_cache,
            physics_cache_root=self.out_dir,
        )

        if auto_match_seeds and adj.get("recommend_self_refine"):
            to_ref = [b for b in adj["recommend_self_refine"] if b in self.basin_cifs][:2]
            if to_ref:
                self.self_refine(basins=to_ref, seeds=refine_seeds)
                all_recs = self.all_scored_records()
                xm_support = self.cross_model_consensus() if self.external_records else None
                adj = UniversalRanker.adjudicate(
                    all_recs,
                    self.onto,
                    tok_chains=self.tok_chains,
                    tok_res=self.tok_res,
                    chain_comp=self.chain_comp,
                    pinned_exclude_pairs=pinned_pairs,
                    cross_model_support=xm_support,
                    is_conf=(self.mode == "conformation"),
                    physics_cache=phys_cache,
                    physics_cache_root=self.out_dir,
                )

        self._flush_physics_cache()

        (self.out_dir / "adjudication.json").write_text(json.dumps(adj, indent=2))
        (self.out_dir / "clusters.json").write_text(
            json.dumps(
                {
                    "target": self.tname,
                    "M1": adj["M1"],
                    "B5": adj["B5"],
                    "clusters": adj["clusters"],
                    "radii": adj["radii"],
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
            **adj,
        }
        (self.out_dir / "steer_summary.json").write_text(json.dumps(summary, indent=2))
        self.diagnose()
        return adj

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
            regime=self.regime_info or None,
            basin_atlas=self.basin_atlas or None,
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
