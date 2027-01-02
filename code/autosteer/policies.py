"""Steering policies built cleanly on top of SteerSession.

- `auto_peel`: Blind automatic sequential basin peeling (~30 lines).
- `guided_peel`: Agent biological priors pinned while auto-peeling inside valid subspace.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from .priors import load_spec
from .session import SteerSession


def auto_peel(
    session: SteerSession,
    max_rounds: int = 12,
    t0_seeds: Sequence[int] = (42, 43, 44),
    t0_samples: int = 5,
    scout_recycles: int = 2,
    refine_samples: int = 5,
    refine_recycles: int = 32,
    strong_lock: bool = True,
    max_wall_sec: float = 0.0,
) -> Dict[str, Any]:
    """Blind automatic sequential basin peeling as a thin policy over SteerSession."""
    t_start = time.monotonic()
    if not session.initialized:
        diag = session.init_t0(seeds=t0_seeds, samples=t0_samples)
    else:
        diag = session.diagnose()

    t0_lb = (diag.get("leaderboard") or {}).get("T0") or {}
    t0_iptm = float(t0_lb.get("iptm_f", 0.0))
    t0_global = float(t0_lb.get("iptm_g", t0_iptm))

    n_conv = 0
    non_conv_streak = 0
    stale_streak = 0

    for r_i in range(1, int(max_rounds) + 1):
        if max_wall_sec > 0.0 and (time.monotonic() - t_start) > max_wall_sec:
            break
        spec = {
            "round_tag": f"peel_{r_i}",
            "scout_mode": "peel_scouts",
            "thermostat": {
                "scout_samples": 1,
                "scout_recycles": int(scout_recycles),
                "refine_samples": int(refine_samples),
                "refine_recycles": int(refine_recycles),
                "refine_peak": 3.0,
            },
        }
        diag = session.step_round(spec, use_cumulative_excl=True)
        br = (diag.get("branches") or [{}])[0]
        stop = (br.get("when") or {}).get("stop", "ABORT_NOISE")
        if stop in ("CONVERGED_PLATEAU", "WARMUP_CLEAN_TAIL"):
            n_conv += 1
            non_conv_streak = 0
            stale_streak = 0
            m1 = (diag.get("leaderboard") or {}).get("M1") or {}
            if (
                strong_lock
                and r_i >= 2
                and float(m1.get("iptm_f", 0.0)) >= max(0.80, t0_iptm + 0.05)
                and float(m1.get("iptm_g", 0.0)) >= max(0.75, t0_global)
                and float(m1.get("pae_f", 99.0)) < 2.5
                and int(m1.get("clash", 1)) == 0
            ):
                break
        else:
            non_conv_streak += 1
            stale_streak = stale_streak + 1 if stop == "ABORT_NOISE" else 0
        if r_i >= 3 and stale_streak >= 2:
            break
        if non_conv_streak >= (4 if n_conv >= 1 else 5):
            break

    return session.rank_and_finalize()


def guided_peel(
    session: SteerSession,
    base_spec: Union[str, Path, Dict[str, Any]],
    max_rounds: int = 6,
    t0_seeds: Sequence[int] = (42, 43, 44),
    t0_samples: int = 5,
    refine_top_k: int = 2,
    refine_seeds: Sequence[int] = (61, 62, 63),
) -> Dict[str, Any]:
    """Pin agent biological priors while peeling alternate basins inside the valid subspace."""
    if not session.initialized:
        session.init_t0(seeds=t0_seeds, samples=t0_samples)

    cfg = load_spec(base_spec)
    validated_basins: List[str] = []

    # Round 1: execute the agent's initial biological spec (supports hypotheses branching)
    diag = session.step_round(cfg, use_cumulative_excl=False)
    for b in diag.get("branches") or []:
        if (b.get("why") or {}).get("code") == "VALIDATED_BY_UNBIASED_TRUNK":
            validated_basins.append(b["id"])

    # Subsequent rounds: peel additional basins while pinning base_spec's permanent exclusions
    base_excl = list(cfg.get("exclude") or [])
    base_thermo = dict(cfg.get("thermostat") or {})
    for r_i in range(2, int(max_rounds) + 1):
        peel_spec = {
            "round_tag": f"guided_peel_{r_i}",
            "provenance": cfg.get("provenance", ""),
            "exclude": base_excl,
            "scout_mode": "peel_scouts",
            "thermostat": {
                "scout_samples": int(base_thermo.get("scout_samples", 1)),
                "scout_recycles": int(base_thermo.get("scout_recycles", 2)),
                "refine_samples": int(base_thermo.get("refine_samples", 5)),
                "refine_recycles": int(base_thermo.get("refine_recycles", 32)),
            },
        }
        diag = session.step_round(peel_spec, use_cumulative_excl=True)
        br = (diag.get("branches") or [{}])[0]
        if (br.get("why") or {}).get("code") == "VALIDATED_BY_UNBIASED_TRUNK":
            validated_basins.append(br["id"])
        elif (br.get("when") or {}).get("stop") == "ABORT_NOISE":
            if (diag.get("space") or {}).get("masked_surf_frac", 0.0) >= 0.34:
                break

    if refine_top_k > 0 and validated_basins and refine_seeds:
        session.self_refine(
            basins=list(dict.fromkeys(validated_basins))[: int(refine_top_k)],
            seeds=refine_seeds,
        )

    return session.rank_and_finalize()
