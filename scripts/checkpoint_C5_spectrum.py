#!/usr/bin/env python3
"""
C5 Spectrum checkpoint (Phase-2).

Goal:
- Demonstrate a reproducible spectral signature that responds to drive.
- Run TWO harnesses:
  (1) AM toy harness (deterministic sanity control)
  (2) ψ-winding-derived observable harness (DFT-grounded path)

This file contains the *gate logic* only: it orchestrates harness runs and
evaluates pass/fail conditions with explicit tolerances and explicit reporting.

No silent tuning:
- all knobs are defined in CONFIG below
- all outputs include config + measured peaks + pass/fail reasons

Expected companion scripts (to be implemented under phase2/scripts/):
- toy_spectrum_C5_am.py
- toy_spectrum_C5_psiwinding.py

Each harness script must expose a function:
    run_harness(config: dict) -> dict

Returned dict must include (minimum):
- "dt": float
- "n": int (samples)
- "f0_hz": float
- "Omega_hz": float
- "df_hz": float (frequency resolution, or effective tolerance basis)
- "peaks_hz": list[float]  (peak freqs found, best-first or unsorted; ok either way)
- "psd_meta": dict (method/window/overlap/etc; freeform)
Optionally:
- "sidebands_expected": bool
- "debug": dict

Pass conditions:
- Carrier peak near f0 within tol_f0_hz
- Two sidebands near f0 ± Omega within tol_sb_hz
- Sideband tracking: changing Omega moves sidebands accordingly (two-run check)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Harness imports (Phase-2 scripts)
# These modules are expected to exist in phase2/scripts/ once implemented.
from scripts.toy_spectrum_C5_am import run_harness as run_am_harness
from scripts.toy_spectrum_C5_psiwinding import run_harness as run_psiwinding_harness


@dataclass(frozen=True)
class C5Config:
    # Frequencies in Hz (arbitrary units are fine as long as consistent).
    f0_hz: float = 1.0
    omega1_hz: float = 0.15
    omega2_hz: float = 0.27

    # Sampling
    dt_s: float = 0.01
    n_samples: int = 131072  # power of 2 helps FFT-based methods

    # PSD + peak picking behavior (passed through to harness)
    psd_method: str = "welch"  # "fft" or "welch"
    welch_nperseg: int = 8192
    welch_noverlap: int = 4096
    peak_k: int = 12  # number of peaks to return / consider

    # Tolerances
    # If harness provides df_hz, we use max(abs_tol, df_mult*df_hz).
    abs_tol_f0_hz: float = 0.02
    abs_tol_sb_hz: float = 0.03
    df_mult_f0: float = 2.5
    df_mult_sb: float = 3.0

    # Gate behavior
    require_symmetric_sidebands: bool = True  # require both +Omega and -Omega
    require_tracking: bool = True  # require omega sweep tracking

def _reject_placeholder(run: dict, label: str) -> None:
    meta = run.get("psd_meta", {}) or {}
    if bool(meta.get("placeholder", False)):
        raise RuntimeError(f"{label} harness is placeholder=True; C5 cannot be considered meaningful yet.")

def _nearest(freqs: List[float], target: float) -> Tuple[float | None, float]:
    """Return (nearest_freq_or_None, abs_error)."""
    if not freqs:
        return None, float("inf")
    best = min(freqs, key=lambda f: abs(f - target))
    return best, abs(best - target)


def _tol(df_hz: float | None, abs_tol: float, df_mult: float) -> float:
    if df_hz is None or not math.isfinite(df_hz) or df_hz <= 0:
        return abs_tol
    return max(abs_tol, df_mult * df_hz)


def _check_triplet(
    peaks_hz: List[float],
    f0_hz: float,
    omega_hz: float,
    df_hz: float | None,
    abs_tol_f0: float,
    abs_tol_sb: float,
    df_mult_f0: float,
    df_mult_sb: float,
    require_symmetric: bool,
) -> Dict[str, Any]:
    """
    Check carrier and sidebands against peaks list.

    Returns a structured dict with:
    - pass: bool
    - carrier: {...}
    - sidebands: {...}
    - reasons: [str]
    """
    reasons: List[str] = []

    tol_f0 = _tol(df_hz, abs_tol_f0, df_mult_f0)
    tol_sb = _tol(df_hz, abs_tol_sb, df_mult_sb)

    carrier_f, carrier_err = _nearest(peaks_hz, f0_hz)
    carrier_ok = carrier_f is not None and carrier_err <= tol_f0
    if not carrier_ok:
        reasons.append(f"carrier_not_found_within_tol (target={f0_hz:.6g}, tol={tol_f0:.6g})")

    # Sidebands at f0 ± omega
    sb_plus_target = f0_hz + omega_hz
    sb_minus_target = f0_hz - omega_hz

    sbp_f, sbp_err = _nearest(peaks_hz, sb_plus_target)
    sbm_f, sbm_err = _nearest(peaks_hz, sb_minus_target)

    sbp_ok = sbp_f is not None and sbp_err <= tol_sb
    sbm_ok = sbm_f is not None and sbm_err <= tol_sb

    if require_symmetric:
        sidebands_ok = sbp_ok and sbm_ok
        if not sbp_ok:
            reasons.append(
                f"sideband_plus_missing (target={sb_plus_target:.6g}, tol={tol_sb:.6g})"
            )
        if not sbm_ok:
            reasons.append(
                f"sideband_minus_missing (target={sb_minus_target:.6g}, tol={tol_sb:.6g})"
            )
    else:
        sidebands_ok = sbp_ok or sbm_ok
        if not sidebands_ok:
            reasons.append(
                f"sidebands_missing (targets={sb_minus_target:.6g},{sb_plus_target:.6g}, tol={tol_sb:.6g})"
            )

    passed = carrier_ok and sidebands_ok

    return {
        "pass": bool(passed),
        "tolerances_hz": {"carrier": tol_f0, "sidebands": tol_sb},
        "carrier": {
            "target_hz": f0_hz,
            "found_hz": carrier_f,
            "abs_err_hz": carrier_err,
            "ok": bool(carrier_ok),
        },
        "sidebands": {
            "omega_hz": omega_hz,
            "plus": {
                "target_hz": sb_plus_target,
                "found_hz": sbp_f,
                "abs_err_hz": sbp_err,
                "ok": bool(sbp_ok),
            },
            "minus": {
                "target_hz": sb_minus_target,
                "found_hz": sbm_f,
                "abs_err_hz": sbm_err,
                "ok": bool(sbm_ok),
            },
            "ok": bool(sidebands_ok),
            "require_symmetric": bool(require_symmetric),
        },
        "reasons": reasons,
    }


def _check_tracking(
    triplet1: Dict[str, Any],
    triplet2: Dict[str, Any],
    omega1_hz: float,
    omega2_hz: float,
    df_hz_1: float | None,
    df_hz_2: float | None,
) -> Dict[str, Any]:
    """
    Check that sidebands move when omega changes.

    We compare found sideband centers (plus/minus) between runs and require the delta
    to be in the right direction and roughly match Δomega within a loose tolerance.

    We do NOT require amplitude tracking; only frequency placement.
    """
    reasons: List[str] = []
    ok = True

    # Extract found values
    sb1p = triplet1["sidebands"]["plus"]["found_hz"]
    sb1m = triplet1["sidebands"]["minus"]["found_hz"]
    sb2p = triplet2["sidebands"]["plus"]["found_hz"]
    sb2m = triplet2["sidebands"]["minus"]["found_hz"]

    if any(v is None for v in [sb1p, sb1m, sb2p, sb2m]):
        return {
            "pass": False,
            "reasons": ["tracking_unavailable_missing_sidebands"],
        }

    # Expected movement
    dOmega = omega2_hz - omega1_hz
    d_plus = float(sb2p) - float(sb1p)
    d_minus = float(sb1m) - float(sb2m)  # minus sideband moves opposite direction in frequency

    # Tolerance: allow a few bins worth of slack from both runs
    df1 = df_hz_1 if (df_hz_1 and df_hz_1 > 0) else 0.0
    df2 = df_hz_2 if (df_hz_2 and df_hz_2 > 0) else 0.0
    tol = max(0.05, 5.0 * max(df1, df2))  # intentionally loose

    # Direction checks
    if dOmega > 0:
        if d_plus <= 0:
            ok = False
            reasons.append("tracking_direction_failed_plus")
        if d_minus <= 0:
            ok = False
            reasons.append("tracking_direction_failed_minus")
    elif dOmega < 0:
        if d_plus >= 0:
            ok = False
            reasons.append("tracking_direction_failed_plus")
        if d_minus >= 0:
            ok = False
            reasons.append("tracking_direction_failed_minus")
    else:
        # If no change in omega, no tracking requirement
        return {"pass": True, "reasons": []}

    # Magnitude checks (rough)
    if abs(d_plus - dOmega) > tol:
        ok = False
        reasons.append(f"tracking_magnitude_failed_plus (d_plus={d_plus:.6g}, dOmega={dOmega:.6g}, tol={tol:.6g})")
    if abs(d_minus - dOmega) > tol:
        ok = False
        reasons.append(f"tracking_magnitude_failed_minus (d_minus={d_minus:.6g}, dOmega={dOmega:.6g}, tol={tol:.6g})")

    return {
        "pass": bool(ok),
        "dOmega_hz": dOmega,
        "d_plus_hz": d_plus,
        "d_minus_hz": d_minus,
        "tol_hz": tol,
        "reasons": reasons,
    }


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    import json

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def run_c5_spectrum_checkpoint(results_dir: Path) -> Dict[str, Any]:
    """
    Entry point called by phase2/scripts/run_checkpoint_C5.py.

    Returns a dict:
    {
      "am": {...},
      "psiwinding": {...},
      "summary": {...}
    }
    """
    cfg = C5Config()

    # --- AM harness (two omegas for tracking) ---
    am_run1_cfg = asdict(cfg) | {"Omega_hz": cfg.omega1_hz, "f0_hz": cfg.f0_hz}
    am_run2_cfg = asdict(cfg) | {"Omega_hz": cfg.omega2_hz, "f0_hz": cfg.f0_hz}

    am1 = run_am_harness(am_run1_cfg)
    _reject_placeholder(am1, "AM omega1")
    am2 = run_am_harness(am_run2_cfg)
    _reject_placeholder(am2, "AM omega2")

    am_trip1 = _check_triplet(
        peaks_hz=list(am1.get("peaks_hz", [])),
        f0_hz=cfg.f0_hz,
        omega_hz=cfg.omega1_hz,
        df_hz=am1.get("df_hz"),
        abs_tol_f0=cfg.abs_tol_f0_hz,
        abs_tol_sb=cfg.abs_tol_sb_hz,
        df_mult_f0=cfg.df_mult_f0,
        df_mult_sb=cfg.df_mult_sb,
        require_symmetric=cfg.require_symmetric_sidebands,
    )
    am_trip2 = _check_triplet(
        peaks_hz=list(am2.get("peaks_hz", [])),
        f0_hz=cfg.f0_hz,
        omega_hz=cfg.omega2_hz,
        df_hz=am2.get("df_hz"),
        abs_tol_f0=cfg.abs_tol_f0_hz,
        abs_tol_sb=cfg.abs_tol_sb_hz,
        df_mult_f0=cfg.df_mult_f0,
        df_mult_sb=cfg.df_mult_sb,
        require_symmetric=cfg.require_symmetric_sidebands,
    )

    am_tracking = _check_tracking(
        am_trip1,
        am_trip2,
        omega1_hz=cfg.omega1_hz,
        omega2_hz=cfg.omega2_hz,
        df_hz_1=am1.get("df_hz"),
        df_hz_2=am2.get("df_hz"),
    )

    am_pass = am_trip1["pass"] and am_trip2["pass"] and (am_tracking["pass"] if cfg.require_tracking else True)

    am_report = {
        "pass": bool(am_pass),
        "config": asdict(cfg),
        "runs": {"omega1": am1, "omega2": am2},
        "checks": {"triplet_omega1": am_trip1, "triplet_omega2": am_trip2, "tracking": am_tracking},
    }

    _write_json(results_dir / "c5_spectrum_am.json", am_report)

    # --- ψ-winding harness (two omegas for tracking) ---
    psi_run1_cfg = asdict(cfg) | {"Omega_hz": cfg.omega1_hz, "f0_hz": cfg.f0_hz}
    psi_run2_cfg = asdict(cfg) | {"Omega_hz": cfg.omega2_hz, "f0_hz": cfg.f0_hz}

    psi1 = run_psiwinding_harness(psi_run1_cfg)
    _reject_placeholder(psi1, "PSI omega1")
    psi2 = run_psiwinding_harness(psi_run2_cfg)
    _reject_placeholder(psi2, "PSI omega2")

    psi_trip1 = _check_triplet(
        peaks_hz=list(psi1.get("peaks_hz", [])),
        f0_hz=cfg.f0_hz,
        omega_hz=cfg.omega1_hz,
        df_hz=psi1.get("df_hz"),
        abs_tol_f0=cfg.abs_tol_f0_hz,
        abs_tol_sb=cfg.abs_tol_sb_hz,
        df_mult_f0=cfg.df_mult_f0,
        df_mult_sb=cfg.df_mult_sb,
        require_symmetric=cfg.require_symmetric_sidebands,
    )
    psi_trip2 = _check_triplet(
        peaks_hz=list(psi2.get("peaks_hz", [])),
        f0_hz=cfg.f0_hz,
        omega_hz=cfg.omega2_hz,
        df_hz=psi2.get("df_hz"),
        abs_tol_f0=cfg.abs_tol_f0_hz,
        abs_tol_sb=cfg.abs_tol_sb_hz,
        df_mult_f0=cfg.df_mult_f0,
        df_mult_sb=cfg.df_mult_sb,
        require_symmetric=cfg.require_symmetric_sidebands,
    )

    psi_tracking = _check_tracking(
        psi_trip1,
        psi_trip2,
        omega1_hz=cfg.omega1_hz,
        omega2_hz=cfg.omega2_hz,
        df_hz_1=psi1.get("df_hz"),
        df_hz_2=psi2.get("df_hz"),
    )

    psi_pass = psi_trip1["pass"] and psi_trip2["pass"] and (psi_tracking["pass"] if cfg.require_tracking else True)

    psi_report = {
        "pass": bool(psi_pass),
        "config": asdict(cfg),
        "runs": {"omega1": psi1, "omega2": psi2},
        "checks": {"triplet_omega1": psi_trip1, "triplet_omega2": psi_trip2, "tracking": psi_tracking},
    }

    _write_json(results_dir / "c5_spectrum_psiwinding.json", psi_report)

    # --- Summary ---
    overall_pass = bool(am_pass and psi_pass)
    summary = {
        "pass": overall_pass,
        "am_pass": bool(am_pass),
        "psiwinding_pass": bool(psi_pass),
        "artifacts": {
            "am": str((results_dir / "c5_spectrum_am.json").as_posix()),
            "psiwinding": str((results_dir / "c5_spectrum_psiwinding.json").as_posix()),
        },
    }

    return {
        "am": {"pass": bool(am_pass), "artifact": summary["artifacts"]["am"]},
        "psiwinding": {"pass": bool(psi_pass), "artifact": summary["artifacts"]["psiwinding"]},
        "summary": summary,
    }