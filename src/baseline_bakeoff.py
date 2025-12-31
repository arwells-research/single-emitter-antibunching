# src/baseline_bakeoff.py
"""
Baseline Bake-Off (C6): Classical competitors vs DFT-grounded ψ-winding model

This module implements:
- Baseline A: renewal + refractory (dead time) point process
- Baseline B: simple stochastic "shelving" rate model (classical 3-state)
- DFT path: uses the repo's ψ-winding engine via src.toy_engine_psiwinding.run_psiwinding()

Core bake-off rule (per BASELINES.md):
- Baselines may be tuned at ONE operating point only (drive_ref).
- They must then predict the rest of the sweep WITHOUT retuning.

Outputs:
- results/bakeoff/bakeoff_results.json

Design note:
- run_psiwinding() signature varies across iterations. We adapt using inspect.signature
  and call it with supported parameter names/positions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import inspect
import json
import math
import numpy as np

from src import event_mapping
from src import g2 as g2lib
from src.toy_engine_psiwinding import PsiWindingParams, run_psiwinding


# ---------------------------
# Helpers: robust extraction
# ---------------------------

def _safe_jsonable(x):
    # Convert numpy + scalars to JSON-safe types
    import numpy as np
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, np.generic):
        return x.item()
    return str(x)

def _summarize_array(a, max_head=8):
    import numpy as np
    a = np.asarray(a)

    if a.size == 0:
        return {"shape": list(a.shape), "dtype": str(a.dtype), "size": 0}

    flat = a.ravel()

    # If complex, summarize magnitude AND keep a small head/tail of (re,im)
    if np.iscomplexobj(flat):
        mag = np.abs(flat)
        def cpair(z):
            return {"re": float(np.real(z)), "im": float(np.imag(z))}
        return {
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "size": int(a.size),
            "complex": True,
            "mag": {
                "min": float(np.min(mag)),
                "max": float(np.max(mag)),
                "mean": float(np.mean(mag)),
                "std": float(np.std(mag)),
                "head": [float(x) for x in mag[:max_head]],
                "tail": [float(x) for x in mag[-max_head:]],
            },
            "head": [cpair(z) for z in flat[:max_head]],
            "tail": [cpair(z) for z in flat[-max_head:]],
        }

    # Real-valued array
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "size": int(a.size),
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "head": [float(x) for x in flat[:max_head]],
        "tail": [float(x) for x in flat[-max_head:]],
    }

def _object_tree(obj, max_depth=6, max_children=80):
    """
    Return a shallow-ish tree of attribute/keys so we can see what's in run_psiwinding().
    """
    import numpy as np

    seen = set()

    def rec(x, depth):
        if depth > max_depth:
            return {"type": type(x).__name__, "trunc": True}
        xid = id(x)
        if xid in seen:
            return {"type": type(x).__name__, "cycle": True}
        seen.add(xid)

        # arrays
        if isinstance(x, np.ndarray):
            return {"type": "ndarray", "summary": _summarize_array(x)}
        # dataclass
        if is_dataclass(x):
            d = asdict(x)
            out = {"type": type(x).__name__, "dataclass": True, "fields": {}}
            for i, (k, v) in enumerate(d.items()):
                if i >= max_children:
                    out["fields"]["__trunc__"] = True
                    break
                out["fields"][k] = rec(v, depth + 1)
            return out
        # dict
        if isinstance(x, dict):
            out = {"type": "dict", "keys": [], "items": {}}
            for i, (k, v) in enumerate(list(x.items())[:max_children]):
                out["keys"].append(str(k))
                out["items"][str(k)] = rec(v, depth + 1)
            if len(x) > max_children:
                out["items"]["__trunc__"] = True
            return out
        # list/tuple
        if isinstance(x, (list, tuple)):
            out = {"type": type(x).__name__, "len": len(x), "items": []}
            for i, v in enumerate(x[:min(len(x), 12)]):
                out["items"].append(rec(v, depth + 1))
            if len(x) > 12:
                out["items"].append({"__trunc__": True})
            return out

        # scalar-ish
        return {"type": type(x).__name__, "value": _safe_jsonable(x)}

    return rec(obj, 0)

def _get_attr(obj: Any, names: List[str], default: Any = None) -> Any:
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if hasattr(obj, n):
            return getattr(obj, n)
    return default


def _maybe_asdict(obj: Any) -> Any:
    try:
        return asdict(obj)  # dataclass -> dict
    except Exception:
        return obj

def _unwrap_run_obj(run_obj: Any) -> Any:
    """
    Normalize various return shapes:
      - PsiWindingRun
      - dict wrappers
      - (run, meta) tuples
    """
    if isinstance(run_obj, (tuple, list)):
        return run_obj[0] if len(run_obj) >= 1 else run_obj
    if isinstance(run_obj, dict):
        for k in ["run", "result", "psiwinding", "psiwinding_run", "data", "out"]:
            if k in run_obj:
                return run_obj[k]
    return run_obj

def _as_float_array(v: Any) -> Optional[np.ndarray]:
    if v is None:
        return None
    try:
        arr = np.asarray(v, dtype=float).reshape(-1)
        if arr.size == 0:
            return None
        return arr
    except Exception:
        return None

def _iter_children(obj: Any) -> List[Tuple[str, Any]]:
    """
    Return (name, value) children for dicts / dataclasses / objects.
    Keep it shallow per node; recursion is handled by the walker.
    """
    if obj is None:
        return []

    if isinstance(obj, dict):
        return [(str(k), obj[k]) for k in obj.keys()]

    # dataclass
    if is_dataclass(obj):
        try:
            d = asdict(obj)
            if isinstance(d, dict):
                return [(str(k), d[k]) for k in d.keys()]
        except Exception:
            pass

    # general object: scan attributes conservatively
    out: List[Tuple[str, Any]] = []
    try:
        for name in dir(obj):
            if name.startswith("_"):
                continue
            # avoid methods
            try:
                val = getattr(obj, name)
            except Exception:
                continue
            if callable(val):
                continue
            out.append((name, val))
    except Exception:
        pass
    return out

def _walk_find_array(obj: Any, names: List[str], max_depth: int = 6) -> Optional[np.ndarray]:
    """
    Recursively search for the first array-like field matching any name in `names`.
    """
    want = set(names)
    seen: set[int] = set()

    def rec(node: Any, depth: int) -> Optional[np.ndarray]:
        if node is None or depth > max_depth:
            return None

        nid = id(node)
        if nid in seen:
            return None
        seen.add(nid)

        # direct hit: dict key / attribute name
        if isinstance(node, dict):
            for nm in names:
                if nm in node:
                    arr = _as_float_array(node.get(nm))
                    if arr is not None:
                        return arr

        # attribute-style hit
        for nm in names:
            if hasattr(node, nm):
                try:
                    arr = _as_float_array(getattr(node, nm))
                    if arr is not None:
                        return arr
                except Exception:
                    pass

        # recurse into children
        for _child_name, child_val in _iter_children(node):
            arr = rec(child_val, depth + 1)
            if arr is not None:
                return arr

        return None

    return rec(obj, 0)

def _find_first_array(obj: Any, names: List[str]) -> Optional[np.ndarray]:
    """
    Try dict-like and attribute-like access for any of the given names.
    """
    if obj is None:
        return None

    # dict-like
    if isinstance(obj, dict):
        for n in names:
            if n in obj:
                arr = _as_float_array(obj.get(n))
                if arr is not None:
                    return arr

    # attribute-like
    for n in names:
        if hasattr(obj, n):
            arr = _as_float_array(getattr(obj, n))
            if arr is not None:
                return arr

    return None


def _extract_event_times_seconds(run_obj: Any) -> Optional[np.ndarray]:
    """
    Attempt to pull event timestamps out of PsiWindingRun or wrappers.

    Order:
      1) If the run already contains explicit event time arrays, use them.
      2) Engine-specific fallback for toy_engine_psiwinding:
         treat upward steps in n_series as event times, using t as the timebase.
    """
    run = _unwrap_run_obj(run_obj)

    # 1) Explicit event arrays (generic / historical names)
    candidates = [
        # direct
        ["events_s"],
        ["event_times_s"],
        ["events"],
        ["event_times"],
        ["timestamps_s"],
        ["timestamps"],
        # mapping-specific
        ["events_W_s", "events_W"],
        ["events_E_s", "events_E"],
        ["events_w_s", "events_w"],
        ["events_e_s", "events_e"],
    ]

    for names in candidates:
        arr = _find_first_array(run, names)
        if arr is None:
            continue
        arr = np.asarray(arr, dtype=float).reshape(-1)
        if arr.size >= 2:
            # If it looks like sample indices rather than seconds, caller may convert using dt.
            return np.sort(arr)

    # 2) toy_engine_psiwinding fallback: derive events from upward transitions in n_series
    #    (Your PsiWindingRun exposes: t, n_series, n_raw, lam_series, mode_series)
    t = _find_first_array(run, ["t_s", "t", "time_s", "time", "times_s", "times"])
    n_series = _find_first_array(run, ["n_series", "n", "n_int", "n_steps"])

    if t is not None and n_series is not None:
        try:
            t = np.asarray(t, dtype=float).reshape(-1)
            n_series = np.asarray(n_series, dtype=float).reshape(-1)

            if t.size >= 3 and t.size == n_series.size:
                # Event = entering a higher excitation/winding state (integer step up)
                dn = np.diff(n_series)
                idx = np.where(dn > 0.5)[0] + 1  # step occurs at i->i+1, so take i+1 time

                if idx.size >= 2:
                    ev = t[idx]
                    # guard against duplicates / non-monotonic timebases
                    ev = np.asarray(ev, dtype=float).reshape(-1)
                    ev = ev[np.isfinite(ev)]
                    if ev.size >= 2:
                        ev = np.unique(ev)
                        if ev.size >= 2:
                            return np.sort(ev)
        except Exception:
            pass

    return None

def _json_sanitize(x: Any) -> Any:
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): _json_sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_sanitize(v) for v in x]
    return str(x)

def _extract_series(run_obj: Any) -> Dict[str, np.ndarray]:
    """
    Extract continuous series needed to build events.
    Keys we care about: t, w_raw, w, P

    This is robust to nesting inside PsiWindingRun.
    """
    run = _unwrap_run_obj(run_obj)
    out: Dict[str, np.ndarray] = {}

    # time axis candidates
    t = _walk_find_array(
        run,
        ["t_s", "t", "times_s", "times", "time_s", "time", "t_sec", "t_seconds"],
    )
    if t is not None:
        out["t"] = t

    # winding candidates
    n_raw = _walk_find_array(run, ["n_raw"])
    if n_raw is not None:
        out["n_raw"] = n_raw

    n_series = _walk_find_array(run, ["n_series"])
    if n_series is not None:
        out["n_series"] = n_series

    lam = _walk_find_array(run, ["lam_series", "lam"])
    if lam is not None:
        out["lam"] = lam

    # power/proxy candidates
    P = _walk_find_array(
        run,
        ["P_rad", "P", "prad", "power", "power_proxy", "P_series", "prad_series", "P_proxy", "P_proxy_series"],
    )
    if P is not None:
        out["P"] = P

    # dt/n fallbacks if no explicit time
    if "t" not in out:
        dt = _walk_find_array(run, ["dt_s", "dt", "delta_t_s", "delta_t"])
        n = _walk_find_array(run, ["n_samples", "n", "nsamples", "N"])
        if dt is not None and n is not None:
            try:
                dtf = float(np.asarray(dt).reshape(-1)[0])
                nn = int(np.asarray(n).reshape(-1)[0])
                out["t"] = np.arange(nn, dtype=float) * dtf
            except Exception:
                pass

    return out



def _resolve_event_mapping_funcs() -> Dict[str, Any]:
    """
    src.event_mapping has evolved. Resolve the right function names dynamically.
    """
    import src.event_mapping as em

    def pick(names: List[str]) -> Optional[Any]:
        for n in names:
            fn = getattr(em, n, None)
            if callable(fn):
                return fn
        return None

    fn_w = pick([
        "events_from_winding_crossing",
        "events_from_winding_threshold",
        "events_from_winding",
        "events_from_w_raw_crossing",
        "events_from_w_raw_threshold",
    ])
    fn_p = pick([
        "events_from_prad_peaks",
        "events_from_P_rad_peaks",
        "events_from_power_peaks",
        "events_from_prad",
        "events_from_power",
    ])

    return {"w": fn_w, "p": fn_p}


def _events_from_series(run_obj: Any, *, prefer: str = "W*") -> Optional[np.ndarray]:
    """
    Engine-truth event extraction for toy_engine_psiwinding:
    define an "event" as ANY transition in n_series (0<->1),
    timestamped by t[i] at the transition index.

    This avoids relying on rising-only edges (which may be absent depending on initial conditions).
    """
    run = _unwrap_run_obj(run_obj)

    t = _find_first_array(run, ["t_s", "t", "time_s", "time", "times_s", "times"])
    n = _find_first_array(run, ["n_series"])

    if t is None or n is None:
        return None

    t = np.asarray(t, dtype=float).reshape(-1)
    n = np.asarray(n, dtype=float).reshape(-1)

    if t.size < 3 or n.size != t.size:
        return None

    # Event = any state transition (0->1 OR 1->0)
    dn = np.diff(n)
    idx = np.where(np.abs(dn) > 0.5)[0] + 1
    if idx.size < 2:
        return None

    ev = t[idx]
    ev = ev[np.isfinite(ev)]
    if ev.size < 2:
        return None

    ev = np.unique(ev)
    return np.sort(ev) if ev.size >= 2 else None


def _write_psiwinding_debug_artifact(path: str, run_obj: Any) -> None:
    """
    Emit a small JSON describing what we got back from run_psiwinding, to fix extraction quickly.
    """
    run = _unwrap_run_obj(run_obj)
    payload: Dict[str, Any] = {
        "type": str(type(run)),
        "is_dict": isinstance(run, dict),
        "keys": sorted(list(run.keys())) if isinstance(run, dict) else None,
        "attrs_sample": None,
    }

    if not isinstance(run, dict):
        attrs = [a for a in dir(run) if not a.startswith("_")]
        payload["attrs_sample"] = attrs[:120]

        # also include a few candidate sizes if present
        sizes: Dict[str, Any] = {}
        for nm in ["t", "t_s", "w_raw", "winding_raw", "P", "P_rad", "events", "events_s", "events_W", "events_E"]:
            if hasattr(run, nm):
                arr = _as_float_array(getattr(run, nm))
                if arr is not None:
                    sizes[nm] = int(arr.size)
        payload["sizes"] = sizes

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

# ---------------------------
# Adapter: call run_psiwinding
# ---------------------------

def _call_run_psiwinding(params: PsiWindingParams, T_s: float, seed: int) -> Any:
    # Signature in this repo: run_psiwinding(p, *, seed=0)
    # Duration is controlled via params (t_max_s, dt_s, etc.)
    return run_psiwinding(params, seed=int(seed))

# ---------------------------
# Baseline models
# ---------------------------

class BaselineA_RenewalRefractory:
    """
    Classical renewal process with fixed refractory time.
    Tuned once to (mean_rate, tau_recovery_proxy).
    Frozen thereafter.
    """

    def __init__(self, mean_rate_hz: float, tau_dead_s: float):
        self.mean_rate_hz = float(mean_rate_hz)
        self.tau_dead_s = float(tau_dead_s)
        self._recalc()

    def _recalc(self) -> None:
        lam = self.mean_rate_hz
        td = self.tau_dead_s
        denom = max(1e-9, 1.0 - lam * td)
        self.lambda_live_hz = lam / denom

    def tune(self, mean_rate_hz: float, tau_dead_s: float) -> Dict[str, float]:
        self.mean_rate_hz = float(mean_rate_hz)
        self.tau_dead_s = float(tau_dead_s)
        self._recalc()
        return {
            "mean_rate_hz": self.mean_rate_hz,
            "tau_dead_s": self.tau_dead_s,
            "lambda_live_hz": self.lambda_live_hz,
        }

    def generate_events(self, *, T_s: float, rng: np.random.Generator) -> np.ndarray:
        t = 0.0
        ev: List[float] = []
        while t < T_s:
            wait = float(rng.exponential(1.0 / max(1e-12, self.lambda_live_hz)))
            t += wait
            if t >= T_s:
                break
            ev.append(t)
            t += self.tau_dead_s
        return np.asarray(ev, dtype=float)


class BaselineB_StochasticShelving:
    """
    Simple classical 3-state (g,e,s) stochastic simulation.
    Tuned once to match approximate mean rate + recovery timescale.
    Frozen thereafter.
    """

    def __init__(self, pump_hz: float, emit_hz: float, shelf_hz: float, unshelf_hz: float):
        self.pump_hz = float(pump_hz)
        self.emit_hz = float(emit_hz)
        self.shelf_hz = float(shelf_hz)
        self.unshelf_hz = float(unshelf_hz)

    def tune(self, mean_rate_hz: float, tau_rec_s: float) -> Dict[str, float]:
        self.unshelf_hz = 1.0 / max(1e-9, tau_rec_s)
        self.emit_hz = 10.0 * self.unshelf_hz
        self.shelf_hz = 0.5 * self.emit_hz
        self.pump_hz = 10.0 * max(1e-9, mean_rate_hz)
        return {
            "pump_hz": self.pump_hz,
            "emit_hz": self.emit_hz,
            "shelf_hz": self.shelf_hz,
            "unshelf_hz": self.unshelf_hz,
        }

    def generate_events(self, *, T_s: float, dt_s: float, rng: np.random.Generator) -> np.ndarray:
        st = 0  # 0=g,1=e,2=s
        t = 0.0
        ev: List[float] = []
        n = int(math.ceil(T_s / dt_s))
        for _ in range(n):
            t += dt_s
            if st == 0:
                if rng.random() < self.pump_hz * dt_s:
                    st = 1
            elif st == 1:
                r = rng.random()
                p_emit = self.emit_hz * dt_s
                p_shelf = self.shelf_hz * dt_s
                if r < p_emit:
                    st = 0
                    ev.append(t)
                elif r < (p_emit + p_shelf):
                    st = 2
            else:
                if rng.random() < self.unshelf_hz * dt_s:
                    st = 0
        return np.asarray(ev, dtype=float)


def _compute_g2_and_recovery(
    events_s: np.ndarray, *, tau_max_s: float, nbins: int = 60
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """
    Compute a simple g2(τ) estimate and recovery-time proxies from event timestamps.

    Returns:
      (g2_payload, metrics)

    g2_payload keys:
      - tau_s: bin centers
      - g2: estimated g2 values
      - meta: small metadata

    metrics keys:
      - g2_plateau: estimate of asymptotic g2 value (using last 20% bins)
      - tau_cross_50: first τ where g2 >= 0.5*plateau
      - tau_cross_90: first τ where g2 >= 0.9*plateau
    """
    ev = np.asarray(events_s, dtype=float).reshape(-1)
    ev = ev[np.isfinite(ev)]
    ev.sort()

    if ev.size < 3:
        # Too few events for a meaningful g2 histogram; still return minimal metrics.
        # Provide NaNs for recovery crossings.
        metrics = {
            "g2_plateau": float("nan"),
            "tau_cross_50": float("nan"),
            "tau_cross_90": float("nan"),
        }
        g2_payload = {
            "tau_s": [],
            "g2": [],
            "meta": {
                "tau_max_s": float(tau_max_s),
                "nbins": int(nbins),
                "n_events": int(ev.size),
                "note": "insufficient events for g2/recovery (need >=3)",
            },
        }
        return g2_payload, metrics

    tau_max_s = float(tau_max_s)
    if not (tau_max_s > 0):
        raise ValueError("tau_max_s must be > 0")

    nbins = int(nbins)
    if nbins < 5:
        nbins = 5

    # τ bins
    edges = np.linspace(0.0, tau_max_s, nbins + 1)
    tau = 0.5 * (edges[:-1] + edges[1:])

    # Prefer repo g2 implementation if it exists and matches a known signature.
    g2_vals = None
    try:
        # Try common patterns in your repo (adapt as needed)
        if hasattr(g2lib, "g2_from_events"):
            g2_vals = g2lib.g2_from_events(ev, tau_max_s=tau_max_s, nbins=nbins)
        elif hasattr(g2lib, "compute_g2_from_events"):
            g2_vals = g2lib.compute_g2_from_events(ev, tau_max_s=tau_max_s, nbins=nbins)
        elif hasattr(g2lib, "g2_histogram"):
            g2_vals = g2lib.g2_histogram(ev, edges)
    except TypeError:
        g2_vals = None
    except Exception:
        g2_vals = None

    # Fallback: crude histogram of inter-event delays normalized to plateau ~1
    if g2_vals is None:
        # collect positive delays up to tau_max_s
        delays = []
        for i in range(ev.size):
            # walk forward until delay exceeds tau_max_s
            t0 = ev[i]
            j = i + 1
            while j < ev.size:
                dt = ev[j] - t0
                if dt <= 0:
                    j += 1
                    continue
                if dt > tau_max_s:
                    break
                delays.append(dt)
                j += 1
        delays = np.asarray(delays, dtype=float)
        hist, _ = np.histogram(delays, bins=edges)

        # Normalize by expected counts per bin for a Poisson process with same mean rate.
        T_total = float(ev[-1] - ev[0])
        rate = (ev.size - 1) / max(1e-12, T_total)
        expected = rate * (ev.size - 1) * np.diff(edges)  # rough
        g2_vals = hist / np.maximum(expected, 1e-12)

    g2_vals = np.asarray(g2_vals, dtype=float).reshape(-1)
    if g2_vals.size != tau.size:
        # If the library returned different shape, coerce via interpolation to our tau grid
        x = np.linspace(0.0, tau_max_s, g2_vals.size)
        g2_vals = np.interp(tau, x, g2_vals)

    # Plateau estimate from last 20% of bins
    k0 = max(1, int(0.8 * g2_vals.size))
    plateau = float(np.mean(g2_vals[k0:])) if g2_vals.size >= 5 else float(np.mean(g2_vals))
    if not np.isfinite(plateau) or plateau <= 0:
        plateau = 1.0

    # Crossing times
    def first_cross(frac: float) -> float:
        thr = frac * plateau
        idx = np.where(g2_vals >= thr)[0]
        return float(tau[idx[0]]) if idx.size else float("nan")

    metrics = {
        "g2_plateau": plateau,
        "tau_cross_50": first_cross(0.5),
        "tau_cross_90": first_cross(0.9),
    }

    g2_payload = {
        "tau_s": tau.tolist(),
        "g2": g2_vals.tolist(),
        "meta": {
            "tau_max_s": tau_max_s,
            "nbins": nbins,
            "n_events": int(ev.size),
        },
    }

    return g2_payload, metrics

# ---------------------------
# Bake-off runner
# ---------------------------

class BakeOffRunner:
    def __init__(self, *, output_dir: Path, seed: int = 123):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(int(seed))

    def _make_psiwinding_params(
        self, *, drive: float, T_s: float, base_params: Optional[Dict[str, Any]] = None
    ) -> PsiWindingParams:
        base_params = dict(base_params or {})
        p = PsiWindingParams(**base_params)

        # --- Bakeoff safety: keep steps manageable (psi_series is recorded) ---
        if hasattr(p, "dt_s") and ("dt_s" not in base_params):
            try:
                p.dt_s = 2e-4
            except Exception:
                pass

        if hasattr(p, "t_max_s"):
            try:
                p.t_max_s = float(T_s)
            except Exception:
                pass

        # --- Drive mapping: DO NOT bind drive to center_speed by default ---
        # We want drive to actually change excitation/switching frequency.
        dv = float(drive)

        # Primary: periodic drive / detuning knob
        if hasattr(p, "phase_offset_hz"):
            try:
                p.phase_offset_hz = dv
            except Exception:
                pass

        # Secondary: speed of build/unwind dynamics
        if hasattr(p, "build_rate"):
            try:
                p.build_rate = dv
            except Exception:
                pass

        if hasattr(p, "unwind_rate"):
            try:
                p.unwind_rate = dv
            except Exception:
                pass

        # Leave center_speed alone unless user explicitly provided it in base_params.
        # (Mapping drive -> center_speed tends to "move the vortex" rather than increase event cycling.)
        if hasattr(p, "center_speed") and ("center_speed" in base_params):
            try:
                p.center_speed = float(base_params["center_speed"])
            except Exception:
                pass

        return p

    def run_dft_psiwinding(
        self, *, drive: float, T_s: float, base_params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        params = self._make_psiwinding_params(drive=drive, T_s=T_s, base_params=base_params)

        # Seed: prefer field in params if present, else 0.
        seed0 = int(_get_attr(params, ["seed"], 0) or 0)

        # OOM guard: toy_engine_psiwinding allocates psi_series with shape (steps, size, size)
        steps_est = int(
            math.ceil(
                float(getattr(params, "t_max_s", T_s)) / max(1e-12, float(getattr(params, "dt_s", 1e-5)))
            )
        )
        if steps_est > 200_000:
            raise RuntimeError(
                f"Refusing to run psiwinding with steps={steps_est} (will OOM). Increase dt_s or lower T_s."
            )

        run = _call_run_psiwinding(params, float(T_s), seed0)

        # 1) Try explicit event arrays if present (older variants)
        events = _extract_event_times_seconds(run)

        min_events = 6  # enough to stabilize tau_cross_50 a bit
        max_retries = 4

        # Ensure enough events by extending duration (bounded by OOM guard)
        for _ in range(max_retries):
            if events is not None and len(events) >= min_events:
                break

            # Extend duration
            if hasattr(params, "t_max_s"):
                params.t_max_s = float(getattr(params, "t_max_s", T_s)) * 2.0

            # OOM guard
            steps_est = int(math.ceil(float(getattr(params, "t_max_s", T_s)) / max(1e-12, float(getattr(params, "dt_s", 1e-5)))))
            if steps_est > 200_000:
                break

            run = _call_run_psiwinding(params, float(getattr(params, "t_max_s", T_s)), seed0)

            # Re-extract events (your established path)
            events = _extract_event_times_seconds(run)
            if events is None or len(events) < 2:
                events = _events_from_series(run, prefer="W*")
            if events is None or len(events) < 2:
                events = _events_from_series(run, prefer="E")
        
        # If events look like sample indices (very large vs T_s), convert using dt if available.
        if events is not None and events.size >= 2:
            try:
                if float(np.max(events)) > (10.0 * float(T_s)):
                    dt = _find_first_array(run, ["dt_s", "dt"])
                    if dt is not None:
                        dtf = float(np.asarray(dt).reshape(-1)[0])
                        events = events * dtf
            except Exception:
                pass

        # 2) Guaranteed engine-truth fallback: events are rising edges of n_series
        #    (bypasses event_mapping drift entirely)
        if events is None or len(events) < 2:
            events = _events_from_series(run)

        # 3) If still failing, dump debug and bail
        if events is None or len(events) < 2:
            dbg_path = str(Path("results/bakeoff") / "psiwinding_debug.json")
            Path(dbg_path).parent.mkdir(parents=True, exist_ok=True)

            debug = {
                "note": "psiwinding extraction failed (<2 events). Dumping run object tree + params.",
                "drive": float(drive),
                "T_s": float(T_s),
                "params": asdict(params) if is_dataclass(params) else _safe_jsonable(params),
                "run_type": type(run).__name__,
                "run_tree": _object_tree(run),
                "events_attempt": {
                    "prefer": "n_series_transitions",
                    "events_found": int(len(events)) if events is not None else 0,
                },
                "run_psiwinding_signature": str(inspect.signature(run_psiwinding)),
            }

            try:
                with open(dbg_path, "w", encoding="utf-8") as f:
                    json.dump(debug, f, indent=2)
            except Exception as e:
                with open(dbg_path, "w", encoding="utf-8") as f:
                    json.dump({"debug_write_error": repr(e)}, f, indent=2)

            raise RuntimeError(
                "Could not extract/build events from psiwinding run (need >=2 events). "
                f"Wrote debug artifact: {dbg_path}"
            )
        # If we got too few events for g2/recovery, extend duration (within OOM guard) and retry a few times.
        min_events_for_g2 = 3
        if events is not None and len(events) < min_events_for_g2:
            for _ in range(3):
                # double duration
                if hasattr(params, "t_max_s"):
                    params.t_max_s = float(getattr(params, "t_max_s", T_s)) * 2.0
                # re-check OOM guard
                steps_est = int(
                    math.ceil(float(getattr(params, "t_max_s", T_s)) / max(1e-12, float(getattr(params, "dt_s", 1e-5))))
                )
                if steps_est > 200_000:
                    break
                run = _call_run_psiwinding(params, float(getattr(params, "t_max_s", T_s)), seed0)
                events = _events_from_series(run)
                if events is not None and len(events) >= min_events_for_g2:
                    break
        g2_payload, metrics = _compute_g2_and_recovery(
            events, tau_max_s=min(0.25 * float(T_s), 0.05), nbins=60
        )

        # Small JSON-safe run summary (do NOT include raw arrays / psi_series)
        t_arr = _find_first_array(run, ["t"])
        n_t = int(np.asarray(t_arr).size) if t_arr is not None else None

        run_summary = {
            "fields": ["t", "n_series", "n_raw", "lam_series", "mode_series"],
            "n_t": n_t,
            "dt_s": float(getattr(params, "dt_s", float("nan"))),
            "t_max_s": float(getattr(params, "t_max_s", float("nan"))),
        }

        return {
            "drive": float(drive),
            "events_count": int(len(events)),
            "g2": g2_payload,  # lists (JSON-safe)
            "metrics": {k: float(v) for k, v in metrics.items()},
            "run_summary": run_summary,
        }

    def run_bakeoff(
        self,
        *,
        drive_values: List[float],
        drive_ref: float,
        T_s: float = 20.0,
        base_params: Optional[Dict[str, Any]] = None,
        shelving_dt_s: float = 5e-4,
    ) -> Dict[str, Any]:
        drive_values = [float(x) for x in drive_values]
        drive_ref = float(drive_ref)
        if drive_ref not in drive_values:
            raise ValueError("drive_ref must be one of drive_values")

        ref = self.run_dft_psiwinding(drive=drive_ref, T_s=T_s, base_params=base_params)
        mean_rate_hz = int(ref["events_count"]) / float(T_s)

        ref_metrics = ref["metrics"]
        tau_ref = float(ref_metrics.get("tau_cross_50", ref_metrics.get("tau_cross_90", float("nan"))))
        if not math.isfinite(tau_ref) or tau_ref <= 0:
            raise RuntimeError("Reference recovery time could not be extracted (tau_cross_50/90 invalid).")

        # Tune baselines ONCE
        A_model = BaselineA_RenewalRefractory(mean_rate_hz, tau_ref)
        A_params = A_model.tune(mean_rate_hz, tau_ref)

        B_model = BaselineB_StochasticShelving(1.0, 1.0, 1.0, 1.0)
        B_params = B_model.tune(mean_rate_hz, tau_ref)

        results: Dict[str, Any] = {
            "drive_values": drive_values,
            "drive_ref": drive_ref,
            "T_s": float(T_s),
            "reference": {
                "mean_rate_hz": float(mean_rate_hz),
                "tau_ref_s": float(tau_ref),
                "psiwinding": ref,
            },
            "baselineA_params": A_params,
            "baselineB_params": B_params,
            "runs": {
                "DFT": [],
                "BaselineA": [],
                "BaselineB": [],
            },
        }

        tau_max_s = min(0.25 * T_s, 0.05)
        nbins = 60

        for dv in drive_values:
            dft = self.run_dft_psiwinding(drive=dv, T_s=T_s, base_params=base_params)
            results["runs"]["DFT"].append(dft)

            # Baseline A: frozen parameters (ignore dv)
            A_events = A_model.generate_events(T_s=T_s, rng=self.rng)
            g2A, metA = _compute_g2_and_recovery(A_events, tau_max_s=tau_max_s, nbins=nbins)
            results["runs"]["BaselineA"].append({
                "drive": float(dv),
                "events_count": int(len(A_events)),
                "g2": _maybe_asdict(g2A),
                "metrics": {k: float(v) for k, v in metA.items()},
            })

            # Baseline B: frozen rates (ignore dv)
            B_events = B_model.generate_events(T_s=T_s, dt_s=shelving_dt_s, rng=self.rng)
            g2B, metB = _compute_g2_and_recovery(B_events, tau_max_s=tau_max_s, nbins=nbins)
            results["runs"]["BaselineB"].append({
                "drive": float(dv),
                "events_count": int(len(B_events)),
                "g2": _maybe_asdict(g2B),
                "metrics": {k: float(v) for k, v in metB.items()},
            })

        outpath = self.output_dir / "bakeoff_results.json"
        with open(outpath, "w", encoding="utf-8") as f:
            json.dump(_json_sanitize(results), f, indent=2)
        return results


def main() -> None:
    outdir = Path("results/bakeoff")
    runner = BakeOffRunner(output_dir=outdir, seed=123)

    drive_values = [1.0, 2.0, 4.0, 8.0]
    drive_ref = 1.0
    base_params: Optional[Dict[str, Any]] = None

    res = runner.run_bakeoff(
        drive_values=drive_values,
        drive_ref=drive_ref,
        T_s=0.8,              # was 0.2; increases event count without OOM at dt_s=2e-4
        base_params=base_params,
        shelving_dt_s=5e-4,
    )

    outpath = outdir / "bakeoff_results.json"
    print(f"✓ Bake-off wrote: {outpath}")
    print("  Drives:", res["drive_values"])
    print("  Ref mean rate (Hz):", res["reference"]["mean_rate_hz"])
    print("  Ref tau (s):", res["reference"]["tau_ref_s"])


if __name__ == "__main__":
    main()