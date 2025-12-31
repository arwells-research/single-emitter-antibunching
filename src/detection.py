# src/detection.py
"""
detection.py

Layer-2 operational detection mappings.

This module converts continuous-time traces (or sampled time series) into
event timestamps suitable for g^(2)(tau) estimation.

It is intentionally agnostic about "photons" vs "events".
Events are operationally defined via:
- Mapping A: topological discharge completion (n_exc: 1 -> 0)
- Mapping B: radiative proxy threshold crossing while n_exc == 1

Key design features:
- Debounce / hysteresis to avoid chatter
- Optional minimum inter-event separation (detector dead time simulation)
- Timestamp precision control (optional)

Inputs are sampled arrays with a uniform time step dt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, List

import numpy as np


@dataclass
class DebounceConfig:
    """
    Debounce / hysteresis configuration for transition detection.

    hold_samples:
      number of consecutive samples the condition must hold
      before a transition is accepted (prevents chatter).

    min_sep_s:
      minimum separation between events (simulates detector dead time).
      Set to 0.0 for "no detector dead time" requirement.
    """
    hold_samples: int = 3
    min_sep_s: float = 0.0


def _validate_uniform_time(t: np.ndarray) -> float:
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or len(t) < 3:
        raise ValueError("t must be 1D array with >=3 samples")
    dt = np.median(np.diff(t))
    if dt <= 0:
        raise ValueError("non-positive dt")
    # loose uniformity check
    if not np.allclose(np.diff(t), dt, rtol=1e-3, atol=1e-12):
        raise ValueError("t must be (approximately) uniformly sampled")
    return float(dt)


def _apply_min_sep(events: List[float], min_sep_s: float) -> np.ndarray:
    if min_sep_s <= 0:
        return np.array(events, dtype=float)
    kept = []
    last = -np.inf
    for e in events:
        if (e - last) >= min_sep_s:
            kept.append(e)
            last = e
    return np.array(kept, dtype=float)


def detect_events_mapping_A(
    t: np.ndarray,
    n_exc: np.ndarray,
    *,
    debounce: DebounceConfig = DebounceConfig(),
) -> np.ndarray:
    """
    Mapping A: record an event when a topological discharge completes:
      n_exc transitions from 1 -> 0, with debounce.

    Parameters
    ----------
    t : np.ndarray
        Uniform time samples.
    n_exc : np.ndarray
        Integer excitation index sampled at times t.
        Expected values: 0 or 1 (single-emitter regime).
    debounce : DebounceConfig
        Debounce and optional dead time (min_sep_s).

    Returns
    -------
    events : np.ndarray
        Event timestamps (seconds).
    """
    t = np.asarray(t, dtype=float)
    n = np.asarray(n_exc)
    if t.shape != n.shape:
        raise ValueError("t and n_exc must have same shape")

    _validate_uniform_time(t)

    # Ensure values are integers (or close)
    if not np.all(np.isfinite(n)):
        raise ValueError("n_exc contains non-finite values")

    # Convert to int with tolerance
    n_int = np.round(n).astype(int)
    if not np.all(np.abs(n - n_int) < 1e-6):
        raise ValueError("n_exc must be integer (or numerically very close)")

    hold = max(1, int(debounce.hold_samples))

    events: List[float] = []
    # Detect falling edge 1->0 (discharge completion)
    # Require: previous state stable at 1 for hold samples
    # and new state stable at 0 for hold samples.
    for i in range(hold, len(n_int) - hold):
        if n_int[i - 1] == 1 and n_int[i] == 0:
            if np.all(n_int[i - hold : i] == 1) and np.all(n_int[i : i + hold] == 0):
                events.append(float(t[i]))

    return _apply_min_sep(events, debounce.min_sep_s)


def detect_events_mapping_B(
    t: np.ndarray,
    n_exc: np.ndarray,
    p_rad: np.ndarray,
    *,
    threshold: float,
    debounce: DebounceConfig = DebounceConfig(),
    require_excited: bool = True,
) -> np.ndarray:
    """
    Mapping B: record an event when radiative proxy crosses upward through threshold,
    optionally requiring n_exc == 1 during the crossing window.

    Parameters
    ----------
    t : np.ndarray
        Uniform time samples.
    n_exc : np.ndarray
        Integer excitation index sampled at times t.
    p_rad : np.ndarray
        Radiative power proxy sampled at times t (non-negative recommended).
    threshold : float
        Detection threshold for p_rad upward crossing.
    debounce : DebounceConfig
        Debounce and optional dead time (min_sep_s).
    require_excited : bool
        If True, only count threshold crossings that occur while n_exc==1
        (within the debounce window).

    Returns
    -------
    events : np.ndarray
        Event timestamps (seconds).
    """
    t = np.asarray(t, dtype=float)
    n = np.asarray(n_exc)
    p = np.asarray(p_rad, dtype=float)
    if t.shape != n.shape or t.shape != p.shape:
        raise ValueError("t, n_exc, and p_rad must have same shape")

    _validate_uniform_time(t)

    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    hold = max(1, int(debounce.hold_samples))

    n_int = np.round(n).astype(int)
    if not np.all(np.abs(n - n_int) < 1e-6):
        raise ValueError("n_exc must be integer (or numerically very close)")

    events: List[float] = []
    # upward crossings: p[i-1] < thr and p[i] >= thr
    for i in range(hold, len(p) - hold):
        if p[i - 1] < threshold <= p[i]:
            # debounce: require p stays above threshold for 'hold' samples after crossing
            if np.all(p[i : i + hold] >= threshold):
                if require_excited:
                    # require n_exc==1 around the crossing (pre and post)
                    if np.all(n_int[i - hold : i + hold] == 1):
                        events.append(float(t[i]))
                else:
                    events.append(float(t[i]))

    return _apply_min_sep(events, debounce.min_sep_s)


def make_synthetic_trace_single_pulse(
    *,
    T: float = 0.05,
    dt: float = 1e-4,
    pulse_t0: float = 0.02,
    pulse_width: float = 0.002,
    pulse_amp: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a simple synthetic trace useful for detection sanity testing:
    - n_exc toggles 0->1 before a pulse, then 1->0 at pulse time
    - p_rad shows a Gaussian-like pulse

    Returns: (t, n_exc, p_rad)
    """
    if dt <= 0:
        raise ValueError("dt must be > 0")
    t = np.arange(0.0, T + 0.5 * dt, dt, dtype=float)

    # n_exc: excited in a window around pulse; discharge at pulse peak
    n_exc = np.zeros_like(t, dtype=int)
    # excite at pulse_t0 - 2*width, discharge at pulse_t0
    t_excite = pulse_t0 - 2.0 * pulse_width
    n_exc[(t >= t_excite) & (t < pulse_t0)] = 1

    # p_rad: Gaussian pulse centered at pulse_t0
    sigma = pulse_width / 2.0
    p_rad = pulse_amp * np.exp(-0.5 * ((t - pulse_t0) / max(sigma, 1e-12)) ** 2)

    return t, n_exc, p_rad