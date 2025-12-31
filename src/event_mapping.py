# src/event_mapping.py
"""
event_mapping.py

Event extraction from ψ-proxy dynamics.

We provide two Layer-2 event mappings derived from the field evolution, NOT from a
hand-imposed refractory timer:

Mapping W (winding transition completion):
- Event occurs when winding n_exc changes 1 -> 0.

Mapping E (radiative proxy peak during unwinding):
- Define P_rad(t) = ||psi(t) - psi(t-dt)||^2 / dt^2   (proxy for |dψ/dt|^2)
- During an unwinding interval (identified by n=1 window), choose the peak time
  of P_rad as the event timestamp.

Both mappings should yield qualitatively consistent g2 results.

These functions are engine-agnostic; they operate on time series produced by any ψ engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class EventSeries:
    events: np.ndarray
    events_by_segment: List[np.ndarray]


def events_from_winding_transitions(
    t: np.ndarray,
    n_series: np.ndarray,
    *,
    from_n: int = 1,
    to_n: int = 0,
) -> EventSeries:
    """
    Mapping W: event at the first time index where n transitions from from_n -> to_n.

    Args:
        t: time array shape (T,)
        n_series: winding integer estimates shape (T,)
        from_n, to_n: transition definition

    Returns:
        EventSeries with events and events_by_segment (each segment is a 1-event array)
    """
    t = np.asarray(t, dtype=float)
    n = np.asarray(n_series, dtype=int)
    if len(t) != len(n):
        raise ValueError("t and n_series length mismatch")
    if len(t) < 2:
        return EventSeries(events=np.array([], dtype=float), events_by_segment=[])

    fr = int(from_n)
    to = int(to_n)

    ev: List[float] = []
    segs: List[np.ndarray] = []

    for k in range(1, len(t)):
        if n[k - 1] == fr and n[k] == to:
            ev.append(float(t[k]))
            segs.append(np.array([float(t[k])], dtype=float))

    return EventSeries(events=np.array(ev, dtype=float), events_by_segment=segs)


def prad_series(
    psi_series: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Compute P_rad(t) proxy = ||Δψ||^2 / dt^2.
    Returns length T, with prad[0]=0.
    """
    psi = np.asarray(psi_series)
    if psi.ndim != 3:
        raise ValueError("psi_series must be shape (T, N, N)")
    if dt <= 0:
        raise ValueError("dt must be > 0")
    T = psi.shape[0]
    out = np.zeros(T, dtype=float)
    for k in range(1, T):
        d = psi[k] - psi[k - 1]
        out[k] = float(np.vdot(d, d).real) / (dt * dt)
    return out


def _segments_where_n_equals(
    n: np.ndarray,
    target: int,
) -> List[Tuple[int, int]]:
    """
    Return index segments [i0,i1] inclusive where n == target.
    """
    tgt = int(target)
    segs: List[Tuple[int, int]] = []
    in_seg = False
    i0 = 0
    for i in range(len(n)):
        if n[i] == tgt and not in_seg:
            in_seg = True
            i0 = i
        elif n[i] != tgt and in_seg:
            segs.append((i0, i - 1))
            in_seg = False
    if in_seg:
        segs.append((i0, len(n) - 1))
    return segs

def events_from_winding_crossing(
    t: np.ndarray,
    w_raw: np.ndarray,
    *,
    thresh: float = 0.5,
    direction: str = "down",
) -> EventSeries:
    """
    Robust event detection from raw winding w_raw(t).
    direction:
      - "down": detect crossings from >=thresh to <thresh (1 -> 0)
      - "up":   detect crossings from <thresh to >=thresh (0 -> 1)
    """
    t = np.asarray(t, dtype=float)
    w = np.asarray(w_raw, dtype=float)
    if len(t) != len(w):
        raise ValueError("t and w_raw length mismatch")
    if len(t) < 2:
        return EventSeries(events=np.array([], dtype=float), events_by_segment=[])

    thr = float(thresh)
    d = str(direction).strip().lower()
    if d not in ("down", "up"):
        raise ValueError("direction must be 'down' or 'up'")

    ev = []
    segs = []
    for k in range(1, len(t)):
        if d == "down":
            if w[k - 1] >= thr and w[k] < thr:
                ev.append(float(t[k]))
                segs.append(np.array([float(t[k])], dtype=float))
        else:
            if w[k - 1] < thr and w[k] >= thr:
                ev.append(float(t[k]))
                segs.append(np.array([float(t[k])], dtype=float))

    return EventSeries(events=np.array(ev, dtype=float), events_by_segment=segs)
    
def events_from_prad_peaks_during_unwind(
    t: np.ndarray,
    psi_series: np.ndarray,
    n_series: np.ndarray,
    *,
    dt: float,
    unwind_n: int = 1,
    min_segment_len: int = 3,
    peak_mode: str = "max",  # "max" or "first_local_max"
) -> EventSeries:
    """
    Mapping E: events at P_rad peak times during segments where n == unwind_n.

    Practical interpretation:
    - During an unwinding episode (n=1), the field changes rapidly.
    - Use the peak in |dψ/dt|^2 proxy as a consistent "emission timestamp"
      without adding ad-hoc dead-time rules.

    Args:
        t: time array shape (T,)
        psi_series: complex field series shape (T,N,N)
        n_series: integer winding estimates shape (T,)
        dt: timestep
        unwind_n: which winding value indicates "excited/unwinding window"
        min_segment_len: ignore tiny segments
        peak_mode:
            - "max": take the global maximum within segment
            - "first_local_max": take first local maximum within segment (if any), else max

    Returns:
        EventSeries, one event per qualifying segment.
    """
    t = np.asarray(t, dtype=float)
    n = np.asarray(n_series, dtype=int)
    if len(t) != len(n):
        raise ValueError("t and n_series length mismatch")
    if psi_series.shape[0] != len(t):
        raise ValueError("psi_series time length mismatch")
    if len(t) < 2:
        return EventSeries(events=np.array([], dtype=float), events_by_segment=[])

    pm = str(peak_mode).strip().lower()
    if pm not in ("max", "first_local_max"):
        raise ValueError("peak_mode must be 'max' or 'first_local_max'")

    prad = prad_series(psi_series, dt=dt)
    segs = _segments_where_n_equals(n, target=unwind_n)

    ev: List[float] = []
    byseg: List[np.ndarray] = []

    for (i0, i1) in segs:
        if (i1 - i0 + 1) < int(min_segment_len):
            continue

        sl = slice(i0, i1 + 1)
        prad_seg = prad[sl]
        t_seg = t[sl]

        pick_idx = None

        if pm == "first_local_max":
            # local max: prad[k] > prad[k-1] and prad[k] >= prad[k+1]
            for k in range(1, len(prad_seg) - 1):
                if prad_seg[k] > prad_seg[k - 1] and prad_seg[k] >= prad_seg[k + 1]:
                    pick_idx = k
                    break

        if pick_idx is None:
            pick_idx = int(np.argmax(prad_seg))

        te = float(t_seg[pick_idx])
        ev.append(te)
        byseg.append(np.array([te], dtype=float))

    return EventSeries(events=np.array(ev, dtype=float), events_by_segment=byseg)






