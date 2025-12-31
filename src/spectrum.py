#!/usr/bin/env python3
"""
phase2/src/spectrum.py

PSD + peak picking helpers for Phase-2 (C5).

Design goals:
- Minimal dependencies (numpy only).
- Support two PSD modes:
  - "fft": one-shot periodogram
  - "welch": averaged PSD over overlapping windows (Hann window)
- Provide robust, simple peak picking:
  - exclude DC
  - enforce minimum frequency separation
  - return top-k peaks by power

Notes:
- We do NOT try to be a full spectral estimation library.
- The checkpoint tolerances are intentionally loose: pass/fail is about presence
  + tracking, not precise metrology.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

import numpy as np


@dataclass(frozen=True)
class PSDResult:
    freqs_hz: np.ndarray  # shape (K,)
    psd: np.ndarray       # shape (K,)
    df_hz: float
    meta: Dict[str, Any]


def _validate_uniform_series(x: np.ndarray, dt_s: float) -> np.ndarray:
    if dt_s <= 0:
        raise ValueError("dt_s must be > 0")
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be 1D")
    if x.size < 16:
        raise ValueError("x must have at least 16 samples")
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains non-finite values")
    return x


def _detrend_mean(x: np.ndarray) -> np.ndarray:
    return x - float(np.mean(x))


def compute_psd_fft(x: np.ndarray, dt_s: float, *, detrend: bool = True) -> PSDResult:
    """
    Simple one-shot periodogram using rFFT.
    Returns one-sided PSD-like values (not amplitude spectrum).

    The absolute scaling isn't critical for peak locations; we keep it consistent.
    """
    x = _validate_uniform_series(x, dt_s)
    if detrend:
        x = _detrend_mean(x)

    n = x.size
    freqs = np.fft.rfftfreq(n, d=dt_s)
    X = np.fft.rfft(x)
    psd = (np.abs(X) ** 2) / float(n)  # simple power scaling

    df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 0.0
    return PSDResult(
        freqs_hz=freqs,
        psd=psd,
        df_hz=df,
        meta={"method": "fft", "n": int(n), "dt_s": float(dt_s), "detrend": bool(detrend)},
    )


def compute_psd_welch(
    x: np.ndarray,
    dt_s: float,
    *,
    nperseg: int = 8192,
    noverlap: int = 4096,
    detrend: bool = True,
) -> PSDResult:
    """
    Welch PSD with Hann window and mean subtraction per segment (optional).
    """
    x = _validate_uniform_series(x, dt_s)

    n = x.size
    nperseg = int(nperseg)
    noverlap = int(noverlap)

    if nperseg < 32:
        raise ValueError("nperseg must be >= 32")
    if noverlap < 0 or noverlap >= nperseg:
        raise ValueError("noverlap must satisfy 0 <= noverlap < nperseg")
    if n < nperseg:
        # degrade gracefully: single segment
        nperseg = n
        noverlap = 0

    step = nperseg - noverlap
    if step <= 0:
        raise ValueError("invalid step size; reduce noverlap")

    window = np.hanning(nperseg).astype(float)
    win_norm = float(np.sum(window ** 2))
    if win_norm <= 0:
        raise ValueError("window normalization failed")

    # segment starts
    starts = list(range(0, n - nperseg + 1, step))
    if not starts:
        starts = [0]

    acc = None
    k = 0
    for s in starts:
        seg = x[s : s + nperseg]
        if detrend:
            seg = _detrend_mean(seg)
        segw = seg * window
        X = np.fft.rfft(segw)
        p = (np.abs(X) ** 2) / win_norm  # window-power-normalized
        if acc is None:
            acc = p
        else:
            acc = acc + p
        k += 1

    psd = acc / float(k)
    freqs = np.fft.rfftfreq(nperseg, d=dt_s)
    df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 0.0

    return PSDResult(
        freqs_hz=freqs,
        psd=psd,
        df_hz=df,
        meta={
            "method": "welch",
            "dt_s": float(dt_s),
            "n": int(n),
            "nperseg": int(nperseg),
            "noverlap": int(noverlap),
            "segments": int(k),
            "detrend": bool(detrend),
            "window": "hann",
        },
    )


def pick_peaks(
    freqs_hz: np.ndarray,
    psd: np.ndarray,
    *,
    k: int = 10,
    fmin_hz: float = 0.0,
    fmax_hz: Optional[float] = None,
    exclude_dc: bool = True,
    min_separation_hz: Optional[float] = None,
) -> List[Tuple[float, float]]:
    """
    Return up to k peaks as (freq_hz, power) sorted by descending power.

    Peak definition: strict local maximum in psd.

    min_separation_hz:
      If set, enforce a minimum separation between returned peaks.
      (Good to avoid returning multiple adjacent bins around the same peak.)
    """
    freqs_hz = np.asarray(freqs_hz, dtype=float)
    psd = np.asarray(psd, dtype=float)
    if freqs_hz.ndim != 1 or psd.ndim != 1 or freqs_hz.size != psd.size:
        raise ValueError("freqs_hz and psd must be 1D arrays of equal length")
    if freqs_hz.size < 8:
        return []
    if k <= 0:
        return []

    if fmax_hz is None:
        fmax_hz = float(freqs_hz[-1])

    fmin_hz = float(fmin_hz)
    fmax_hz = float(fmax_hz)
    if fmax_hz <= fmin_hz:
        raise ValueError("fmax_hz must be > fmin_hz")

    # Candidate mask
    mask = (freqs_hz >= fmin_hz) & (freqs_hz <= fmax_hz)
    if exclude_dc:
        mask &= freqs_hz > 0.0

    idx = np.where(mask)[0]
    if idx.size < 3:
        return []

    # Local maxima test within masked region
    # We do it by checking i-1 < i > i+1
    cand = []
    for i in idx:
        if i <= 0 or i >= psd.size - 1:
            continue
        if psd[i] > psd[i - 1] and psd[i] > psd[i + 1]:
            cand.append(i)

    if not cand:
        return []

    cand = np.array(cand, dtype=int)
    # sort candidates by descending power
    order = np.argsort(psd[cand])[::-1]
    cand = cand[order]

    peaks: List[Tuple[float, float]] = []
    sep = None if min_separation_hz is None else float(min_separation_hz)

    for i in cand:
        f = float(freqs_hz[i])
        p = float(psd[i])
        if sep is not None and peaks:
            if any(abs(f - f2) < sep for (f2, _p2) in peaks):
                continue
        peaks.append((f, p))
        if len(peaks) >= k:
            break

    return peaks


def compute_psd_and_peaks(
    x: np.ndarray,
    dt_s: float,
    *,
    method: str = "welch",
    welch_nperseg: int = 8192,
    welch_noverlap: int = 4096,
    peak_k: int = 12,
    peak_fmin_hz: float = 0.0,
    peak_fmax_hz: Optional[float] = None,
    exclude_dc: bool = True,
    min_separation_hz: Optional[float] = None,
    detrend: bool = True,
) -> Tuple[PSDResult, List[Tuple[float, float]]]:
    """
    Convenience: compute PSD and return top-k peaks.
    """
    m = str(method).strip().lower()
    if m == "fft":
        psdres = compute_psd_fft(x, dt_s, detrend=detrend)
    elif m == "welch":
        psdres = compute_psd_welch(
            x, dt_s, nperseg=welch_nperseg, noverlap=welch_noverlap, detrend=detrend
        )
    else:
        raise ValueError("method must be 'fft' or 'welch'")

    # Default separation ~ a few bins
    if min_separation_hz is None:
        min_separation_hz = max(0.0, 3.0 * float(psdres.df_hz))

    peaks = pick_peaks(
        psdres.freqs_hz,
        psdres.psd,
        k=int(peak_k),
        fmin_hz=float(peak_fmin_hz),
        fmax_hz=peak_fmax_hz,
        exclude_dc=bool(exclude_dc),
        min_separation_hz=float(min_separation_hz) if min_separation_hz is not None else None,
    )
    return psdres, peaks
