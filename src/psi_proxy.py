# src/psi_proxy.py
"""
psi_proxy.py

A lightweight, DFT-compatible ψ-proxy for topology-driven emitter experiments.

Design goals:
- Provide a *continuous* complex field ψ(x,y) on a 2D grid.
- Support robust integer winding numbers (n_wind ∈ ℤ) computed from ψ.
- Provide simple "build" and "unwind" operations that change topology through
  *field restructuring*, not via an external "dead time" clock.

This is a harness-level proxy, not full DFT.
It exists to:
- replace explicit refractory scheduling with a field-derived exclusivity mechanism,
- enable event extraction from ψ dynamics (winding transition and/or |dψ/dt|^2 proxy),
- keep the analysis pipeline fixed (g2 + spectrum + checkpoints), while swapping engines.

Core idea:
- Use a vortex-like phase field θ(x,y) = n * atan2(y-y0, x-x0)
- Use an amplitude core A(r) to avoid a hard singularity at r=0.
- Form ψ = A(r) * exp(i θ), optionally plus small complex noise.
- "Build" and "unwind" are implemented as a controlled mixing between n=0 and n=1
  fields plus relaxation steps, allowing topology to emerge/disappear as structure forms.

Notes on topology:
- Pure linear mixing of complex fields can temporarily blur winding numerically.
  We therefore include a relaxation operator that reprojects onto unit-modulus
  (phase-only) while retaining a smooth core, which tends to stabilize winding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class Grid2D:
    size: int
    x: np.ndarray  # shape (N,N)
    y: np.ndarray  # shape (N,N)
    r: np.ndarray  # radius from center, shape (N,N)
    cx: float
    cy: float


def make_grid(size: int, *, center: Optional[Tuple[float, float]] = None) -> Grid2D:
    """
    Create a square grid on [-1,1]x[-1,1] with given size.

    IMPORTANT:
    If center is not provided, center the vortex on the *actual central pixel*
    (index N//2). For even N, 0.0 is not a grid point; using (0,0) breaks
    discrete winding estimation.
    """
    if int(size) < 8:
        raise ValueError("size must be >= 8")
    size = int(size)

    lin = np.linspace(-1.0, 1.0, size, dtype=float)
    x, y = np.meshgrid(lin, lin, indexing="xy")

    if center is None:
        c = size // 2
        cx = float(x[c, c])
        cy = float(y[c, c])
    else:
        cx, cy = float(center[0]), float(center[1])

    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    return Grid2D(size=size, x=x, y=y, r=r, cx=cx, cy=cy)


def _core_amplitude(r: np.ndarray, core_sigma: float) -> np.ndarray:
    """
    Smooth core amplitude profile, in (0,1], suppressing center singularity.
    """
    cs = float(core_sigma)
    if cs <= 0:
        raise ValueError("core_sigma must be > 0")
    # Gaussian-ish core: near r=0 -> ~0, for r>>sigma -> ~1
    A = 1.0 - np.exp(-(r ** 2) / (2.0 * cs ** 2))
    # keep bounded away from exactly 0 to avoid angle instability if desired
    return np.clip(A, 1e-6, 1.0)

def make_vortex_field_at(
    grid: Grid2D,
    *,
    n_wind: int,
    center: Tuple[float, float],
    core_sigma: float = 0.08,
    noise_sigma: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """
    Create a vortex-like ψ field with winding n_wind centered at an arbitrary point.

    This is more robust than linear mixing for producing a controlled 0↔1 winding
    on a fixed contour: move the center in/out of the contour.
    """
    n = int(n_wind)
    cx, cy = float(center[0]), float(center[1])

    theta = n * np.arctan2(grid.y - cy, grid.x - cx) + float(phase_offset)

    # core amplitude referenced to vortex center (not grid center)
    r = np.sqrt((grid.x - cx) ** 2 + (grid.y - cy) ** 2)
    A = _core_amplitude(r, core_sigma=core_sigma)

    psi = A * np.exp(1j * theta)

    if noise_sigma and float(noise_sigma) > 0.0:
        if rng is None:
            rng = np.random.default_rng(0)
        sig = float(noise_sigma)
        noise = sig * (rng.standard_normal(psi.shape) + 1j * rng.standard_normal(psi.shape))
        psi = psi + noise

    return psi.astype(np.complex128, copy=False)
    
def make_vortex_field(
    grid: Grid2D,
    *,
    n_wind: int,
    core_sigma: float = 0.08,
    noise_sigma: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """
    Create a vortex-like complex field ψ with integer winding n_wind.

    Args:
        grid: Grid2D
        n_wind: integer winding number (…,-1,0,1,…)
        core_sigma: radius scale for amplitude core
        noise_sigma: complex Gaussian noise std added to ψ
        rng: numpy Generator
        phase_offset: constant phase offset in radians

    Returns:
        psi: complex array shape (N,N)
    """
    n = int(n_wind)
    theta = n * np.arctan2(grid.y - grid.cy, grid.x - grid.cx) + float(phase_offset)
    A = _core_amplitude(grid.r, core_sigma=core_sigma)
    psi = A * np.exp(1j * theta)

    if noise_sigma and float(noise_sigma) > 0.0:
        if rng is None:
            rng = np.random.default_rng(0)
        sig = float(noise_sigma)
        noise = sig * (rng.standard_normal(psi.shape) + 1j * rng.standard_normal(psi.shape))
        psi = psi + noise

    return psi.astype(np.complex128, copy=False)


def relax_phase_only(
    psi: np.ndarray,
    grid: Grid2D,
    *,
    core_sigma: float = 0.08,
    alpha: float = 0.15,
) -> np.ndarray:
    """
    A gentle relaxation/projection step:
    - Mix current ψ toward a clean "phase-only" field with the *same phase* but
      a stable smooth core amplitude profile.
    - This tends to stabilize winding computations under mixing/noise.

    alpha in [0,1]:
      new = (1-alpha)*psi + alpha*(A_core * exp(i*angle(psi)))

    Returns:
        psi_new
    """
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError("alpha must be in [0,1]")
    theta = np.angle(psi)
    A = _core_amplitude(grid.r, core_sigma=core_sigma)
    target = A * np.exp(1j * theta)
    return ((1.0 - a) * psi + a * target).astype(np.complex128, copy=False)


def mix_fields(
    psi_a: np.ndarray,
    psi_b: np.ndarray,
    lam: float,
) -> np.ndarray:
    """
    Linear mix between fields:
      psi = (1-lam)*psi_a + lam*psi_b

    lam in [0,1].
    """
    l = float(lam)
    if not (0.0 <= l <= 1.0):
        raise ValueError("lam must be in [0,1]")
    return ((1.0 - l) * psi_a + l * psi_b).astype(np.complex128, copy=False)


def build_unwind_step(
    grid: Grid2D,
    *,
    lam: float,
    direction: str,
    core_sigma: float = 0.08,
    noise_sigma: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    relax_steps: int = 3,
    relax_alpha: float = 0.15,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """
    Single step generator for a ψ field at control parameter lam.

    direction:
      - "build": lam=0 -> n=0, lam=1 -> n=1
      - "unwind": lam=0 -> n=1, lam=1 -> n=0

    Approach:
      - generate endpoint fields for n=0 and n=1
      - linearly mix based on lam
      - apply a few relaxation steps to stabilize topology numerically

    Returns:
      psi
    """
    d = str(direction).strip().lower()
    if d not in ("build", "unwind"):
        raise ValueError("direction must be 'build' or 'unwind'")

    psi0 = make_vortex_field(
        grid,
        n_wind=0,
        core_sigma=core_sigma,
        noise_sigma=noise_sigma,
        rng=rng,
        phase_offset=phase_offset,
    )
    psi1 = make_vortex_field(
        grid,
        n_wind=1,
        core_sigma=core_sigma,
        noise_sigma=noise_sigma,
        rng=rng,
        phase_offset=phase_offset,
    )

    if d == "build":
        psi = mix_fields(psi0, psi1, lam=lam)
    else:  # unwind
        psi = mix_fields(psi1, psi0, lam=lam)

    rs = int(relax_steps)
    if rs < 0:
        raise ValueError("relax_steps must be >= 0")
    for _ in range(rs):
        psi = relax_phase_only(psi, grid, core_sigma=core_sigma, alpha=relax_alpha)

    return psi


def compute_winding_on_contour(
    psi: np.ndarray,
    contour: np.ndarray,
) -> float:
    """
    Compute winding number on a given contour (list of (i,j) indices).
    Uses phase increments with unwrap.

    Args:
        psi: complex field (N,N)
        contour: array shape (M,2) of integer indices (row,col) following a closed loop

    Returns:
        n_wind (float, close to integer)
    """
    if contour.ndim != 2 or contour.shape[1] != 2:
        raise ValueError("contour must be shape (M,2) indices")
    ph = np.angle(psi)
    idx = contour.astype(int)
    # sample phases along contour in order
    phases = ph[idx[:, 0], idx[:, 1]].astype(float)
    # ensure closed loop: last point should equal first; if not, wrap it
    if not (idx[0, 0] == idx[-1, 0] and idx[0, 1] == idx[-1, 1]):
        phases = np.concatenate([phases, phases[:1]])
    # phase differences, wrapped to [-pi,pi]
    dphi = np.diff(phases)
    dphi = (dphi + np.pi) % (2.0 * np.pi) - np.pi
    total = float(np.sum(dphi))
    return total / (2.0 * np.pi)


def square_contour(grid: Grid2D, radius: float = 0.35) -> np.ndarray:
    """
    Build a square contour around the center at approximate radius in coordinate units.
    This is a simple index-space contour; robust enough for harness-level winding tests.
    """
    r = float(radius)
    if r <= 0 or r >= 0.95:
        raise ValueError("radius must be in (0,0.95)")
    N = grid.size
    # map coordinate radius to index half-width
    # grid spans [-1,1] with N points: step ~ 2/(N-1)
    step = 2.0 / (N - 1)
    half = int(round(r / step))
    half = max(2, min(half, (N // 2) - 2))

    c = N // 2
    top = c - half
    bot = c + half
    left = c - half
    right = c + half

    pts = []
    # top edge (left->right)
    for j in range(left, right + 1):
        pts.append((top, j))
    # right edge (top->bot)
    for i in range(top + 1, bot + 1):
        pts.append((i, right))
    # bottom edge (right->left)
    for j in range(right - 1, left - 1, -1):
        pts.append((bot, j))
    # left edge (bot->top)
    for i in range(bot - 1, top - 1, -1):
        pts.append((i, left))
    # close loop
    pts.append(pts[0])
    return np.array(pts, dtype=int)


def compute_winding(
    psi: np.ndarray,
    grid: Grid2D,
    *,
    radius: float = 0.35,
) -> float:
    """
    Convenience winding computation on a default square contour.

    Returns:
        winding number (float near integer)
    """
    contour = square_contour(grid, radius=radius)
    return compute_winding_on_contour(psi, contour)