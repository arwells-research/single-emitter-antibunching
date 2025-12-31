# Phase-2 Notes — Spectrum and Cross-Signature Strengthening

This document records the **scope, rationale, and outcomes** of Phase-2 work in
the `single-emitter-antibunching` repository.

Phase-2 is **non-blocking** with respect to Layer-1 go/no-go validation.
All Layer-1 claims are fully supported by Phase-1 checkpoints (C4, C4W).
Phase-2 provides **independent strengthening signatures** and comparative structure
once exclusivity has been established.

No speculative or forward-looking promises are made here.

---

## 0) Phase-1 freeze (completed)

### Locked checkpoints
- `scripts/run_checkpoint_C4.py` — PASS
- `scripts/checkpoint_C4W_psiwinding.py` — PASS

### Guardrail
Phase-1 files change **only** for documentation corrections or bugfixes that preserve
C4/C4W PASS behavior.

---

## 1) Phase-2 isolation (implemented)

Phase-2 work was developed under a separate top-level directory to avoid
destabilizing Phase-1 results.

Directory structure:

phase2/
- README.md
- src/
  - spectrum.py          (PSD + peak detection helpers)
  - observables.py       (spectral observables)
  - qme_bridge.py        (optional validation only)
- scripts/
  - checkpoint_C5_spectrum.py
  - toy_spectrum_C5_am.py
  - toy_spectrum_C5_psiwinding.py
  - run_checkpoint_C5.py
- results/

Phase-2 code is runnable without modifying Phase-1 internals.

---

## 2) Phase-2 checkpoints

### C5 — Spectrum checkpoint (PASS)

**Purpose:**  
Demonstrate an independent **frequency-domain signature** that responds to drive
and is compatible with ψ-winding (topology-driven) dynamics.

**Harnesses:**
- Deterministic AM control harness
- ψ-winding–derived harness (DFT-grounded)

**Pass conditions:**
- PSD shows a carrier at expected f₀ (within df-based tolerance)
- Symmetric sidebands appear near f₀ ± Ω
- Changing Ω shifts sidebands accordingly (tracking gate)

**Critical implementation constraint (locked):**
- ψ-derived spectrum **requires a phase-coherent (linear) readout** of ψ(t)
  (e.g. coherent projection ⟨φ,ψ(t)⟩)
- Quadratic difference proxies (e.g. |ψ(t)−ψ(t−1)|²) do **not** preserve carrier
  structure and are explicitly excluded from C5 gating

**Status:**
- AM harness: PASS
- ψ-winding harness: PASS
- Guarded by: `phase2/scripts/run_checkpoint_C5.py`

This result is documented in `RESULTS.md` and `TESTS.md`.

---

### C6 — Predictive classical baseline bake-off (PASS)

**Note:**  
C6 is conceptually linked to Phase-2 (predictive separation across signatures),
but is implemented and guarded in the **main repository**.

**Purpose:**  
Demonstrate predictive failure of fixed-parameter classical baselines across a
drive sweep, while ψ-winding (DFT) dynamics remain drive-coupled.

**Outcome:**
- ψ-winding model shows material drive dependence via:
  - event-rate variation (required channel)
  - recovery-time variation when present
- At least one classical baseline fails predictively under fixed parameters

**Status:** PASS across multiple run durations  
**Guarded by:** `scripts/checkpoint_C6_bakeoff.py`

C6 is now part of the canonical test suite and is **not experimental**.

---

### C7 — QME bridge (optional, validation only)

**Purpose:**  
Compare effective parameters extracted from Layer-1/2 dynamics to qualitative
trends in a standard quantum master-equation or quantum-jump model.

**Constraints:**
- Explicit parameter extraction
- No silent tuning
- Validation only (non-engine)

**Status:** Not run  
**Note:** This is explicitly optional and not required for any current claim.

---

## 3) Promotion status

Because **C5 and C6 have both passed**, promotion of selected Phase-2 files into
the canonical paths is now **eligible but not mandatory**.

### Eligible promotions
- `phase2/src/spectrum.py` → `src/spectrum.py`
- `phase2/scripts/checkpoint_C5_spectrum.py` → `scripts/checkpoint_C5_spectrum.py`
- `phase2/scripts/run_checkpoint_C5.py` → `scripts/run_checkpoint_C5.py`

Promotion is a maintenance decision only and does not affect validated claims.

---

## 4) Key lessons from Phase-2

- ψ-winding dynamics support **both** time-domain antibunching and
  frequency-domain structure.
- Observable choice matters:
  - coherent (linear) readout preserves carrier structure
  - quadratic proxies do not
- Spectral structure is **observable-dependent**, not imposed by scheduling or
  detection artifacts.
- Independent signatures strengthen the exclusivity interpretation without
  modifying the Layer-1 engine.

---

## 5) Current state summary

- Phase-1: **C4 PASS**, **C4W PASS**
- Phase-2: **C5 PASS**
- Predictive separation: **C6 PASS**
- ψ-winding engine now supports:
  - intrinsic antibunching (time domain)
  - coherent spectral structure (frequency domain)

Phase-2 is complete at the level required to support all current claims.
