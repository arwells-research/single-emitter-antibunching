# TODO — Single-Emitter Antibunching

## Phase 1 — Layer-1 Go/No-Go

### Documentation
- [x] REQUIREMENTS.md
- [x] METHODS.md (Layer-1)
- [x] TESTS.md
- [x] SESSION_LOG.md
- [x] RESULTS.md

### Core Implementation
- [x] ψ-winding engine (build/unwind topology)
- [x] Robust winding computation (multiple contours)
- [x] Contour robustness test (A1)
- [x] n ≥ 2 stress test (A2)
- [ ] Formalize `compute_n_exc()` API  
      (currently implicit via winding + contour logic)

### Antibunching Pipeline
- [x] Event timestamp generation (explicit scheduling)
- [x] g²(τ) estimator
- [x] Continuous-drive antibunching test (toy)
- [x] Dead-time independence (background washout)
- [x] Recovery-time dependence on drive (τ50 / τ90)

### Classical Baselines
- [x] Classical renewal / refractory baseline
- [x] Classical stochastic shelving baseline
- [x] Tune-once / predict-many bake-off harness
- [x] Automated checkpoint:
  - `scripts/checkpoint_C6_bakeoff.py`
- [x] C6 PASS:
  - DFT shows drive dependence (τ and/or rate)
  - At least one classical baseline fails predictively
  - High-drive separation enforced
- [x] Baseline bake-off integrated into TESTS.md (D2)
- [x] Results recorded in RESULTS.md

---

## Phase 1b — ψ→Topology→Events (DFT-Grounded Bridge)

### ψ-Winding Bridge (Layer-1)
- [x] ψ→winding extraction produces `n_unique=[0,1]`
- [x] W* event mapping (winding threshold crossing)
- [x] E event mapping (P_rad / |dψ/dt|² proxy)
- [x] Sufficient event counts for g² estimation
- [x] Agreement between W* and E mappings

### ψ-Winding Multisignature Harness
- [x] `scripts/toy_multisignature_demo_psiwinding.py`
- [x] Adaptive tail definition based on t90
- [x] Automated checkpoint:
  - `scripts/checkpoint_C4W_psiwinding.py`
- [x] C4W PASS:
  - antibunching dip (`g2_first≈0`)
  - recovery-time knob works (t50 decreases)
  - background washes out τ→0 suppression
  - long-delay tail ≈ 1 within harness tolerance

---

## Phase 2 — Physics Extensions (post Phase-1)

### Spectrum Signature (C5)
- [x] Phase-2 isolation under `phase2/`
      (no Phase-1 code modification)
- [x] C5 spectrum checkpoint runner:
  - `phase2/scripts/run_checkpoint_C5.py`
- [x] Deterministic AM spectrum harness:
  - carrier + symmetric sidebands
  - Ω-tracking
- [x] ψ-derived spectrum harness (ψ-winding):
  - coherent (linear) readout of ψ(t)
  - carrier at f₀ with symmetric sidebands f₀ ± Ω
  - Ω-tracking
- [x] C5 PASS (AM + ψ-derived)
- [x] C5 documented in TESTS.md and RESULTS.md

### Optional (Not Blocking)
- [ ] Decide whether AM spectrum remains part of C5
      or is promoted into a shared harness
- [ ] Promote reusable spectrum helpers from `phase2/src/`
      into top-level `src/`
- [ ] Tighten C5 tolerances once statistics improve
- [ ] Refactor ψ-winding engine into a reusable module

### Quantum-Optics Extensions (Optional)
- [ ] Spectrum under strong drive (Mollow-style triplet)
- [ ] Higher-order correlations (g³ sanity check)
- [ ] Quantum master-equation bridge (validation only)

### Real-System Comparison (Stretch)
- [ ] Select candidate emitter (e.g., NV⁻ center)
- [ ] Parameter extraction from DFT
- [ ] Quantitative g²(τ) comparison (no fitting)

---

## Now (current focus)

- [ ] Consolidate Phase-1 + Phase-2 results into a single internal summary
- [ ] Decide promotion scope for Phase-2 (what exits `phase2/`)
- [ ] Prepare “Layer-1 Go/No-Go + Phase-2 Strengthening” narrative
      for handoff / paper outline
- [ ] Freeze Layer-1 code paths (tagged baseline)
- [ ] Open Phase-3 ideas in a separate, non-blocking branch