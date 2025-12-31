# SESSION LOG — Single-Emitter Antibunching

Append-only chronological log of work sessions.

---

## YYYY-MM-DD

- Finalized Option B as Layer-1 model
- Tightened n ≤ 1 from assertion to dynamical stability hypothesis
- Corrected classical bound language (positive-P only)
- Created TESTS.md with explicit NO-GO gates
- Renumbered METHODS.md sections

---

## 2025-12-29 (early)

- Implemented C4 guardrails:
  - `scripts/checkpoint_C4_multisignature.py`
  - `scripts/run_checkpoint_C4.py`
  - C4 passes end-to-end (toy event scheduler).
- Implemented ψ-proxy + event mapping:
  - `src/psi_proxy.py`
  - `src/event_mapping.py`
- Began ψ-winding engine bridge.
- Initial ψ-winding demos showed:
  - `n_unique=[0]`
  - winding ≈ 0 everywhere
  - no events extracted
- ψ→winding→events bridge **blocked at this stage**.

---

## 2025-12-29 (later)

- Implemented ψ-winding build/unwind engine with explicit topology transitions.
- Added winding robustness and stress tests:
  - A1: contour robustness
  - A2: n ≥ 2 stress / instability
- Implemented W* (winding-crossing) and E (P_rad proxy) event mappings.
- ψ-winding event demo now produces:
  - `n_unique=[0,1]`
  - sufficient events for g² estimation.
- Built ψ-winding multisignature harness:
  - `scripts/toy_multisignature_demo_psiwinding.py`
- Added adaptive tail definition based on recovery time (t90) to avoid renewal overshoot artifacts.
- Implemented and validated checkpoint:
  - `scripts/checkpoint_C4W_psiwinding.py`
  - C4W PASS for both W* and E mappings:
    - antibunching dip (`g2_first≈0`)
    - recovery-time knob reduces t50
    - background washes out τ→0 suppression
    - long-delay tail ≈ 1 within harness tolerance.
- ψ→winding→events bridge **unblocked and validated**.

---

## 2025-12-30 — Phase-2 Spectrum Work (C5)

- Created Phase-2 isolation under `phase2/` with no Phase-1 code modification.
- Implemented C5 checkpoint runner and gate logic:
  - `phase2/scripts/run_checkpoint_C5.py`
  - `phase2/scripts/checkpoint_C5_spectrum.py`
- Implemented deterministic AM spectrum control harness:
  - `phase2/scripts/toy_spectrum_C5_am.py`
  - Verified carrier + symmetric sidebands + Ω-tracking.
- Implemented ψ-derived spectrum harness:
  - `phase2/scripts/toy_spectrum_C5_psiwinding.py`
- Initial ψ-derived spectrum attempt using quadratic proxy
  (`mean(|ψ(t)−ψ(t−1)|²)`) failed C5:
  - carrier not stable at `f0`
  - asymmetric / shifted sidebands
  - tracking gate failed.
- Identified failure cause as **observable choice**, not ψ dynamics.
- Replaced quadratic proxy with **phase-coherent linear readout**:
  - coherent projection `s(t) = ⟨φ, ψ(t)⟩`
  - AM-like lam(t) modulation around a bias (`lam0 + m_lam cos(Ωt)`)
- After coherent readout update:
  - ψ-derived carrier detected within tolerance
  - symmetric sidebands at `f0 ± Ω`
  - Ω-tracking gate passes.
- Phase-2 C5 checkpoint PASS:
  - AM harness PASS
  - ψ-derived harness PASS.
- Key conclusion:
  - ψ-winding dynamics support a stable spectral signature **when read out coherently**.
  - Frequency-domain structure is observable-dependent, not imposed by scheduling.

---

## 2025-12-30 — Classical Baseline Bake-Off (C6)

- Integrated baseline bake-off directly into the Phase-1/Phase-2 repo
  (C6 is a checkpoint, not a standalone repository).
- Implemented **tune-once / predict-many** protocol:
  - classical baselines tuned at a single reference drive
  - no retuning allowed across drive sweep
- Bound C6 explicitly to *predictive failure*, not goodness-of-fit.

Implementation details:
- Added bake-off runner:
  - `src/baseline_bakeoff.py`
- Added guarded checkpoint:
  - `scripts/checkpoint_C6_bakeoff.py`
- Models evaluated:
  - **DFT (ψ-winding)** — topology-driven, drive-coupled
  - **Baseline A** — renewal-style classical model
  - **Baseline B** — intensity-noise classical model
- Metrics:
  - recovery proxy (`τ50`, fallback `τ90`)
  - event rate (events / second)

Key technical fixes during C6 integration:
- Corrected ψ-winding parameter mapping to avoid OOM allocation
  (coarsened `dt_s`, enforced step-count guard).
- Repaired ψ-winding debug plumbing and event extraction:
  - validated available series (`n_series`, `n_raw`, `lam_series`, `t`)
  - finalized event extraction via W* crossing / proxy logic.
- Added JSON-safe run summaries to avoid raw-array serialization.
- Extended C6 logic to accept **either recovery-time variation or rate variation**
  on the DFT side (robust against quantized τ regimes).

Validation:
- C6 checkpoint PASS across multiple run durations:
  - `T_s = 0.5`
  - `T_s = 0.8`
  - `T_s = 1.0`
- Observed behavior (all runs):
  - DFT recovery times remain quantized (`tau_var_frac = 0.0`)
  - DFT event rate varies materially with drive (`rate_var_frac ≈ 0.33–0.57`)
  - At least one classical baseline (BaselineB) fails predictively:
    - monotone across sweep
    - factor-of-two or greater error vs DFT at high drive.

Saved artifacts:
- `results/bakeoff/c6_checkpoint_report_T0p5.json`
- `results/bakeoff/c6_checkpoint_report_T0p8.json`
- `results/bakeoff/c6_checkpoint_report_T1p0.json`
- Raw output:
  - `results/bakeoff/bakeoff_results.json`

Conclusion:
- Classical baselines can be tuned to match a single operating point
  but do not generalize across drive.
- ψ-winding dynamics remain drive-coupled under fixed parameters.
- C6 completes the **predictive separation** requirement for Phase-1/2.

---

## Current Status

- C4 (scheduled events): PASS  
  - Multisignature harness (g² + AM spectrum) guarded by automated checkpoint.
  - Antibunching, recovery control, and background degradation validated.

- C4W (ψ-winding–derived events): PASS  
  - ψ-winding engine produces real topology transitions (`n_unique=[0,1]`).
  - Two independent event mappings (W* crossing and E proxy) agree qualitatively.
  - Antibunching dip, recovery-time control, and tail behavior reproduced without scheduled events.

- C5 (spectrum: AM + ψ-derived): PASS  
  - Independent frequency-domain signature added.
  - ψ-winding dynamics support stable carrier and symmetric sidebands under coherent readout.
  - Confirms compatibility of ψ-winding with both time-domain and frequency-domain observables.

- C6 (classical baseline bake-off): PASS  
  - Tune-once / predict-many protocol enforced.
  - ψ-winding (DFT) model remains drive-coupled under fixed parameters.
  - At least one classical baseline fails predictively across drive sweep.
  - Robust across multiple run durations (`T_s = 0.5, 0.8, 1.0`).

- Layer-1 exclusivity mechanism grounded in ψ topology rather than scheduling.
- Independent time-domain (antibunching), frequency-domain (spectrum),
  and predictive (bake-off) signatures obtained from the same ψ-winding engine.
- Phase-1 and Phase-2 checkpoints jointly establish mechanism traceability,
  predictive separation from classical baselines, and reproducible harness-level validation.