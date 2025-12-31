# TESTS — Single-Emitter Antibunching (DFT)

This document defines the **mandatory tests and falsification gates** for the
`single-emitter-antibunching` project.

All claims made by this repository must be traceable to a **passing test below**
*and* to a corresponding **mechanism definition in METHODS.md**.
Any failure constitutes a **NO-GO** for the current Layer-1 model.

---

## Test Group A — Topological Integrity (Layer 1 Validity)

(See METHODS §1.3–§1.5)

### A1. Robust Winding Computation

**Goal:**  
Verify that the topological excitation index \( n_{\mathrm{exc}} \) is a
well-defined invariant of the DFT field.

**Procedure:**
- Compute \( n_{\mathrm{exc}} \) using at least two closed contours \( C_1, C_2 \)
  enclosing the excitation core.
- Apply small perturbations to \( \psi(x,t) \)
  (noise, grid refinement, time stepping).
- Recompute \( n_{\mathrm{exc}} \).

**Pass condition:**
- \( n_{\mathrm{exc}} \) is identical (integer-stable) across contours
  and perturbations.

**Fail (NO-GO) if:**
- \( n_{\mathrm{exc}} \) depends on contour choice.
- \( n_{\mathrm{exc}} \) fluctuates between integers due to numerical noise.

---

### A2. Single-Emitter Ceiling Stability Test

(See METHODS §1.4)

**Goal:**  
Verify that a single localized emitter admits only
\( n_{\mathrm{exc}} \in \{0,1\} \) as dynamically stable topologies.

**Procedure:**
- Drive the system aggressively to attempt formation of
  \( n_{\mathrm{exc}} \ge 2 \).
- Observe long-time evolution of the DFT field.

**Pass condition (any one sufficient):**
- \( n_{\mathrm{exc}} \ge 2 \) configurations split into multiple
  spatially separated \( n_{\mathrm{exc}} = 1 \) cores
  (multi-emitter regime), **or**
- \( n_{\mathrm{exc}} \ge 2 \) configurations dynamically relax to
  \( n_{\mathrm{exc}} \in \{0,1\} \).

**Fail (NO-GO) if:**
- A single localized excitation with stable
  \( n_{\mathrm{exc}} \ge 2 \) persists.

---

## Test Group B — Antibunching Core Signature

(See METHODS §1.6–§1.7)

### B1. Continuous-Drive Antibunching

**Goal:**  
Demonstrate intrinsic antibunching under stationary continuous drive.

**Procedure:**
- Run long-time simulation with one emitter and constant drive \( \Omega \).
- Extract event timestamps from a Layer-2 detection mapping.
- Compute \( g^{(2)}(\tau) \).

**Pass condition:**
- \( g^{(2)}(0) < 1 \)
- \( g^{(2)}(\tau) \rightarrow 1 \) for \( \tau \gg \tau_{\mathrm{recovery}} \)

**Fail (NO-GO) if:**
- \( g^{(2)}(0) \ge 1 \)
- Antibunching appears only transiently or only under pulsed/gated drive.

---

### B2. Detector Dead-Time Independence

(See METHODS §1.7, §1.8)

**Goal:**  
Exclude detector artifacts as the source of antibunching.

**Procedure:**
- Repeat B1 with detector dead time explicitly set to zero.
- Repeat with nonzero dead time as a control.

**Pass condition:**
- Antibunching persists when dead time = 0.

**Fail (NO-GO) if:**
- Antibunching disappears when dead time is removed.

---

### B3. Recovery-Time Scaling with Drive

(See METHODS §1.6–§1.7)

**Goal:**  
Verify that the antibunching dip width reflects intrinsic emitter dynamics.

**Procedure:**
- Sweep drive strength \( \Omega \) across multiple values.
- Measure \( \tau_{\mathrm{recovery}} \) from \( g^{(2)}(\tau) \).

**Pass condition:**
- \( \tau_{\mathrm{recovery}} \) varies systematically with \( \Omega \).
- Scaling is consistent across runs.

**Fail (NO-GO) if:**
- \( \tau_{\mathrm{recovery}} \) is fixed or tunable only by ad-hoc parameters.

---

## Test Group C — Robustness and Degradation

(See METHODS §1.8–§2)

### C1. Detection Mapping Robustness

**Goal:**  
Ensure antibunching is not an artifact of a single readout rule.

**Procedure:**
- Apply at least two Layer-2 detection mappings:
  - topological transition mapping (\( n_{\mathrm{exc}}: 1 \rightarrow 0 \))
  - ψ-derived radiative power / flux proxy
- Compute \( g^{(2)}(\tau) \) for both.

**Pass condition:**
- Both mappings yield qualitatively consistent antibunching
  and recovery behavior.

**Fail (NO-GO) if:**
- Antibunching appears only for one mapping.

---

### C2. Background and Multi-Emitter Degradation

(See METHODS §1.4, §1.7)

**Goal:**  
Confirm correct loss of antibunching when exclusivity is broken.

**Procedure:**
- Add background Poisson events.
- Add a second emitter or allow multiple excitation cores.
- Recompute \( g^{(2)}(\tau) \).

**Pass condition:**
- \( g^{(2)}(0) \rightarrow 1 \) (and may exceed 1)
  as background/multiplicity increases.

**Fail (NO-GO) if:**
- Antibunching persists despite broken exclusivity.

---

## Test Group D — Classical Baseline Bake-Off (Predictive Separation)

(See BASELINES.md; enforced by C6)

### D1. Classical Renewal Model Comparison

**Goal:**  
Defeat the “just a refractory model” objection.

**Procedure:**
- Implement classical renewal/refractory model.
- Fit parameters to match mean rate and
  \( \tau_{\mathrm{recovery}} \) at one drive \( \Omega_1 \).
- Predict behavior at \( \Omega_2 \) without retuning.

**Pass condition:**
- Classical model fails to match DFT pump dependence.

**Fail (NO-GO) if:**
- Classical model matches all observables without retuning.

---

### D2. Predictive Baseline Bake-Off (C6)

**Goal:**  
Demonstrate predictive separation between ψ-winding dynamics and
fixed-parameter classical baselines.

**Procedure:**
- Select a reference drive \( \Omega_1 \).
- Tune all classical baselines at \( \Omega_1 \) only.
- Sweep drive \( \Omega \in \{\Omega_1, \Omega_2, \Omega_3, \dots\} \)
  with no retuning.
- Measure:
  - recovery proxy (τ50, fallback τ90)
  - event rate (events / second)

**Pass condition:**
- ψ-winding (DFT) dynamics show material drive dependence via at least one channel:
  - recovery-time variation **or**
  - event-rate variation.
- At least one classical baseline fails predictively:
  - remains effectively stuck, **or**
  - exhibits large mismatch with DFT at high drive.

**Fail (NO-GO) if:**
- Classical baselines track DFT across the sweep without retuning.

---

## Test Group E — Spectrum Signature (Phase-2, Strengthening)

(See METHODS §3; Phase-2 only)

> These tests are **not required** for Layer-1 go/no-go,
> but provide an independent frequency-domain signature
> from the same ψ-winding engine.

### E1. Spectrum Gate (C5)

**Goal:**  
Demonstrate a reproducible spectral signature compatible with ψ-winding dynamics.

**Procedure:**
- Run Phase-2 C5 checkpoint:
  - deterministic AM control harness
  - ψ-derived harness with identical drive parameters
- Compute PSD and detect spectral peaks.

**Pass condition:**
- AM harness shows carrier + symmetric sidebands with Ω-tracking.
- ψ-derived harness shows the same qualitative structure
  under a phase-coherent readout.

**Fail (NO-GO for Phase-2 claims) if:**
- Carrier is absent or unstable in ψ-derived spectrum.
- Sidebands are asymmetric or fail Ω-tracking.

---

## Decision Rule

**Proceed with Layer-1 claims if:**
- All Test Groups A–D pass.

**Proceed with Phase-2 strengthening claims if:**
- Test Group E passes.

**Terminate or revise Layer-1 model if:**
- Any single NO-GO condition in Test Groups A–D is triggered.