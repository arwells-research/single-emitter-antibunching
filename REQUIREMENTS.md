# REQUIREMENTS — Single-Emitter Antibunching (DFT)

This document defines the **hard requirements, falsification gates, and scope
constraints** governing the `single-emitter-antibunching` repository.

The requirements below originated as a Layer-1 go/no-go test and now serve as
**regression guards** on a validated mechanism. Any violation constitutes a
**NO-GO for the current claim set**.

---

## 0. Primary Objective (Layer-1 Closure)

Establish and preserve a **reproducible, DFT-grounded mechanism** for
single-emitter antibunching under **stationary continuous drive**, without
invoking detector artifacts, pulsed excitation, or imported quantum-jump
postulates.

Antibunching functions as a **discreteness gauge** and as a boundary condition
on admissible dynamics within the validated scope.

---

## 1. Hard Requirements (Must Pass)

R1. **Single emitter, continuous drive**  
    Stationary regime; no pulsing, gating, or synchronized scheduling.

R2. **Event-based statistics**  
    Compute and report \( g^{(2)}(\tau) \) from detection events derived from
    the underlying model state.

R3. **Antibunching signature**  
    Show \( g^{(2)}(0) < 1 \) with recovery toward \(\sim 1\) at long delay.

R4. **Dead-time independence**  
    Antibunching persists with detector dead time explicitly set to zero.

R5. **Drive dependence**  
    At least one intrinsic observable (recovery time and/or emission rate)
    varies systematically with drive strength or recovery-rate control.

R6. **Background / multi-emitter degradation**  
    Mixing background or independent emitters degrades
    \( g^{(2)}(0) \to 1 \) (and may exceed 1).

R7. **Mechanism traceability (DFT-grounded)**  
    Clear causal chain:  
    DFT primitive → state variables → **topological or dynamical exclusivity**
    → post-event suppression → antibunching.  
    No ad-hoc refractory or veto rules.

R8. **Detection-mapping robustness**  
    At least two operationally distinct detection mappings
    (e.g., winding-based and power/flux proxies) yield qualitatively consistent
    antibunching and recovery behavior.

---

## 2. Falsification Gates (Any = NO-GO)

F1. Antibunching requires detector dead time, post-selection, or event vetoing.  
F2. Antibunching appears only under pulsed or gated drive (unless explicitly scoped).  
F3. Reset/exclusivity rule is not DFT-motivated (arbitrary refractory hack).  
F4. Effect disappears under a reasonable alternative detection mapping.  
F5. Effect requires importing quantum-jump or collapse postulates as the
    *primary engine* (effective validation bridges are allowed).

---

## 3. Mandatory Baseline Comparisons (Predictive)

Baseline models are used **only as competitors**, not as explanatory engines.

B1. **Classical renewal / refractory model**  
    Tuned to match mean rate and recovery at **one** reference operating point.

B2. **Classical stochastic rate-equation / shelving model**  
    Tuned analogously where applicable.

B3. **Predictive failure requirement (C6)**  
    When tested away from the calibration point:
    - DFT observables vary with drive
    - At least one classical baseline fails to track that variation
      **without retuning**
    - Clear separation is observed at high drive

Failure to produce a predictive mismatch constitutes a **NO-GO**.

---

## 4. Reporting Discipline

- Every plotted curve must be reproducible via a script in `scripts/`.
- Every run writes:
  - raw event timestamps
  - configuration metadata (JSON).
- No manual plot edits or undocumented post-processing.
- Long-delay behavior is assessed using an **adaptive tail definition**
  relative to recovery time, not fixed bin fractions.

---

## 5. Scope Constraints

- No attempt is made to model full quantum electrodynamics or ab initio
  solid-state electronic structure within Phase 1.
- Results are formulated at the level of an **effective field-dynamical
  mechanism** and its observable signatures.
- Quantum master equations or quantum-jump formalisms may appear **only as
  validation bridges** in Phase 2, not as primary mechanisms.

---

## 6. Phase-2 Strengthening (Optional, Not Layer-1 Blocking)

These items strengthen interpretive and comparative claims but are **not
required** for Layer-1 validity.

P1. **Frequency-domain signature (C5)**  
    A reproducible spectrum with carrier and drive-induced sidebands,
    produced by the same engine used for antibunching.

P2. **ψ-derived spectral compatibility**  
    The spectrum is obtained from a ψ-winding (topology-driven) path using a
    phase-coherent readout, without scheduled events.

P3. **Cross-signature consistency**  
    Time-domain (antibunching) and frequency-domain (spectrum) signatures
    coexist for the same configuration family.

Failure of Phase-2 items does **not** invalidate Phase-1 claims. Passing them
enables stronger comparative and mechanistic statements.