# Single-Emitter Antibunching (Dual-Frame Theory)

**Author:** A. R. Wells  
**Affiliation:** Dual-Frame Research Group  
**License (docs/papers):** CC BY 4.0 (see LICENSE-CCBY)  
**Code license:** MIT (see LICENSE)

---

## Purpose

This repository provides a **reproducible reference implementation and validation record**
for **single-emitter antibunching in Dual-Frame Theory (DFT)**, grounded in a
ψ-winding–based exclusivity mechanism and guarded by explicit falsification tests.

The work originated as a sharply defined go/no-go investigation into whether DFT could
produce **stationary antibunching under continuous drive** without relying on detector
dead time, pulsed excitation, or imported photon/quantum-jump postulates. That question
has now been answered in the affirmative within the scope of the models and tests
contained here.

Antibunching is treated as a **discreteness gauge** and as a boundary condition on
permissible dynamics: any proposed extension of the framework must preserve the
validated antibunching behavior or explicitly motivate its loss.

---

## What is demonstrated (current status)

The repository demonstrates, in controlled and fully reproducible toy systems:

- **Stationary antibunching:** event streams exhibit g²(0) < 1 with recovery toward unity.
- **Dead-time independence:** antibunching persists when detector dead time is explicitly set to zero.
- **Drive dependence:** recovery time and/or emission rate vary systematically with continuous drive.
- **Background degradation:** mixing independent/background events washes out the antibunching dip.
- **Mechanism traceability:** antibunching arises from a **DFT-grounded exclusivity mechanism**
  (topological or dynamical reset), not from ad-hoc refractory scheduling.
- **Detection robustness:** qualitatively consistent antibunching is obtained from multiple,
  operationally distinct detection mappings.
- **Predictive classical failure:** classical baseline models can be tuned to match **one**
  operating point, but fail to predict the full drive sweep **without retuning**
  (formalized and enforced by Checkpoint C6).

All claims are guarded by automated checkpoints and reproducible scripts.

---

## Canonical checkpoints

Four canonical checkpoints define the validated scope of this repository.

### C4 — Multisignature sanity harness (scheduled-event control)

- Explicit toy emitter with controlled recovery dynamics.
- Guards against estimator, binning, or plotting artifacts.
- Demonstrates:
  - antibunching dip
  - recovery-time scaling
  - background washout
- **No DFT claim is made here**; this is a control harness.
- Checkpointed by:
  - `scripts/checkpoint_C4_multisignature.py`
  - `scripts/run_checkpoint_C4.py`

---

### C4W — ψ-winding–derived events (DFT-grounded)

- Events are extracted from ψ-like field evolution via **topological winding
  build/unwind dynamics**.
- Exclusivity arises from field topology, not imposed dead time or scheduling.
- Two independent detection mappings agree:
  - **W\***: winding-threshold crossing
  - **E**: ψ-derived radiative power proxy
- Demonstrates antibunching, recovery scaling, and background degradation
  using **ψ-derived events only**.
- Checkpointed by:
  - `scripts/checkpoint_C4W_psiwinding.py`

---

### C5 — Spectrum checkpoint (Phase-2 strengthening)

- Independent **frequency-domain** signature under continuous drive.
- Deterministic AM control harness shows:
  - carrier at f₀
  - symmetric sidebands at f₀ ± Ω
  - correct Ω-tracking
- ψ-derived harness produces the same qualitative spectral structure when ψ is
  read out via a **phase-coherent (linear) observable**.
- Confirms that ψ-winding dynamics support spectral structure without scheduled events.
- Checkpointed by:
  - `phase2/scripts/checkpoint_C5_spectrum.py`
  - `phase2/scripts/run_checkpoint_C5.py`

---

### C6 — Predictive classical baseline bake-off

- Formalizes the **“tune once, predict many”** rule for classical competitors.
- Baselines (renewal/refractory, stochastic shelving) may be tuned at **one**
  reference drive only.
- Across a drive sweep, the checkpoint requires:
  - DFT observables (τ recovery and/or emission rate) vary materially with drive
  - At least one classical baseline fails to track that variation without retuning
  - Clear separation at high drive
- This defeats the “just a refractory model” objection at the **predictive level**.
- Checkpointed by:
  - `scripts/checkpoint_C6_bakeoff.py`

---

All checkpoints are exercised together by running:

    PYTHONPATH=. python scripts/run_all_checkpoints.py

All checkpoints currently **PASS**.

---

## What is *not* claimed

- This repository does **not** claim to exhaust or refute all conceivable classical
  stochastic particle models. The scope is limited to the specific baseline classes
  implemented and tested under the explicit **tune-once, predict-many** constraint.

- The results place constraints on **classical field descriptions** of antibunching,
  including those admitting a positive Glauber–Sudarshan P-representation, using
  standard quantum-optics criteria. Any such interpretation must be assessed carefully
  and with appropriate citations.

- No quantitative claim is made about any specific physical material, nor about
  ab initio electronic structure or full quantum electrodynamics. The results are
  formulated at the level of an **effective field-dynamical mechanism** and its
  observable signatures (g² statistics and spectral structure), which serve as
  constraints on more detailed microscopic models.

---

## Repository map

- `REQUIREMENTS.md` — project goals, hard requirements, falsification gates (**read first**)
- `METHODS.md` — model definitions, ψ-winding mechanism, detection mappings, estimators
- `TESTS.md` — explicit NO-GO gates and checkpoint definitions
- `BASELINES.md` — classical competitor models and bake-off rule
- `RESULTS.md` — current findings and checkpoint outcomes
- `SESSION_LOG.md` — append-only development log
- `TODO.md` — forward work plan
- `src/` — core implementation
- `scripts/` — reproducible demos, harnesses, and checkpoints
- `results/` — generated artifacts (JSON/CSV), committed only when stable

---

## Project policy

- Public updates occur only after clear success or partial success.
- All reported results must be reproducible via scripts in `scripts/`.
- No manual plot editing or undocumented post-processing.
- Extensions beyond the current scope are introduced only after passing
  new, explicit checkpoints.
