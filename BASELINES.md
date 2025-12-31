# BASELINES — Classical Competitor Models

This document defines the **classical reference models** used to test whether the
observed antibunching and multi-signature behavior can be reproduced **without**
DFT-grounded field topology or intrinsic exclusivity.

Baselines are used strictly for **bake-off and falsification**, not as alternative
interpretations of the DFT mechanism.

---

## Baseline A — Renewal Process with Refractory Period

**Description:**  
A classical point process with an enforced dead time or a state-dependent hazard
function (renewal / refractory model).

**Capabilities:**
- Can produce antibunching-like suppression at short τ.
- Can be tuned to match a chosen mean rate and a single recovery time
  \( \tau_{\mathrm{recovery}} \).

**Limitations:**
- Requires explicit dead time or hazard shaping.
- Recovery behavior is not intrinsically coupled to continuous drive.
- Predictive behavior across drive sweeps requires retuning.
- Does not naturally support multiple independent signatures
  (e.g. spectrum + g²) without additional structure.

**Use in this project:**
- Tuned to match the DFT model at **one operating point only**.
- Evaluated for predictive failure across drive sweeps (C6).

---

## Baseline B — Stochastic Rate-Equation / Shelving Model

**Description:**  
Classical population dynamics with stochastic transitions between levels,
optionally including shelving states.

**Capabilities:**
- Can reproduce antibunching-like g² features with sufficient states and tuning.
- Can be calibrated to match mean emission rates and recovery times.

**Limitations:**
- Requires explicit state design and parameter fitting.
- Drive dependence is not intrinsic and typically remains monotone or fixed.
- No structural link between exclusivity, topology, and emission events.

**Use in this project:**
- Calibrated at a single reference drive.
- Tested for predictive failure under drive sweeps and
  background / multi-emitter degradation (C6).

---

## Bake-Off and Comparison Rule (Mandatory)

All baselines are subject to the following constraints:

- Baselines may be tuned to match **at most one operating point**
  (mean rate and recovery proxy).
- After calibration, baselines must **predict** behavior at other drive strengths
  **without retuning**.
- Evaluation is based on **predictive separation**, not goodness-of-fit.

A baseline is considered to **fail the bake-off** if it:

- remains effectively stuck or monotone across a drive sweep, **or**
- exhibits large mismatch with DFT behavior at high drive, **or**
- cannot reproduce multiple signatures consistently without retuning.

---

## Observed Outcome — Predictive Bake-Off (C6)

The predictive baseline bake-off is enforced by the automated
**Checkpoint C6**:

- `scripts/checkpoint_C6_bakeoff.py`

**Protocol:**
- All baselines are tuned at a single reference drive.
- Drive is swept over multiple values with **no retuning**.
- Two independent observables are evaluated:
  - recovery proxy (τ50, fallback τ90)
  - event rate (events / second)

**Observed behavior:**

- Classical baselines (A and B):
  - remain monotone or effectively fixed across the sweep, **and/or**
  - diverge significantly from DFT behavior at high drive.
- ψ-winding (DFT) dynamics:
  - exhibit material drive dependence via recovery time
    and/or event rate.
  - maintain consistency across observables without retuning.

**Outcome:**
- At least one classical baseline fails predictively under the sweep.
- The DFT-grounded model passes under identical conditions.

This result is:
- reproducible,
- guarded by an automated checkpoint,
- documented in `RESULTS.md`.

---

## Interpretation Boundary

Failure of these baselines does **not** imply that no classical model could ever
reproduce antibunching under all conditions.

It demonstrates that **fixed-parameter classical competitors**, tuned at one
operating point, **do not generalize predictively** across the tested drive
sweeps without introducing additional structure or retuning.

This predictive separation is the intended scope of the bake-off.