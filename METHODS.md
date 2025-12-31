# METHODS

This document defines the **model structure, dynamical mechanism, and measurement
discipline** used in the `single-emitter-antibunching` repository.

The methods are organized by **layer**, with strict separation between:
- intrinsic DFT dynamics (Layer 1),
- operational detection mappings (Layer 2),
- optional validation bridges (Layer 3).

Only Layer-1 dynamics are considered *mechanism-bearing*.

---

## 1. Model layers

### 1.1 Layer 1: Topological Excitation Number (DFT-grounded)

Layer 1 defines the **intrinsic emitter dynamics** responsible for exclusivity and
post-emission suppression under stationary continuous drive.

An emission event corresponds to a **physical topological discharge**
of the emitter state:

\[
n_{\mathrm{exc}} : 1 \rightarrow 0
\]

Antibunching arises from this intrinsic reset and does **not** rely on detector dead
time, post-selection, or externally imposed refractory rules.

---

### 1.2 State definition

The Layer-1 emitter state is defined as:

\[
s(t) = \{ \psi(x,t),\; n_{\mathrm{exc}}(t),\; \Omega(t) \}
\]

where:

- \(\psi(x,t)\) is the Dual-Frame Theory (DFT) field configuration on a fixed domain \(D\)
- \(n_{\mathrm{exc}}(t) \in \mathbb{Z}\) is a **topological excitation index** derived from \(\psi\)
- \(\Omega(t)\) is a continuous external drive field

No photon number, quantum jump, or measurement postulate is introduced at this layer.

---

### 1.3 Definition of the topological excitation index

The excitation index is defined as a winding (homotopy) invariant of the field:

\[
n_{\mathrm{exc}}[\psi] = \frac{1}{2\pi} \oint_C \nabla \theta(x) \cdot d\ell
\]

where:

- \(\theta(x)\) is a phase-like field extracted from \(\psi(x,t)\) using a fixed,
  documented mapping
- \(C\) is a closed contour enclosing the localized excitation core
- The integral is evaluated using phase unwrapping to avoid branch-cut artifacts

Properties:

- \(n_{\mathrm{exc}}\) is integer-valued by topology
- \(n_{\mathrm{exc}}\) cannot change continuously
- Changes occur only via global restructuring of \(\psi(x,t)\)

Interpretation:

- \(n_{\mathrm{exc}} = 0\): ground topology (no winding)
- \(n_{\mathrm{exc}} = 1\): single-wound excitation
- \(n_{\mathrm{exc}} \ge 2\): higher winding classes (multi-core or unstable)

---

### 1.4 Single-emitter admissible topology

A **single-emitter configuration** is defined as a DFT field \(\psi(x,t)\) containing
exactly one localized excitation core region \(R \subset D\).

**Single-Emitter Stability Principle (validated):**

For a single localized excitation core, only the topological classes

\[
n_{\mathrm{exc}} \in \{0,1\}
\]

are dynamically stable.

Configurations with \(n_{\mathrm{exc}} \ge 2\) either:

- split into multiple spatially separated \(n_{\mathrm{exc}}=1\) cores
  (multi-emitter regime), or
- dynamically relax to \(n_{\mathrm{exc}} \in \{0,1\}\)

This ceiling is **not imposed** as a rule; it is enforced dynamically by the DFT
evolution and guarded by explicit stress tests (A2).

Persistence of a single localized \(n_{\mathrm{exc}} \ge 2\) core constitutes
falsification of the Layer-1 model.

---

### 1.5 Field dynamics under continuous drive

The DFT field evolves according to:

\[
\frac{\partial \psi}{\partial t} = F_{\mathrm{DFT}}(\psi;\Omega(t))
\]

where:

- \(F_{\mathrm{DFT}}\) is the DFT evolution operator
- \(\Omega(t)\) is a stationary, continuous drive

Between topological transitions, \(n_{\mathrm{exc}}(t)\) is conserved.

Topological transitions occur only when \(\psi(x,t)\) undergoes restructuring
sufficient to change the winding number.

---

### 1.6 Excitation and emission transitions

**Excitation (0 → 1):**
- Continuous drive builds phase structure in \(\psi\)
- Completion of a \(2\pi\) winding around \(C\) yields
  \(n_{\mathrm{exc}} : 0 \rightarrow 1\)
- The build time \(\tau_{\mathrm{build}}\) emerges dynamically and depends on \(\Omega\)

**Emission / discharge (1 → 0):**
- The wound excitation relaxes and radiates
- Completion of unwinding yields
  \(n_{\mathrm{exc}} : 1 \rightarrow 0\)
- The discharge time \(\tau_{\mathrm{emit}}\) emerges dynamically

At all times:

- Fractional excitation is forbidden by topology
- Between transitions, \(n_{\mathrm{exc}}\) is strictly conserved

---

### 1.7 Origin of exclusivity and antibunching

Immediately after an emission event:

- The system occupies the ground topology \(n_{\mathrm{exc}} = 0\)
- No excitation exists to unwind
- Emission is therefore impossible until excitation rebuilds

The **recovery time**

\[
\tau_{\mathrm{recovery}} = \text{time required for } n_{\mathrm{exc}} : 0 \rightarrow 1
\]

produces intrinsic event suppression:

- \(\tau = 0^+\): emission probability = 0
- \(\tau \ll \tau_{\mathrm{recovery}}\): emission suppressed
- \(\tau \approx \tau_{\mathrm{recovery}}\): emission resumes

This mechanism produces antibunching **independent of detector behavior**.

---

### 1.8 Layer separation discipline

**Layer 1 includes:**
- Continuous DFT field dynamics
- Topological excitation computation
- Intrinsic excitation and discharge transitions

**Layer 1 explicitly excludes:**
- Photon ontology
- Measurement collapse
- Quantum-jump rules

Detection appears only in Layer 2 as an operational mapping.
Quantum master equations may appear only in Layer 3 as validation.

---

### 1.9 Falsification conditions (Layer 1)

The Layer-1 model is falsified if any occur:

- \(n_{\mathrm{exc}}\) is contour-dependent or numerically unstable
- Stable single-core configurations with \(n_{\mathrm{exc}} \ge 2\) persist
- Antibunching requires detector dead time or post-selection
- Emission occurs without an \(n_{\mathrm{exc}} : 1 \rightarrow 0\) transition
- Exclusivity cannot be traced to topological constraints

---

### 1.10 Status (ψ-derived implementation)

**Status:** ψ-derived event extraction is implemented and validated.

- The ψ-winding engine produces real topology transitions
  (\(n_{\mathrm{exc}} \in \{0,1\}\))
- Two independent event mappings are supported:
  - **W\***: winding-threshold crossing
  - **E**: radiative-power proxy \(|d\psi/dt|^2\)
- Both mappings reproduce antibunching, recovery-time scaling,
  and background degradation
- Automated checkpoint **C4W: PASS**

ψ-winding is the **canonical Layer-1 realization** used throughout this repository.

---

## 2. Layer 2: Operational detection mappings

Layer 2 defines readouts that convert state trajectories into event timestamps.

At minimum, two mappings are required and must agree qualitatively.
Mappings do **not** introduce dynamics; they only expose events.

---

## 3. Layer 3 (optional): Effective quantum-optics bridge

Layer 3 may extract effective rates from Layer 1/2 and compare them to
quantum-optical formalisms (e.g., master equations).

This layer is **validation-only** and does not supply the mechanism.

---

## 4. Event statistics

### g² estimator

A single canonical estimator is defined for \(g^{(2)}(\tau)\), including
normalization, binning, and confidence handling.

### Additional diagnostics (optional)

- waiting-time distribution \(w(\tau)\)
- Fano factor over fixed windows