#!/usr/bin/env python3
# scripts/detection_sanity_checks.py
"""
Sanity checks for Layer-2 detection mappings A and B.

This script verifies that:
- Mapping A detects the 1->0 discharge transition (with debounce)
- Mapping B detects an upward threshold crossing while n_exc==1
- Dead time behaves as expected (optional)

Usage:
  PYTHONPATH=. python scripts/detection_sanity_checks.py
"""

import json
import os

import numpy as np

from src.detection import (
    DebounceConfig,
    detect_events_mapping_A,
    detect_events_mapping_B,
    make_synthetic_trace_single_pulse,
)


def main():
    os.makedirs("results", exist_ok=True)

    t, n_exc, p_rad = make_synthetic_trace_single_pulse(
        T=0.05, dt=1e-4, pulse_t0=0.02, pulse_width=0.002, pulse_amp=1.0
    )

    # Mapping A: should detect discharge near 0.02s
    evA = detect_events_mapping_A(
        t, n_exc, debounce=DebounceConfig(hold_samples=3, min_sep_s=0.0)
    )

    # Mapping B: threshold at 0.5 should be crossed on rising edge
    evB = detect_events_mapping_B(
        t,
        n_exc,
        p_rad,
        threshold=0.5,
        debounce=DebounceConfig(hold_samples=3, min_sep_s=0.0),
        require_excited=True,
    )

    out = {
        "evA_count": int(len(evA)),
        "evA_first": float(evA[0]) if len(evA) else None,
        "evB_count": int(len(evB)),
        "evB_first": float(evB[0]) if len(evB) else None,
    }

    print("=== detection sanity ===")
    print(f"Mapping A: n={out['evA_count']} first={out['evA_first']}")
    print(f"Mapping B: n={out['evB_count']} first={out['evB_first']}")

    # Loose assertions: each should find exactly one event
    if len(evA) != 1:
        raise SystemExit(f"Expected 1 event for mapping A, got {len(evA)}")
    if len(evB) != 1:
        raise SystemExit(f"Expected 1 event for mapping B, got {len(evB)}")

    # Dead-time check: duplicate pulses should be suppressed
    # Create a two-pulse trace quickly by stacking pulses into p_rad and toggling n_exc windows.
    t2 = t
    n2 = np.copy(n_exc)
    p2 = np.copy(p_rad)
    # add second pulse at 0.022 (close)
    _, n_b, p_b = make_synthetic_trace_single_pulse(
        T=0.05, dt=1e-4, pulse_t0=0.022, pulse_width=0.002, pulse_amp=1.0
    )
    # union excitation windows
    n2 = np.maximum(n2, n_b)
    p2 = p2 + p_b

    evB_no_dt = detect_events_mapping_B(
        t2,
        n2,
        p2,
        threshold=0.5,
        debounce=DebounceConfig(hold_samples=3, min_sep_s=0.0),
        require_excited=True,
    )
    evB_dt = detect_events_mapping_B(
        t2,
        n2,
        p2,
        threshold=0.5,
        debounce=DebounceConfig(hold_samples=3, min_sep_s=0.005),  # 5ms dead time
        require_excited=True,
    )

    out["evB_two_pulse_no_deadtime"] = int(len(evB_no_dt))
    out["evB_two_pulse_deadtime"] = int(len(evB_dt))

    print(f"Mapping B two-pulse no dead time: {len(evB_no_dt)} events")
    print(f"Mapping B two-pulse with dead time: {len(evB_dt)} events")

    # With dead time > pulse spacing, should collapse to 1 event
    if len(evB_dt) != 1:
        raise SystemExit("Dead-time suppression sanity check failed.")

    path = "results/detection_sanity_checks.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote: {path}")
    print("PASS: detection mapping sanity checks")
    raise SystemExit(0)


if __name__ == "__main__":
    main()