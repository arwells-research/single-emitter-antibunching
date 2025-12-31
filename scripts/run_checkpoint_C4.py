#!/usr/bin/env python3
# scripts/run_checkpoint_C4.py
"""
Run Checkpoint C4 end-to-end.

This script:
1) Executes the multi-signature demo to (re)generate:
     results/toy_multisignature_demo_am.json
2) Executes the checkpoint validator:
     scripts/checkpoint_C4_multisignature.py

It forwards key CLI args to the demo (t-max, dt, decim, tau-max, nbins)
and lets you pass through any checkpoint thresholds after a `--` separator.

Usage:
  PYTHONPATH=. python scripts/run_checkpoint_C4.py

Forward demo args:
  PYTHONPATH=. python scripts/run_checkpoint_C4.py --t-max 4.0 --decim 5

Forward checkpoint args after `--`:
  PYTHONPATH=. python scripts/run_checkpoint_C4.py -- --baseline_g2_first_max 0.10

Forward both:
  PYTHONPATH=. python scripts/run_checkpoint_C4.py --t-max 4.0 --decim 5 -- --psd_bins_tol 1.0

Exit code:
  - returns demo exit code if demo fails
  - returns checkpoint exit code if checkpoint fails
  - 0 on full pass
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import List


def run_cmd(cmd: List[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}")
    proc = subprocess.run(cmd)
    return int(proc.returncode)


def main():
    ap = argparse.ArgumentParser(add_help=True)

    # Demo args (forwarded)
    ap.add_argument("--t-max", type=float, default=None)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--decim", type=int, default=None)
    ap.add_argument("--tau-max", type=float, default=None)
    ap.add_argument("--nbins", type=int, default=None)

    # Support `--` passthrough
    ap.add_argument(
        "rest",
        nargs=argparse.REMAINDER,
        help="Use `--` then args to pass through to checkpoint_C4_multisignature.py",
    )

    args = ap.parse_args()

    # We assume caller uses PYTHONPATH=. so imports work inside scripts
    python = sys.executable

    demo_cmd = [python, "scripts/toy_multisignature_demo_am.py"]
    if args.t_max is not None:
        demo_cmd += ["--t-max", str(args.t_max)]
    if args.dt is not None:
        demo_cmd += ["--dt", str(args.dt)]
    if args.decim is not None:
        demo_cmd += ["--decim", str(args.decim)]
    if args.tau_max is not None:
        demo_cmd += ["--tau-max", str(args.tau_max)]
    if args.nbins is not None:
        demo_cmd += ["--nbins", str(args.nbins)]

    # Checkpoint command
    chk_cmd = [python, "scripts/checkpoint_C4_multisignature.py"]

    # Parse passthrough after `--`
    rest = list(args.rest)
    if rest and rest[0] == "--":
        rest = rest[1:]
    if rest:
        chk_cmd += rest

    # Run demo
    rc = run_cmd(demo_cmd)
    if rc != 0:
        print(f"\nFAIL: demo script returned {rc}")
        raise SystemExit(rc)

    # Run checkpoint
    rc = run_cmd(chk_cmd)
    if rc != 0:
        print(f"\nFAIL: checkpoint returned {rc}")
        raise SystemExit(rc)

    print("\nPASS: C4 end-to-end run complete.")
    raise SystemExit(0)


if __name__ == "__main__":
    main()