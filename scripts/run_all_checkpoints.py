#!/usr/bin/env python3
"""
run_all_checkpoints.py

Single command to run the canonical project checkpoints.

Design:
- No arguments needed; just run from repo root with PYTHONPATH=.
- Runs Phase-1 checkpoints (C4, C4W) and promoted Phase-2 checkpoint (C5).
- Fails fast (default) but still writes a small summary JSON for debugging.

Usage:
  PYTHONPATH=. python scripts/run_all_checkpoints.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional


@dataclass
class Step:
    name: str
    cmd: List[str]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_step(step: Step) -> Dict[str, object]:
    """
    Run a step as a subprocess, capturing output.

    Returns a dict with status, returncode, stdout/stderr (truncated), and cmd.
    """
    proc = subprocess.run(
        step.cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
        env=os.environ.copy(),
    )

    # Keep logs small but useful
    def _tail(s: str, max_chars: int = 4000) -> str:
        s = s or ""
        if len(s) <= max_chars:
            return s
        return s[-max_chars:]

    ok = (proc.returncode == 0)
    return {
        "name": step.name,
        "ok": ok,
        "returncode": int(proc.returncode),
        "cmd": list(step.cmd),
        "stdout_tail": _tail(proc.stdout),
        "stderr_tail": _tail(proc.stderr),
    }


def main(argv: Optional[List[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    # No CLI surface for now; keep it dead simple and deterministic.
    if argv:
        print("run_all_checkpoints.py takes no arguments.", file=sys.stderr)
        return 2

    # Canonical checkpoints (promoted to scripts/)
    steps = [
        Step(
            name="C4 (scheduled-event multisignature)",
            cmd=[sys.executable, "scripts/run_checkpoint_C4.py"],
        ),
        Step(
            name="C4W (psi-winding multisignature)",
            cmd=[sys.executable, "scripts/checkpoint_C4W_psiwinding.py"],
        ),
        Step(
            name="C5 (spectrum: AM + psi-derived)",
            cmd=[sys.executable, "scripts/run_checkpoint_C5.py"],
        ),
    ]

    print("=== Running all checkpoints (C4, C4W, C5) ===")
    print("Tip: run from repo root as: PYTHONPATH=. python scripts/run_all_checkpoints.py")
    print()

    results: List[Dict[str, object]] = []
    overall_ok = True

    for step in steps:
        print(f"--- {step.name} ---")
        res = _run_step(step)
        results.append(res)

        if res["ok"]:
            print("PASS")
        else:
            overall_ok = False
            print("FAIL")
            # Print helpful tails immediately
            if res.get("stdout_tail"):
                print("\n[stdout tail]\n" + str(res["stdout_tail"]))
            if res.get("stderr_tail"):
                print("\n[stderr tail]\n" + str(res["stderr_tail"]))
            print()

            # Fail fast: stop at first failure (keeps signal high)
            break

        print()

    report = {
        "checkpoint": "ALL",
        "timestamp": _utc_now_iso(),
        "status": "PASS" if overall_ok else "FAIL",
        "steps": results,
    }

    # Write report near other artifacts (but keep it in repo tree)
    out_path = os.path.join("results", "all_checkpoints_report.json")
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=False)
        print(f"Summary report written to: {os.path.abspath(out_path)}")
    except Exception as e:
        print(f"Warning: could not write summary report: {e}", file=sys.stderr)

    print(f"Overall status: {'PASS' if overall_ok else 'FAIL'}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())