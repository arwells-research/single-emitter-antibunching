#!/usr/bin/env python3
"""
Phase-2 runner: C5 Spectrum checkpoint.

This script is intentionally thin. It:
- Runs the AM spectrum harness (deterministic control)
- Runs the ψ-winding spectrum harness (DFT-grounded path)
- Collects pass/fail status
- Writes a single checkpoint report

Phase-1 codepaths must not be modified by this script.
"""

import json
import sys
from pathlib import Path
from datetime import datetime, timezone

# Local imports (Phase-2 only)
from scripts.checkpoint_C5_spectrum import run_c5_spectrum_checkpoint


def main():
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "phase2" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase-2 C5: Spectrum checkpoint ===")

    report = {
        "checkpoint": "C5",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "UNKNOWN",
        "subchecks": {},
    }

    try:
        results = run_c5_spectrum_checkpoint(results_dir)

        report["subchecks"] = results
        all_pass = all(v.get("pass", False) for v in results.values())
        report["status"] = "PASS" if all_pass else "FAIL"

    except Exception as e:
        report["status"] = "ERROR"
        report["error"] = str(e)
        print("ERROR during C5 execution:", e)

    out_path = results_dir / "c5_checkpoint_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"C5 checkpoint status: {report['status']}")
    print(f"Report written to: {out_path}")

    if report["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()