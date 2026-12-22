#!/usr/bin/env python3
"""Run every numerical check and rebuild every figure of both papers.

  python run_all.py            (from the repository root; about a minute)

Prints one line per script with its last line of output. Figures are written to fig/,
plotted values and recomputed numbers to checks/data/. No API access is needed.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    # theory: numerical examples and checks
    "checks/test_concentration.py", "checks/jacobi_endpoint.py", "checks/endpoint.py",
    "checks/trate.py", "checks/longrun.py", "checks/continuum.py", "checks/smallnoise.py",
    "checks/finite_lineages.py", "checks/hetero.py", "checks/check_types.py",
    "checks/check_kpos.py", "checks/kunif.py", "checks/probing.py", "checks/selfplay.py",
    # Figure 1 (fig_frontier.py first: it writes checks/frontier.csv)
    "checks/fig_frontier.py", "checks/fig_mechanism.py", "checks/short/fig_mechanism.py",
    # experiments (working paper, Section 8)
    "checks/exp_all.py",
]

failed = []
for s in SCRIPTS:
    t = time.time()
    r = subprocess.run([sys.executable, s], cwd=ROOT, capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or [""])[-1][:90]
    print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} {s:38s} {time.time() - t:5.1f}s  {last}")
    if r.returncode:
        failed.append(s)
        print(r.stderr[-2000:])
sys.exit(1 if failed else 0)
