#!/usr/bin/env python3
"""Rebuild every experiment figure, data file and number from the run files.

  python checks/exp_all.py        (from the paper folder; about 10 seconds)
"""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ("exp_derive", "fig_exp1_main", "fig_exp1_rates", "fig_exp2_main", "fig_rep_exp1",
               "fig_rep_exp2", "exp_serving", "exp_numbers"):
    print(f"== {script}")
    runpy.run_path(str(HERE / f"{script}.py"), run_name="__main__")
