#!/usr/bin/env python3
"""Recompute every experiment quantity used by the figures and the text from the raw
run files, and check it against the report each run wrote when it was analysed.

  python checks/exp_derive.py

For each main run this
  1. copies the run directory to a temporary folder and runs the package's own
     analysis on it (simid.analysis.analyze for Experiment 1, simid.analysis2.analyze
     for Experiment 2) from rounds.jsonl, so the run directory is never modified;
  2. compares every number in the recomputed report with the stored report.json
     (largest absolute difference written to data/derived/verification.csv);
  3. writes data/derived/<run>.json (the recomputed report) and, for Experiment 1,
     data/derived/<run>_strangers.csv (one row per stranger: its family, model,
     configuration and type Q), and for Experiment 2 data/derived/<run>_periods.csv
     (one row per period) and data/derived/<run>_bootstrap.json (bootstrap draws
     used in the text, see below).

Types. A stranger's type Q is the mean per-call logprob probability of A over all
calls that share its configuration (model, system prompt, temperature; provider
and sampling settings are fixed per model within a run). Strangers with the same
configuration are behavioural clones of each other and get the same Q.

Bootstrap (Experiment 2). The analysis resamples, within each framing, whole
block-by-framing triplets (the passive, LEAN A and LEAN B periods that share
stranger personas), 2,000 replications, seed from the run's config.yaml;
intervals are 2.5% and 97.5% percentiles. The same index matrix is used here
for the quantities the analysis does not report (difference of passive slopes
between arms; first-stage gaps by framing).
"""
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from exp_common import DERIVED, EXP1, EXP2, RUNS, family_of


def numeric_leaves(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from numeric_leaves(v, f"{prefix}/{k}")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from numeric_leaves(v, f"{prefix}[{i}]")
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield prefix, float(d)


def compare(new, old):
    a, b = dict(numeric_leaves(new)), dict(numeric_leaves(old))
    common = [k for k in a if k in b and np.isfinite(a[k]) and np.isfinite(b[k])]
    diffs = [(abs(a[k] - b[k]), k) for k in common]
    worst = max(diffs) if diffs else (0.0, "")
    return len(common), worst[0], worst[1], len(set(b) - set(a))


def analysed_copy(run, analyze):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / run
        shutil.copytree(RUNS / run, d)
        out = analyze(d, make_figures=False)
        return json.loads(json.dumps(out, default=float))


def exp1(run, rows_ver):
    from simid.analysis import analyze, build_truth, load_rounds
    from simid.population import Config, load_population
    rep = analysed_copy(run, analyze)
    rows_ver.append((run, *compare(rep, json.loads((RUNS / run / "report.json").read_text()))))
    (DERIVED / f"{run}.json").write_text(json.dumps(rep, indent=1))
    cfg = Config.load(RUNS / run / "config.yaml")
    partners = load_population(RUNS / run / "population.json")
    rounds, _ = load_rounds(RUNS / run)
    tr = build_truth(cfg, partners, rounds)
    with open(DERIVED / f"{run}_strangers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "vendor", "family", "population_group", "model", "temperature",
                    "config_key", "Q", "calls_in_config", "Q_own_calls", "own_calls"])
        for p in partners:
            if p.kind == "copy":
                continue
            v, fam = family_of(p.group, p.model)
            own = tr["per_q"][p.id]
            w.writerow([p.id, v, fam, p.group, p.model, p.temperature, p.config_key,
                        f"{tr['Q_true'][p.id]:.10f}", len(tr["cfg_q"][p.config_key]),
                        f"{np.mean(own):.10f}", len(own)])
    # copies (for the copies-versus-S check)
    cq = [q for p in partners if p.kind == "copy" for q in tr["per_q"][p.id]]
    rep_extra = {"S": tr["S"], "S_sd": tr["S_sd"], "n_agent": tr["n_agent"],
                 "agent_share_A": tr["agent_freq"], "copy_q_mean": float(np.mean(cq)),
                 "copy_q_sd": float(np.std(cq)), "copy_calls": len(cq)}
    (DERIVED / f"{run}_extra.json").write_text(json.dumps(rep_extra, indent=1))


def exp2(run, rows_ver):
    from simid import analysis2 as A2
    from simid.exp2 import Exp2Config
    rep = analysed_copy(run, A2.analyze)
    rows_ver.append((run, *compare(rep, json.loads((RUNS / run / "report.json").read_text()))))
    (DERIVED / f"{run}.json").write_text(json.dumps(rep, indent=1))

    cfg = Exp2Config.load(RUNS / run / "config.yaml")
    prereg = json.loads((RUNS / run / "prereg.json").read_text())
    plan, recs, _ = A2.load(RUNS / run)
    rows = A2.period_table(cfg, plan, recs)
    with open(DERIVED / f"{run}_periods.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "block", "framing", "k", "x_agent_mean_Q", "copies_mean_Q",
                    "same_vendor_strangers_mean_Q", "other_vendor_strangers_mean_Q"])
        for r in rows:
            w.writerow([r["t"], r["block"], r["framing"], r["k"], f"{r['agent_q'].mean():.6f}",
                        f"{r['copy_q'].mean():.6f}", f"{r['sv_q'].mean():.6f}", f"{r['ov_q'].mean():.6f}"])

    # Same bootstrap index matrix as simid.analysis2.analyze (paired design).
    B = int(prereg["analysis"]["bootstrap"])
    rng = np.random.default_rng(cfg.seed)
    k = np.array([r["k"] for r in rows], float)
    fr = np.array([r["framing"] for r in rows])
    blk = np.array([r["block"] for r in rows])
    unit = blk * 100 + fr
    order = np.lexsort((k, unit))
    bu = A2._boot_index_units(unit[order], fr[order], B, rng)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    bidx = order[bu][:, inv]
    x = np.array([r["agent_q"].mean() for r in rows])
    n_c, n_s = cfg.copies_per_period, cfg.strangers_per_period
    P0 = k == 0

    x_lin = np.array([np.r_[r["agent_q"], r["copy_q"]].mean() for r in rows])
    P1 = k != 0

    def estimator(share, name):
        """Point estimate and bootstrap draws for one arm, as in simid.analysis2."""
        y, wq, _, _ = A2.arm_arrays(rows, n_s, share, n_c)
        yy, xx = (wq, x_lin) if name.startswith("pop_") else (y, x)
        mask = P0 if name.endswith("passive_ols") else P1
        mb = mask[bidx]
        yb, xb = yy[bidx][mb].reshape(B, -1), xx[bidx][mb].reshape(B, -1)
        if name.endswith("iv"):
            kb = k[bidx][mb].reshape(B, -1)
            return A2._iv(yy[mask], xx[mask], k[mask]), A2._iv(yb, xb, kb)
        return A2._slope(yy[mask], xx[mask]), A2._slope(yb, xb)

    contrast = {}
    for name in ("pop_iv", "pop_passive_ols", "iv", "passive_ols"):
        v0, b0 = estimator(0.0, name)
        v1, b1 = estimator(1.0, name)
        d = b1 - b0
        contrast[name] = {"s0": float(v0), "s1": float(v1), "s1_minus_s0": float(v1 - v0),
                          "ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
    gaps = {}
    for f in range(4):
        sel_p = (fr == f) & (k == 1)
        sel_m = (fr == f) & (k == -1)
        est = x[sel_p].mean() - x[sel_m].mean()
        xb, kb, fb = x[bidx], k[bidx], fr[bidx]
        bp = np.nanmean(np.where((fb == f) & (kb == 1), xb, np.nan), axis=1)
        bm = np.nanmean(np.where((fb == f) & (kb == -1), xb, np.nan), axis=1)
        d = bp - bm
        gaps[f] = {"estimate": float(est), "ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                   "periods_plus": int(sel_p.sum()), "periods_minus": int(sel_m.sum())}
    extra = {"replications": B, "seed": cfg.seed,
             "note": "pop_* use partners' logprob Q and the lineage's pooled Q; others realised actions",
             "contrast_s1_minus_s0": contrast,
             "first_stage_gap_by_framing": gaps}
    (DERIVED / f"{run}_bootstrap.json").write_text(json.dumps(extra, indent=1))


if __name__ == "__main__":
    DERIVED.mkdir(parents=True, exist_ok=True)
    ver = []
    for run in EXP1.values():
        exp1(run, ver)
    for run in EXP2.values():
        exp2(run, ver)
    with open(DERIVED / "verification.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "numbers_compared", "max_abs_difference", "where", "stored_only"])
        for r in ver:
            w.writerow([r[0], r[1], f"{r[2]:.3g}", r[3], r[4]])
    for r in ver:
        print(f"{r[0]}: {r[1]} numbers recomputed from rounds.jsonl, max |diff| vs stored report "
              f"{r[2]:.2g} ({r[3] or '-'})")
