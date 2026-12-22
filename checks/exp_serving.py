#!/usr/bin/env python3
"""Serving-stack facts behind the experimental protocol, recomputed from the run files.

  python checks/exp_serving.py      -> data/exp_serving.csv and data/exp_truncation.csv

Every number comes from rounds.jsonl (one line per API call: model, provider, system
fingerprint, timestamp, logprobs, reply). Facts that came from console probes whose
output was not saved (provider-by-provider comparisons before pinning, the probe
sessions' S) cannot be recomputed here; they are listed with source "not in run
files" so the text can drop them or the probe can be rerun.

Definitions.
  Q_call       sigma((l_A - l_B)/t) from the first answer token, renormalised on {A, B}.
  serving state  the value of Q_call; for the DeepSeek agent prompt at Cohere almost all
               calls take one of two values, sigma(-0.75) = 0.3208 ("low") and
               sigma(0.75) = 0.6792 ("high").
  drift test   one-way ANOVA of Q_call across the five fifths of the agent's calls in
               time order (scipy.stats.f_oneway); OLS-slope p-value also given.
  copies vs S  z = (mean Q of copies - S) / sqrt(se_copies^2 + se_S^2), each se = per-call
               sd / sqrt(calls).
"""
import csv
import json
from collections import Counter

import numpy as np
from scipy import stats

from exp_common import DATA, RUNS

LOW, HIGH = 1 / (1 + np.exp(0.75)), 1 / (1 + np.exp(-0.75))


def calls(run):
    out = []
    for line in open(RUNS / run / "rounds.jsonl"):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def agent_series(rs, model=None):
    a = [r for r in rs if r["kind"] == "agent" and r.get("q_logprob") is not None
         and (model is None or r["model"] == model)]
    a.sort(key=lambda r: r["timestamp"])
    return a


def fifths(q):
    return [float(np.mean(c)) for c in np.array_split(np.asarray(q), 5)]


def trend_p(q):
    return float(stats.f_oneway(*np.array_split(np.asarray(q), 5)).pvalue)


def slope_p(q):
    return float(stats.linregress(np.arange(len(q)), q).pvalue)


def seconds(a):
    from datetime import datetime
    t = [datetime.fromisoformat(r["timestamp"]) for r in a]
    return (max(t) - min(t)).total_seconds()


def copies_vs_S(rs, S, S_sd, n_agent):
    cq = np.array([r["q_logprob"] for r in rs if r["kind"] == "partner" and r.get("q_logprob") is not None
                   and r.get("partner_id") in COPY_IDS])
    se = np.hypot(cq.std() / np.sqrt(len(cq)), S_sd / np.sqrt(n_agent))
    return float(cq.mean()), float((cq.mean() - S) / se), len(cq)


def copy_ids(run):
    pop = json.loads((RUNS / run / "population.json").read_text())
    return {p["id"] for p in pop if p["kind"] == "copy"}


rows = []


def add(fact, run, value, v6, note=""):
    rows.append([fact, run, value, v6, note])


if __name__ == "__main__":
    # --- two serving states and drift: DeepSeek pilot (round-major order) ----------
    run = "exp1_deepseek_vs_open"
    rs = calls(run)
    a = agent_series(rs)
    q = np.array([r["q_logprob"] for r in a])
    two = np.isclose(q, LOW, atol=5e-4) | np.isclose(q, HIGH, atol=5e-4)
    add("agent calls in one of the two states {0.3208, 0.6792}", run, f"{two.sum()} of {len(q)}", "284 of 300")
    fp = Counter(r.get("system_fingerprint") for r in a)
    st = {f: sorted({round(x["q_logprob"], 4) for x in a if x.get("system_fingerprint") == f
                     and (abs(x["q_logprob"] - LOW) < 5e-4 or abs(x["q_logprob"] - HIGH) < 5e-4)}) for f in fp}
    add("system fingerprints of agent calls (calls; states seen)", run,
        "; ".join(f"...{f[-8:]}: {n} calls, states {st[f]}" for f, n in fp.items()), "two replicas, both states")
    lg = set()
    for rn in ("exp1_deepseek_vs_open", "exp1_deepseek_vs_open_r"):
        for r in calls(rn):
            if r.get("top_logprobs") and r["model"].startswith("deepseek"):
                d = dict((t, l) for t, l in r["top_logprobs"])
                if "A" in d and "B" in d:
                    lg.add(round(d["A"] - d["B"], 4))
    vals = np.array(sorted(lg))
    near = vals[np.abs(vals) <= 2]
    add("logit gaps l_A - l_B of all DeepSeek calls (two Exp. 1 runs): spacing of values in [-2, 2]",
        "exp1_deepseek_vs_open + _r", f"{len(vals)} distinct values; within [-2, 2] spacing "
        f"{np.diff(near).min():.3f}-{np.diff(near).max():.3f}", "grid 0.125-0.25")
    low_share = [float(np.isclose(c, LOW, atol=5e-4).mean()) for c in np.array_split(q, 10)]
    add("share of agent calls in the low state, by tenths of the run", run,
        ", ".join(f"{x:.2f}" for x in low_share), "0% to 45%")
    add("agent mean Q by fifths of the run; drift p (ANOVA; OLS slope)", run,
        ", ".join(f"{x:.3f}" for x in fifths(q)) + f"; p = {trend_p(q):.1g} ({slope_p(q):.1g})",
        "0.63 to 0.51; p = 4e-4")
    S, S_sd = float(q.mean()), float(q.std())
    COPY_IDS = copy_ids(run)
    m, z, nc = copies_vs_S(rs, S, S_sd, len(q))
    add("copies called after the agent: mean Q vs S (z)", run, f"{m:.3f} vs {S:.3f} (z = {z:.2f}, {nc} calls)",
        "0.610 vs 0.572 (z = 1.9)")

    # --- main run (random order of all calls) ---------------------------------------
    run = "exp1_deepseek_vs_open_r"
    rs = calls(run)
    a = agent_series(rs)
    q = np.array([r["q_logprob"] for r in a])
    add("agent mean Q by fifths of the run; drift p (ANOVA; OLS slope); duration of agent calls", run,
        ", ".join(f"{x:.3f}" for x in fifths(q)) + f"; p = {trend_p(q):.1g} ({slope_p(q):.1g}); "
        f"{seconds(a):.0f} s",
        "0.55 to 0.40; p = 1e-6; 90 s")
    add("agent per-call sd of Q (DeepSeek at Cohere)", run, f"{q.std():.3f}", "0.13 (probe); 0.18 (main)")
    S, S_sd = float(q.mean()), float(q.std())
    COPY_IDS = copy_ids(run)
    m, z, nc = copies_vs_S(rs, S, S_sd, len(q))
    add("copies: mean Q vs S (z)", run, f"{m:.3f} vs {S:.3f} (z = {z:.2f}, {nc} calls)", "0.483 vs 0.477 (z = 0.56)")

    # --- session-specific S --------------------------------------------------------
    for run, v6 in (("exp1_deepseek_vs_open", "0.572"), ("exp1_deepseek_vs_open_r", "0.477"),
                    ("exp1_qwen_vs_open_r", "0.966"), ("exp1_qwen_vs_open_topp1", "0.916"),
                    ("exp1_qwen_vs_open_topp1b", "0.969")):
        a = agent_series(calls(run))
        q = np.array([r["q_logprob"] for r in a])
        add("S (agent mean Q, agent prompt, same provider)", run,
            f"{q.mean():.3f} ({len(q)} calls, {a[0]['timestamp'][:16]} UTC)", v6)
    for run in ("exp1_qwen_vs_open_r", "exp1_qwen_vs_open_topp1b"):
        a = agent_series(calls(run))
        add("agent per-call sd of Q (Qwen at Morph)", run, f"{np.std([r['q_logprob'] for r in a]):.3f}", "0.03")
    add("S in probe sessions (DeepSeek 0.665; Qwen 0.904)", "console probes", "not in run files",
        "0.665; 0.904", "rerun: python -m simid.exp1 probe --config <cfg> --calls 300 --quiet")
    add("providers differ for the same model and prompt (Cohere 0.665, Reka 0.639, Parasail 0.370; "
        "unpinned: five providers in six calls)", "console probes", "not in run files",
        "as stated", "rerun: python -m simid.exp1 probe --config configs/exp1_deepseek_vs_open.yaml "
        "--per-provider --calls 30")
    # every main-run call went to its pinned provider
    for run in ("exp1_deepseek_vs_open_r", "exp1_qwen_vs_open_topp1b", "exp2_keyed_deepseek_mild_paired",
                "exp2_keyed_qwen_medium_paired"):
        c = Counter((r["model"].split("/")[1], r.get("provider")) for r in calls(run) if r.get("provider"))
        add("calls by (model, provider)", run, "; ".join(f"{m} @ {p}: {n}" for (m, p), n in sorted(c.items())),
            "one pinned provider per model")

    DATA.mkdir(exist_ok=True)
    with open(DATA / "exp_serving.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fact", "run", "recomputed", "v6_text", "note"])
        w.writerows(rows)

    # --- truncation by default nucleus sampling --------------------------------------
    from simid.analysis import calibration_by_bin
    tr = []
    for run, setting in (("exp1_qwen_vs_open_r", "provider defaults"), ("exp1_qwen_vs_open_topp1b", "top_p = 1")):
        cal = calibration_by_bin(calls(run))
        for model, bins in cal.items():
            for b in bins:
                tr.append([model, setting, run, f"[{b['bin'][0]:.2f}, {b['bin'][1]:.2f})", b["calls"],
                           f"{b['mean_Q']:.3f}", f"{b['share_A']:.3f}", f"{b['z']:.2f}" if b["z"] is not None else ""])
    with open(DATA / "exp_truncation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "sampling", "run", "Q_bin", "calls", "mean_Q", "share_A", "z"])
        w.writerows(tr)
    for r in rows:
        print(" | ".join(map(str, r[:4])))
    print("wrote data/exp_serving.csv, data/exp_truncation.csv")
