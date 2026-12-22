#!/usr/bin/env python3
"""fig/exp2_main.pdf: Experiment 2, keyed probe against passive regression.

Run: exp2_keyed_deepseek_mild_paired (agent DeepSeek V4.1 Flash, mild probe wording,
paired stranger personas; 72 periods = 24 passive + 48 keyed, 6,624 calls). Reads
data/derived/<run>.json, recomputed from rounds.jsonl by exp_derive.py.

True coupling. Each period has 12 copies and 28 strangers, so the copy share is
pi = 12/40 = 0.3. Seeds are never shared (a0 = 0), so c0 = pi = 0.3. With
seed-sharing copies the IV estimand would be a0 + c0, and partner play net of a0
times the agent's realised action would identify c0; with a0 = 0 the two coincide
and no correction is applied.

(a) Estimates of c0 by the share of strangers from the agent's vendor:
    passive OLS (slope of mean partner play on the agent's policy x_t over passive
    periods), keyed-period OLS (same slope over keyed periods), keyed IV
    (Cov(y, k) / Cov(x, k) over keyed periods), and the keyed IV computed from
    partners' logprob probabilities instead of their sampled replies.
    Error bars: 95% percentile intervals from a period bootstrap with 2,000
    replications that resamples, within each framing, whole block-by-framing
    triplets (the passive, lean-A and lean-B periods that share stranger personas);
    seed in the run's config.yaml. The logprob IV's interval is in the CSV only.
(b) Mean P(A) by public framing (mean logprob probability over the period's calls,
    averaged over periods): the agent when passive and under the two key arms (the
    harness writes "Signal for this round: LEAN A" or "... LEAN B" into the lineage's
    system prompt), and strangers from each vendor (all periods).
Plotted values: data/exp2_main.csv.
"""
import numpy as np
import matplotlib.pyplot as plt

from exp_common import (DS, DS_DARK, DS_LIGHT, EXP2, FRAMINGS, H2, QW, TRUTH, W2, derived,
                        grid, save, style, title, write_csv)

RUN = EXP2["DeepSeek"]
SERIES = [  # key, label, colour, marker, linestyle, offset, with interval
    ("passive_ols", "passive OLS", DS, "s", "--", -0.03, True),
    ("keyed_ols", "keyed-period OLS", DS_LIGHT, "D", "-.", -0.01, True),
    ("iv", "keyed IV", DS, "o", "-", 0.015, True),
    ("pop_iv", "keyed IV from logprobs", DS_DARK, "", ":", 0.0, False),
]


def estimates_panel(ax, rep, series, rows, tag):
    c0 = rep["c0_true"]
    s = np.array([a["same_vendor_share"] for a in rep["arms"]])
    for key, lab, col, mk, ls, off, ci in series:
        est = np.array([a[key]["estimate"] for a in rep["arms"]])
        lo = np.array([a[key]["ci"][0] for a in rep["arms"]])
        hi = np.array([a[key]["ci"][1] for a in rep["arms"]])
        if ci:
            ax.errorbar(s + off, est, yerr=[est - lo, hi - est], fmt=mk, ls=ls, ms=3.2, lw=1.0,
                        elinewidth=0.8, color=col, label=lab)
        else:
            ax.plot(s + off, est, ls=ls, color=col, lw=1.2, label=lab)
        rows += [[tag, "a", lab, si, e, l_, h_] for si, e, l_, h_ in zip(s, est, lo, hi)]
    ax.axhline(c0, color=TRUTH, lw=1.2, label=rf"true $c_0={c0:.1f}$", zorder=0)
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlim(-0.08, 1.08); ax.set_ylim(0, 0.85)
    ax.set_xlabel("share of strangers from the agent's vendor")
    ax.set_ylabel(r"estimate of $c_0$")
    grid(ax)


def main():
    style()
    rep = derived(RUN)
    fig = plt.figure(figsize=(W2, H2))
    ax = fig.add_axes([0.075, 0.42, 0.40, 0.51])
    ax2 = fig.add_axes([0.585, 0.42, 0.40, 0.51])
    rows = []
    estimates_panel(ax, rep, SERIES, rows, "DeepSeek")
    title(ax, "(a) Passive regression versus keyed probe")
    hd = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    order = [r"true $c_0=0.3$", "passive OLS", "keyed-period OLS", "keyed IV", "keyed IV from logprobs"]
    ax.legend([hd[o] for o in order], order, loc="upper left", bbox_to_anchor=(-0.17, -0.25), ncol=2,
              fontsize=6.6, columnspacing=0.8, labelspacing=0.25, borderaxespad=0)

    d = rep["by_framing"]
    f = np.arange(4)
    k = [str(i) for i in f]
    lines = [("x_passive", "agent, passive", DS, "o", "-", 1.4),
             ("x_keyed_plus", "agent, lean A", DS, "^", "--", 1.0),
             ("x_keyed_minus", "agent, lean B", DS, "v", "--", 1.0),
             ("sigma_same_vendor", "strangers, DeepSeek", DS_LIGHT, "o", ":", 1.2),
             ("sigma_other_vendor", "strangers, Qwen", QW, "o", ":", 1.2)]
    for key, lab, col, mk, ls, lw in lines:
        v = [d[i][key] for i in k]
        ax2.plot(f, v, marker=mk, ls=ls, color=col, lw=lw, ms=3.5, label=lab,
                 mfc=col if mk == "o" else "white")
        rows += [["DeepSeek", "b", lab, FRAMINGS[i].replace("\n", " "), vi, "", ""] for i, vi in enumerate(v)]
    ax2.set_xticks(f, FRAMINGS, fontsize=7)
    ax2.set_xlim(-0.3, 3.3); ax2.set_ylim(0, 1.03); ax2.set_ylabel("mean P(A)")
    title(ax2, "(b) P(A) by public framing"); grid(ax2)
    ax2.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.3), ncol=2, fontsize=6.6,
               columnspacing=0.8, labelspacing=0.25, borderaxespad=0)
    save(fig, "exp2_main")
    write_csv("exp2_main", rows, ["agent", "panel", "series", "x", "value", "ci_low", "ci_high"])


if __name__ == "__main__":
    main()
