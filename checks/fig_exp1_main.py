#!/usr/bin/env python3
"""fig/exp1_main.pdf: Experiment 1, repeated matches with a known copy share.

Run: exp1_deepseek_vs_open_r (agent DeepSeek V4.1 Flash, S = 0.477; n = 500 partners,
150 copies, pi = 0.3, T_max = 8). Reads data/derived/<run>.json and
data/derived/<run>_strangers.csv written by exp_derive.py from rounds.jsonl.

(a) Estimates of the copy share by rounds per partner T.
    - true pi; sharp bound u_T computed from the measured types (Christoffel formula).
    - fixed needle and split-round estimates. Error bars: estimate +- 1.96 x the
      sample standard error (standard deviation of the n per-partner values divided
      by sqrt(n)); a normal-approximation 95% interval, no bootstrap.
      Dotted lines: each estimator's exact mean given the true types ("oracle").
      The split-round estimator is defined for even T only.
    - upper confidence bounds at level 95%: single needle (degree T), and the
      dictionary of needles (Bonferroni over its degrees).
    Points or interval ends above the axis are drawn at the edge with an arrow and
    their value.
(b) Histogram of the 350 stranger types Q by family (stacked), bins of width 0.025;
    vertical line at S.
Plotted values: data/exp1_main.csv.
"""
import csv

import numpy as np
import matplotlib.pyplot as plt

from exp_common import (EXP1, FAMILY, NEEDLE, SPLIT, UCB, TRUTH, BOUND, DERIVED, H2, W2,
                        derived, grid, save, style, title, write_csv)

RUN = EXP1["DeepSeek"]
YMAX = 1.15


def hist_panel(ax, run, agent, order, S, label_x=None):
    rows = list(csv.DictReader(open(DERIVED / f"{run}_strangers.csv")))
    bins = np.linspace(0, 1, 41)
    data, cols, hatches, labels = [], [], [], []
    for key in order:
        q = [float(r["Q"]) for r in rows if (r["vendor"], r["family"]) == key]
        lab, col, hat = FAMILY[key]
        data.append(q); cols.append(col); hatches.append(hat); labels.append(f"{lab} ({len(q)})")
    _, _, patches = ax.hist(data, bins=bins, stacked=True, color=cols, label=labels,
                            edgecolor="white", linewidth=0.3)
    for pset, hat in zip(patches, hatches):
        for p in pset:
            p.set_hatch(hat)
    ax.axvline(S, color=TRUTH, lw=1.2)
    ymax = ax.get_ylim()[1]
    x = S + 0.015 if label_x is None else label_x
    ax.text(x, ymax * 0.93, f"$S={S:.3f}$", fontsize=7.5, ha="left" if S < 0.8 else "right")
    ax.set_xlim(0, 1); ax.set_xlabel("stranger type $Q$"); ax.set_ylabel("strangers")
    grid(ax)
    counts = [np.histogram(d, bins=bins)[0] for d in data]
    return bins, counts, labels


def main():
    style()
    rep = derived(RUN)
    S = rep["S"]
    by = rep["by_T"]
    T = np.array([r["T"] for r in by])
    fig = plt.figure(figsize=(W2, H2))
    ax = fig.add_axes([0.075, 0.42, 0.405, 0.51])
    ax2 = fig.add_axes([0.585, 0.42, 0.405, 0.51])

    ax.plot(T, [r["pi"] for r in by], color=TRUTH, lw=1.3, label=r"true $b_0$")
    ax.plot(T, [r["u_T"] for r in by], color=BOUND, lw=1.3, ls="--", label=r"sharp bound $u_T$")
    out = []
    for key, lab, col, mk, off in (("needle", "fixed needle", NEEDLE, "o", -0.12),
                                   ("split", "split-round", SPLIT, "s", 0.12)):
        pts = [r for r in by if key in r]
        t = np.array([r["T"] for r in pts], float)
        est = np.array([r[key]["estimate"] for r in pts])
        se = np.array([r[key]["se_sample"] for r in pts])
        lo, hi = est - 1.96 * se, est + 1.96 * se
        ax.errorbar(t + off, est, yerr=[est - np.maximum(lo, 0), np.minimum(hi, YMAX) - est],
                    fmt=mk, ms=3.2, lw=0.8, capsize=0, color=col,
                    label=f"{lab}, 95% interval")
        ax.plot(t + off, [r[key]["oracle_mean"] for r in pts], ls=":", lw=1.0, color=col,
                label=f"{lab}, exact mean")
        for ti, l_, h_ in zip(t, lo, hi):
            if h_ > YMAX:
                ax.annotate("", xy=(ti + off, YMAX), xytext=(ti + off, YMAX - 0.07),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, mutation_scale=7))
                ax.text(ti + off - 0.2, 0.06, f"interval\n[{l_:.2f}, {h_:.2f}]", fontsize=6.3,
                        color=col, ha="right", va="bottom")
            if l_ < 0:
                ax.annotate("", xy=(ti + off, 0), xytext=(ti + off, 0.07),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, mutation_scale=7))
        for r, ti, e, s_, l_, h_ in zip(pts, t, est, se, lo, hi):
            out.append([key, int(ti), e, s_, l_, h_, r[key]["oracle_mean"], r[key]["oracle_sd"]])
    ucb1 = np.array([r["needle"]["ucb"] for r in by])
    ucbd = np.array([r["needle"]["ucb_dictionary"] for r in by])
    sel = T >= 2   # at T = 1 every estimator is trivially 1
    ax.plot(T[sel], np.minimum(ucb1[sel], YMAX), "v", mfc="white", mec=UCB, ms=4, mew=0.8, ls="none",
            label="upper confidence bound (single needle)")
    ax.plot(T[sel], ucbd[sel], "v", color=UCB, ms=4, ls="none",
            label="upper confidence bound (dictionary of needles)")
    for ti, u in zip(T, ucb1):
        if u > YMAX:
            ax.annotate("", xy=(ti, YMAX), xytext=(ti, YMAX - 0.05),
                        arrowprops=dict(arrowstyle="-|>", color=UCB, lw=0.6, mutation_scale=6))
            ax.text(ti - 0.2, YMAX - 0.01, f"{u:.2f}", fontsize=6.3, color=UCB, ha="right", va="top")
    ax.set_xlim(0.5, 8.6); ax.set_ylim(0, YMAX); ax.set_xticks(range(1, 9))
    ax.set_xlabel("rounds per partner $T$"); ax.set_ylabel("copy share")
    title(ax, "(a) Estimates and the sharp bound"); grid(ax)
    hd = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    l = [r"true $b_0$", "fixed needle, 95% interval", "split-round, 95% interval",
         r"sharp bound $u_T$", "fixed needle, exact mean", "split-round, exact mean",
         "upper confidence bound (single needle)", "upper confidence bound (dictionary of needles)"]
    h = [hd[x] for x in l]
    first = ax.legend(h[:6], l[:6], loc="upper left", bbox_to_anchor=(-0.17, -0.25), ncol=2, fontsize=6.6,
                      columnspacing=0.8, handlelength=1.8, labelspacing=0.25, borderaxespad=0)
    ax.add_artist(first)
    ax.legend(h[6:], l[6:], loc="upper left", bbox_to_anchor=(-0.17, -0.52), ncol=1, fontsize=6.6,
              handlelength=1.8, labelspacing=0.25, borderaxespad=0)

    order = [("DeepSeek", "persona"), ("DeepSeek", "paraphrase"), ("DeepSeek", "temperature"),
             ("Qwen", "persona"), ("Qwen", "agent_prompt")]
    bins, counts, labels = hist_panel(ax2, RUN, "DeepSeek", order, S)
    title(ax2, "(b) The 350 strangers")
    ax2.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.25), ncol=1, fontsize=6.6,
               columnspacing=0.8, handlelength=1.6, labelspacing=0.25, borderaxespad=0)
    save(fig, "exp1_main")

    rows = [["a", *o] for o in out]
    rows += [["a", "u_T", int(r["T"]), r["u_T"], "", "", "", "", ""] for r in by]
    rows += [["a", "ucb_single_needle", int(r["T"]), r["needle"]["ucb"], "", "", "", "", ""] for r in by]
    rows += [["a", "ucb_dictionary", int(r["T"]), r["needle"]["ucb_dictionary"], "", "", "", "", ""] for r in by]
    rows += [["a", "pi", int(r["T"]), r["pi"], "", "", "", "", ""] for r in by]
    for lab, c in zip(labels, counts):
        rows += [["b", f"hist: {lab}", f"{bins[i]:.3f}-{bins[i+1]:.3f}", int(v), "", "", "", "", ""]
                 for i, v in enumerate(c)]
    rows.append(["b", "S", "", S, "", "", "", "", ""])
    write_csv("exp1_main", rows, ["panel", "series", "T_or_bin", "value", "se", "ci_low", "ci_high",
                                  "oracle_mean", "oracle_sd"])


if __name__ == "__main__":
    main()
