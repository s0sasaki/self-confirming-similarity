#!/usr/bin/env python3
"""fig/rep_exp1.pdf: Experiment 1 stranger pool around the second agent, and the
identification gap against the stranger mass near S for both pools.

Runs: exp1_qwen_vs_open_topp1b (agent Qwen4 35B-A3B, S = 0.969, sampling with
top_p = 1) and exp1_deepseek_vs_open_r (agent DeepSeek, S = 0.477). Each: 350
strangers with types pooled by configuration (data/derived/<run>_strangers.csv,
from exp_derive.py) and 150 copies at S (pi = 0.3, n = 500; mu({S}) = pi).

(a) Histogram of the 350 stranger types Q around Qwen by family (stacked), bins of
    width 0.025, vertical line at S.
(b) Ratio of the exact gap u_T - mu({S}) (Christoffel formula) to the stranger mass in
    a window around S, T = 4, 6, 8, 12, 16, 24, 32:
      - window [S - 1/T, S + 1/T] (dotted);
      - window [S - c Delta_T(S), S + c Delta_T(S)], Delta_T(S) = sqrt(S(1-S))/T + 1/T^2,
        drawn as a band over c in {1, 1.5, 2, 3} (shaded, solid edges). No value of c
        is singled out: c = 2 was picked in an earlier note after seeing these data,
        so the figure shows the whole range and the CSV gives every c.
    No sampling is involved; everything is exact given the measured types.
Plotted values: data/rep_exp1.csv.
"""
import numpy as np
import matplotlib.pyplot as plt

from exp_common import (BOUND, DS, EXP1, H2, QW, W2, derived, grid, save, style, title, write_csv)
from fig_exp1_main import hist_panel
from fig_exp1_rates import gaps, pool

TS = [4, 6, 8, 12, 16, 24, 32]
CS = [1.0, 1.5, 2.0, 3.0]


def main():
    style()
    fig = plt.figure(figsize=(W2, H2))
    ax = fig.add_axes([0.075, 0.42, 0.40, 0.51])
    ax2 = fig.add_axes([0.585, 0.42, 0.40, 0.51])
    rows = []

    Sq = derived(EXP1["Qwen"])["S"]
    order = [("Qwen", "persona"), ("Qwen", "paraphrase"), ("Qwen", "temperature"),
             ("DeepSeek", "persona"), ("DeepSeek", "agent_prompt")]
    bins, counts, labels = hist_panel(ax, EXP1["Qwen"], "Qwen", order, Sq, label_x=Sq - 0.015)
    title(ax, "(a) The 350 strangers around Qwen")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.17, -0.25), ncol=1, fontsize=6.6,
              labelspacing=0.25, borderaxespad=0)
    for lab, c in zip(labels, counts):
        rows += [["a", f"hist: {lab}", "", f"{bins[i]:.3f}-{bins[i+1]:.3f}", int(v)] for i, v in enumerate(c)]
    rows.append(["a", "S", "", "", Sq])

    for name, col in (("DeepSeek", DS), ("Qwen", QW)):
        S, Q, nc, n = pool(EXP1[name])
        gap = gaps(S, Q, nc, n, TS)
        T = np.array(TS, float)
        d = np.abs(Q - S)
        r1 = gap / np.array([(d <= 1 / t).sum() / n for t in T])
        delta = np.sqrt(S * (1 - S)) / T + 1 / T ** 2
        rc = np.array([gap / np.array([(d <= c * dl).sum() / n for dl in delta]) for c in CS])
        lo, hi = rc.min(0), rc.max(0)
        ax2.fill_between(T, lo, hi, color=col, alpha=0.22, lw=0)
        ax2.plot(T, lo, color=col, lw=0.9)
        ax2.plot(T, hi, color=col, lw=0.9)
        ax2.plot([], [], color=col, lw=6, alpha=0.35, solid_capstyle="butt",
                 label=f"{name} pool ($S={S:.2f}$), window $c\\,\\Delta_T(S)$, $c\\in[1,3]$")
        ax2.plot(T, r1, ls=":", marker="s", ms=3, color=col, lw=1.1, label=f"{name} pool, window $1/T$")
        for i, t in enumerate(TS):
            rows.append(["b", f"{name}: gap", "", t, gap[i]])
            rows.append(["b", f"{name}: ratio, window 1/T", "", t, r1[i]])
            for c, rr in zip(CS, rc):
                rows.append(["b", f"{name}: ratio, window c*Delta_T(S)", c, t, rr[i]])
    ax2.axhline(1, color=BOUND, lw=0.8, ls="--")
    ax2.set_xscale("log", base=2); ax2.set_yscale("log")
    ax2.set_xticks(TS, [str(t) for t in TS]); ax2.minorticks_off()
    ax2.set_yticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    ax2.set_ylim(0.25, 10); ax2.set_xlabel(r"rounds per partner $T$")
    ax2.set_ylabel(r"gap $/$ stranger mass in window")
    title(ax2, "(b) Gap versus stranger mass near $S$"); grid(ax2)
    ax2.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.25), ncol=1, fontsize=6.6,
               labelspacing=0.25, borderaxespad=0)
    save(fig, "rep_exp1")
    write_csv("rep_exp1", rows, ["panel", "series", "c", "T_or_bin", "value"])


if __name__ == "__main__":
    main()
