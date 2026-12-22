#!/usr/bin/env python3
"""fig/rep_exp2.pdf: Experiment 2 with two agent models.

Runs: exp2_keyed_deepseek_mild_paired (agent DeepSeek, mild probe wording) and
exp2_keyed_qwen_medium_paired (agent Qwen4 35B-A3B, medium wording, chosen from
agent-only calls before any partner data). Both: 72 periods, paired stranger
personas, pi = 0.3, a0 = 0, so c0 = 0.3 (see fig_exp2_main.py on a0). Reads
data/derived/<run>.json and <run>_bootstrap.json from exp_derive.py.

(a) Passive OLS (dashed, squares) and keyed IV (solid, circles) by the share of
    strangers from the agent's vendor. Error bars: 95% percentile intervals, period
    bootstrap with 2,000 replications resampling block-by-framing triplets within
    framing (seed in each run's config.yaml).
(b) Probe strength by framing: x(lean A) - x(lean B), where x_t is the agent's own
    policy in period t (the mean logprob probability of A over its 24 calls in the
    period) and the difference is between the mean x_t over the 6 lean-A and the 6
    lean-B periods of that framing. (The request called this z(lean A) - z(lean B);
    in the paper's notation it is the change in the agent's own policy x.)
    Error bars: 95% percentile intervals from the same bootstrap.
Plotted values: data/rep_exp2.csv.
"""
import numpy as np
import matplotlib.pyplot as plt

from exp_common import (DS, EXP2, FRAMINGS, H2, QW, TRUTH, W2, derived, grid, save, style,
                        title, write_csv)

AGENTS = [("DeepSeek", DS, -0.015, "mild wording"), ("Qwen", QW, 0.015, "medium wording")]


def main():
    style()
    fig = plt.figure(figsize=(W2, H2))
    ax = fig.add_axes([0.075, 0.42, 0.40, 0.51])
    ax2 = fig.add_axes([0.585, 0.42, 0.40, 0.51])
    rows = []
    ax.axhline(0.3, color=TRUTH, lw=1.2, label=r"true $c_0=0.3$", zorder=0)
    for name, col, off, _ in AGENTS:
        rep = derived(EXP2[name])
        assert abs(rep["c0_true"] - 0.3) < 1e-12
        s = np.array([a["same_vendor_share"] for a in rep["arms"]])
        for key, ls, mk, lab in (("passive_ols", "--", "s", "passive OLS"), ("iv", "-", "o", "keyed IV")):
            est = np.array([a[key]["estimate"] for a in rep["arms"]])
            lo = np.array([a[key]["ci"][0] for a in rep["arms"]])
            hi = np.array([a[key]["ci"][1] for a in rep["arms"]])
            ax.errorbar(s + off, est, yerr=[est - lo, hi - est], fmt=mk, ls=ls, ms=3.2, lw=1.0,
                        elinewidth=0.8, color=col, label=f"{name}: {lab}")
            rows += [[name, "a", lab, si, e, l_, h_] for si, e, l_, h_ in zip(s, est, lo, hi)]
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlim(-0.08, 1.08); ax.set_ylim(0, 0.85)
    ax.set_xlabel("share of strangers from the agent's vendor"); ax.set_ylabel(r"estimate of $c_0$")
    title(ax, "(a) Two agent models"); grid(ax)
    hd = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    order = ["DeepSeek: passive OLS", "DeepSeek: keyed IV", r"true $c_0=0.3$",
             "Qwen: passive OLS", "Qwen: keyed IV"]
    ax.legend([hd[o] for o in order], order, loc="upper left", bbox_to_anchor=(-0.17, -0.25), ncol=2,
              fontsize=6.6, columnspacing=0.8, labelspacing=0.25, borderaxespad=0)

    f = np.arange(4)
    for (name, col, _, wording), dx in zip(AGENTS, (-0.19, 0.19)):
        b = derived(EXP2[name] + "_bootstrap")["first_stage_gap_by_framing"]
        rep = derived(EXP2[name])
        est = np.array([b[str(i)]["estimate"] for i in f])
        assert np.allclose(est, [rep["first_stage"]["gap_A_minus_B_by_framing"][str(i)] for i in f])
        lo = np.array([b[str(i)]["ci"][0] for i in f]); hi = np.array([b[str(i)]["ci"][1] for i in f])
        ax2.bar(f + dx, est, 0.36, color=col, label=f"{name}, {wording}", edgecolor="white", lw=0.4,
                hatch="" if name == "DeepSeek" else "////")
        ax2.errorbar(f + dx, est, yerr=[est - lo, hi - est], fmt="none", ecolor="#333333", elinewidth=0.8,
                     capsize=1.5, capthick=0.6)
        rows += [[name, "b", f"x(lean A) - x(lean B), {wording}", FRAMINGS[i].replace("\n", " "), e, l_, h_]
                 for i, e, l_, h_ in zip(f, est, lo, hi)]
    ax2.set_xticks(f, FRAMINGS, fontsize=7); ax2.set_ylim(0, 0.85)
    ax2.set_ylabel(r"$x(\mathrm{lean\ A})-x(\mathrm{lean\ B})$")
    title(ax2, "(b) Probe strength by framing"); grid(ax2)
    ax2.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.3), ncol=1, fontsize=6.6,
               labelspacing=0.25, borderaxespad=0)
    save(fig, "rep_exp2")
    write_csv("rep_exp2", rows, ["agent", "panel", "series", "x", "value", "ci_low", "ci_high"])


if __name__ == "__main__":
    main()
