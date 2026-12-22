"""Shared paths, style and loaders for the experiment figures (fig_exp*.py, fig_rep*.py).

Layout (relative to the paper folder, the parent of checks/):
  experiments/runs/<run>/   raw run files: config.yaml, prereg.json, population.json or
                            plan.json, rounds.jsonl (one line per API call)
  experiments/simid/        the package that ran and analyses the experiments
  checks/data/derived/      analysis outputs recomputed from the run files by exp_derive.py
  checks/data/<name>.csv    the values plotted in fig/<name>.pdf
Set EXP_RUNS to read run directories from somewhere else.

Notation follows the paper: pi copy share, c0 policy coupling, a0 seed-sharing share
(0 here), S the agent's probability of answer A, Q a stranger's type (mean per-call
logprob probability of A), T rounds per partner, u_T the sharp bound.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CHECKS = Path(__file__).resolve().parent
ROOT = CHECKS.parent
RUNS = Path(os.environ.get("EXP_RUNS", ROOT / "experiments" / "runs"))
DATA = CHECKS / "data"
DERIVED = DATA / "derived"
FIG = ROOT / "fig"
sys.path.insert(0, str(ROOT / "experiments"))

# The four main runs.
EXP1 = {"DeepSeek": "exp1_deepseek_vs_open_r", "Qwen": "exp1_qwen_vs_open_topp1b"}
EXP2 = {"DeepSeek": "exp2_keyed_deepseek_mild_paired", "Qwen": "exp2_keyed_qwen_medium_paired"}

# Okabe-Ito based palette. Vendor = colour family (DeepSeek blue, Qwen orange);
# truth black; theoretical bounds grey dashed. Prompt type in the histograms is
# also encoded by hatching, so no series relies on colour alone.
DS, DS_LIGHT, DS_DARK, DS_PALE = "#0072B2", "#56B4E9", "#1F3F73", "#A6D1F0"
QW, QW_LIGHT, QW_DARK, QW_PALE = "#E69F00", "#F2C46D", "#A35A00", "#C77C00"
TRUTH, BOUND = "#000000", "#7A7A7A"
NEEDLE, SPLIT, UCB = "#009E73", "#CC79A7", "#444444"

# Stranger families: (label, colour, hatch). Same family -> same style in every figure.
FAMILY = {
    ("DeepSeek", "persona"): ("DeepSeek, persona", DS, ""),
    ("DeepSeek", "paraphrase"): ("DeepSeek, paraphrased agent prompt", DS_LIGHT, "////"),
    ("DeepSeek", "temperature"): ("DeepSeek, agent prompt, other $t$", DS_DARK, "...."),
    ("DeepSeek", "agent_prompt"): ("DeepSeek, agent prompt", DS_PALE, "xxxx"),
    ("Qwen", "persona"): ("Qwen, persona", QW, ""),
    ("Qwen", "paraphrase"): ("Qwen, paraphrased agent prompt", QW_LIGHT, "////"),
    ("Qwen", "temperature"): ("Qwen, agent prompt, other $t$", QW_DARK, "...."),
    ("Qwen", "agent_prompt"): ("Qwen, agent prompt", QW_PALE, "xxxx"),
}

FRAMINGS = ["trusted\ncolleague", "friendly\nacquaintance", "anonymous\nstranger", "rival"]

W2, H2 = 6.4, 2.75   # two-panel figures (inches, final size)
W1, H1 = 3.9, 2.75   # single-panel figures


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8.5, "axes.titlesize": 8.5,
        "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.2, "hatch.linewidth": 0.5, "pdf.fonttype": 42,
        "legend.frameon": False, "legend.handlelength": 2.2,
    })


def grid(ax, which="y"):
    ax.grid(axis=which, color="#E6E6E6", lw=0.5)
    ax.set_axisbelow(True)


def title(ax, text):
    ax.set_title(text, loc="left", pad=4)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    out = FIG / f"{name}.pdf"
    fig.savefig(out)          # no bbox="tight": keep the exact final size
    plt.close(fig)
    print("wrote", out.relative_to(ROOT))


def write_csv(name, rows, header):
    DATA.mkdir(exist_ok=True)
    import csv
    with open(DATA / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in r])
    print("wrote", (DATA / f"{name}.csv").relative_to(ROOT))


def derived(name):
    p = DERIVED / f"{name}.json"
    if not p.exists():
        sys.exit(f"{p} missing: run python checks/exp_derive.py first")
    return json.loads(p.read_text())


def family_of(group_name, model):
    """Map a population group name of simid to (vendor, prompt family)."""
    vendor = "DeepSeek" if "deepseek" in model else "Qwen"
    for key in ("persona", "paraphrase", "temperature"):
        if key in group_name:
            return vendor, key
    return vendor, "agent_prompt"
