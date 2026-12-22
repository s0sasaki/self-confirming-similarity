"""Figure 1 (main text): the mechanism of Section 5, game of Example 2.
(a) The identified set c in [0, cbar_T(x)] against exogenous Beta(2,3) strangers, and the
    unique coupling c*(x) that rationalises x (Theorem 13): x is sustainable after T rounds
    iff 0 <= c*(x) <= cbar_T(x).
(b) Excess cooperation over the correct-belief benchmark against the Herfindahl index: the largest
    excess reached by equilibria with equal or two unequal inflated groups plus deflated mass
    (checks/frontier.csv, from fig_frontier.py), the bound Kbar*H of Theorem 18(iii) and the small-group slope Upsilon_H (sharp constant, proved in WP Theorem 35(vi); v14 drops only the K-natural line).
Run fig_frontier.py first.
Short (journal) version of Figure 1: same computation as checks/fig_mechanism.py, fewer lines in (b).
Run: python3 checks/short/fig_mechanism.py   (writes fig/short/fig_mechanism.pdf)"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import roots_legendre
from scipy.optimize import brentq
import importlib.util, sys, io, contextlib, os
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # helpers live in checks/

def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(here, name + ".py"))
    src = open(os.path.join(here, name + ".py")).read()
    return src

# helpers from trate.py (Christoffel functions by the Stieltjes procedure)
ns = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(load("trate").split("# ---------- Part 1")[0], ns)
LamT, cstar, phi, xhat_m = ns["LamT"], ns["cstar"], ns["phi"], ns["xhat"]
pi_, c0, tau, kap, h = ns["pi_"], ns["c0"], ns["tau"], ns["kap"], ns["h"]

gx, gw = roots_legendre(3000); gx = (gx + 1) / 2; gw = gw / 2
bw = gw * 12 * gx * (1 - gx) ** 2           # Beta(2,3)
m = 0.4                                     # its mean
x = np.linspace(0.02, 0.98, 1200)
cs = cstar(x, m)

INK, INK2, GRID = "#1a1a1a", "#666666", "#e5e5e5"
BLUES = {1: "#84b9f3", 4: "#338ced", 16: "#1b64be", 64: "#0e3d7e"}
ORANGE = "#f47230"
plt.rcParams.update({"font.size": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, ax = plt.subplots(1, 2, figsize=(5.5, 3.15))   # drawn at the TE text width (33pc), no scaling

a = ax[0]
a.axhspan(0, c0, color="#efefef", lw=0)
a.text(0.64, c0 / 2, "deflated: $c\\leq c_0$", color=INK2, va="center", ha="center", fontsize=8.5)
for T, col in BLUES.items():
    cb = c0 + (1 - pi_) * LamT(gx, bw, T, x)
    a.plot(x, cb, color=col, lw=1.5, label=f"$\\bar c_{{{T}}}(x)$")
a.plot(x, cs, color=ORANGE, lw=2, label="$c^*(x)$")
xh = xhat_m(m)
a.axvline(xh, color=INK2, lw=0.8, ls=":")
a.text(xh + 0.01, 0.95, "$\\hat x$", color=INK2, fontsize=9)
a.set_xlim(0, 1); a.set_ylim(0, 1)
a.set_xlabel("cooperation probability $x$"); a.set_ylabel("policy coupling")
a.set_title("(a) sustainable after $T$ rounds", fontsize=9, color=INK)
a.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, columnspacing=1.0, handlelength=1.6)
for s in ["top", "right"]: a.spines[s].set_visible(False)

# (b) Herfindahl
exec(open(os.path.join(here, "longrun.py")).read().split("for w in [[1.0]")[0].replace("print(", "(lambda *a, **k: None)("), ns)
build, m_circ, Kbar = ns["build"], ns["m_circ"], ns["Kbar"]
dphi = lambda z: tau / (z * (1 - z)) - 2 * kap * c0
UpsH = (1 - pi_) * h(m_circ) / (dphi(m_circ) + (1 - pi_) * abs(kap))
fr = np.loadtxt(os.path.join(here, "frontier.csv"), delimiter=",", skiprows=1)   # fig_frontier.py
Knat = 1.0658                                                                      # kunif.py
b = ax[1]
H = np.linspace(0, 1, 50)
b.plot(H, Kbar * H, color=INK2, lw=1, ls="--", label="bound $\\bar K \\mathcal{H}_\\infty$")
b.plot(H, UpsH * H, color=ORANGE, lw=1.5, ls=(0, (6, 2, 1, 2)), label="small groups")
b.plot(fr[:, 0], fr[:, 1], "o-", ms=2.8, lw=1, color="#257de0", mec="white", mew=0.5,
       label="attained by equilibria")
b.axhline(1 - m_circ, color=INK2, lw=0.8, ls=":")
b.text(1.0, 1 - m_circ + 0.025, "$1-m^{\\circ}$", color=INK2, fontsize=8.5, ha="right")
b.plot([0.5], [0.4375 - m_circ], "s", ms=5, color=INK, mec="white", mew=0.8,
       label="two-group equilibrium")
b.set_xlim(0, 1.02); b.set_ylim(0, 1.2)
b.set_xlabel("Herfindahl index $\\mathcal{H}_\\infty$")
b.set_ylabel("excess over $m^{\\circ}$")
b.set_title("(b) excess vs concentration", fontsize=9, color=INK)
b.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, columnspacing=0.8, handlelength=1.6)
for s in ["top", "right"]: b.spines[s].set_visible(False)
fig.tight_layout()
os.makedirs(os.path.join(here, "..", "fig", "short"), exist_ok=True)
fig.savefig(os.path.join(here, "..", "fig", "short", "fig_mechanism.pdf"), bbox_inches="tight", pad_inches=0.02)
print(f"xhat={xh:.4f} m_circ={m_circ:.4f} Kbar={Kbar:.3f} UpsH={UpsH:.4f}")
