#!/usr/bin/env python3
"""fig/exp1_rates.pdf: identification gap and local stranger mass on the measured pool.

Pool: the 350 strangers of exp1_deepseek_vs_open_r (agent DeepSeek, S = 0.477), with
types Q pooled by configuration (data/derived/<run>_strangers.csv, from exp_derive.py),
plus the 150 copies at S (pi = 0.3, n = 500). No stranger is an exact clone, so
mu({S}) = pi.

Series (all exact, no sampling):
  - gap u_T - mu({S}) = Lambda_T(mu_perp; S), by the Christoffel formula
    (simid.christoffel.gap_T);
  - stranger mass within 1/T of S, mu_perp([S - 1/T, S + 1/T]) (each stranger 1/500);
  - reference line 1/T.
Check: the same gap from checks/concentration.py applied to pools/pool_deepseek.csv
(gap = (1 - pi) * ell_T(Xi, S), Xi the stranger law normalised to one); the largest
difference is printed and written to the CSV.
Plotted values: data/exp1_rates.csv.
"""
import csv

import numpy as np
import matplotlib.pyplot as plt

from exp_common import (CHECKS, DERIVED, DS, DS_LIGHT, BOUND, EXP1, H1, W1, derived, grid, save,
                        style, write_csv)

RUN = EXP1["DeepSeek"]
TS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]


def pool(run):
    rep = derived(run)
    S = rep["S"]
    rows = list(csv.DictReader(open(DERIVED / f"{run}_strangers.csv")))
    Q = np.array([float(r["Q"]) for r in rows])
    n_copies = 150
    n = n_copies + len(Q)
    return S, Q, n_copies, n


def gaps(S, Q, n_copies, n, Ts):
    from simid.christoffel import gap_T
    atoms = np.r_[S, Q]
    w = np.r_[n_copies, np.ones(len(Q))] / n
    return np.array([gap_T(atoms, w, S, T) for T in Ts])


def main():
    style()
    S, Q, nc, n = pool(RUN)
    pi = nc / n
    gap = gaps(S, Q, nc, n, TS)
    mass = np.array([(np.abs(Q - S) <= 1 / T).sum() / n for T in TS])

    import concentration as C
    pts, wts = C.load(str(CHECKS / "pools" / "pool_deepseek.csv"))
    alt = np.array([(1 - pi) * C.ell_T(pts, wts, S, T) for T in TS])
    check = float(np.max(np.abs(alt - gap)))
    print(f"gap: simid.christoffel vs concentration.py, max |diff| = {check:.2e}")

    fig, ax = plt.subplots(figsize=(W1, H1))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.17, top=0.96)
    ax.loglog(TS, gap, "o-", ms=3.2, color=DS, label=r"gap $u_T-\mu(\{S\})$")
    ax.loglog(TS, mass, "s--", ms=3, color=DS_LIGHT, lw=1.0,
              label=r"stranger mass $\mu_\perp([S-1/T,\,S+1/T])$")
    ax.loglog(TS, 1 / np.array(TS, float), ":", color=BOUND, lw=1.0, label=r"$1/T$")
    ax.set_xlabel(r"rounds per partner $T$"); ax.set_ylabel("copy share / probability mass")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128], ["1", "2", "4", "8", "16", "32", "64", "128"])
    ax.minorticks_off()
    ax.legend(loc="lower left")
    grid(ax, "both")
    save(fig, "exp1_rates")
    write_csv("exp1_rates", [[T, g, m, 1 / T, g / m if m > 0 else "", a] for T, g, m, a in zip(TS, gap, mass, alt)],
              ["T", "gap_uT_minus_mu_S", "stranger_mass_within_1_over_T", "one_over_T", "ratio_gap_to_mass",
               "gap_from_concentration_py"])


if __name__ == "__main__":
    main()
