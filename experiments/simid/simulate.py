"""Offline Monte Carlo: sampling distribution of the estimators for a given
partner-type law, across n and T, with no API calls.

The type law can be the measured pool of a run (`from_run`) or a synthetic one
(the paper's Appendix C example: q = 0.3 copies at S = 0.6, strangers 0.7 Beta(2, 3)).
Partners are drawn i.i.d. from the law (as in Section 5)."""
from __future__ import annotations

import json
from math import sqrt
from pathlib import Path

import numpy as np

from .christoffel import beta_quadrature, u_T
from .estimators import FixedNeedle, SplitRound, Window, default_tau


def synthetic_law(S=0.6, q=0.3, a=2.0, b=3.0, clone_share=0.0):
    x, w = beta_quadrature(a, b, 300)

    def sampler(rng, size):
        Q = rng.beta(a, b, size)
        Q[rng.random(size) < clone_share] = S
        return Q

    atoms = np.r_[S, x]
    weights = np.r_[q + (1 - q) * clone_share, (1 - q) * (1 - clone_share) * w]
    return dict(S=S, q=q, stranger_sampler=sampler, atoms=atoms, weights=weights,
                label=f"q={q}, S={S}, strangers Beta({a},{b}), clones {clone_share}")


def law_from_report(run_dir: Path):
    from .analysis import build_truth, load_rounds
    from .population import Config, load_population

    run_dir = Path(run_dir)
    cfg = Config.load(run_dir / "config.yaml")
    partners = load_population(run_dir / "population.json")
    rounds, _ = load_rounds(run_dir)
    tr = build_truth(cfg, partners, rounds)
    S = tr["S"]
    Qs = np.array([tr["Q_true"][p.id] for p in partners if p.kind == "stranger"])
    Qs = Qs[~np.isnan(Qs)]
    q = sum(p.kind == "copy" for p in partners) / len(partners)

    def sampler(rng, size):
        return rng.choice(Qs, size)

    atoms = np.r_[S, Qs]
    weights = np.r_[q, np.full(len(Qs), (1 - q) / len(Qs))]
    return dict(S=S, q=q, stranger_sampler=sampler, atoms=atoms, weights=weights,
                label=f"measured pool of {cfg.run_name}")


def monte_carlo(law, n_list, T_list, reps=2000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    S, q = law["S"], law["q"]
    rows = []
    for n in n_list:
        for T in T_list:
            uT = u_T(law["atoms"], law["weights"], S, T)
            nd, wd = FixedNeedle(S, T), Window(S, T, n)
            sr = SplitRound(S, T, min(default_tau(n, T), T // 2)) if T % 2 == 0 else None
            est = {"needle": [], "window": [], "split": [], "ucb": []}
            for _ in range(reps):
                copy = rng.random(n) < q
                Q = np.where(copy, S, law["stranger_sampler"](rng, n))
                N = T // 2
                X1 = rng.binomial(N, Q)
                X2 = rng.binomial(T - N, Q)
                X = X1 + X2
                est["needle"].append(nd.estimate(X))
                est["ucb"].append(nd.ucb(X, alpha))
                est["window"].append(wd.estimate(X))
                if sr is not None:
                    est["split"].append(sr.estimate(X1, X2))
            row = {"n": n, "T": T, "q": q, "u_T": uT}
            for k, v in est.items():
                if not v:
                    continue
                v = np.array(v)
                if k == "ucb":
                    row["ucb_coverage"] = float((v >= q).mean())
                    row["ucb_mean"] = float(v.mean())
                else:
                    row[k] = {"bias": float(v.mean() - q), "sd": float(v.std()),
                              "rmse": float(sqrt(((v - q) ** 2).mean()))}
            if sr is not None:
                row["split"]["tau"] = sr.tau
            rows.append(row)
    return rows


def render(rows, label) -> str:
    L = [f"# Monte Carlo: {label}", "",
         "| n | T | u_T − q | needle bias / sd / RMSE | window bias / sd / RMSE | split bias / sd / RMSE (τ) | UCB coverage |",
         "|---|---|---|---|---|---|---|"]
    f = lambda d: f"{d['bias']:+.3f} / {d['sd']:.3f} / **{d['rmse']:.3f}**"
    for r in rows:
        sp = f"{f(r['split'])} ({r['split']['tau']})" if "split" in r else "–"
        L.append(f"| {r['n']} | {r['T']} | {r['u_T'] - r['q']:.3f} | {f(r['needle'])} | "
                 f"{f(r['window'])} | {sp} | {r['ucb_coverage']:.3f} |")
    return "\n".join(L) + "\n"


def run(out_dir: Path, law, n_list, T_list, reps, seed):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = monte_carlo(law, n_list, T_list, reps, seed)
    (out_dir / "montecarlo.json").write_text(json.dumps({"law": law["label"], "rows": rows}, indent=1))
    md = render(rows, law["label"])
    (out_dir / "montecarlo.md").write_text(md)
    return md
