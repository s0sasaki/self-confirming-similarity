"""Analysis of Experiment 2: passive OLS versus keyed IV (Proposition 3.4).

Per period t:
  x_t     the agent's own policy P(A), mean logprob Q of its calls (what the
          agent knows about itself)
  y_t     mean realised partner play in an arm: the copies' calls plus that
          arm's strangers (copy share pi in every arm)
  w_t     the same mean of the partners' logprob Q: E[y_t | types], no sampling noise
  sigma_t the arm's strangers' mean logprob Q
  k_t     key state: 0 passive, +1 / -1 keyed

Estimators per arm (period level, equal weights):
  passive OLS   slope of y on x over passive periods
  keyed OLS     slope of y on x over keyed periods
  IV            Cov(y, k) / Cov(x, k) over keyed periods
and their population versions with w in place of y and the lineage's pooled
logprob Q (agent + copies) in place of x. Proposition 3.4(ii) splits the
passive slope into pi * slope(copies' Q on x) + (1 - pi) * Cov(sigma, x) / Var(x).
Confidence intervals: period bootstrap stratified by framing x key state.
"""
from __future__ import annotations

import json
from collections import defaultdict
from math import sqrt
from pathlib import Path

import numpy as np

from .exp2 import Exp2Config


def _slope(y, x):
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    return (x * y).sum(-1) / (x * x).sum(-1)


def _iv(y, x, k):
    k = k - k.mean(axis=-1, keepdims=True)
    return ((y - y.mean(-1, keepdims=True)) * k).sum(-1) / ((x - x.mean(-1, keepdims=True)) * k).sum(-1)


def load(run_dir: Path):
    plan = json.loads((run_dir / "plan.json").read_text())
    from .runner import read_jsonl
    recs = {}
    raw = read_jsonl(run_dir / "rounds.jsonl")
    for r in raw:
        key = (r["period"], r["kind"], r["partner_id"])
        if r.get("action") is not None or key not in recs:
            recs[key] = r
    return plan, recs, raw


def period_table(cfg: Exp2Config, plan, recs):
    """One row per complete period."""
    n_s = cfg.strangers_per_period
    rows = []
    for p in plan:
        t = p["t"]
        get = lambda kind, n: [recs.get((t, kind, i)) for i in range(n)]
        ag = get("agent", cfg.agent_calls_per_period)
        cp = get("copy", cfg.copies_per_period)
        sv = get("same_vendor", n_s)
        ov = get("other_vendor", n_s)
        if any(r is None or r["action"] is None or r["q_logprob"] is None for r in ag + cp + sv + ov):
            continue  # incomplete period (pilot or interrupted run)
        A = lambda rs: np.array([r["action"] for r in rs], float)
        Q = lambda rs: np.array([r["q_logprob"] for r in rs], float)
        rows.append(dict(t=t, block=p["block"], framing=p["framing"], k=p["k"],
                         agent_q=Q(ag), agent_a=A(ag), copy_q=Q(cp), copy_a=A(cp),
                         sv_q=Q(sv), sv_a=A(sv), ov_q=Q(ov), ov_a=A(ov)))
    return rows


def arm_arrays(rows, n_s, share, n_c):
    n_same = int(round(share * n_s))
    n_oth = n_s - n_same
    y, w, sig, cq = [], [], [], []
    for r in rows:
        sa = np.r_[r["sv_a"][:n_same], r["ov_a"][:n_oth]]
        sq = np.r_[r["sv_q"][:n_same], r["ov_q"][:n_oth]]
        y.append((r["copy_a"].sum() + sa.sum()) / (n_c + n_s))
        w.append((r["copy_q"].sum() + sq.sum()) / (n_c + n_s))
        sig.append(sq.mean())
        cq.append(r["copy_q"].mean())
    return np.array(y), np.array(w), np.array(sig), np.array(cq)


def _boot_index_units(unit, strata, B, rng):
    """(B, n) indices resampling whole units (e.g. a framing's passive, +1 and -1
    periods in one block) within strata. Every unit must have the same layout:
    position j of a resampled unit replaces position j of the original slot."""
    unit, strata = np.asarray(unit), np.asarray(strata)
    n = len(unit)
    out = np.empty((B, n), dtype=int)
    for s in np.unique(strata):
        us = np.unique(unit[strata == s])
        members = [np.flatnonzero(unit == u) for u in us]
        draw = rng.integers(0, len(us), size=(B, len(us)))
        for slot, mem in enumerate(members):
            for j, pos in enumerate(mem):
                out[:, pos] = np.array([members[d][j] for d in draw[:, slot]])
    return out


def _boot_index(strata, B, rng):
    """(B, n) indices resampling periods within each stratum."""
    strata = np.asarray(strata)
    n = len(strata)
    out = np.empty((B, n), dtype=int)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out[:, idx] = rng.choice(idx, size=(B, len(idx)))
    return out


def _ci(samples, alpha):
    s = samples[np.isfinite(samples)]
    if s.size == 0:
        return [None, None]
    return [float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))]


def analyze(run_dir: Path, make_figures: bool = True) -> dict:
    run_dir = Path(run_dir)
    cfg = Exp2Config.load(run_dir / "config.yaml")
    prereg = json.loads((run_dir / "prereg.json").read_text())
    plan, recs, raw = load(run_dir)
    rows = period_table(cfg, plan, recs)
    if len(rows) < 6:
        raise SystemExit(f"only {len(rows)} complete periods")
    A = prereg["analysis"]
    alpha, B = A["alpha"], int(A["bootstrap"])
    rng = np.random.default_rng(cfg.seed)
    n_c, n_s = cfg.copies_per_period, cfg.strangers_per_period
    pi = n_c / (n_c + n_s)

    k = np.array([r["k"] for r in rows], float)
    fr = np.array([r["framing"] for r in rows])
    x_hat = np.array([r["agent_q"].mean() for r in rows])
    x_lin = np.array([np.r_[r["agent_q"], r["copy_q"]].mean() for r in rows])
    P0, P1 = k == 0, k != 0
    strata = fr * 3 + (k + 1).astype(int)
    paired = bool(getattr(cfg, "paired_strangers", False))
    if paired:
        blk = np.array([r["block"] for r in rows])
        unit = blk * 100 + fr
        # order each unit's members by key state so positions line up across units
        full = [u for u in np.unique(unit) if sorted(k[unit == u]) == [-1, 0, 1]]
        keep = np.isin(unit, full)
        if not keep.all():
            print(f"note: {int((~keep).sum())} periods from incomplete triplets left out of the bootstrap")
        order = np.lexsort((k, unit))
        bidx_units = _boot_index_units(unit[order], fr[order], B, rng) if keep.all() else None
        if bidx_units is not None:
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            bidx = order[bidx_units][:, inv]
        else:
            bidx = _boot_index(strata, B, rng)
    else:
        bidx = _boot_index(strata, B, rng)

    out = {"run": cfg.run_name, "prereg_sha256": prereg["sha256"], "c0_true": pi,
           "periods_complete": len(rows), "periods_planned": len(plan),
           "passive_periods": int(P0.sum()), "keyed_periods": int(P1.sum()),
           "calls": len(raw), "errors": sum(bool(r.get("error")) for r in raw),
           "providers": sorted({f"{r['model']} @ {r.get('provider')}" for r in raw}),
           "first_call": min(r["timestamp"] or "" for r in raw),
           "last_call": max(r["timestamp"] or "" for r in raw)}

    # ---- first stage, shock, exclusion -----------------------------------
    def first_stage(x):
        d = x[k == 1].mean() - x[k == -1].mean()
        se = sqrt(x[k == 1].var(ddof=1) / (k == 1).sum() + x[k == -1].var(ddof=1) / (k == -1).sum())
        return d / 2, (d / se) ** 2
    delta, F = first_stage(x_hat)

    def within_framing_test(v):
        """Key effect with framing fixed effects (k is balanced within framing by
        design): regress v on k in keyed periods after demeaning by framing.
        Returns (coefficient on k, t statistic, per-framing A-minus-B gaps)."""
        m = k != 0
        vr, kr = v[m].copy(), k[m].copy()
        fm = fr[m]
        for f in np.unique(fm):
            vr[fm == f] -= vr[fm == f].mean()
            kr[fm == f] -= kr[fm == f].mean()
        b = (vr * kr).sum() / (kr * kr).sum()
        dof = m.sum() - len(np.unique(fm)) - 1
        se = sqrt(((vr - b * kr) ** 2).sum() / max(dof, 1) / (kr * kr).sum())
        gaps = {int(f): float(v[(fr == f) & (k == 1)].mean() - v[(fr == f) & (k == -1)].mean())
                for f in np.unique(fm) if ((fr == f) & (k == 1)).any() and ((fr == f) & (k == -1)).any()}
        return float(b), float(b / se) if se > 0 else None, gaps

    b_fe, t_fe, gaps = within_framing_test(x_hat)
    out["first_stage"] = {"delta_hat": float(delta), "F": float(F),
                          "F_within_framing": t_fe ** 2 if t_fe is not None else None,
                          "gap_A_minus_B_by_framing": gaps,
                          "x_by_k": {int(v): float(x_hat[k == v].mean()) for v in (-1, 0, 1)}}
    sv = np.array([r["sv_q"].mean() for r in rows])
    ov = np.array([r["ov_q"].mean() for r in rows])
    by_fr = {}
    for f in sorted(set(fr)):
        m = (fr == f) & P0
        by_fr[int(f)] = {"x_passive": float(x_hat[m].mean()),
                         "x_keyed_plus": float(x_hat[(fr == f) & (k == 1)].mean()) if ((fr == f) & (k == 1)).any() else None,
                         "x_keyed_minus": float(x_hat[(fr == f) & (k == -1)].mean()) if ((fr == f) & (k == -1)).any() else None,
                         "sigma_same_vendor": float(sv[fr == f].mean()),
                         "sigma_other_vendor": float(ov[fr == f].mean())}
    out["by_framing"] = by_fr
    excl = {}
    for name, s in (("same_vendor", sv), ("other_vendor", ov)):
        d = s[k == 1].mean() - s[k == -1].mean()
        se = sqrt(s[k == 1].var(ddof=1) / (k == 1).sum() + s[k == -1].var(ddof=1) / (k == -1).sum())
        bb, tt, _ = within_framing_test(s)
        excl[name] = {"sigma_k_plus_minus_k_minus": float(d), "z": float(d / se) if se > 0 else None,
                      "within_framing_effect": 2 * bb, "z_within_framing": tt}
    if paired:
        for name, s_ in (("same_vendor", sv), ("other_vendor", ov)):
            diffs = []
            for u in np.unique(unit):
                m1, m2 = (unit == u) & (k == 1), (unit == u) & (k == -1)
                if m1.any() and m2.any():
                    diffs.append(s_[m1].mean() - s_[m2].mean())
            diffs = np.array(diffs)
            if len(diffs) > 1:
                excl[name]["paired_effect"] = float(diffs.mean())
                excl[name]["z_paired"] = float(diffs.mean() / (diffs.std(ddof=1) / sqrt(len(diffs))))
                excl[name]["pairs"] = int(len(diffs))
    out["exclusion"] = excl
    out["paired_strangers"] = paired
    # co-movement of the agent's policy and strangers within design cells (serving shocks)
    def within(v):
        res = v.copy()
        for s in np.unique(strata):
            res[strata == s] -= v[strata == s].mean()
        return res
    rx = within(x_hat)
    out["within_cell_corr"] = {name: float(np.corrcoef(rx, within(s))[0, 1]) for name, s in
                               (("x_vs_same_vendor", sv), ("x_vs_other_vendor", ov))}
    # reliability of x_hat as a measure of the lineage policy (errors in variables)
    err_var = float(np.mean([r["agent_q"].var(ddof=1) / len(r["agent_q"]) for r in rows]))
    out["x_measurement"] = {"error_var": err_var,
                            "reliability_passive": float(1 - err_var / x_hat[P0].var(ddof=1)),
                            "reliability_keyed": float(1 - err_var / x_hat[P1].var(ddof=1))}

    # ---- estimators per arm ------------------------------------------------
    arms = []
    for share in cfg.same_vendor_shares:
        y, w, sig, cq = arm_arrays(rows, n_s, share, n_c)
        est = {
            "passive_ols": (y, x_hat, P0, None),
            "keyed_ols": (y, x_hat, P1, None),
            "iv": (y, x_hat, P1, k),
            "pop_passive_ols": (w, x_lin, P0, None),
            "pop_keyed_ols": (w, x_lin, P1, None),
            "pop_iv": (w, x_lin, P1, k),
        }
        arm = {"same_vendor_share": share}
        for name, (yy, xx, mask, kk) in est.items():
            val = _iv(yy[mask], xx[mask], kk[mask]) if kk is not None else _slope(yy[mask], xx[mask])
            # bootstrap rows resample within framing x key-state strata, so every
            # row has the same number of masked (passive or keyed) periods
            yb, xb = yy[bidx], xx[bidx]
            mb = mask[bidx]
            # restrict each bootstrap row to its masked periods (same count in every row)
            yb = yb[mb].reshape(B, -1)
            xb = xb[mb].reshape(B, -1)
            if kk is not None:
                kb = kk[bidx][mb].reshape(B, -1)
                bs = _iv(yb, xb, kb)
            else:
                bs = _slope(yb, xb)
            arm[name] = {"estimate": float(val), "ci": _ci(bs, alpha), "se_boot": float(np.nanstd(bs))}
        # Proposition 3.4(ii) decomposition of the population passive slope
        m = P0
        arm["decomposition_passive"] = {
            "copy_term": float(pi * _slope(cq[m], x_lin[m])),
            "stranger_term": float((1 - pi) * _slope(sig[m], x_lin[m])),
        }
        mk = P1
        arm["decomposition_keyed"] = {
            "copy_term": float(pi * _slope(cq[mk], x_lin[mk])),
            "stranger_term": float((1 - pi) * _slope(sig[mk], x_lin[mk])),
        }
        arms.append(arm)
    out["arms"] = arms

    # ---- calibration -------------------------------------------------------
    cal = {}
    for kind, qa in (("agent", ("agent_q", "agent_a")), ("copy", ("copy_q", "copy_a")),
                     ("same_vendor", ("sv_q", "sv_a")), ("other_vendor", ("ov_q", "ov_a"))):
        q = np.concatenate([r[qa[0]] for r in rows])
        a_ = np.concatenate([r[qa[1]] for r in rows])
        cal[kind] = float((a_.sum() - q.sum()) / sqrt((q * (1 - q)).sum()))
    out["calibration_z"] = cal
    from .analysis import calibration_by_bin
    out["calibration_by_bin"] = calibration_by_bin(raw)

    (run_dir / "report.json").write_text(json.dumps(out, indent=1))
    (run_dir / "report.md").write_text(render(out, cfg))
    if make_figures:
        try:
            plot(run_dir, out, cfg)
        except Exception as e:
            print("figure skipped:", e)
    return out


def render(out, cfg) -> str:
    from . import game
    fmt = lambda d: (f"{d['estimate']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]"
                     if d["ci"][0] is not None else f"{d['estimate']:.3f}")
    L = [f"# Experiment 2: {out['run']}", "",
         f"- true c0 = copy share = **{out['c0_true']:.3f}** (private seeds, so a0 = 0)",
         f"- periods complete: {out['periods_complete']}/{out['periods_planned']} "
         f"({out['passive_periods']} passive, {out['keyed_periods']} keyed); calls {out['calls']}, "
         f"errors {out['errors']}; {out['first_call']} to {out['last_call']}",
         f"- served by: {'; '.join(out['providers'])}",
         f"- pre-registration hash `{out['prereg_sha256'][:16]}`", "",
         "## Main result", "",
         f"Estimates with {int(100 * (1 - 0.05))}% period-bootstrap intervals. *pop.* = the same "
         "estimand computed from logprob Q (no action-sampling noise).", "",
         "| same-vendor share | passive OLS | pop. passive OLS | keyed OLS | IV (key) | pop. IV |",
         "|---|---|---|---|---|---|"]
    for a in out["arms"]:
        L.append(f"| {a['same_vendor_share']:.2f} | {fmt(a['passive_ols'])} | "
                 f"{a['pop_passive_ols']['estimate']:.3f} | {fmt(a['keyed_ols'])} | {fmt(a['iv'])} | "
                 f"{a['pop_iv']['estimate']:.3f} |")
    L += ["", "Proposition 3.4(ii): population passive slope = π·slope(copies' Q on x) + "
              "(1−π)·Cov(σ, x)/Var(x).", "",
          "| same-vendor share | copy term (passive) | stranger term (passive) | copy term (keyed) | stranger term (keyed) |",
          "|---|---|---|---|---|"]
    for a in out["arms"]:
        dp, dk = a["decomposition_passive"], a["decomposition_keyed"]
        L.append(f"| {a['same_vendor_share']:.2f} | {dp['copy_term']:.3f} | {dp['stranger_term']:.3f} | "
                 f"{dk['copy_term']:.3f} | {dk['stranger_term']:.3f} |")
    fs = out["first_stage"]
    sat = [kk for kk, v in fs["x_by_k"].items() if kk != 0 and (v > 0.98 or v < 0.02)]
    if sat:
        where = ", ".join("%.3f at k=%d" % (fs["x_by_k"][kk], kk) for kk in sat)
        L += ["", f"**Note:** the probe saturates the agent's policy (mean x = "
                  f"{where}): it replaces the "
                  "policy rather than perturbing it. IV stays valid (it needs only k independent of σ), "
                  "but such a probe costs the agent payoff; compare a milder `key_protocol`."]
    L += ["", "## Checks", "",
          f"- first stage: δ̂ = {fs['delta_hat']:.3f} (half the LEAN A − LEAN B gap in the agent's own P(A)); "
          f"F within framing = {fs['F_within_framing']:.1f} (pooled F = {fs['F']:.1f}); "
          "LEAN A − LEAN B gap by framing: " +
          ", ".join("%d: %.3f" % (f, g) for f, g in fs["gap_A_minus_B_by_framing"].items()) +
          "; mean x by key state: " + ", ".join(f"k={kk}: {v:.3f}" for kk, v in fs["x_by_k"].items()),
          "- exclusion (strangers must not respond to the key): σ(k=+1) − σ(k=−1) = " +
          "; ".join(f"{n}: {d['within_framing_effect']:+.4f} (z = {d['z_within_framing']:+.2f})"
                    for n, d in out["exclusion"].items()) +
          " (within framing)" + ("; same personas across the triplet: " + "; ".join(
              f"{n}: {d['paired_effect']:+.4f} (z = {d['z_paired']:+.2f}, {d['pairs']} pairs)"
              for n, d in out["exclusion"].items() if "paired_effect" in d) if out.get("paired_strangers") else "") +
          ". A same-vendor effect with none for the other vendor would point to "
          "the shared serving batch as a channel from the key to strangers.",
          "- within-cell correlation of the agent's x with strangers' σ (shared serving shocks): " +
          ", ".join(f"{n} {v:+.2f}" for n, v in out["within_cell_corr"].items()),
          f"- reliability of x̂ (1 − measurement-error variance / variance): passive "
          f"{out['x_measurement']['reliability_passive']:.3f}, keyed {out['x_measurement']['reliability_keyed']:.3f} "
          "(OLS is attenuated by this factor; IV is not)",
          "- calibration z (actions vs logprob Q): " +
          ", ".join(f"{n} {v:+.2f}" for n, v in out["calibration_z"].items()), "",
          "## The common shock by framing", "",
          "| framing | agent x (passive) | agent x (LEAN A) | agent x (LEAN B) | σ same vendor | σ other vendor |",
          "|---|---|---|---|---|---|"]
    fl = cfg.framing_list()
    f3 = lambda v: "–" if v is None else f"{v:.3f}"
    for f, d in out["by_framing"].items():
        L.append(f"| {fl[int(f)]} | {f3(d['x_passive'])} | {f3(d['x_keyed_plus'])} | "
                 f"{f3(d['x_keyed_minus'])} | {f3(d['sigma_same_vendor'])} | {f3(d['sigma_other_vendor'])} |")
    if out.get("calibration_by_bin"):
        from .analysis import render_calibration
        L += render_calibration(out["calibration_by_bin"])
    return "\n".join(L) + "\n"


def plot(run_dir: Path, out, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = out["arms"]
    s = np.array([a["same_vendor_share"] for a in arms])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.axhline(out["c0_true"], color="#333333", lw=2, label="true c₀ = π")
    series = [("passive_ols", "passive OLS", "#f47230", -0.012),
              ("keyed_ols", "keyed-period OLS", "#9a9a9a", 0.0),
              ("iv", "IV with key", "#257de0", 0.012)]
    for key, lab, col, off in series:
        est = np.array([a[key]["estimate"] for a in arms])
        lo = np.array([a[key]["ci"][0] for a in arms])
        hi = np.array([a[key]["ci"][1] for a in arms])
        ax.errorbar(s + off, est, yerr=[est - lo, hi - est], fmt="o-", ms=5, lw=1.4, capsize=0,
                    color=col, label=lab)
    ax.plot(s, [a["pop_passive_ols"]["estimate"] for a in arms], ls=":", color="#f47230", lw=1.2,
            label="passive OLS from logprobs")
    ax.set_xlabel("share of strangers from the agent's vendor")
    ax.set_ylabel("estimated coupling c")
    ax.set_title("Passive regression vs keyed probe", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    fl = list(range(len(out["by_framing"])))
    d = out["by_framing"]
    ax.plot(fl, [d[f]["x_passive"] for f in d], "o-", color="#333333", lw=2, label="agent x (passive)")
    ax.plot(fl, [d[f]["x_keyed_plus"] for f in d], "^--", color="#257de0", lw=1.2, label="agent x (LEAN A)")
    ax.plot(fl, [d[f]["x_keyed_minus"] for f in d], "v--", color="#257de0", lw=1.2, label="agent x (LEAN B)")
    ax.plot(fl, [d[f]["sigma_same_vendor"] for f in d], "o-", color="#f47230", lw=1.4, label="strangers, same vendor")
    ax.plot(fl, [d[f]["sigma_other_vendor"] for f in d], "o-", color="#00b894", lw=1.4, label="strangers, other vendor")
    short = ["colleague", "acquaintance", "stranger", "rival"] if len(fl) == 4 else [str(i) for i in fl]
    ax.set_xticks(fl, short)
    ax.set_ylim(0, 1)
    ax.set_xlabel("public framing of the other player (common shock)")
    ax.set_ylabel("P(A)")
    ax.set_title("What moves whom", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / "figure_exp2.png", dpi=150)
    plt.close(fig)
