"""Analysis of an Experiment 1 run against ground truth.

Ground truth comes from the design and from logprobs:
  pi         realised copy share of the pool (fixed by design)
  S          agent's P(A), from logprobs of the agent-calibration calls
  Q_i        each stranger's P(A), averaged over the logprobs of its own rounds
  mu         pool law = (n_copies/n) delta_S + (1/n) sum_strangers delta_{Q_i}
  u_T        sharp identification bound for mu (Theorem 4.6)

For each pre-registered T (using the first T rounds of every partner):
  needle     fixed needle estimate (Thm 5.4) and Prop 5.2 upper bounds
  window     window estimator (Prop 5.5)
  split      split-round estimator (Sec 5.1), even T only
Each estimator is also given its exact mean and sd conditional on the true
types ("oracle"), so the observed value can be read as bias + noise.
"""
from __future__ import annotations

import json
from collections import defaultdict
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import binom

from .christoffel import gap_T, u_T
from .estimators import FixedNeedle, SplitRound, Window, default_tau, dictionary_ucb
from .population import Config, load_population


# ---------------------------------------------------------------------------
# exact conditional moments given true types
# ---------------------------------------------------------------------------

def oracle_moments_counts(values_by_count: np.ndarray, T: int, Q: np.ndarray):
    """Mean and sd of (1/n) sum_i v(X_i), X_i ~ Bin(T, Q_i)."""
    P = binom.pmf(np.arange(T + 1)[None, :], T, Q[:, None])
    m1 = P @ values_by_count
    m2 = P @ values_by_count ** 2
    n = len(Q)
    return float(m1.mean()), float(sqrt(max((m2 - m1 ** 2).sum(), 0.0)) / n)


def oracle_moments_split(sr: SplitRound, Q: np.ndarray):
    N = sr.N
    ks = np.arange(N + 1)
    from .estimators import u_statistics
    gU = u_statistics(ks, N, sr.S, len(sr.a) - 1) @ sr.a        # value of sum a_l U_l by X''
    P = binom.pmf(ks[None, :], N, Q[:, None])
    Eg, Eg2 = P @ gU, P @ gU ** 2
    W = sr.W(Q)
    m1 = W * Eg / sr.W_S
    m2 = W * Eg2 / sr.W_S ** 2
    n = len(Q)
    return float(m1.mean()), float(sqrt(max((m2 - m1 ** 2).sum(), 0.0)) / n)


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def load_rounds(run_dir: Path):
    from .runner import read_jsonl
    recs = read_jsonl(run_dir / "rounds.jsonl")
    # keep the last valid record per key (reruns append)
    by_key = {}
    for r in recs:
        if r.get("action") is not None or r["key"] not in by_key:
            by_key[r["key"]] = r
    return list(by_key.values()), recs


def build_truth(cfg: Config, partners, rounds):
    agent = [r for r in rounds if r["kind"] == "agent" and r["action"] is not None]
    if not agent:
        raise SystemExit("no agent-calibration calls in rounds.jsonl")
    agent_freq = float(np.mean([r["action"] for r in agent]))
    agent_q = [r["q_logprob"] for r in agent if r["q_logprob"] is not None]

    per = defaultdict(dict)
    per_q = defaultdict(list)
    cfg_q = defaultdict(list)   # per-call logprob Q pooled by (model, prompt, temperature)
    for r in rounds:
        if r["kind"] == "partner" and r["action"] is not None:
            per[r["partner_id"]][r["round"]] = r["action"]
            if r["q_logprob"] is not None:
                per_q[r["partner_id"]].append(r["q_logprob"])
                cfg_q[r["config_key"]].append(r["q_logprob"])

    calib = defaultdict(list)
    for r in rounds:
        if r["kind"] == "calib" and r["action"] is not None:
            calib[r["config_key"]].append(r["action"])

    if cfg.q_source_for(cfg.agent["model"]) == "logprobs":
        if not agent_q:
            raise SystemExit("the agent's model is set to logprobs but its calls returned none; "
                             "pin a provider with logprobs or set its q_source: sampling")
        S = float(np.mean(agent_q))
        S_sd = float(np.std(agent_q))
        S_source = "logprobs"
    else:
        S, S_sd = agent_freq, sqrt(agent_freq * (1 - agent_freq) / len(agent))
        S_source = "sampling"

    Q_true, Q_se, Q_src = {}, {}, {}
    for p in partners:
        if p.kind == "copy":
            Q_true[p.id], Q_se[p.id], Q_src[p.id] = S, 0.0, S_source
        elif cfg.q_source_for(p.model) == "logprobs":
            # Serving is not deterministic: each call has its own Q_call and the
            # partner's type is its mean, estimated from every call that shares
            # the partner's configuration.
            q = cfg_q[p.config_key]
            Q_true[p.id] = float(np.mean(q)) if q else np.nan
            Q_se[p.id] = float(np.std(q, ddof=1) / sqrt(len(q))) if len(q) > 1 else np.nan
            Q_src[p.id] = "logprobs"
        else:
            c = calib.get(p.config_key, [])
            Q_true[p.id] = float(np.mean(c)) if c else np.nan
            Q_se[p.id] = float(sqrt(Q_true[p.id] * (1 - Q_true[p.id]) / len(c))) if c else np.nan
            Q_src[p.id] = "sampling"
    return dict(S=S, S_sd=S_sd, S_source=S_source, agent_freq=agent_freq, n_agent=len(agent),
                per=per, per_q=per_q, cfg_q=cfg_q, Q_true=Q_true, Q_se=Q_se, Q_src=Q_src)


# ---------------------------------------------------------------------------
# main analysis
# ---------------------------------------------------------------------------

def analyze(run_dir: Path, make_figures: bool = True) -> dict:
    run_dir = Path(run_dir)
    cfg = Config.load(run_dir / "config.yaml")
    prereg = json.loads((run_dir / "prereg.json").read_text())
    partners = load_population(run_dir / "population.json")
    rounds, raw = load_rounds(run_dir)
    tr = build_truth(cfg, partners, rounds)
    S = tr["S"]
    A = prereg["analysis"]
    alpha = A["alpha"]

    prov_by_model = defaultdict(set)
    for r in raw:
        if r.get("provider"):
            prov_by_model[r["model"]].add(r["provider"])
    out = {"run": cfg.run_name, "prereg_sha256": prereg["sha256"], "S": S,
           "S_source": tr["S_source"],
           "providers_by_model": {m: sorted(v) for m, v in prov_by_model.items()},
           "S_logprob_sd_across_calls": tr["S_sd"], "agent_empirical_share_A": tr["agent_freq"],
           "n_agent_calls": tr["n_agent"], "models_seen": sorted({str(r.get("response_model")) for r in raw}),
           "providers_seen": sorted({str(r.get("provider")) for r in raw}),
           "first_call": min((r.get("timestamp") or "") for r in raw),
           "last_call": max((r.get("timestamp") or "") for r in raw),
           "calls_total": len(raw), "calls_with_error": sum(bool(r.get("error")) for r in raw),
           "invalid_replies": sum(r.get("attempts", 1) - (r.get("action") is not None) for r in raw)}
    multi = [m for m, v in prov_by_model.items() if len(v) > 1]
    if multi:
        out["warning_providers"] = ("served by several providers, so (H1) may fail: "
                                    + ", ".join(multi))
    if not 0.02 < S < 0.98:
        out["warning"] = ("S is near 0 or 1: identification degenerates at the boundary (F5). "
                          "Adjust the game prompt so the agent mixes.")

    # ---- per-T estimates -------------------------------------------------
    results = []
    for T in A["T_list"]:
        ids = [p.id for p in partners if all(r in tr["per"][p.id] for r in range(T))
               and not np.isnan(tr["Q_true"][p.id])]
        pmap = {p.id: p for p in partners}
        n = len(ids)
        if n == 0:
            continue
        acts = np.array([[tr["per"][i][r] for r in range(T)] for i in ids])
        X = acts.sum(axis=1)
        Q = np.array([tr["Q_true"][i] for i in ids])
        is_copy = np.array([pmap[i].kind == "copy" for i in ids])
        pi = float(is_copy.mean())
        atoms = np.r_[S, Q[~is_copy]]
        weights = np.r_[is_copy.sum(), np.ones((~is_copy).sum())] / n
        uT = u_T(atoms, weights, S, T)
        row = {"T": T, "n": n, "pi": pi, "u_T": uT, "gap_T": uT - pi}

        nd = FixedNeedle(S, T)
        row["needle"] = {"estimate": nd.estimate(X),
                         "se_sample": float(nd.values(X).std(ddof=1) / sqrt(n)),
                         "ucb": nd.ucb(X, alpha), "beta": nd.beta}
        row["needle"]["oracle_mean"], row["needle"]["oracle_sd"] = oracle_moments_counts(nd.b, T, Q)
        ms = A.get("needle_dictionary_m") or list(range(1, T // 2 + 1))
        row["needle"]["ucb_dictionary"], row["needle"]["ucb_dictionary_m"] = dictionary_ucb(X, S, T, alpha, ms)

        wd = Window(S, T, n, A.get("window_h"))
        row["window"] = {"estimate": wd.estimate(X), "h": wd.h,
                         "se_sample": float(wd.values(X).std(ddof=1) / sqrt(n))}
        row["window"]["oracle_mean"], row["window"]["oracle_sd"] = oracle_moments_counts(
            wd.inside.astype(float), T, Q)

        if T % 2 == 0:
            tau = A.get("split_tau") or default_tau(n, T)
            tau = min(tau, T // 2)
            sr = SplitRound(S, T, tau)
            X1, X2 = acts[:, : T // 2].sum(1), acts[:, T // 2:].sum(1)
            v = sr.values(X1, X2)
            row["split"] = {"estimate": float(v.mean()), "tau": tau, "H": sr.H,
                            "se_sample": float(v.std(ddof=1) / sqrt(n))}
            row["split"]["oracle_mean"], row["split"]["oracle_sd"] = oracle_moments_split(sr, Q)
        results.append(row)
    out["by_T"] = results
    out["T_primary"] = A.get("T_primary")

    # ---- strangers near S, calibration and stability diagnostics ---------
    groups = defaultdict(list)
    for p in partners:
        if p.kind == "stranger" and not np.isnan(tr["Q_true"][p.id]):
            groups[p.group].append(p)
    diag = {}
    for g, ps in groups.items():
        Qg = np.array([tr["Q_true"][p.id] for p in ps])
        d = np.abs(Qg - S)
        obs = sum(sum(tr["per"][p.id].values()) for p in ps)
        nr = sum(len(tr["per"][p.id]) for p in ps)
        exp = sum(tr["Q_true"][p.id] * len(tr["per"][p.id]) for p in ps)
        var = sum(tr["Q_true"][p.id] * (1 - tr["Q_true"][p.id]) * len(tr["per"][p.id]) for p in ps)
        keys = {p.config_key for p in ps}
        within_sd = [np.std(tr["cfg_q"][k], ddof=1) for k in keys if len(tr["cfg_q"][k]) > 1]
        se = [tr["Q_se"][p.id] for p in ps]
        diag[g] = {"n": len(ps), "Q_source": tr["Q_src"][ps[0].id],
                   "Q_mean_se": float(np.nanmean(se)), "Q_quantiles": np.quantile(Qg, [0, .1, .25, .5, .75, .9, 1]).round(4).tolist(),
                   "share_within_0.01": float((d <= .01).mean()), "share_within_0.02": float((d <= .02).mean()),
                   "share_within_0.05": float((d <= .05).mean()), "share_within_0.10": float((d <= .10).mean()),
                   "rounds": nr, "observed_A": obs, "expected_A_from_Q": round(exp, 2),
                   "calibration_z": (obs - exp) / sqrt(var) if var > 0 else None,
                   "serving_noise_sd": float(np.median(within_sd)) if within_sd else None}
    copies = [p for p in partners if p.kind == "copy"]
    cq = [q for p in copies for q in tr["per_q"][p.id]]
    cobs = sum(sum(tr["per"][p.id].values()) for p in copies)
    cn = sum(len(tr["per"][p.id]) for p in copies)
    diag["copy"] = {"n": len(copies), "logprob_Q_mean": float(np.mean(cq)) if cq else None,
                    "logprob_Q_sd_across_calls": float(np.std(cq)) if cq else None,
                    "rounds": cn, "observed_A": cobs,
                    "calibration_z": (cobs - S * cn) / sqrt(S * (1 - S) * cn) if cn else None}
    out["stationarity"] = stationarity(cfg, partners, rounds, tr)
    out["calibration_by_bin"] = calibration_by_bin(rounds)
    out["S_se"] = tr["S_sd"] / sqrt(max(tr["n_agent"], 1)) if tr["S_source"] == "logprobs" else tr["S_sd"]
    out["groups"] = diag

    (run_dir / "report.json").write_text(json.dumps(out, indent=1, default=float))
    (run_dir / "report.md").write_text(render_markdown(out))
    if make_figures:
        try:
            plot_run(run_dir, out, partners, tr)
        except Exception as e:  # plotting is optional
            print("figure skipped:", e)
    return out


BINS = [(0, .02), (.02, .05), (.05, .5), (.5, .95), (.95, .98), (.98, 1.0001)]


def calibration_by_bin(records):
    """Realised share of A against logprob Q by Q bin, per model. A provider that
    truncates sampling (top_p < 1) shows share 1.000 in the 0.95-0.98 bin."""
    out = {}
    by_model = defaultdict(list)
    for r in records:
        if r.get("q_logprob") is not None and r.get("action") is not None:
            by_model[r["model"]].append((r["q_logprob"], r["action"]))
    for m, v in by_model.items():
        q = np.array([a for a, _ in v]); a = np.array([b for _, b in v], float)
        rows = []
        for lo, hi in BINS:
            k = (q >= lo) & (q < hi)
            if k.sum():
                var = (q[k] * (1 - q[k])).sum()
                rows.append({"bin": [lo, min(hi, 1.0)], "calls": int(k.sum()), "mean_Q": float(q[k].mean()),
                             "share_A": float(a[k].mean()),
                             "z": float((a[k].sum() - q[k].sum()) / sqrt(var)) if var > 0 else None})
        out[m] = rows
    return out


def render_calibration(cal):
    L = ["", "## Calibration by logprob bin", "",
         "| model | Q bin | calls | mean Q | share A | z |", "|---|---|---|---|---|---|"]
    for m, rows in cal.items():
        for r in rows:
            z = "–" if r["z"] is None else f"{r['z']:+.1f}"
            L.append(f"| {m} | [{r['bin'][0]:.2f}, {r['bin'][1]:.2f}) | {r['calls']} | {r['mean_Q']:.3f} | "
                     f"{r['share_A']:.3f} | {z} |")
    L.append("")
    L.append("Share A = 1.000 with mean Q around 0.96 over many calls means the provider truncates the "
             "minority token (top_p < 1): types near 0 or 1 are then g(Q), not Q. Set `sampling: {top_p: 1.0}`.")
    return L


def stationarity(cfg, partners, rounds, tr):
    """Does the agent's per-call Q drift over the run, and do copies see the S
    that the agent-calibration calls measured?"""
    pmap = {p.id: p for p in partners}
    agent = sorted((r for r in rounds if r["kind"] == "agent" and r["q_logprob"] is not None),
                   key=lambda r: r["timestamp"] or "")
    res = {"call_order": cfg.call_order}
    if len(agent) >= 20:
        q = np.array([r["q_logprob"] for r in agent])
        parts = np.array_split(q, 5)
        means = [float(c.mean()) for c in parts]
        # one-way ANOVA across time fifths
        from scipy.stats import f_oneway
        res["agent_Q_by_time_fifth"] = [round(m, 4) for m in means]
        res["agent_drift_p"] = float(f_oneway(*parts).pvalue)
    cq = [r for r in rounds if r["kind"] == "partner" and r["q_logprob"] is not None
          and pmap[r["partner_id"]].kind == "copy"]
    if cq:
        q = np.array([r["q_logprob"] for r in cq])
        se = sqrt(q.var(ddof=1) / len(q) + (tr["S_sd"] ** 2) / max(tr["n_agent"], 1)) if len(q) > 1 else np.nan
        res["copies_mean_logprob_Q"] = float(q.mean())
        res["copies_minus_S_z"] = float((q.mean() - tr["S"]) / se) if se > 0 else None
        by_round = defaultdict(list)
        for r in cq:
            by_round[r["round"]].append(r["q_logprob"])
        res["copies_Q_by_round"] = {int(k): round(float(np.mean(v)), 4) for k, v in sorted(by_round.items())}
    return res


def render_markdown(out: dict) -> str:
    L = [f"# Experiment 1: {out['run']}", ""]
    L.append(f"- S (agent P(A), from {out['S_source']}) = {out['S']:.4f} (se {out['S_se']:.4f}, "
             f"per-call sd {out['S_logprob_sd_across_calls']:.3f}); agent empirical share A = "
             f"{out['agent_empirical_share_A']:.3f} over {out['n_agent_calls']} calls")
    L.append(f"- calls: {out['calls_total']} ({out['calls_with_error']} errors, "
             f"{out['invalid_replies']} invalid replies retried); {out['first_call']} to {out['last_call']}")
    L.append(f"- upstream models: {', '.join(out['models_seen'])}; providers: {', '.join(out['providers_seen'])}")
    L.append(f"- pre-registration hash: `{out['prereg_sha256'][:16]}`; primary T = {out['T_primary']}")
    for m, v in out["providers_by_model"].items():
        L.append(f"- {m}: served by {', '.join(v)}")
    if "warning_providers" in out:
        L.append(f"- **WARNING:** {out['warning_providers']}")
    if "warning" in out:
        L.append(f"- **WARNING:** {out['warning']}")
    st = out.get("stationarity", {})
    if st:
        L += ["", "## Serving stationarity", "",
              f"- call order: {st.get('call_order')}"]
        if "agent_Q_by_time_fifth" in st:
            L.append(f"- agent per-call Q by fifths of the run: {st['agent_Q_by_time_fifth']} "
                     f"(drift test p = {st['agent_drift_p']:.3g})")
        if "copies_mean_logprob_Q" in st:
            z = st["copies_minus_S_z"]
            L.append(f"- copies' mean per-call Q = {st['copies_mean_logprob_Q']:.4f} vs S = {out['S']:.4f}"
                     + (f" (z = {z:+.2f})" if z is not None else ""))
            L.append(f"- copies' mean per-call Q by round: {st['copies_Q_by_round']}")
        L.append("- Under (H1) with serving noise, S and the copies' Q agree and nothing drifts. "
                 "With call_order: round_major a drift p < 0.01 or |z| > 3 means S was measured "
                 "under different serving conditions from the copies' rounds.")
    L += ["", "## Estimates against ground truth", "",
          "Oracle = exact mean ± sd given the true partner types.", "",
          "| T | n | true π | sharp u_T | needle (oracle) | Prop 5.2 UCB | dict. UCB | window (oracle) | split (oracle) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in out["by_T"]:
        nd, wd, sp = r["needle"], r["window"], r.get("split")
        s = (f"{sp['estimate']:.3f} ({sp['oracle_mean']:.3f}±{sp['oracle_sd']:.3f}, τ={sp['tau']})"
             if sp else "–")
        L.append(f"| {r['T']} | {r['n']} | {r['pi']:.3f} | {r['u_T']:.3f} | "
                 f"{nd['estimate']:.3f} ({nd['oracle_mean']:.3f}±{nd['oracle_sd']:.3f}) | "
                 f"{nd['ucb']:.3f} | {nd['ucb_dictionary']:.3f} | "
                 f"{wd['estimate']:.3f} ({wd['oracle_mean']:.3f}±{wd['oracle_sd']:.3f}) | {s} |")
    L += ["", "## Strangers near the agent's behaviour, and calibration", "",
          "| group | Q from (mean se) | n | Q quantiles (0,10,25,50,75,90,100%) | ≤0.01 | ≤0.02 | ≤0.05 | ≤0.10 | calib. z | serving-noise sd |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for g, d in out["groups"].items():
        if g == "copy":
            continue
        z = f"{d['calibration_z']:.2f}" if d["calibration_z"] is not None else "–"
        wsd = d["serving_noise_sd"]
        L.append(f"| {g} | {d['Q_source']} ({d['Q_mean_se']:.3f}) | {d['n']} | {d['Q_quantiles']} | {d['share_within_0.01']:.2f} | "
                 f"{d['share_within_0.02']:.2f} | {d['share_within_0.05']:.2f} | {d['share_within_0.10']:.2f} | "
                 f"{z} | {wsd if wsd is None else f'{wsd:.4f}'} |")
    c = out["groups"].get("copy")
    if c:
        cz = f"{c['calibration_z']:.2f}" if c["calibration_z"] is not None else "–"
        L += ["", f"Copies: n = {c['n']}, logprob Q mean {c['logprob_Q_mean']}, sd across calls "
                  f"{c['logprob_Q_sd_across_calls']} (serving noise; theory needs it independent across calls, "
                  f"not zero), "
                  f"calibration z = {cz}."]
    L += ["", "Calibration z compares observed A counts with Σ T·Q. For logprob groups |z| > 3 means the "
              "logprob-derived Q does not describe sampling (check `logprob_temperature_scaling`, "
              "provider pinning, or switch that model to `q_source: sampling`). For sampling groups "
              "it compares the partners' rounds with the separate calibration calls. "
              "Proximity shares (≤0.01 …) include the error of each Q, about the listed se. "
              "Serving-noise sd is the median within-configuration sd of per-call Q."]
    if out.get("calibration_by_bin"):
        L += render_calibration(out["calibration_by_bin"])
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

COLORS = {"needle": "#257de0", "window": "#f47230", "split": "#00b894", "truth": "#333333",
          "bound": "#888888"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_run(run_dir: Path, out, partners, tr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = out["by_T"]
    Ts = np.array([r["T"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(Ts, [r["pi"] for r in rows], color=COLORS["truth"], lw=2, label="true π")
    ax.plot(Ts, [r["u_T"] for r in rows], color=COLORS["bound"], lw=2, ls="--", label="sharp bound u_T")
    for name, off in (("needle", -0.12), ("window", 0.0), ("split", 0.12)):
        pts = [(r["T"], r[name]) for r in rows if name in r]
        if not pts:
            continue
        t = np.array([p[0] for p in pts]) + off
        est = np.array([p[1]["estimate"] for p in pts])
        se = np.array([p[1]["se_sample"] for p in pts])
        ax.errorbar(t, est, yerr=1.96 * se, fmt="o", ms=5, lw=1.2, capsize=0,
                    color=COLORS[name], label=f"{name} (±1.96 se)")
        ax.plot(t, [p[1]["oracle_mean"] for p in pts], ls=":", lw=1.2, color=COLORS[name])
    ax.set_xlabel("rounds per partner T")
    ax.set_ylabel("copy share")
    ax.set_title("Estimates vs truth (dotted: exact mean given true types)", fontsize=10)
    ax.set_ylim(-0.1, 1.05)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    groups = sorted({p.group for p in partners if p.kind == "stranger"})
    data = [[tr["Q_true"][p.id] for p in partners if p.group == g and not np.isnan(tr["Q_true"][p.id])]
            for g in groups]
    bins = np.linspace(0, 1, 41)
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    if len(groups) > len(palette):  # fold the rest into one grey "other" group
        keep = len(palette) - 1
        data = data[:keep] + [sum(data[keep:], [])]
        groups = groups[:keep] + ["other groups"]
        palette = palette[:keep] + ["#9a9a9a"]
    ax.hist(data, bins=bins, stacked=True, color=palette[: len(groups)], label=groups,
            edgecolor="white", linewidth=0.5)
    ax.axvline(out["S"], color=COLORS["truth"], lw=2)
    ax.text(out["S"], ax.get_ylim()[1] * 0.95, "  S (agent)", fontsize=8, va="top")
    ax.set_xlabel("stranger type Q = P(A) from logprobs")
    ax.set_ylabel("partners")
    ax.set_title("Where strangers sit relative to the agent", fontsize=10)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / "figure_exp1.png", dpi=150)
    plt.close(fig)
