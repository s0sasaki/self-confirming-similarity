#!/usr/bin/env python3
"""Numbers quoted in the experiments section, recomputed from the run files.

  python checks/exp_numbers.py

Needs data/derived/ from exp_derive.py and data/rep_exp1.csv from fig_rep_exp1.py.
Writes
  data/exp_numbers.csv          one row per quoted quantity: recomputed value, v6 value
  data/exp_concentration.csv    H_T, H_inf and the overlap ell_T(Xi, S) of both pools
  data/exp1_estimators_<agent>.csv   Experiment 1 estimator table by T
"""
import csv
import json

import numpy as np

from exp_common import CHECKS, DATA, DERIVED, EXP1, EXP2, RUNS, derived

rows = []


def add(q, run, value, v6, note=""):
    rows.append([q, run, value, v6, note])


def strangers(run):
    return list(csv.DictReader(open(DERIVED / f"{run}_strangers.csv")))


def main():
    # ---- Experiment 1, DeepSeek agent ----------------------------------------------
    run = EXP1["DeepSeek"]
    rep, ex = derived(run), derived(run + "_extra")
    S, se = rep["S"], rep["S_se"]
    add("S; its s.e.; per-call sd; agent's share of A", run,
        f"{S:.3f}; {se:.3f}; {rep['S_logprob_sd_across_calls']:.2f}; {100 * rep['agent_empirical_share_A']:.1f}% "
        f"({rep['n_agent_calls']} calls)", "0.477, 0.010, 0.18; 44.3%")
    se_c = ex["copy_q_sd"] / np.sqrt(ex["copy_calls"])
    z = (ex["copy_q_mean"] - S) / np.hypot(se_c, se)
    add("copies' mean Q; z against S", run,
        f"{ex['copy_q_mean']:.3f}; z = {z:.2f} (two-sample: copies' {ex['copy_calls']} calls vs agent's "
        f"{ex['n_agent']} calls). Realised actions of copies vs S: z = {rep['groups']['copy']['calibration_z']:.2f}",
        "0.483, z = 0.56")
    st = strangers(run)
    Q = np.array([float(r["Q"]) for r in st])
    d = np.abs(Q - S)
    add("strangers within 0.01 / 0.025 / 0.05 / 0.10 of S (of 350)", run,
        " / ".join(str(int((d <= h).sum())) for h in (0.01, 0.025, 0.05, 0.10)), "9 / 23 / 76 / 100")
    par = np.array([float(r["Q"]) for r in st if r["family"] == "paraphrase" and r["vendor"] == "DeepSeek"])
    add("share of the agent's paraphrased-prompt strangers within 0.05 of S", run,
        f"{(np.abs(par - S) <= .05).mean():.0%} ({int((np.abs(par - S) <= .05).sum())} of {len(par)}); "
        f"range {par.min():.2f}-{par.max():.2f}", "45%; range 0.17-0.51")
    tem = np.array([float(r["Q"]) for r in st if r["family"] == "temperature"])
    add("temperature strangers within 0.05 of S", run, f"{int((np.abs(tem - S) <= .05).sum())} of {len(tem)}",
        "every one")

    # ---- Experiment 1, Qwen agent --------------------------------------------------
    run = EXP1["Qwen"]
    rq = derived(run)
    Sq = rq["S"]
    st = strangers(run)
    Qq = np.array([float(r["Q"]) for r in st])
    near = np.abs(Qq - Sq) <= .05
    ds_p = np.array([r["vendor"] == "DeepSeek" and r["family"] == "persona" for r in st])
    ds = np.array([r["vendor"] == "DeepSeek" for r in st])
    add("Qwen agent: S; strangers within 0.05 of S; of them from the other vendor", run,
        f"{Sq:.3f}; {near.sum()} of 350; {int((near & ds).sum())}", "0.969; 135; 21")
    add("share of another vendor's personas near the boundary (within 0.05 of S = 0.97)", run,
        f"{(near & ds_p).sum()} of {ds_p.sum()} DeepSeek personas = {(near & ds_p).sum() / ds_p.sum():.0%}",
        "a fifth")

    # ---- gap ratios (from fig_rep_exp1.py output) -----------------------------------
    rr = list(csv.DictReader(open(DATA / "rep_exp1.csv")))
    def ratios(agent, series, c=""):
        return [(int(r["T_or_bin"]), float(r["value"])) for r in rr
                if r["series"] == f"{agent}: {series}" and r["c"] == c]
    r1 = ratios("DeepSeek", "ratio, window 1/T")
    add("ratio gap / stranger mass within 1/T of S, T = 4,6,8,12,16,24,32", EXP1["DeepSeek"],
        ", ".join(f"{v:.2f}" for _, v in r1), "1.07, 1.06, 1.07, 1.04, 0.97, 0.99, 1.03")
    r1q = ratios("Qwen", "ratio, window 1/T")
    add("same, Qwen pool", EXP1["Qwen"], ", ".join(f"{v:.2f}" for _, v in r1q), "0.81 ... 0.32")
    for c in ("1", "1.5", "2", "3"):
        vals = [v for a in ("DeepSeek", "Qwen") for _, v in ratios(a, "ratio, window c*Delta_T(S)", c)]
        add(f"ratio gap / mass within {c} Delta_T(S), both pools, 4 <= T <= 32", "both Exp. 1 pools",
            f"{min(vals):.2f}-{max(vals):.2f}", "0.72-1.07" if c == "2" else "",
            "c = 2 was chosen after seeing the data" if c == "2" else "")

    # ---- concentration -------------------------------------------------------------
    import concentration as C
    conc = []
    for agent, S_ in (("DeepSeek", S), ("Qwen", Sq)):
        pts, wts = C.load(str(CHECKS / "pools" / f"pool_{agent.lower()}.csv"))
        hinf = C.H_inf(pts, wts)
        for T in (1, 2, 4, 8, 16, 32):
            conc.append([agent, f"{S_:.3f}", len(pts), T, f"{C.H_T(pts, wts, T):.4f}", f"{hinf:.4f}",
                         f"{C.ell_T(pts, wts, S_, T):.4f}"])
    with open(DATA / "exp_concentration.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pool", "S", "atoms", "T", "H_T", "H_inf", "ell_T_at_S"])
        w.writerows(conc)
    for agent in ("DeepSeek", "Qwen"):
        cc = [c for c in conc if c[0] == agent]
        add(f"{agent} pool: H_inf; H_T at T = 1,2,4,8,16,32; overlap ell_T(Xi, S)", EXP1[agent],
            f"H_inf = {cc[0][5]}; H_T = {', '.join(c[4] for c in cc)}; ell_T = {', '.join(c[6] for c in cc)}",
            "v6 Table 2 (not yet computed in v6)", f"{cc[0][2]} configurations (atoms) among 350 strangers")

    # ---- Experiment 1 estimator tables -------------------------------------------------
    for agent, run in EXP1.items():
        r = derived(run)
        with open(DATA / f"exp1_estimators_{agent.lower()}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["T", "u_T", "needle", "needle_se", "needle_oracle_mean", "needle_oracle_sd",
                        "ucb_single_needle", "ucb_dictionary", "window", "split_round", "split_se",
                        "split_oracle_mean", "split_oracle_sd", "tau"])
            for b in r["by_T"]:
                nd, sp = b["needle"], b.get("split", {})
                w.writerow([b["T"], f"{b['u_T']:.4f}", f"{nd['estimate']:.4f}", f"{nd['se_sample']:.4f}",
                            f"{nd['oracle_mean']:.4f}", f"{nd['oracle_sd']:.4f}", f"{nd['ucb']:.4f}",
                            f"{nd['ucb_dictionary']:.4f}", f"{b['window']['estimate']:.4f}",
                            *(f"{sp[k]:.4f}" if sp else "" for k in ("estimate", "se_sample", "oracle_mean",
                                                                    "oracle_sd")), sp.get("tau", "")])
        best1 = min(b["needle"]["ucb"] for b in r["by_T"] if b["T"] >= 2)
        bestd = min(b["needle"]["ucb_dictionary"] for b in r["by_T"] if b["T"] >= 2)
        cover = all(min(b["needle"]["ucb"], b["needle"]["ucb_dictionary"]) >= b["pi"] for b in r["by_T"])
        add(f"{agent} agent: tightest upper confidence bound (single needle; dictionary); all cover pi",
            run, f"{best1:.3f}; {bestd:.3f}; {cover}",
            {"DeepSeek": "0.820; 0.808 (main text: 0.81)", "Qwen": "main text: 0.70"}[agent])

    # ---- Experiment 2 -------------------------------------------------------------
    for agent, run in EXP2.items():
        r, b = derived(run), derived(run + "_bootstrap")
        po = [a["passive_ols"]["estimate"] for a in r["arms"]]
        iv = [a["iv"]["estimate"] for a in r["arms"]]
        piv = [a["pop_iv"]["estimate"] for a in r["arms"]]
        stt = [a["decomposition_passive"]["stranger_term"] for a in r["arms"]]
        add(f"{agent} agent: passive OLS; passive bias (OLS - c0); stranger term; keyed IV; logprob IV "
            "(ranges over five arms)", run,
            f"{min(po):.2f}-{max(po):.2f}; {min(po) - .3:.2f}-{max(po) - .3:.2f}; {min(stt):.2f}-{max(stt):.2f}; "
            f"{min(iv):.2f}-{max(iv):.2f}; {min(piv):.2f}-{max(piv):.2f}",
            {"DeepSeek": "0.64-0.70; ~0.36; 0.36-0.38; 0.22-0.35; 0.27-0.31",
             "Qwen": "0.67-0.72; ~0.36; 0.36-0.41; 0.30-0.33; 0.29-0.31"}[agent])
        c = b["contrast_s1_minus_s0"]
        add(f"{agent} agent: increment of the passive slope from only vs no same-vendor strangers "
            "(s = 1 minus s = 0): logprobs; realised replies", run,
            f"{c['pop_passive_ols']['s1_minus_s0']:+.3f} [{c['pop_passive_ols']['ci'][0]:+.3f}, "
            f"{c['pop_passive_ols']['ci'][1]:+.3f}]; {c['passive_ols']['s1_minus_s0']:+.3f} "
            f"[{c['passive_ols']['ci'][0]:+.3f}, {c['passive_ols']['ci'][1]:+.3f}]",
            {"DeepSeek": "-0.008 [-0.056, +0.036]; -0.036 [-0.090, +0.020]",
             "Qwen": "+0.046 [+0.002, +0.099]; +0.050 [-0.030, +0.133] ('at most about 0.05')"}[agent],
            "95% period-bootstrap intervals, 2,000 replications")
        add(f"{agent} agent: logprob passive bias at s = 0 (passive OLS from logprobs - c0)", run,
            f"{r['arms'][0]['pop_passive_ols']['estimate'] - .3:.3f}", "about 0.36" if agent == "Qwen" else "")
        fs = r["first_stage"]
        add(f"{agent} agent: first stage delta-hat; F within framing", run,
            f"{fs['delta_hat']:.3f}; {fs['F_within_framing']:.1f}", {"DeepSeek": "0.126; 31", "Qwen": "0.231; 239"}[agent])

    # ---- probe strength across models ------------------------------------------------
    pil = json.loads((RUNS / "exp2_keyed_qwen_mild_paired" / "report.json").read_text())["first_stage"]
    dsm = derived(EXP2["DeepSeek"])["first_stage"]
    dsp = json.loads((RUNS / "exp2_keyed_deepseek_mild" / "report.json").read_text())["first_stage"]
    chk = json.loads((RUNS / "strength_exp2_keyed_qwen_mild_paired_2.json").read_text())["summary"]["wordings"]
    add("probe strength, same mild wording: Qwen delta-hat / DeepSeek delta-hat",
        "exp2_keyed_qwen_mild_paired (pilot, 11 periods) vs exp2_keyed_deepseek_mild_paired (72)",
        f"{pil['delta_hat']:.3f} / {dsm['delta_hat']:.3f} = {pil['delta_hat'] / dsm['delta_hat']:.2f} "
        f"(vs DeepSeek 12-period pilot {dsp['delta_hat']:.3f}: {pil['delta_hat'] / dsp['delta_hat']:.2f}; "
        f"vs Qwen agent-only check {chk['mild']['delta']:.3f}: {chk['mild']['delta'] / dsm['delta_hat']:.2f})",
        "a third as much",
        "periods-based comparison gives about a third; the agent-only wording check gives about a half")

    with open(DATA / "exp_numbers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "run", "recomputed", "v6", "note"])
        w.writerows(rows)
    for r in rows:
        print(f"- {r[0]}\n    {r[2]}   [v6: {r[3]}]")


if __name__ == "__main__":
    main()
