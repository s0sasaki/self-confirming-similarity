"""Experiment 2: keyed probe versus passive regression (Proposition 3.4, Remark 3.5).

    python -m simid.exp2 plan     --config configs/exp2_keyed_deepseek.yaml
    python -m simid.exp2 play     --run runs/exp2_keyed_deepseek [--periods 12] [--mock]
    python -m simid.exp2 analyze  --run runs/exp2_keyed_deepseek
    python -m simid.exp2 strength --config configs/exp2_keyed_qwen_mild.yaml   # wording check

Design. Periods t run one after another; within a period every call is made at
once, as simultaneous matches would be. Each period has
  - a public framing eta_t (the common shock), shown to everyone;
  - a public Round ID (nonce), shown to everyone;
  - a key state: passive (no protocol) or keyed, where the lineage's harness
    computes k_t = +/-1 from HMAC(secret key, nonce) and the lineage's system
    prompt says LEAN A or LEAN B. Strangers have no key.
Calls per period: the agent (its own policy x_t, read from logprobs), copies
(same system prompt as the agent, so the same signal), and two stranger pools,
same-vendor and other-vendor. Analysis arms mix the pools at several
same-vendor shares, always with copy share pi.

Periods come in blocks; each block holds every framing once passive, once with
k = +1 and once with k = -1 (nonces are redrawn until the HMAC bit gives the
planned sign, so k is balanced against the framing). `--periods 12` runs the
first block as a pilot.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import secrets
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import game
from .population import Config, _prompt_pool

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Exp2Config:
    run_name: str
    seed: int
    agent: dict
    stranger_pools: dict                      # {same_vendor: {...}, other_vendor: {...}}
    models: dict = field(default_factory=dict)
    copy_share: float = 0.3
    copies_per_period: int = 12
    agent_calls_per_period: int = 24
    replicates: int = 6
    same_vendor_shares: list = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    framings: list | None = None
    game: str = "pd_framed_v1"
    key_protocol: str = "strong"              # wording of the signal: game.KEY_PROTOCOLS
    # True: within a block, the passive, k=+1 and k=-1 periods of a framing get
    # the same stranger personas, so stranger composition cancels in every key
    # comparison; the analysis then resamples these triplets as units.
    paired_strangers: bool = False
    sampling: dict | None = None              # see population.Config.sampling
    q_source: str = "logprobs"
    logprob_temperature_scaling: bool = True
    max_tokens: int = 4
    top_logprobs: int = 10
    max_invalid_retries: int = 3
    max_concurrency: int = 16
    mock: dict = field(default_factory=dict)  # MockBackend settings for --mock
    analysis: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path):
        return cls(**yaml.safe_load(Path(path).read_text()))

    # reuse the Experiment 1 helpers that only read models / q_source / agent
    request_options = Config.request_options
    q_source_for = Config.q_source_for
    sampling_for = Config.sampling_for
    pinning_problems = Config.pinning_problems
    agent_prompt = Config.agent_prompt

    def all_models(self):
        ms = [self.agent["model"]] + [p["model"] for p in self.stranger_pools.values()]
        return list(dict.fromkeys(ms))

    @property
    def strangers_per_period(self) -> int:
        return round(self.copies_per_period * (1 - self.copy_share) / self.copy_share)

    def framing_list(self):
        return list(self.framings or game.FRAMINGS)


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def _nonce_with_bit(rng, key, want):
    while True:
        nonce = "%016x" % rng.getrandbits(64)
        if want == 0 or game.key_bit(key, nonce) == want:
            return nonce


def build_plan(cfg: Exp2Config, secret_key: str) -> list[dict]:
    rng = random.Random(cfg.seed)
    framings = cfg.framing_list()
    base = cfg.agent_prompt()
    t_agent = float(cfg.agent.get("temperature", 1.0))
    n_s = cfg.strangers_per_period
    pools = {name: (spec["model"], _prompt_pool(spec.get("prompts", "personas"), base),
                    float(spec.get("temperature", 1.0)))
             for name, spec in cfg.stranger_pools.items()}
    if set(pools) != {"same_vendor", "other_vendor"}:
        raise SystemExit("stranger_pools needs exactly same_vendor and other_vendor")
    periods = []
    for b in range(cfg.replicates):
        cells = [(f, ks) for f in range(len(framings)) for ks in (0, 1, -1)]
        rng.shuffle(cells)
        shared = {f: {name: [rng.choice(prompts) for _ in range(n_s)]
                      for name, (model, prompts, temp) in pools.items()}
                  for f in range(len(framings))} if cfg.paired_strangers else None
        for f, ks in cells:
            nonce = _nonce_with_bit(rng, secret_key, ks)
            sys_prompt, k = game.lineage_prompt(base, secret_key if ks else None, nonce,
                                                game.KEY_PROTOCOLS[cfg.key_protocol])
            assert k == ks
            tasks = [dict(kind="agent", idx=i, model=cfg.agent["model"], system_prompt=sys_prompt,
                          temperature=t_agent) for i in range(cfg.agent_calls_per_period)]
            tasks += [dict(kind="copy", idx=i, model=cfg.agent["model"], system_prompt=sys_prompt,
                           temperature=t_agent) for i in range(cfg.copies_per_period)]
            for name, (model, prompts, temp) in pools.items():
                chosen = shared[f][name] if shared else [rng.choice(prompts) for _ in range(n_s)]
                tasks += [dict(kind=name, idx=i, model=model, system_prompt=chosen[i],
                               temperature=temp) for i in range(n_s)]
            periods.append(dict(t=len(periods), block=b, framing=f, k=k, nonce=nonce,
                                user_prompt=game.FRAMED_GAME_PROMPTS[cfg.game].format(
                                    nonce=nonce, framing=framings[f]),
                                tasks=tasks))
    return periods


def cmd_plan(a):
    cfg = Exp2Config.load(a.config)
    run_dir = Path(a.runs) / cfg.run_name
    if (run_dir / "rounds.jsonl").exists():
        sys.exit("rounds.jsonl exists: refusing to re-plan a run that has data")
    if run_dir.exists() and not a.force:
        sys.exit(f"{run_dir} exists; use --force to overwrite the plan (only before playing)")
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, run_dir / "config.yaml")
    secret_key = secrets.token_hex(16)
    (run_dir / "secret_key.txt").write_text(secret_key + "\n")
    periods = build_plan(cfg, secret_key)
    (run_dir / "plan.json").write_text(json.dumps(periods))
    analysis = {"bootstrap": 2000, "alpha": 0.05}
    analysis.update(cfg.analysis or {})
    body = {"created": datetime.now(timezone.utc).isoformat(),
            "plan_sha256": hashlib.sha256((run_dir / "plan.json").read_bytes()).hexdigest(),
            "config_sha256": hashlib.sha256((run_dir / "config.yaml").read_bytes()).hexdigest(),
            "estimands": {"truth": "c0 = copy_share (rho0 = 0: private seeds)",
                          "passive_ols": "slope of mean partner play on own policy x_t, passive periods",
                          "keyed_ols": "same slope, keyed periods",
                          "iv": "Cov(partner play, k_t) / Cov(x_t, k_t), keyed periods"},
            "same_vendor_shares": cfg.same_vendor_shares, "analysis": analysis}
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    (run_dir / "prereg.json").write_text(json.dumps(body, indent=1))
    n_calls = sum(len(p["tasks"]) for p in periods)
    print(f"planned {run_dir}: {len(periods)} periods in {cfg.replicates} blocks of "
          f"{len(periods) // cfg.replicates}; per period {cfg.agent_calls_per_period} agent + "
          f"{cfg.copies_per_period} copy + 2 x {cfg.strangers_per_period} stranger calls")
    print(f"copy share per arm = {cfg.copies_per_period}/"
          f"{cfg.copies_per_period + cfg.strangers_per_period} = "
          f"{cfg.copies_per_period / (cfg.copies_per_period + cfg.strangers_per_period):.3f}")
    print(f"calls needed (before invalid-reply retries): {n_calls}; pilot (--periods "
          f"{len(periods) // cfg.replicates}) = {sum(len(p['tasks']) for p in periods[:len(periods) // cfg.replicates])}")


# ---------------------------------------------------------------------------
# play
# ---------------------------------------------------------------------------

def _backend(cfg: Exp2Config, mock: bool):
    if mock:
        from .backend import MockBackend
        m = dict(cfg.mock or {})
        fe = m.pop("framing_effects", None)
        if isinstance(fe, list):  # effects listed in framing order
            fe = dict(zip(cfg.framing_list(), fe))
        return MockBackend(seed=cfg.seed, paraphrases=game.PARAPHRASES, framing_effects=fe, **m)
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    from .backend import OpenRouterBackend
    return OpenRouterBackend(max_concurrency=cfg.max_concurrency)


async def _run(backend, cfg, periods, out_path, done):
    from .runner import play_one
    import time
    t0 = time.time()
    stats = {"calls": 0, "errors": 0, "invalid": 0}
    with open(out_path, "a") as f:
        for i, p in enumerate(periods):
            todo = [x for x in p["tasks"]
                    if f"{x['kind']}|{x['idx']}|{p['t']}" not in done]
            if not todo:
                continue
            recs = await asyncio.gather(*[
                play_one(backend, cfg, kind=x["kind"], partner_id=x["idx"], rnd=p["t"],
                         model=x["model"], system_prompt=x["system_prompt"],
                         temperature=x["temperature"], user_prompt=p["user_prompt"])
                for x in todo])
            for r in recs:
                r.update(period=p["t"], framing=p["framing"], k=p["k"])
                f.write(json.dumps(r) + "\n")
                stats["calls"] += 1
                stats["errors"] += bool(r.get("error"))
                stats["invalid"] += r["action"] is None and not r.get("error")
            f.flush()
            print(f"  period {i + 1}/{len(periods)} (t={p['t']}, framing {p['framing']}, "
                  f"k={p['k']:+d}): {len(recs)} calls  errors={stats['errors']} "
                  f"invalid={stats['invalid']}  {time.time() - t0:.0f}s", flush=True)
    from .runner import _close
    await _close(backend)
    return stats


def load_done(path: Path) -> set[str]:
    from .runner import read_jsonl
    return {f"{r['kind']}|{r['partner_id']}|{r['period']}" for r in read_jsonl(path)
            if r.get("action") is not None}


def cmd_play(a):
    run_dir = Path(a.run)
    cfg = Exp2Config.load(run_dir / "config.yaml")
    bad = cfg.pinning_problems()
    if bad and not (a.mock or a.allow_unpinned):
        sys.exit("not pinned to exactly one provider: " + ", ".join(bad))
    periods = json.loads((run_dir / "plan.json").read_text())
    if a.periods:
        periods = periods[: a.periods]
    out = run_dir / "rounds.jsonl"
    done = load_done(out)
    n = sum(1 for p in periods for x in p["tasks"] if f"{x['kind']}|{x['idx']}|{p['t']}" not in done)
    print(f"{n} calls to make over {len(periods)} periods")
    if n and not a.mock:
        from .runner import preflight
        models = sorted({x["model"] for p in periods for x in p["tasks"]})
        bad = asyncio.run(preflight(_backend(cfg, False), cfg, models, periods[0]["user_prompt"]))
        if bad:
            for m, e in bad.items():
                print(f"preflight failed for {m}: {e[:400]}")
            sys.exit("Nothing was run. Fix the request settings and run play again.")
    if n:
        print("done:", asyncio.run(_run(_backend(cfg, a.mock), cfg, periods, out, done)))


# ---------------------------------------------------------------------------
# strength: calibrate the key wording on the agent alone
# ---------------------------------------------------------------------------

async def _strength(backend, cfg, wordings, n, seed, nonces=1):
    from .runner import play_one
    rng = random.Random(seed)
    key = secrets.token_hex(16)        # a throwaway key, never used by any run
    base = cfg.agent_prompt()
    t_agent = float(cfg.agent.get("temperature", 1.0))
    framings = cfg.framing_list()
    cells = [(None, f, 0) for f in range(len(framings))]
    cells += [(w, f, k) for w in wordings for f in range(len(framings)) for k in (1, -1)]
    jobs = []
    for w, f, k in cells:
        for j in range(nonces):        # several Round IDs per cell: the ID itself moves some models
            nonce = _nonce_with_bit(rng, key, k)
            sp, kk = game.lineage_prompt(base, key if k else None, nonce,
                                         game.KEY_PROTOCOLS[w] if w else game.KEY_PROTOCOL)
            up = game.FRAMED_GAME_PROMPTS[cfg.game].format(nonce=nonce, framing=framings[f])
            jobs += [((w, f, k, j), dict(kind="strength", partner_id=i, rnd=j, model=cfg.agent["model"],
                                         system_prompt=sp, temperature=t_agent, user_prompt=up))
                     for i in range(n)]
    rng.shuffle(jobs)                   # every cell sees the same mix of serving conditions
    recs = await asyncio.gather(*[play_one(backend, cfg, **j) for _, j in jobs])
    from .runner import _close
    await _close(backend)
    out = {}
    for (cell, _), r in zip(jobs, recs):
        out.setdefault(cell, []).append(r)
    return out


def cmd_strength(a):
    """Agent-only calls: P(A) by framing under LEAN A and LEAN B for each wording.
    Each cell uses several Round IDs; uncertainty is computed across IDs, since the
    ID string itself can shift a model's P(A) (Qwen4 35B-A3B, 2026-12-04)."""
    import numpy as np
    cfg = Exp2Config.load(a.config)
    bad = cfg.pinning_problems()
    if bad and not a.mock:
        sys.exit("not pinned to exactly one provider: " + ", ".join(bad))
    for w in a.wordings:
        if w not in game.KEY_PROTOCOLS:
            sys.exit(f"unknown wording {w!r}; choose from {sorted(game.KEY_PROTOCOLS)}")
    nf = len(cfg.framing_list())
    n_calls = nf * (1 + 2 * len(a.wordings)) * a.nonces * a.calls
    print(f"{n_calls} agent calls ({cfg.agent['model']}): {a.nonces} Round IDs x {a.calls} calls per cell")
    res = asyncio.run(_strength(_backend(cfg, a.mock), cfg, a.wordings, a.calls, cfg.seed + 1, a.nonces))

    def stat(w, f, k):
        per_id = []
        for j in range(a.nonces):
            q = [r["q_logprob"] for r in res.get((w, f, k, j), []) if r.get("q_logprob") is not None]
            if q:
                per_id.append(float(np.mean(q)))
        per_id = np.array(per_id)
        se = float(per_id.std(ddof=1) / np.sqrt(len(per_id))) if len(per_id) > 1 else float("nan")
        return float(per_id.mean()), se, per_id

    within = [np.std([r["q_logprob"] for r in rs if r.get("q_logprob") is not None], ddof=1)
              for rs in res.values() if len(rs) > 1]
    between = [stat(w, f, k)[2].std(ddof=1) for (w, f, k) in {c[:3] for c in res} if a.nonces > 1]
    summary = {"config": str(a.config), "agent": cfg.agent["model"], "calls_per_id": a.calls,
               "ids_per_cell": a.nonces, "passive": [stat(None, f, 0)[0] for f in range(nf)],
               "median_sd_within_id": float(np.median(within)) if within else None,
               "median_sd_between_ids": float(np.median(between)) if between else None,
               "wordings": {}}
    print(f"\npassive P(A) by framing: " + "  ".join(f"{x:.3f}" for x in summary["passive"]))
    if between:
        print(f"P(A) sd within one Round ID {summary['median_sd_within_id']:.3f}, "
              f"between Round IDs {summary['median_sd_between_ids']:.3f} (medians over cells)")
    print(f"\n{'wording':<8}{'framing':>8}{'LEAN B':>9}{'LEAN A':>9}{'A - B':>8}{'se':>7}")
    for w in a.wordings:
        gaps, ses, rows = [], [], []
        for f in range(nf):
            mb, sb, _ = stat(w, f, -1)
            ma, sa, _ = stat(w, f, 1)
            se = float(np.hypot(sa, sb))
            gaps.append(ma - mb)
            ses.append(se)
            rows.append({"framing": f, "lean_B": mb, "lean_A": ma, "gap": ma - mb, "gap_se": se})
            print(f"{w:<8}{f:>8}{mb:>9.3f}{ma:>9.3f}{ma - mb:>+8.3f}{se:>7.3f}")
        delta = float(np.mean(gaps) / 2)
        delta_se = float(np.sqrt(np.sum(np.square(ses))) / (2 * nf))
        sat = sum(r["lean_A"] > 0.98 for r in rows) + sum(r["lean_B"] < 0.02 for r in rows)
        # rough: the DeepSeek main run had delta 0.126 and IV half-widths ~0.10
        hw = 0.10 * 0.126 / delta if delta > 0 else float("inf")
        summary["wordings"][w] = {"rows": rows, "delta": delta, "delta_se": delta_se,
                                  "saturated_cells": sat, "projected_iv_halfwidth": hw}
        print(f"{'':<8}delta = {delta:.3f} (se {delta_se:.3f}); cells at the boundary: {sat}/{2 * nf}; "
              f"projected IV 95% half-width for 72 periods ~ {hw:.2f}\n")
    out = Path(a.out or f"runs/strength_{cfg.run_name}.json")
    if out.exists() and not a.out:
        i = 2
        while out.with_name(f"{out.stem}_{i}.json").exists():
            i += 1
        out = out.with_name(f"{out.stem}_{i}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = [dict(r, cell=[c[0], c[1], c[2], c[3]]) for c, rs in res.items() for r in rs]
    out.write_text(json.dumps({"summary": summary, "calls": raw}))
    print(f"saved {out}. The projection scales the DeepSeek main run's interval by 0.126/delta; "
          "Round-ID noise in the main run can make the real interval wider.")


def cmd_analyze(a):
    from .analysis2 import analyze
    analyze(Path(a.run), make_figures=not a.no_figures)
    print((Path(a.run) / "report.md").read_text())


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m simid.exp2", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan")
    s.add_argument("--config", required=True)
    s.add_argument("--runs", default="runs")
    s.add_argument("--force", action="store_true")
    s.set_defaults(f=cmd_plan)
    s = sub.add_parser("play")
    s.add_argument("--run", required=True)
    s.add_argument("--periods", type=int, default=None, help="only the first N periods (pilot)")
    s.add_argument("--mock", action="store_true")
    s.add_argument("--allow-unpinned", action="store_true")
    s.set_defaults(f=cmd_play)
    s = sub.add_parser("strength", help="calibrate the key wording on agent-only calls")
    s.add_argument("--config", required=True)
    s.add_argument("--wordings", nargs="+", default=["mild", "medium", "strong"])
    s.add_argument("--nonces", type=int, default=6, help="Round IDs per framing x key cell")
    s.add_argument("--calls", type=int, default=4, help="calls per Round ID")
    s.add_argument("--out", default=None)
    s.add_argument("--mock", action="store_true")
    s.set_defaults(f=cmd_strength)
    s = sub.add_parser("analyze")
    s.add_argument("--run", required=True)
    s.add_argument("--no-figures", action="store_true")
    s.set_defaults(f=cmd_analyze)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
