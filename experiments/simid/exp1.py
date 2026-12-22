"""Experiment 1: repeated matches with a known copy share.

    python -m simid.exp1 probe     --config configs/exp1_deepseek_agent.yaml
    python -m simid.exp1 probe     --config ... --per-provider --models deepseek/deepseek-v4.1-flash
    python -m simid.exp1 probe     --config ... --models qwen/qwen4-35b-a3b z-ai/glm-5.3-flash
    python -m simid.exp1 plan      --config configs/exp1_deepseek_agent.yaml
    python -m simid.exp1 play      --run runs/exp1_deepseek_agent [--limit 200] [--mock]
    python -m simid.exp1 analyze   --run runs/exp1_deepseek_agent
    python -m simid.exp1 simulate  [--run runs/...] --n 500 2000 --T 2 4 6 8 12 16

`plan` freezes the partner pool and the pre-registered analysis (hash in
prereg.json). `play` makes the calls and can be rerun to resume. `analyze`
never changes the pre-registered choices.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .population import Config, build_population, load_population, save_population

ROOT = Path(__file__).resolve().parent.parent


def _backend(cfg: Config, mock: bool):
    if mock:
        from . import game
        from .backend import MockBackend
        return MockBackend(seed=cfg.seed, paraphrases=game.PARAPHRASES)
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    from .backend import OpenRouterBackend
    return OpenRouterBackend(max_concurrency=cfg.max_concurrency)


def _print_probe(rows, cfg, show_calls=True):
    for r in rows:
        tag = r["model"] + (f" @ {r['pinned_provider']}" if r["pinned_provider"] else "")
        print(f"\n{tag}")
        if r["errors"]:
            print(f"   -> ERROR: {r['errors'][0][:400]}")
            continue
        if show_calls:
            for c in r["per_call"]:
                print(f"   {str(c['provider']):<16} reply={c['text']!r:<6} Q={c['Q']}  finish={c['finish']}")
        flags = []
        if r["parsed"] < r["calls"]:
            flags.append("some replies did not parse as A/B (raise max_tokens or turn reasoning off)")
        uses_lp = cfg.q_source_for(r["model"]) == "logprobs"
        if r["logprobs_returned"] < r["calls"] and uses_lp:
            flags.append(f"logprobs on {r['logprobs_returned']}/{r['calls']} calls")
        if len(r["providers"]) > 1:
            flags.append(f"{len(r['providers'])} providers served it: pin one")
        p = r["Q_mean"] if r["Q_mean"] is not None else r["share_A"]
        if p is not None and r["calls"] >= 6 and not (0.02 < p < 0.98):
            flags.append(f"P(A) = {p:.2f} with the agent prompt: fine for a stranger, degenerate as the agent")
        if r.get("calls_Q_ge_095", 0) >= 20:
            exp_b = sum(1 - c["Q"] for c in r["per_call"] if c["Q"] is not None and c["Q"] >= 0.95)
            print(f"   calls with Q >= 0.95: {r['calls_Q_ge_095']}, B replies {r['B_when_Q_ge_095']} "
                  f"(about {exp_b:.1f} expected without truncation)")
        if r["Q_mean"] is not None:
            sd = f"{r['Q_sd']:.3f}" if r["Q_sd"] is not None else "–"
            print(f"   mean Q = {r['Q_mean']:.3f}, sd of per-call Q (serving noise) = {sd}, "
                  f"share A = {r['share_A']:.2f} over {r['parsed']} replies")
        print("   -> " + ("OK" if not flags else "; ".join(flags)))


def _save_probe(cfg, rows, tag):
    """Keep every probe result: runs/probes/<time>_<config>_<tag>.json"""
    out = Path("runs/probes")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    f = out / f"{stamp}_{cfg.run_name}_{tag}.json"
    f.write_text(json.dumps({"config_run_name": cfg.run_name, "sampling": getattr(cfg, "sampling", None),
                             "rows": rows}, indent=1))
    print(f"\n(saved {f})")


def cmd_probe(a):
    from .runner import list_endpoints, probe, probe_providers
    cfg = Config.load(a.config)
    backend = _backend(cfg, a.mock)
    show = a.calls <= 10 and not a.quiet
    if not a.per_provider:
        rows = asyncio.run(probe(backend, cfg, a.calls, a.models))
        if a.json:
            print(json.dumps(rows, indent=1))
        _print_probe(rows, cfg, show)
        if not a.mock:
            _save_probe(cfg, rows, "probe")
        return
    for model in (a.models or cfg.all_models()):
        provs = list(a.providers or [])
        n_ep = {}
        if not provs and not a.mock:
            eps = list_endpoints(model)
            print(f"\n== {model}: {len(eps)} endpoints listed by OpenRouter")
            for e in eps:
                print(f"   {str(e['provider']):<16} tag={e['tag']!s:<28} quant={e['quantization']!s:<8} "
                      f"logprobs={e['logprobs']} status={e['status']}")
            for e in eps:
                n_ep[e["provider"]] = n_ep.get(e["provider"], 0) + 1
            provs = [e["provider"] for e in eps if e["logprobs"] or a.all]
        provs = list(dict.fromkeys(provs))          # each provider name once
        if a.mock and not provs:
            provs = ["mock"]
        if not provs:
            print(f"   no endpoint for {model} advertises logprobs; it needs q_source: sampling")
            continue
        rows = asyncio.run(probe_providers(backend, cfg, model, provs, a.calls))
        if a.json:
            print(json.dumps(rows, indent=1))
        _print_probe(rows, cfg, show)
        if not a.mock:
            _save_probe(cfg, rows, "providers_" + model.replace("/", "_"))
        usable = [r for r in rows if not r["errors"] and r["logprobs_returned"] == r["calls"]]
        usable.sort(key=lambda r: (n_ep.get(r["pinned_provider"], 1) > 1, r["Q_sd"] or 0))
        print(f"\n   ranking for {model} (logprobs on every call; one endpoint first, then lowest serving noise):")
        print(f"   {'provider':<18}{'endpoints':>9}{'mean Q':>9}{'sd Q':>8}{'share A':>9}")
        for r in usable:
            print(f"   {r['pinned_provider']:<18}{n_ep.get(r['pinned_provider'], '?'):>9}"
                  f"{r['Q_mean']:>9.3f}{(r['Q_sd'] or 0):>8.3f}{r['share_A']:>9.2f}")
        if not usable:
            print("   none: use q_source: sampling for this model")
        print("   For the agent's model also prefer mean Q well inside (0.1, 0.9). A provider name "
              "with several endpoints may switch between them; pinning by its tag may fix that.")


def cmd_endpoints(a):
    """Which providers serve a model, and which parameters each accepts."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    from .runner import list_endpoints
    want = ["logprobs", "top_logprobs", "top_p", "top_k", "min_p", "temperature", "reasoning"]
    for model in a.models:
        eps = list_endpoints(model)
        print(f"\n== {model}: {len(eps)} endpoints")
        print(f"   {'provider':<18}{'tag':<26}" + "".join(f"{w:>13}" for w in want))
        for e in eps:
            sp = set(e["supported_parameters"])
            print(f"   {str(e['provider']):<18}{str(e['tag']):<26}" +
                  "".join(f"{('yes' if w in sp else '-'):>13}" for w in want))


def cmd_plan(a):
    cfg = Config.load(a.config)
    run_dir = Path(a.runs) / cfg.run_name
    if run_dir.exists() and not a.force:
        sys.exit(f"{run_dir} exists; use --force to overwrite the plan (only before playing)")
    if (run_dir / "rounds.jsonl").exists():
        sys.exit("rounds.jsonl exists: refusing to re-plan a run that has data")
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, run_dir / "config.yaml")
    partners = build_population(cfg)
    pop_hash = save_population(run_dir / "population.json", partners)
    analysis = {"T_list": list(range(1, cfg.T_max + 1)), "T_primary": None, "alpha": 0.05,
                "window_h": None, "split_tau": None, "needle_dictionary_m": None}
    analysis.update(cfg.analysis or {})
    if analysis["T_primary"] is None:
        import math
        analysis["T_primary"] = max(2, 2 * round(math.log(cfg.n_partners) / 2))
    body = {"created": datetime.now(timezone.utc).isoformat(), "population_sha256": pop_hash,
            "config_sha256": hashlib.sha256((run_dir / "config.yaml").read_bytes()).hexdigest(),
            "analysis": analysis}
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    (run_dir / "prereg.json").write_text(json.dumps(body, indent=1))
    n_calls = cfg.agent_calibration_calls + cfg.n_partners * cfg.T_max
    if cfg.calibration_calls_per_config:
        n_cfg = len({p.config_key for p in partners
                     if p.kind == "stranger" and cfg.q_source_for(p.model) == "sampling"})
        n_calls += n_cfg * cfg.calibration_calls_per_config
        print(f"sampling-calibrated stranger configs: {n_cfg} x {cfg.calibration_calls_per_config} calls")
    for m in cfg.all_models():
        print(f"  {m}: Q from {cfg.q_source_for(m)}")
    kinds = {}
    for p in partners:
        kinds[p.group] = kinds.get(p.group, 0) + 1
    print(f"planned {run_dir}: {len(partners)} partners {kinds}")
    print(f"pre-registered analysis: {analysis}")
    print(f"calls needed (before invalid-reply retries): {n_calls}")


def cmd_play(a):
    from .runner import build_tasks, load_done, run_tasks
    run_dir = Path(a.run)
    cfg = Config.load(run_dir / "config.yaml")
    bad = cfg.pinning_problems()
    if bad and not (a.mock or a.allow_unpinned):
        sys.exit("not pinned to exactly one provider (with allow_fallbacks: false): "
                 + ", ".join(bad) + "\nSet models.<model>.provider.order in the config "
                 "(run `probe --per-provider`), re-plan, or pass --allow-unpinned.")
    partners = load_population(run_dir / "population.json")
    out = run_dir / "rounds.jsonl"
    tasks = build_tasks(cfg, partners, load_done(out))
    if tasks and not a.mock:
        from . import game
        from .runner import preflight
        bad = asyncio.run(preflight(_backend(cfg, False), cfg, sorted({t["model"] for t in tasks}),
                                    game.GAME_PROMPTS[cfg.game]))
        if bad:
            for m, e in bad.items():
                print(f"preflight failed for {m}: {e[:400]}")
            sys.exit("Nothing was run. Fix the request settings (see `python -m simid.exp1 endpoints "
                     "--models ...`) and run play again.")
    print(f"{len(tasks)} calls to make" + (f" (limited to {a.limit})" if a.limit else ""))
    if not tasks:
        return
    stats = asyncio.run(run_tasks(_backend(cfg, a.mock), cfg, tasks, out, a.limit))
    print("done:", stats)


def cmd_analyze(a):
    from .analysis import analyze
    out = analyze(Path(a.run), make_figures=not a.no_figures)
    print((Path(a.run) / "report.md").read_text())


def cmd_simulate(a):
    from . import simulate as sim
    law = sim.law_from_report(a.run) if a.run else sim.synthetic_law(a.S, a.q, a.a, a.b, a.clones)
    out_dir = Path(a.out or (Path(a.run) / "montecarlo" if a.run else "runs/montecarlo_synthetic"))
    print(sim.run(out_dir, law, a.n, a.T, a.reps, a.seed))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m simid.exp1", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("probe", help="check models: logprobs, parsing, provider")
    s.add_argument("--config", required=True)
    s.add_argument("--calls", type=int, default=6)
    s.add_argument("--mock", action="store_true")
    s.add_argument("--json", action="store_true", help="also print the raw result")
    s.add_argument("--quiet", action="store_true", help="do not list individual calls")
    s.add_argument("--per-provider", action="store_true",
                   help="pin each provider in turn (from OpenRouter's endpoint list)")
    s.add_argument("--models", "--model", dest="models", nargs="+", default=None,
                   help="probe these models instead of the config's (any OpenRouter id)")
    s.add_argument("--providers", nargs="+", default=None,
                   help="with --per-provider: these provider names instead of the listing")
    s.add_argument("--all", action="store_true",
                   help="with --per-provider: also try endpoints that do not list logprobs")
    s.set_defaults(f=cmd_probe)

    s = sub.add_parser("endpoints", help="list providers and the parameters each accepts")
    s.add_argument("--models", nargs="+", required=True)
    s.set_defaults(f=cmd_endpoints)

    s = sub.add_parser("plan", help="freeze partner pool and pre-registered analysis")
    s.add_argument("--config", required=True)
    s.add_argument("--runs", default="runs")
    s.add_argument("--force", action="store_true")
    s.set_defaults(f=cmd_plan)

    s = sub.add_parser("play", help="make the API calls (resumable)")
    s.add_argument("--run", required=True)
    s.add_argument("--limit", type=int, default=None, help="only make this many calls (pilot)")
    s.add_argument("--mock", action="store_true", help="offline mock model instead of OpenRouter")
    s.add_argument("--allow-unpinned", action="store_true",
                   help="run even if a model is not pinned to one provider (breaks H1)")
    s.set_defaults(f=cmd_play)

    s = sub.add_parser("analyze", help="estimates vs ground truth")
    s.add_argument("--run", required=True)
    s.add_argument("--no-figures", action="store_true")
    s.set_defaults(f=cmd_analyze)

    s = sub.add_parser("simulate", help="offline Monte Carlo of the estimators")
    s.add_argument("--run", default=None, help="use the measured pool of this run as the type law")
    s.add_argument("--n", type=int, nargs="+", default=[500])
    s.add_argument("--T", type=int, nargs="+", default=[2, 4, 6, 8, 12, 16])
    s.add_argument("--reps", type=int, default=2000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--S", type=float, default=0.6)
    s.add_argument("--q", type=float, default=0.3)
    s.add_argument("--a", type=float, default=2.0)
    s.add_argument("--b", type=float, default=3.0)
    s.add_argument("--clones", type=float, default=0.0)
    s.add_argument("--out", default=None)
    s.set_defaults(f=cmd_simulate)

    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
