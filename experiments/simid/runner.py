"""Running the calls: probe, agent calibration, partner rounds, and (in sampling
mode) per-configuration calibration. Results are appended to rounds.jsonl and a
rerun resumes where it stopped."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from . import game
from .population import Config, Partner, config_key


def _task_key(kind, partner_id, rnd, ckey):
    return f"{kind}|{partner_id}|{rnd}|{ckey}"


def read_jsonl(path: Path) -> list[dict]:
    """Records of a JSONL log; a line cut off by an interruption is skipped (its
    call is then simply made again on resume)."""
    out = []
    if path.exists():
        for i, line in enumerate(path.read_text().splitlines()):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"note: skipping an incomplete line {i + 1} in {path}")
    return out


def load_done(path: Path) -> set[str]:
    return {r["key"] for r in read_jsonl(path) if r.get("action") is not None}


async def _close(backend):
    close = getattr(backend, "aclose", None)
    if close is not None:
        try:
            await close()
        except Exception:
            pass


async def play_one(backend, cfg: Config, *, kind, partner_id, rnd, model, system_prompt,
                   temperature, user_prompt, provider_override=None):
    opts = cfg.request_options(model)
    if provider_override is not None:
        opts["provider"] = provider_override
    attempts, rec, action = 0, {}, None
    while attempts <= cfg.max_invalid_retries:
        attempts += 1
        rec = await backend.query(model=model, system_prompt=system_prompt,
                                  user_prompt=user_prompt, temperature=temperature,
                                  max_tokens=cfg.max_tokens, top_logprobs=cfg.top_logprobs,
                                  want_logprobs=cfg.q_source_for(model) == "logprobs",
                                  sampling=cfg.sampling_for(model), **opts)
        if rec.get("error"):
            break
        action = game.parse_action(rec.get("text"))
        if action is not None:
            break
    q, mass, note = game.q_from_top_logprobs(rec.get("top_logprobs"), temperature,
                                             cfg.logprob_temperature_scaling)
    ckey = config_key(model, system_prompt, temperature)
    return {
        "key": _task_key(kind, partner_id, rnd, ckey), "kind": kind,
        "partner_id": partner_id, "round": rnd, "config_key": ckey, "model": model,
        "temperature": temperature, "action": action, "attempts": attempts,
        "q_logprob": q, "valid_mass": mass, "lp_note": note,
        **{k: rec.get(k) for k in ("text", "top_logprobs", "response_model", "provider",
                                   "system_fingerprint", "finish_reason", "usage",
                                   "timestamp", "error")},
    }


def build_tasks(cfg: Config, partners: list[Partner], done: set[str]):
    agent_model = cfg.agent["model"]
    agent_prompt = cfg.agent_prompt()
    agent_t = float(cfg.agent.get("temperature", 1.0))
    tasks = []

    def add(kind, pid, r, model, prompt, t):
        k = _task_key(kind, pid, r, config_key(model, prompt, t))
        if k not in done:
            tasks.append(dict(kind=kind, partner_id=pid, rnd=r, model=model,
                              system_prompt=prompt, temperature=t))

    for r in range(cfg.agent_calibration_calls):
        add("agent", -1, r, agent_model, agent_prompt, agent_t)
    for r in range(cfg.T_max):          # round-major order: a partial run has
        for p in partners:              # every partner at the same depth
            add("partner", p.id, r, p.model, p.system_prompt, p.temperature)
    if cfg.calibration_calls_per_config > 0:
        # Q of strangers whose model gives no logprobs is measured by extra calls
        # per distinct (model, prompt, temperature); copies share S, which comes
        # from the agent-calibration calls.
        seen = {}
        for p in partners:
            if p.kind == "stranger" and cfg.q_source_for(p.model) == "sampling":
                seen.setdefault(p.config_key, p)
        for ck, p in seen.items():
            for r in range(cfg.calibration_calls_per_config):
                add("calib", -1, r, p.model, p.system_prompt, p.temperature)
    if cfg.call_order == "random":
        import random
        random.Random(f"{cfg.seed}-order-{len(done)}").shuffle(tasks)
    elif cfg.call_order != "round_major":
        raise ValueError(f"unknown call_order {cfg.call_order!r}")
    return tasks


async def run_tasks(backend, cfg: Config, tasks, out_path: Path, limit: int | None = None):
    user_prompt = game.GAME_PROMPTS[cfg.game]
    if limit is not None:
        tasks = tasks[:limit]
    total, t0 = len(tasks), time.time()
    lock = asyncio.Lock()
    stats = {"done": 0, "invalid": 0, "errors": 0}
    err_by_model = {}
    with open(out_path, "a") as f:
        async def worker(t):
            rec = await play_one(backend, cfg, user_prompt=user_prompt, **t)
            async with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                stats["done"] += 1
                stats["errors"] += bool(rec.get("error"))
                if rec.get("error"):
                    d = err_by_model.setdefault(rec["model"], {})
                    msg = rec["error"][:160]
                    d[msg] = d.get(msg, 0) + 1
                stats["invalid"] += rec["action"] is None and not rec.get("error")
                if stats["done"] % 100 == 0 or stats["done"] == total:
                    print(f"  {stats['done']}/{total} calls  "
                          f"errors={stats['errors']} invalid={stats['invalid']}  "
                          f"{time.time() - t0:.0f}s", flush=True)
        # bounded queue of coroutines; the backend's semaphore limits concurrency
        chunk = 2000
        try:
            for i in range(0, total, chunk):
                await asyncio.gather(*(worker(t) for t in tasks[i:i + chunk]))
        finally:
            await _close(backend)
    for m, msgs in err_by_model.items():
        n = sum(msgs.values())
        top = max(msgs, key=msgs.get)
        print(f"  ERRORS for {m}: {n} calls failed; most common: {top}")
    if err_by_model:
        print("  Failed calls are retried by running `play` again (after fixing the cause).")
    return stats


def _summarise(model, recs, provider=None):
    qs = [r["q_logprob"] for r in recs if r["q_logprob"] is not None]
    parsed = [r["action"] for r in recs if r["action"] is not None]
    return {
        "model": model,
        "pinned_provider": provider,
        "errors": [r["error"] for r in recs if r.get("error")][:2],
        "parsed": len(parsed),
        "calls": len(recs),
        "share_A": sum(parsed) / len(parsed) if parsed else None,
        "logprobs_returned": len(qs),
        "Q_mean": sum(qs) / len(qs) if qs else None,
        "Q_spread": (max(qs) - min(qs)) if qs else None,
        # provider-side truncation check: with top_p < 1 a token below 1 - top_p is never sampled
        "B_when_Q_ge_095": sum(1 for r in recs if r["q_logprob"] is not None and r["q_logprob"] >= 0.95 and r["action"] == 0),
        "calls_Q_ge_095": sum(1 for r in recs if r["q_logprob"] is not None and r["q_logprob"] >= 0.95 and r["action"] is not None),
        "Q_sd": (sum((q - sum(qs) / len(qs)) ** 2 for q in qs) / (len(qs) - 1)) ** 0.5 if len(qs) > 1 else None,
        "per_call": [{"provider": r["provider"], "text": r["text"],
                      "Q": None if r["q_logprob"] is None else round(r["q_logprob"], 4),
                      "finish": r["finish_reason"]} for r in recs],
        "response_models": sorted({str(r["response_model"]) for r in recs}),
        "providers": sorted({str(r["provider"]) for r in recs}),
    }


async def probe(backend, cfg: Config, n_calls: int = 6, models=None):
    """Each model with its configured request options and the agent's prompt:
    logprobs present, replies parse, P(A) away from 0/1, who served it."""
    user_prompt = game.GAME_PROMPTS[cfg.game]
    report = []
    for model in (models or cfg.all_models()):
        recs = await asyncio.gather(*[
            play_one(backend, cfg, kind="probe", partner_id=-1, rnd=i, model=model,
                     system_prompt=cfg.agent_prompt(), temperature=1.0, user_prompt=user_prompt)
            for i in range(n_calls)])
        report.append(_summarise(model, recs))
    await _close(backend)
    return report


def list_endpoints(model: str, api_key: str | None = None) -> list[dict]:
    """OpenRouter's endpoint list for a model: provider name, quantization and
    supported parameters. Returns [] if the listing cannot be fetched."""
    import os
    import urllib.request

    key = api_key or os.getenv("OPENROUTER_API_KEY")
    try:
        req = urllib.request.Request(f"https://openrouter.ai/api/v1/models/{model}/endpoints",
                                     headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            eps = (json.loads(r.read().decode()).get("data") or {}).get("endpoints") or []
    except Exception as e:  # listing is a convenience only
        print(f"  (could not list endpoints for {model}: {e!r})")
        return []
    return [{"provider": e.get("provider_name"), "tag": e.get("tag"),
             "quantization": e.get("quantization"),
             "logprobs": "logprobs" in (e.get("supported_parameters") or []),
             "supported_parameters": sorted(e.get("supported_parameters") or []),
             "status": e.get("status")} for e in eps]


async def probe_providers(backend, cfg: Config, model: str, providers: list[str],
                          n_calls: int = 6):
    """Pin each provider in turn (no fallbacks) and call it n_calls times with the
    agent's prompt. A usable provider returns logprobs on every call, and its Q is
    the same on every call (deterministic serving), up to rounding."""
    user_prompt = game.GAME_PROMPTS[cfg.game]
    out = []
    for prov in providers:
        pin = {"order": [prov], "allow_fallbacks": False, "require_parameters": True}
        recs = await asyncio.gather(*[
            play_one(backend, cfg, kind="probe", partner_id=-1, rnd=i, model=model,
                     system_prompt=cfg.agent_prompt(), temperature=1.0,
                     user_prompt=user_prompt, provider_override=pin)
            for i in range(n_calls)])
        out.append(_summarise(model, recs, prov))
    await _close(backend)
    return out


async def preflight(backend, cfg, models, user_prompt):
    """One call per model with the run's exact request settings. Returns
    {model: error message} for the models whose call failed."""
    recs = await asyncio.gather(*[
        play_one(backend, cfg, kind="preflight", partner_id=-1, rnd=0, model=m,
                 system_prompt=cfg.agent_prompt(), temperature=1.0, user_prompt=user_prompt)
        for m in models])
    await _close(backend)
    return {m: r["error"] for m, r in zip(models, recs) if r.get("error")}
