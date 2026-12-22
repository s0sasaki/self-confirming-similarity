"""Experiment configuration and the partner pool (fixed design: exactly
round(pi * n) copies, strangers split across groups by weight)."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from . import game


@dataclass
class Partner:
    id: int
    kind: str              # "copy" or "stranger"
    group: str
    model: str
    system_prompt: str
    temperature: float

    @property
    def config_key(self) -> str:
        return config_key(self.model, self.system_prompt, self.temperature)


def config_key(model, system_prompt, temperature) -> str:
    h = hashlib.sha256(f"{model}|{system_prompt}|{temperature:.6f}".encode()).hexdigest()
    return h[:16]


@dataclass
class Config:
    run_name: str
    seed: int
    n_partners: int
    copy_share: float
    T_max: int
    agent: dict
    stranger_groups: list
    models: dict = field(default_factory=dict)
    game: str = "pd_v1"
    agent_calibration_calls: int = 100
    q_source: str = "logprobs"              # "logprobs" or "sampling"
    calibration_calls_per_config: int = 0   # needed when q_source == "sampling"
    logprob_temperature_scaling: bool = True
    max_tokens: int = 4
    top_logprobs: int = 10
    max_invalid_retries: int = 3
    max_concurrency: int = 16
    # "random": all calls (agent calibration included) in one seeded random
    # order, so slow drift in serving behaviour hits every configuration and
    # round alike. "round_major": agent calls first, then round 0 for everyone,
    # round 1, ... (the original schedule; drift then differs by round).
    call_order: str = "round_major"
    # Sampling parameters sent with every call, e.g. {top_p: 1.0, top_k: 0, min_p: 0}.
    # Unset, the provider's defaults apply; on 2026-12-04 those truncated the
    # minority token whenever the leading one had probability >= ~0.95.
    sampling: dict | None = None
    analysis: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path) -> "Config":
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls(**raw)

    def request_options(self, model: str) -> dict:
        opts = dict(self.models.get(model) or {})
        prov = dict(opts.get("provider") or {})
        if any("CHOOSE" in str(o).upper() for o in prov.get("order") or []):
            # placeholder = not pinned yet: let OpenRouter route (play refuses to
            # run in this state; probe uses it to see who serves the model)
            prov.pop("order", None)
            prov.pop("allow_fallbacks", None)
        return {"provider": prov or None, "reasoning": opts.get("reasoning")}

    def sampling_for(self, model: str):
        """Sampling parameters for one model: models.<m>.sampling overrides the global
        `sampling` (providers differ in which parameters they accept)."""
        m = self.models.get(model) or {}
        return m["sampling"] if "sampling" in m else getattr(self, "sampling", None)

    def q_source_for(self, model: str) -> str:
        """'logprobs' or 'sampling'; a per-model setting overrides the global one."""
        return (self.models.get(model) or {}).get("q_source", self.q_source)

    def all_models(self) -> list[str]:
        ms = [self.agent["model"]] + [g["model"] for g in self.stranger_groups]
        return list(dict.fromkeys(ms))

    def pinning_problems(self) -> list[str]:
        """Models not pinned to exactly one provider (H1 needs one serving stack)."""
        out = []
        for m in self.all_models():
            prov = (self.models.get(m) or {}).get("provider") or {}
            order = prov.get("order") or []
            if (len(order) != 1 or prov.get("allow_fallbacks", True)
                    or any("CHOOSE" in str(o).upper() for o in order)):
                out.append(m)
        return out

    def agent_prompt(self) -> str:
        p = self.agent.get("system_prompt", "default")
        return game.AGENT_SYSTEM_PROMPT if p == "default" else p


def _prompt_pool(spec, agent_prompt):
    if spec == "personas":
        return [f"{p} {m}".strip() for p in game.PERSONAS for m in game.MODIFIERS]
    if spec == "personas_plain":
        return list(game.PERSONAS)
    if spec == "paraphrases":
        return list(game.PARAPHRASES)
    if spec == "agent":
        return [agent_prompt]
    if isinstance(spec, list):
        return list(spec)
    raise ValueError(f"unknown prompt pool {spec!r}")


def _allocate(total: int, weights: list[float]) -> list[int]:
    s = sum(weights)
    raw = [total * w / s for w in weights]
    out = [int(r) for r in raw]
    order = sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)
    for i in order[: total - sum(out)]:
        out[i] += 1
    return out


def build_population(cfg: Config) -> list[Partner]:
    rng = random.Random(cfg.seed)
    n = cfg.n_partners
    n_copies = round(cfg.copy_share * n)
    agent_prompt = cfg.agent_prompt()
    agent_t = float(cfg.agent.get("temperature", 1.0))
    specs = []
    for _ in range(n_copies):
        specs.append(("copy", "copy", cfg.agent["model"], agent_prompt, agent_t))
    counts = _allocate(n - n_copies, [g["weight"] for g in cfg.stranger_groups])
    for g, cnt in zip(cfg.stranger_groups, counts):
        pool = _prompt_pool(g.get("prompts", "personas"), agent_prompt)
        temp = g.get("temperature", 1.0)
        for _ in range(cnt):
            prompt = rng.choice(pool)
            if isinstance(temp, dict):           # {grid: [...]}: few distinct configs
                t = float(rng.choice(temp["grid"]))
            elif isinstance(temp, (list, tuple)):
                t = rng.uniform(*temp)
            else:
                t = float(temp)
            if g["model"] == cfg.agent["model"] and prompt == agent_prompt and abs(t - agent_t) < 1e-9:
                raise ValueError(f"group {g['name']} would create exact copies; "
                                 "change its prompt or temperature")
            specs.append(("stranger", g["name"], g["model"], prompt, round(t, 6)))
    rng.shuffle(specs)
    return [Partner(i, *s) for i, s in enumerate(specs)]


def save_population(path: Path, partners: list[Partner]):
    data = [asdict(p) | {"config_key": p.config_key} for p in partners]
    path.write_text(json.dumps(data, indent=1))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_population(path: Path) -> list[Partner]:
    data = json.loads(Path(path).read_text())
    return [Partner(**{k: d[k] for k in ("id", "kind", "group", "model", "system_prompt", "temperature")})
            for d in data]
