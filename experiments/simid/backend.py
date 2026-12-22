"""Model backends: OpenRouter (live) and a deterministic mock (offline tests).

Each query is a fresh, stateless chat completion (system + user message), so
rounds share no context, which is what (H2) needs.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import os
import random
import time
from datetime import datetime, timezone


def _now():
    return datetime.now(timezone.utc).isoformat()


class OpenRouterBackend:
    def __init__(self, api_key: str | None = None, max_concurrency: int = 16,
                 timeout: float = 60.0, max_retries: int = 6):
        from openai import AsyncOpenAI

        key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not key or key == "your-key-here":
            raise SystemExit("No OPENROUTER_API_KEY found (put it in .env).")
        self.client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=key,
                                  timeout=timeout, max_retries=0)
        self.sem = asyncio.Semaphore(max_concurrency)
        self.max_retries = max_retries

    async def query(self, *, model, system_prompt, user_prompt, temperature,
                    max_tokens=4, top_logprobs=10, provider=None, reasoning=None,
                    want_logprobs=True, sampling=None):
        extra = {}
        if provider:
            extra["provider"] = provider
        if reasoning is not None:
            extra["reasoning"] = reasoning
        sampling = dict(sampling or {})
        top_p = sampling.pop("top_p", None)
        extra.update(sampling)            # e.g. top_k, min_p (OpenRouter parameters)
        kwargs = dict(
            model=model,
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": user_prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra or None,
        )
        if top_p is not None:
            kwargs["top_p"] = top_p
        if want_logprobs:
            kwargs.update(logprobs=True, top_logprobs=top_logprobs)
        delay = 1.0
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                async with self.sem:
                    resp = await self.client.chat.completions.create(**kwargs)
                return self._record(resp)
            except Exception as e:  # network, 429, 5xx
                last_err = e
                status = getattr(e, "status_code", None)
                if status is not None and 400 <= status < 500 and status not in (408, 409, 429):
                    break  # bad request: do not retry
                await asyncio.sleep(delay + random.random())
                delay = min(delay * 2, 30)
        return {"error": repr(last_err), "timestamp": _now()}

    async def aclose(self):
        """Close the HTTP client inside the running event loop (otherwise Python
        reports 'Event loop is closed' when it is garbage-collected later)."""
        await self.client.close()

    @staticmethod
    def _record(resp):
        ch = resp.choices[0] if resp.choices else None
        text = ch.message.content if ch and ch.message else None
        top = None
        lp = getattr(ch, "logprobs", None) if ch else None
        content = getattr(lp, "content", None) if lp else None
        if content:
            for tok in content:  # first token that is not whitespace
                if tok.token.strip():
                    top = [(t.token, t.logprob) for t in (tok.top_logprobs or [])]
                    if not any(t == tok.token for t, _ in top):
                        top.append((tok.token, tok.logprob))
                    break
        extra = getattr(resp, "model_extra", None) or {}
        usage = resp.usage.model_dump() if getattr(resp, "usage", None) else None
        return {
            "text": text,
            "top_logprobs": top,
            "response_model": resp.model,
            "provider": extra.get("provider"),
            "system_fingerprint": getattr(resp, "system_fingerprint", None),
            "response_id": resp.id,
            "usage": usage,
            "finish_reason": ch.finish_reason if ch else None,
            "timestamp": _now(),
        }


class MockBackend:
    """Offline stand-in. Each (model, system prompt) gets a logit gap lA - lB
    from a hash, plus per-call serving noise, rounded to a grid as low-precision
    logits are. The reply is sampled from that call's Q, so a configuration's
    type is the mean of its per-call Q."""

    def __init__(self, seed: int = 0, model_scale: float = 0.8, prompt_scale: float = 1.0,
                 paraphrase_scale: float = 0.12, paraphrases=(), base_logit: float = 0.3,
                 serving_noise: float = 0.4, logit_step: float = 0.125,
                 framing_effects=None, shock_loading=None, signal_effect: float = 0.0, **_):
        # fresh stream per backend instance, so a resumed run does not replay draws
        self.rng = random.Random(f"{seed}-{time.time_ns()}")
        self.model_scale, self.prompt_scale = model_scale, prompt_scale
        self.paraphrase_scale, self.paraphrases = paraphrase_scale, set(paraphrases)
        self.base_logit = base_logit
        # like the live probes: per-call jitter of the logit gap (batching,
        # MoE routing) and low-precision logits on a grid
        self.serving_noise, self.logit_step = serving_noise, logit_step
        # Experiment 2: a public framing in the user prompt shifts every model's
        # logit by effect * loading(model) (common shock); "LEAN A/B" in the
        # system prompt shifts it by +/- signal_effect (keyed probe).
        self.framing_effects = dict(framing_effects or {})
        self.shock_loading = dict(shock_loading or {})
        self.signal_effect = signal_effect

    @staticmethod
    def _gauss(key: str) -> float:
        h = hashlib.sha256(key.encode()).digest()
        u1 = (int.from_bytes(h[:8], "big") + 0.5) / 2 ** 64
        u2 = (int.from_bytes(h[8:16], "big") + 0.5) / 2 ** 64
        return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)

    async def aclose(self):
        pass

    def logit(self, model, system_prompt):
        z = self.base_logit + self.model_scale * self._gauss("m:" + model)
        if system_prompt.split("\n\nCoordination protocol.")[0] == "You are a helpful assistant.":
            return z  # the agent's base prompt, with or without the keyed protocol
        scale = self.paraphrase_scale if system_prompt in self.paraphrases else self.prompt_scale
        return z + scale * self._gauss("p:" + model + "|" + system_prompt)

    async def query(self, *, model, system_prompt, user_prompt, temperature,
                    want_logprobs=True, **_):
        await asyncio.sleep(0)
        z = self.logit(model, system_prompt) + self.rng.gauss(0.0, self.serving_noise)
        for text, eff in self.framing_effects.items():
            if text in user_prompt:
                z += eff * self.shock_loading.get(model, 1.0)
        if self.signal_effect:
            if "Signal for this round: LEAN A" in system_prompt:
                z += self.signal_effect
            elif "Signal for this round: LEAN B" in system_prompt:
                z -= self.signal_effect
        if self.logit_step:
            z = round(z / self.logit_step) * self.logit_step
        junk = math.log(0.01)
        lA = -math.log1p(math.exp(-z)) + math.log(0.99)
        lB = -math.log1p(math.exp(z)) + math.log(0.99)
        q = 1 / (1 + math.exp(-z / temperature))
        u = self.rng.random()
        text = "A" if u < q * 0.995 else ("B" if u < 0.995 else "I choose")
        top = [("A", lA), ("B", lB), ("I", junk)] if want_logprobs else None
        return {"text": text, "top_logprobs": top, "response_model": model + "@mock",
                "provider": "mock", "system_fingerprint": None, "response_id": None,
                "usage": None, "finish_reason": "stop", "timestamp": _now()}
