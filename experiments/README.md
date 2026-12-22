# similarity-identification

Code for the experiments in *Is My Partner a Copy? Identifying Similarity Among AI
Agents from Anonymous Play*. Implemented: Experiment 1 (repeated matches with a
known copy share, Sections 4.3 and 5) and Experiment 2 (keyed probe versus
passive regression, Proposition 3.4 and Remark 3.5).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # put OPENROUTER_API_KEY=... in .env
python -m pytest -q           # 47 tests: theory checks + an offline end-to-end run (no API key needed)
```

## Experiment 1 workflow

```bash
# 0. Check each model: are logprobs returned, do replies parse as A/B,
#    which provider answered, is the agent's P(A) away from 0 and 1?
python -m simid.exp1 probe --config configs/exp1_deepseek_agent.yaml
#    Then pin one provider per model. This pins each provider that advertises
#    logprobs in turn; choose one with logprobs on every call and a stable Q,
#    and put it in models.<model>.provider.order. (Use --providers A B C to name
#    providers yourself if the endpoint listing fails.)
python -m simid.exp1 probe --config configs/exp1_deepseek_agent.yaml \
    --per-provider --models deepseek/deepseek-v4.1-flash --calls 8
#    Any OpenRouter model can be checked before adding it to a config:
python -m simid.exp1 probe --config configs/exp1_deepseek_agent.yaml \
    --models qwen/qwen4-35b-a3b z-ai/glm-5.3-flash

# 1. Freeze the partner pool and the pre-registered analysis (prereg.json).
python -m simid.exp1 plan --config configs/exp1_deepseek_agent.yaml

# 2. Make the calls. Resumable: rerun the same command after an interruption.
#    Start with a pilot (--limit 300) and look at the report before the full run.
python -m simid.exp1 play --run runs/exp1_deepseek_agent --limit 300
python -m simid.exp1 play --run runs/exp1_deepseek_agent

# 3. Estimates against ground truth -> report.md, report.json, figure_exp1.png
python -m simid.exp1 analyze --run runs/exp1_deepseek_agent

# 4. Offline Monte Carlo of the estimators (no API calls), using the measured
#    pool as the type law, to see how RMSE moves with n and T.
python -m simid.exp1 simulate --run runs/exp1_deepseek_agent --n 500 2000 10000 --T 2 4 6 8 12 16
```

Add `--mock` to `probe` or `play` to use an offline stand-in model, which is useful
for trying the whole pipeline without spending credits.

Configs: `exp1_deepseek_vs_open.yaml` (agent = DeepSeek V4.1 Flash pinned to
Cohere; outside strangers = Qwen4 35B-A3B pinned to Morph; everything on logprobs;
GLM-5.3 Flash was dropped because all its endpoints force reasoning), `exp1_deepseek_agent.yaml` (outside strangers = GPT-5.6 Luna, on
sampling calibration) and `exp1_luna_agent.yaml` (roles swapped).
Each has n = 500, π = 0.3 and T_max = 8: 4,000 partner calls, 100
agent-calibration calls, and 17 × 40 = 680 sampling-calibration calls for the
Luna strangers (Luna returns no logprobs). The Luna-agent config is marked not
viable: in the first probe Luna chose B every time, so S ≈ 0.

## Design

| Paper | Implementation |
|---|---|
| copy = same weights and prompt | partner with the agent's model, system prompt and temperature; exactly round(π n) of them |
| strangers, spread Q incl. near S | groups: same model with personas (16 × 6 prompt variants), same model with paraphrases of the agent prompt (near-clones), same model at other temperatures, other vendor with personas, other vendor with the agent prompt |
| (H2) independence across rounds | every round is a fresh, stateless API call; no seed is sent |
| (H1) fixed type | provider pinning per model (`models:` in config); response model id, provider and fingerprint logged per call; within-partner spread of logprob Q reported |
| true type Q | per model (`models.<m>.q_source`): P(A) from the first answer token's logprobs, renormalised over {A, B} and averaged over the partner's own calls; or, for models without logprobs, the share of A in separate calibration calls per distinct (model, prompt, temperature) |
| S | P(A) for the agent's prompt, from 100 agent-calibration calls |
| μ, u_T | pool law (n_copies/n) δ_S + (1/n) Σ δ_{Q_i}; u_T by the Christoffel formula (Theorem 4.6) |
| Prop 5.2 | fixed-needle UCB, plus the dictionary version over needles of degree 2, 4, …, T at level α/\|D\| |
| Thm 5.4 | fixed needle p_T = A², A the Christoffel polynomial of Lebesgue measure on [0, 1] |
| Prop 5.5 | window estimator, h = √(log n / 2T) |
| Sec 5.1 | split-round estimator, needle G from Lemma A.2 (j = 2), τ = max{1, ⌊log(n/T)/5.55⌋} |

Each estimator is reported with its **exact mean and sd given the true partner
types** ("oracle" columns), so its error splits into bias and noise without simulation.

Pre-registration: `plan` writes `prereg.json` with the T list, primary T (≈ log n),
α, window width rule, τ rule and needle dictionary, together with hashes of the
config and pool. `analyze` reads only these choices. A data-driven certificate
needs a sample split (F4) and is not implemented.

## Experiment 2 workflow

```bash
python -m simid.exp2 plan    --config configs/exp2_keyed_deepseek.yaml
python -m simid.exp2 play    --run runs/exp2_keyed_deepseek --periods 12   # pilot: one full block
python -m simid.exp2 analyze --run runs/exp2_keyed_deepseek
python -m simid.exp2 play    --run runs/exp2_keyed_deepseek                # the rest (resumes)
python -m simid.exp2 analyze --run runs/exp2_keyed_deepseek
```

| Proposition 3.4 | Implementation |
|---|---|
| periods t | 72 periods in 6 blocks; a block holds each of 4 framings once passive, once with k = +1, once with k = −1; within a period all calls are simultaneous |
| common shock η_t | public framing of the other player (trusted colleague … rival), in everyone's user prompt |
| keyed perturbation k_t | k = ±1 from HMAC(secret key, public Round ID), computed by the lineage's harness (a model cannot hash reliably); the lineage's system prompt says LEAN A / LEAN B. Strangers see the Round ID but have no key. Nonces are redrawn until the bit has the planned sign, so k is balanced against the framing |
| own play x_t | the agent's own P(A) that period, mean logprob Q of 24 agent calls |
| partner play | 12 copies (same prompt and signal as the agent, private seeds) + 28 strangers per arm, so π = 0.3 = c₀ |
| arms | strangers drawn from same-vendor (DeepSeek personas) and other-vendor (Qwen personas) pools at shares 0, ¼, ½, ¾, 1 |
| (ii) passive OLS | slope of mean partner play on x_t over passive periods |
| (iii) keyed IV | Cov(partner play, k_t)/Cov(x_t, k_t) over keyed periods |

The report gives each estimate with a period bootstrap interval (stratified by
framing × key state), the same estimands computed from logprobs, the
Proposition 3.4(ii) split into a copy term and the stranger term
(1−π)Cov(σ,x)/Var(x), and checks: first-stage F, exclusion (strangers' σ must
not differ between k = +1 and −1), within-cell co-movement of x and σ (shared
serving shocks), reliability of x̂ (OLS attenuation), calibration. 6,624 calls.

## Second agent model (replication)

Same protocols with the roles of the two models swapped: Qwen4 35B-A3B on Morph
is the agent, DeepSeek V4.1 Flash on Cohere the outside vendor.

```bash
# Experiment 2 (mild probe, paired personas): pilot = first block, then the rest
python -m simid.exp2 plan    --config configs/exp2_keyed_qwen_mild.yaml
python -m simid.exp2 play    --run runs/exp2_keyed_qwen_mild_paired --periods 12
python -m simid.exp2 analyze --run runs/exp2_keyed_qwen_mild_paired
python -m simid.exp2 play    --run runs/exp2_keyed_qwen_mild_paired
python -m simid.exp2 analyze --run runs/exp2_keyed_qwen_mild_paired

# Experiment 1 stranger pool re-measured around the second agent
python -m simid.exp1 plan    --config configs/exp1_qwen_vs_open.yaml
python -m simid.exp1 play    --run runs/exp1_qwen_vs_open_r
python -m simid.exp1 analyze --run runs/exp1_qwen_vs_open_r
```

`tests/test_configs.py` checks that every shipped config plans and that the Qwen
Experiment 2 config differs from the DeepSeek one only in run name, seed, agent,
stranger pools and mock settings.

### Code map

- `simid/christoffel.py`: Christoffel functions, u_T, gap, LP cross-check, Beta quadrature
- `simid/estimators.py`: Bernstein coefficients, fixed needle, Prop 5.2 bounds, window, split-round
- `simid/game.py`: game prompt, personas, paraphrases, answer parsing, Q from logprobs
- `simid/backend.py`: OpenRouter backend (logprobs, retries, concurrency) and the mock
- `simid/population.py`: config and fixed-design partner pool
- `simid/runner.py`: probe, calls, resumable JSONL log
- `simid/analysis.py`: ground truth, estimates, diagnostics, report and figure
- `simid/simulate.py`: offline Monte Carlo
- `simid/exp2.py`, `simid/analysis2.py`: Experiment 2 plan, runner, estimation
- `tests/`: Theorem 4.6 vs the LP and Appendix C values; unbiasedness of the Bernstein and U-statistics; needle properties; Prop 5.2 coverage; mock end-to-end run

## Things to check on the first pilot

1. **Logprobs.** A model without logprobs gets `q_source: sampling`: its Q is
   estimated from `calibration_calls_per_config` extra calls per distinct
   prompt, so it is approximate (se is shown in the report), and its prompt
   pool should stay small. The agent's model should have logprobs, so that S is exact.
2. **Reasoning off.** Answers must be a single letter. If replies are empty or
   truncated (`finish_reason: length`), the model is reasoning first: adjust
   `reasoning:` for that model or raise `max_tokens`.
3. **S away from 0 and 1.** If the agent always picks one action, every bound is
   degenerate (F5). Change the game framing in `simid/game.py` (add a new key, so
   old runs stay reproducible).
4. **Calibration z-scores** in the report compare observed A counts with
   Σ T·Q. If |z| > 3 for the temperature group only, flip
   `logprob_temperature_scaling`. If |z| > 3 everywhere, the logprobs do not
   describe the sampler, and Q must come from sampling.
5. **Serving noise.** Even a single pinned provider returns a different Q on each
   call: batching changes the logits, and logprobs are coarse (logit gaps on a
   0.125–0.25 grid). The theory only needs that noise to be independent across
   calls; then a partner's type is the mean of its per-call Q. The analysis pools
   every call of a (model, prompt, temperature) configuration to estimate it, and
   reports the noise sd. The probe ranks providers by it (`--calls 30 --quiet`).
6. **Provider.** `play` refuses to run until every model is pinned to exactly one
   provider with `allow_fallbacks: false` (override: `--allow-unpinned`).
   Different providers of one model behave differently, so an unpinned "copy"
   is not a copy.
