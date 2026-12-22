# Experiment 1: exp1_deepseek_vs_open

- S (agent P(A), from logprobs) = 0.5719 (se 0.0094, per-call sd 0.163); agent empirical share A = 0.573 over 300 calls
- calls: 500 (0 errors, 0 invalid replies retried); 2026-12-04T20:50:59.199074+00:00 to 2026-12-04T20:51:09.135562+00:00
- upstream models: deepseek/deepseek-v4.1-flash, qwen/qwen4-35b-a3b; providers: Cohere, Morph
- pre-registration hash: `9275f8ece1fe93ce`; primary T = 6
- deepseek/deepseek-v4.1-flash: served by Cohere
- qwen/qwen4-35b-a3b: served by Morph

## Serving stationarity

- call order: round_major
- agent per-call Q by fifths of the run: [0.6284, 0.5853, 0.5964, 0.5418, 0.5076] (drift test p = 0.00036)
- copies' mean per-call Q = 0.6096 vs S = 0.5719 (z = +1.90)
- copies' mean per-call Q by round: {0: 0.6096}
- Under (H1) with serving noise, S and the copies' Q agree and nothing drifts. With call_order: round_major a drift p < 0.01 or |z| > 3 means S was measured under different serving conditions from the copies' rounds.

## Estimates against ground truth

Oracle = exact mean ± sd given the true partner types.

| T | n | true π | sharp u_T | needle (oracle) | Prop 5.2 UCB | dict. UCB | window (oracle) | split (oracle) |
|---|---|---|---|---|---|---|---|---|
| 1 | 200 | 0.335 | 0.932 | 1.000 (1.000±0.000) | 1.000 | 1.000 | 1.000 (1.000±0.000) | – |

## Strangers near the agent's behaviour, and calibration

| group | Q from (mean se) | n | Q quantiles (0,10,25,50,75,90,100%) | ≤0.01 | ≤0.02 | ≤0.05 | ≤0.10 | calib. z | serving-noise sd |
|---|---|---|---|---|---|---|---|---|---|
| same_model_persona | logprobs (0.000) | 84 | [0.0009, 0.0015, 0.0124, 0.0805, 0.5448, 0.9674, 0.9987] | 0.00 | 0.00 | 0.00 | 0.02 | -0.17 | 0.0000 |
| qwen_persona | logprobs (0.026) | 55 | [0.133, 0.1964, 0.3924, 0.7773, 0.9936, 0.9999, 1.0] | 0.00 | 0.00 | 0.00 | 0.05 | 0.97 | 0.0000 |
| same_model_paraphrase | logprobs (0.000) | 45 | [0.148, 0.148, 0.2227, 0.4378, 0.5, 0.5, 0.5] | 0.00 | 0.00 | 0.00 | 0.29 | -0.36 | 0.0000 |
| same_model_temperature | logprobs (0.037) | 35 | [0.3359, 0.4532, 0.542, 0.6514, 0.6971, 0.7186, 0.7449] | 0.00 | 0.00 | 0.00 | 0.43 | 0.24 | 0.0000 |
| qwen_agent_prompt | logprobs (0.016) | 35 | [0.925, 0.925, 0.925, 0.925, 0.925, 0.925, 0.925] | 0.00 | 0.00 | 0.00 | 0.00 | -0.76 | 0.0621 |

Copies: n = 150, logprob Q mean 0.6096466666595689, sd across calls 0.1417131423991133 (serving noise; theory needs it independent across calls, not zero), calibration z = 1.65.

Calibration z compares observed A counts with Σ T·Q. For logprob groups |z| > 3 means the logprob-derived Q does not describe sampling (check `logprob_temperature_scaling`, provider pinning, or switch that model to `q_source: sampling`). For sampling groups it compares the partners' rounds with the separate calibration calls. Proximity shares (≤0.01 …) include the error of each Q, about the listed se. Serving-noise sd is the median within-configuration sd of per-call Q.
