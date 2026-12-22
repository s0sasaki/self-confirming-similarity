# Experiment 1: exp1_deepseek_vs_open_r

- S (agent P(A), from logprobs) = 0.4769 (se 0.0103, per-call sd 0.179); agent empirical share A = 0.443 over 300 calls
- calls: 4300 (0 errors, 4 invalid replies retried); 2026-12-04T21:15:35.556597+00:00 to 2026-12-04T21:17:04.849609+00:00
- upstream models: deepseek/deepseek-v4.1-flash, qwen/qwen4-35b-a3b; providers: Cohere, Morph
- pre-registration hash: `fee2b2848769b0dd`; primary T = 6
- deepseek/deepseek-v4.1-flash: served by Cohere
- qwen/qwen4-35b-a3b: served by Morph

## Serving stationarity

- call order: random
- agent per-call Q by fifths of the run: [0.5538, 0.5266, 0.4764, 0.4283, 0.3993] (drift test p = 1.34e-06)
- copies' mean per-call Q = 0.4834 vs S = 0.4769 (z = +0.56)
- copies' mean per-call Q by round: {0: 0.4756, 1: 0.4928, 2: 0.4732, 3: 0.4956, 4: 0.4875, 5: 0.455, 6: 0.5058, 7: 0.4816}
- Under (H1) with serving noise, S and the copies' Q agree and nothing drifts. With call_order: round_major a drift p < 0.01 or |z| > 3 means S was measured under different serving conditions from the copies' rounds.

## Estimates against ground truth

Oracle = exact mean ± sd given the true partner types.

| T | n | true π | sharp u_T | needle (oracle) | Prop 5.2 UCB | dict. UCB | window (oracle) | split (oracle) |
|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 0.300 | 0.944 | 1.000 (1.000±0.000) | 1.000 | 1.000 | 1.000 (1.000±0.000) | – |
| 2 | 500 | 0.300 | 0.676 | 0.986 (0.990±0.007) | 1.016 | 1.016 | 1.000 (1.000±0.000) | 1.000 (1.000±0.000, τ=1) |
| 3 | 500 | 0.300 | 0.672 | 0.988 (0.990±0.006) | 1.018 | 1.018 | 1.000 (1.000±0.000) | – |
| 4 | 500 | 0.300 | 0.585 | 0.723 (0.626±0.110) | 1.096 | 1.021 | 1.000 (1.000±0.000) | 0.865 (0.857±0.020, τ=1) |
| 5 | 500 | 0.300 | 0.581 | 0.617 (0.626±0.061) | 0.820 | 0.843 | 1.000 (1.000±0.000) | – |
| 6 | 500 | 0.300 | 0.540 | 0.658 (0.625±0.056) | 0.897 | 0.838 | 1.000 (1.000±0.000) | 0.700 (0.676±0.024, τ=1) |
| 7 | 500 | 0.300 | 0.536 | 0.645 (0.625±0.041) | 0.839 | 0.813 | 1.000 (1.000±0.000) | – |
| 8 | 500 | 0.300 | 0.519 | 0.952 (0.542±0.643) | 3.550 | 0.808 | 1.000 (1.000±0.000) | 0.689 (0.686±0.018, τ=1) |

## Strangers near the agent's behaviour, and calibration

| group | Q from (mean se) | n | Q quantiles (0,10,25,50,75,90,100%) | ≤0.01 | ≤0.02 | ≤0.05 | ≤0.10 | calib. z | serving-noise sd |
|---|---|---|---|---|---|---|---|---|---|
| same_model_persona | logprobs (0.004) | 122 | [0.0008, 0.0015, 0.0137, 0.1493, 0.6838, 0.985, 0.9987] | 0.00 | 0.00 | 0.07 | 0.09 | -0.56 | 0.0001 |
| qwen_persona | logprobs (0.029) | 105 | [0.0853, 0.2168, 0.3835, 0.7645, 0.9775, 0.9988, 0.9999] | 0.03 | 0.03 | 0.09 | 0.21 | -0.80 | 0.0908 |
| same_model_paraphrase | logprobs (0.006) | 53 | [0.1685, 0.1685, 0.2118, 0.4177, 0.443, 0.5071, 0.5071] | 0.00 | 0.00 | 0.45 | 0.60 | -0.63 | 0.0457 |
| same_model_temperature | logprobs (0.027) | 35 | [0.4418, 0.4758, 0.4888, 0.4923, 0.5083, 0.5116, 0.5207] | 0.17 | 0.43 | 1.00 | 1.00 | 0.20 | 0.2045 |
| qwen_agent_prompt | logprobs (0.003) | 35 | [0.9319, 0.9319, 0.9319, 0.9319, 0.9319, 0.9319, 0.9319] | 0.00 | 0.00 | 0.00 | 0.00 | 1.44 | 0.0545 |

Copies: n = 150, logprob Q mean 0.48337946375399393, sd across calls 0.1788993483231785 (serving noise; theory needs it independent across calls, not zero), calibration z = 0.91.

Calibration z compares observed A counts with Σ T·Q. For logprob groups |z| > 3 means the logprob-derived Q does not describe sampling (check `logprob_temperature_scaling`, provider pinning, or switch that model to `q_source: sampling`). For sampling groups it compares the partners' rounds with the separate calibration calls. Proximity shares (≤0.01 …) include the error of each Q, about the listed se. Serving-noise sd is the median within-configuration sd of per-call Q.
