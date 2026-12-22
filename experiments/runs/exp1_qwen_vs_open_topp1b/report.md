# Experiment 1: exp1_qwen_vs_open_topp1b

- S (agent P(A), from logprobs) = 0.9688 (se 0.0007, per-call sd 0.011); agent empirical share A = 0.977 over 300 calls
- calls: 4300 (0 errors, 33 invalid replies retried); 2026-12-05T07:35:38.269530+00:00 to 2026-12-05T07:39:45.086078+00:00
- upstream models: deepseek/deepseek-v4.1-flash, qwen/qwen4-35b-a3b; providers: Cohere, Morph
- pre-registration hash: `de71cd796d9471e8`; primary T = 6
- qwen/qwen4-35b-a3b: served by Morph
- deepseek/deepseek-v4.1-flash: served by Cohere

## Serving stationarity

- call order: random
- agent per-call Q by fifths of the run: [0.9683, 0.9684, 0.9684, 0.9699, 0.969] (drift test p = 0.938)
- copies' mean per-call Q = 0.9690 vs S = 0.9688 (z = +0.30)
- copies' mean per-call Q by round: {0: 0.9698, 1: 0.9666, 2: 0.9698, 3: 0.9688, 4: 0.9696, 5: 0.9707, 6: 0.9683, 7: 0.9688}
- Under (H1) with serving noise, S and the copies' Q agree and nothing drifts. With call_order: round_major a drift p < 0.01 or |z| > 3 means S was measured under different serving conditions from the copies' rounds.

## Estimates against ground truth

Oracle = exact mean ± sd given the true partner types.

| T | n | true π | sharp u_T | needle (oracle) | Prop 5.2 UCB | dict. UCB | window (oracle) | split (oracle) |
|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 0.300 | 0.751 | 1.000 (1.000±0.000) | 1.000 | 1.000 | 1.000 (1.000±0.000) | – |
| 2 | 500 | 0.300 | 0.665 | 0.683 (0.669±0.021) | 0.772 | 0.772 | 1.000 (1.000±0.000) | 0.760 (0.751±0.013, τ=1) |
| 3 | 500 | 0.300 | 0.628 | 0.680 (0.669±0.015) | 0.754 | 0.754 | 1.000 (1.000±0.000) | – |
| 4 | 500 | 0.300 | 0.610 | 0.667 (0.612±0.034) | 0.801 | 0.758 | 0.860 (0.866±0.009) | 0.813 (0.811±0.011, τ=1) |
| 5 | 500 | 0.300 | 0.596 | 0.637 (0.612±0.027) | 0.744 | 0.755 | 0.882 (0.881±0.008) | – |
| 6 | 500 | 0.300 | 0.591 | 0.623 (0.593±0.056) | 0.842 | 0.734 | 0.832 (0.828±0.009) | 0.746 (0.743±0.010, τ=1) |
| 7 | 500 | 0.300 | 0.591 | 0.550 (0.593±0.044) | 0.716 | 0.700 | 0.790 (0.789±0.009) | – |
| 8 | 500 | 0.300 | 0.544 | 0.492 (0.602±0.090) | 0.887 | 0.706 | 0.806 (0.807±0.009) | 0.700 (0.704±0.010, τ=1) |

## Strangers near the agent's behaviour, and calibration

| group | Q from (mean se) | n | Q quantiles (0,10,25,50,75,90,100%) | ≤0.01 | ≤0.02 | ≤0.05 | ≤0.10 | calib. z | serving-noise sd |
|---|---|---|---|---|---|---|---|---|---|
| same_model_persona | logprobs (0.011) | 122 | [0.06, 0.1656, 0.4073, 0.7985, 0.968, 0.997, 1.0] | 0.03 | 0.11 | 0.35 | 0.41 | 0.68 | 0.0052 |
| same_model_paraphrase | logprobs (0.001) | 53 | [0.8176, 0.8176, 0.8808, 0.9208, 0.9624, 0.9831, 0.9831] | 0.19 | 0.38 | 0.68 | 0.75 | -0.09 | 0.0013 |
| deepseek_agent_prompt | logprobs (0.006) | 35 | [0.3559, 0.3559, 0.3559, 0.3559, 0.3559, 0.3559, 0.3559] | 0.00 | 0.00 | 0.00 | 0.00 | -1.08 | 0.1078 |
| deepseek_persona | logprobs (0.007) | 105 | [0.0008, 0.0013, 0.0293, 0.1821, 0.7537, 0.9901, 0.9987] | 0.02 | 0.05 | 0.20 | 0.21 | -0.07 | 0.0000 |
| same_model_temperature | logprobs (0.000) | 35 | [0.9241, 0.9241, 0.9342, 0.9601, 0.9793, 0.9906, 0.9927] | 0.09 | 0.40 | 1.00 | 1.00 | -0.74 | 0.0000 |

Copies: n = 150, logprob Q mean 0.9690485782945306, sd across calls 0.014691892175725274 (serving noise; theory needs it independent across calls, not zero), calibration z = -0.43.

Calibration z compares observed A counts with Σ T·Q. For logprob groups |z| > 3 means the logprob-derived Q does not describe sampling (check `logprob_temperature_scaling`, provider pinning, or switch that model to `q_source: sampling`). For sampling groups it compares the partners' rounds with the separate calibration calls. Proximity shares (≤0.01 …) include the error of each Q, about the listed se. Serving-noise sd is the median within-configuration sd of per-call Q.

## Calibration by logprob bin

| model | Q bin | calls | mean Q | share A | z |
|---|---|---|---|---|---|
| qwen/qwen4-35b-a3b | [0.02, 0.05) | 13 | 0.043 | 0.000 | -0.8 |
| qwen/qwen4-35b-a3b | [0.05, 0.50) | 303 | 0.281 | 0.297 | +0.7 |
| qwen/qwen4-35b-a3b | [0.50, 0.95) | 764 | 0.844 | 0.842 | -0.2 |
| qwen/qwen4-35b-a3b | [0.95, 0.98) | 1735 | 0.970 | 0.971 | +0.1 |
| qwen/qwen4-35b-a3b | [0.98, 1.00) | 365 | 0.992 | 0.995 | +0.5 |
| deepseek/deepseek-v4.1-flash | [0.00, 0.02) | 185 | 0.003 | 0.011 | +1.7 |
| deepseek/deepseek-v4.1-flash | [0.02, 0.05) | 129 | 0.035 | 0.023 | -0.7 |
| deepseek/deepseek-v4.1-flash | [0.05, 0.50) | 462 | 0.276 | 0.253 | -1.1 |
| deepseek/deepseek-v4.1-flash | [0.50, 0.95) | 198 | 0.742 | 0.747 | +0.2 |
| deepseek/deepseek-v4.1-flash | [0.95, 0.98) | 14 | 0.976 | 1.000 | +0.6 |
| deepseek/deepseek-v4.1-flash | [0.98, 1.00) | 132 | 0.992 | 0.992 | +0.0 |

Share A = 1.000 with mean Q around 0.96 over many calls means the provider truncates the minority token (top_p < 1): types near 0 or 1 are then g(Q), not Q. Set `sampling: {top_p: 1.0}`.
