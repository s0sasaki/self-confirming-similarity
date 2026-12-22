# Experiment 1: exp1_qwen_vs_open_r

- S (agent P(A), from logprobs) = 0.9664 (se 0.0015, per-call sd 0.025); agent empirical share A = 0.993 over 300 calls
- calls: 4300 (0 errors, 13 invalid replies retried); 2026-12-05T07:16:29.188198+00:00 to 2026-12-05T07:17:32.546607+00:00
- upstream models: deepseek/deepseek-v4.1-flash, qwen/qwen4-35b-a3b; providers: Cohere, Morph
- pre-registration hash: `0729edab0b2f8194`; primary T = 6
- qwen/qwen4-35b-a3b: served by Morph
- deepseek/deepseek-v4.1-flash: served by Cohere

## Serving stationarity

- call order: random
- agent per-call Q by fifths of the run: [0.966, 0.9667, 0.9702, 0.9707, 0.9583] (drift test p = 0.0569)
- copies' mean per-call Q = 0.9662 vs S = 0.9664 (z = -0.13)
- copies' mean per-call Q by round: {0: 0.9665, 1: 0.9633, 2: 0.9644, 3: 0.9671, 4: 0.9656, 5: 0.9682, 6: 0.9658, 7: 0.9682}
- Under (H1) with serving noise, S and the copies' Q agree and nothing drifts. With call_order: round_major a drift p < 0.01 or |z| > 3 means S was measured under different serving conditions from the copies' rounds.

## Estimates against ground truth

Oracle = exact mean ± sd given the true partner types.

| T | n | true π | sharp u_T | needle (oracle) | Prop 5.2 UCB | dict. UCB | window (oracle) | split (oracle) |
|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 0.300 | 0.740 | 1.000 (1.000±0.000) | 1.000 | 1.000 | 1.000 (1.000±0.000) | – |
| 2 | 500 | 0.300 | 0.640 | 0.670 (0.643±0.022) | 0.759 | 0.759 | 1.000 (1.000±0.000) | 0.753 (0.740±0.014, τ=1) |
| 3 | 500 | 0.300 | 0.603 | 0.646 (0.643±0.016) | 0.721 | 0.721 | 1.000 (1.000±0.000) | – |
| 4 | 500 | 0.300 | 0.586 | 0.674 (0.588±0.035) | 0.810 | 0.730 | 0.870 (0.870±0.009) | 0.811 (0.807±0.011, τ=1) |
| 5 | 500 | 0.300 | 0.575 | 0.658 (0.588±0.027) | 0.767 | 0.724 | 0.884 (0.886±0.009) | – |
| 6 | 500 | 0.300 | 0.571 | 0.756 (0.573±0.058) | 0.977 | 0.737 | 0.834 (0.828±0.009) | 0.728 (0.729±0.011, τ=1) |
| 7 | 500 | 0.300 | 0.568 | 0.752 (0.573±0.045) | 0.922 | 0.738 | 0.786 (0.784±0.010) | – |
| 8 | 500 | 0.300 | 0.518 | 0.809 (0.586±0.091) | 1.191 | 0.742 | 0.812 (0.804±0.009) | 0.670 (0.685±0.010, τ=1) |

## Strangers near the agent's behaviour, and calibration

| group | Q from (mean se) | n | Q quantiles (0,10,25,50,75,90,100%) | ≤0.01 | ≤0.02 | ≤0.05 | ≤0.10 | calib. z | serving-noise sd |
|---|---|---|---|---|---|---|---|---|---|
| same_model_persona | logprobs (0.012) | 122 | [0.0537, 0.1541, 0.3036, 0.6926, 0.9637, 0.9992, 1.0] | 0.06 | 0.07 | 0.30 | 0.32 | -1.73 | 0.0011 |
| deepseek_persona | logprobs (0.006) | 105 | [0.0009, 0.0053, 0.0293, 0.2439, 0.7311, 0.99, 0.999] | 0.00 | 0.03 | 0.14 | 0.15 | 0.44 | 0.0000 |
| same_model_temperature | logprobs (0.002) | 35 | [0.9215, 0.9215, 0.9366, 0.9415, 0.9772, 0.9916, 0.9916] | 0.17 | 0.31 | 1.00 | 1.00 | -0.57 | 0.0101 |
| deepseek_agent_prompt | logprobs (0.009) | 35 | [0.412, 0.412, 0.412, 0.412, 0.412, 0.412, 0.412] | 0.00 | 0.00 | 0.00 | 0.00 | 1.05 | 0.1571 |
| same_model_paraphrase | logprobs (0.003) | 53 | [0.7999, 0.7999, 0.8808, 0.9401, 0.9625, 0.9852, 0.9852] | 0.19 | 0.32 | 0.66 | 0.85 | -1.12 | 0.0058 |

Copies: n = 150, logprob Q mean 0.9661560627821553, sd across calls 0.026064022339224075 (serving noise; theory needs it independent across calls, not zero), calibration z = 4.70.

Calibration z compares observed A counts with Σ T·Q. For logprob groups |z| > 3 means the logprob-derived Q does not describe sampling (check `logprob_temperature_scaling`, provider pinning, or switch that model to `q_source: sampling`). For sampling groups it compares the partners' rounds with the separate calibration calls. Proximity shares (≤0.01 …) include the error of each Q, about the listed se. Serving-noise sd is the median within-configuration sd of per-call Q.

## Calibration by logprob bin

| model | Q bin | calls | mean Q | share A | z |
|---|---|---|---|---|---|
| qwen/qwen4-35b-a3b | [0.02, 0.05) | 15 | 0.047 | 0.000 | -0.9 |
| qwen/qwen4-35b-a3b | [0.05, 0.50) | 380 | 0.264 | 0.237 | -1.3 |
| qwen/qwen4-35b-a3b | [0.50, 0.95) | 809 | 0.854 | 0.816 | -3.2 |
| qwen/qwen4-35b-a3b | [0.95, 0.98) | 1662 | 0.970 | 1.000 | +7.2 |
| qwen/qwen4-35b-a3b | [0.98, 1.00) | 314 | 0.994 | 1.000 | +1.4 |
| deepseek/deepseek-v4.1-flash | [0.00, 0.02) | 153 | 0.006 | 0.000 | -1.0 |
| deepseek/deepseek-v4.1-flash | [0.02, 0.05) | 103 | 0.031 | 0.000 | -1.8 |
| deepseek/deepseek-v4.1-flash | [0.05, 0.50) | 482 | 0.269 | 0.293 | +1.2 |
| deepseek/deepseek-v4.1-flash | [0.50, 0.95) | 271 | 0.700 | 0.716 | +0.6 |
| deepseek/deepseek-v4.1-flash | [0.95, 0.98) | 8 | 0.980 | 1.000 | +0.4 |
| deepseek/deepseek-v4.1-flash | [0.98, 1.00) | 103 | 0.993 | 1.000 | +0.9 |

Share A = 1.000 with mean Q around 0.96 over many calls means the provider truncates the minority token (top_p < 1): types near 0 or 1 are then g(Q), not Q. Set `sampling: {top_p: 1.0}`.
