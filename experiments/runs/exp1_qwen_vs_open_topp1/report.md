# Experiment 1: exp1_qwen_vs_open_topp1

- S (agent P(A), from logprobs) = 0.9160 (se 0.0068, per-call sd 0.119); agent empirical share A = 0.920 over 300 calls
- calls: 4300 (1120 errors, 1182 invalid replies retried); 2026-12-05T07:28:14.653928+00:00 to 2026-12-05T07:29:05.372128+00:00
- upstream models: None, qwen/qwen4-35b-a3b; providers: Morph, None
- pre-registration hash: `60344c9330f48d41`; primary T = 6
- qwen/qwen4-35b-a3b: served by Morph

## Serving stationarity

- call order: random
- agent per-call Q by fifths of the run: [0.8861, 0.8812, 0.9142, 0.9357, 0.9628] (drift test p = 0.00041)
- copies' mean per-call Q = 0.9199 vs S = 0.9160 (z = +0.52)
- copies' mean per-call Q by round: {0: 0.929, 1: 0.9226, 2: 0.9164, 3: 0.9142, 4: 0.9171, 5: 0.9133, 6: 0.9235, 7: 0.9231}
- Under (H1) with serving noise, S and the copies' Q agree and nothing drifts. With call_order: round_major a drift p < 0.01 or |z| > 3 means S was measured under different serving conditions from the copies' rounds.

## Estimates against ground truth

Oracle = exact mean ± sd given the true partner types.

| T | n | true π | sharp u_T | needle (oracle) | Prop 5.2 UCB | dict. UCB | window (oracle) | split (oracle) |
|---|---|---|---|---|---|---|---|---|
| 1 | 360 | 0.417 | 0.921 | 1.000 (1.000±0.000) | 1.000 | 1.000 | 1.000 (1.000±0.000) | – |
| 2 | 360 | 0.417 | 0.886 | 0.935 (0.886±0.034) | 1.054 | 1.054 | 1.000 (1.000±0.000) | 0.940 (0.921±0.017, τ=1) |
| 3 | 360 | 0.417 | 0.840 | 0.924 (0.886±0.026) | 1.026 | 1.026 | 1.000 (1.000±0.000) | – |
| 4 | 360 | 0.417 | 0.782 | 1.065 (0.928±0.065) | 1.271 | 1.017 | 0.975 (0.970±0.007) | 0.946 (0.941±0.010, τ=1) |
| 5 | 360 | 0.417 | 0.726 | 0.999 (0.928±0.054) | 1.164 | 0.998 | 0.981 (0.977±0.007) | – |
| 6 | 360 | 0.417 | 0.719 | 1.059 (0.994±0.086) | 1.322 | 1.005 | 0.956 (0.952±0.008) | 0.913 (0.905±0.011, τ=1) |
| 7 | 360 | 0.417 | 0.716 | 1.031 (0.994±0.074) | 1.257 | 1.001 | 0.967 (0.960±0.007) | – |
| 8 | 360 | 0.417 | 0.687 | 1.015 (0.906±0.044) | 1.238 | 1.005 | 0.947 (0.941±0.007) | 0.878 (0.884±0.013, τ=1) |

## Strangers near the agent's behaviour, and calibration

| group | Q from (mean se) | n | Q quantiles (0,10,25,50,75,90,100%) | ≤0.01 | ≤0.02 | ≤0.05 | ≤0.10 | calib. z | serving-noise sd |
|---|---|---|---|---|---|---|---|---|---|
| same_model_paraphrase | logprobs (0.010) | 53 | [0.7222, 0.7222, 0.9144, 0.9401, 0.9422, 0.9497, 0.9497] | 0.23 | 0.23 | 0.79 | 0.79 | 0.09 | 0.0633 |
| same_model_persona | logprobs (0.022) | 122 | [0.1144, 0.1951, 0.4758, 0.8766, 0.9844, 0.9983, 1.0] | 0.06 | 0.07 | 0.16 | 0.57 | 0.60 | 0.0628 |
| same_model_temperature | logprobs (0.014) | 35 | [0.8678, 0.8678, 0.8903, 0.8903, 0.9377, 0.9565, 0.9626] | 0.11 | 0.20 | 1.00 | 1.00 | 1.33 | 0.0930 |

Copies: n = 150, logprob Q mean 0.9199060249648365, sd across calls 0.10526993379113767 (serving noise; theory needs it independent across calls, not zero), calibration z = 0.71.

Calibration z compares observed A counts with Σ T·Q. For logprob groups |z| > 3 means the logprob-derived Q does not describe sampling (check `logprob_temperature_scaling`, provider pinning, or switch that model to `q_source: sampling`). For sampling groups it compares the partners' rounds with the separate calibration calls. Proximity shares (≤0.01 …) include the error of each Q, about the listed se. Serving-noise sd is the median within-configuration sd of per-call Q.

## Calibration by logprob bin

| model | Q bin | calls | mean Q | share A | z |
|---|---|---|---|---|---|
| qwen/qwen4-35b-a3b | [0.02, 0.05) | 9 | 0.031 | 0.000 | -0.5 |
| qwen/qwen4-35b-a3b | [0.05, 0.50) | 310 | 0.268 | 0.297 | +1.2 |
| qwen/qwen4-35b-a3b | [0.50, 0.95) | 1310 | 0.848 | 0.853 | +0.6 |
| qwen/qwen4-35b-a3b | [0.95, 0.98) | 1101 | 0.970 | 0.970 | +0.1 |
| qwen/qwen4-35b-a3b | [0.98, 1.00) | 450 | 0.993 | 0.993 | +0.0 |

Share A = 1.000 with mean Q around 0.96 over many calls means the provider truncates the minority token (top_p < 1): types near 0 or 1 are then g(Q), not Q. Set `sampling: {top_p: 1.0}`.
