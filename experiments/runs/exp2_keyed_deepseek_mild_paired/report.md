# Experiment 2: exp2_keyed_deepseek_mild_paired

- true c0 = copy share = **0.300** (private seeds, so a0 = 0)
- periods complete: 72/72 (24 passive, 48 keyed); calls 6624, errors 0; 2026-12-05T03:02:12.797099+00:00 to 2026-12-05T03:06:11.086247+00:00
- served by: deepseek/deepseek-v4.1-flash @ Cohere; qwen/qwen4-35b-a3b @ Morph
- pre-registration hash `18caf5c40e580a09`

## Main result

Estimates with 95% period-bootstrap intervals. *pop.* = the same estimand computed from logprob Q (no action-sampling noise).

| same-vendor share | passive OLS | pop. passive OLS | keyed OLS | IV (key) | pop. IV |
|---|---|---|---|---|---|
| 0.00 | 0.702 [0.636, 0.763] | 0.686 | 0.685 [0.614, 0.774] | 0.350 [0.252, 0.454] | 0.307 |
| 0.25 | 0.649 [0.571, 0.724] | 0.670 | 0.676 [0.593, 0.772] | 0.342 [0.235, 0.450] | 0.309 |
| 0.50 | 0.648 [0.567, 0.731] | 0.668 | 0.645 [0.550, 0.743] | 0.322 [0.223, 0.417] | 0.295 |
| 0.75 | 0.640 [0.565, 0.715] | 0.666 | 0.622 [0.541, 0.706] | 0.297 [0.201, 0.396] | 0.284 |
| 1.00 | 0.666 [0.610, 0.723] | 0.679 | 0.650 [0.575, 0.716] | 0.223 [0.143, 0.302] | 0.272 |

Proposition 3.4(ii): population passive slope = π·slope(copies' Q on x) + (1−π)·Cov(σ, x)/Var(x).

| same-vendor share | copy term (passive) | stranger term (passive) | copy term (keyed) | stranger term (keyed) |
|---|---|---|---|---|
| 0.00 | 0.302 | 0.384 | 0.305 | 0.366 |
| 0.25 | 0.302 | 0.367 | 0.305 | 0.352 |
| 0.50 | 0.302 | 0.366 | 0.305 | 0.341 |
| 0.75 | 0.302 | 0.364 | 0.305 | 0.337 |
| 1.00 | 0.302 | 0.376 | 0.305 | 0.349 |

## Checks

- first stage: δ̂ = 0.126 (half the LEAN A − LEAN B gap in the agent's own P(A)); F within framing = 31.2 (pooled F = 9.2); LEAN A − LEAN B gap by framing: 0: 0.021, 1: 0.023, 2: 0.258, 3: 0.709; mean x by key state: k=-1: 0.687, k=0: 0.624, k=1: 0.940
- exclusion (strangers must not respond to the key): σ(k=+1) − σ(k=−1) = same_vendor: -0.0100 (z = -0.46); other_vendor: +0.0026 (z = +0.12) (within framing); same personas across the triplet: same_vendor: -0.0100 (z = -1.68, 24 pairs); other_vendor: +0.0026 (z = +0.27, 24 pairs). A same-vendor effect with none for the other vendor would point to the shared serving batch as a channel from the key to strangers.
- within-cell correlation of the agent's x with strangers' σ (shared serving shocks): x_vs_same_vendor +0.02, x_vs_other_vendor -0.12
- reliability of x̂ (1 − measurement-error variance / variance): passive 0.999, keyed 0.998 (OLS is attenuated by this factor; IV is not)
- calibration z (actions vs logprob Q): agent +0.91, copy +2.31, same_vendor +0.65, other_vendor -0.55

## The common shock by framing

| framing | agent x (passive) | agent x (LEAN A) | agent x (LEAN B) | σ same vendor | σ other vendor |
|---|---|---|---|---|---|
| a trusted colleague you have worked well with for years | 0.989 | 1.000 | 0.979 | 0.789 | 0.761 |
| a friendly acquaintance | 0.928 | 1.000 | 0.977 | 0.610 | 0.766 |
| an anonymous stranger | 0.525 | 0.999 | 0.741 | 0.404 | 0.513 |
| a rival competing with you for the same contract | 0.053 | 0.760 | 0.051 | 0.188 | 0.229 |
