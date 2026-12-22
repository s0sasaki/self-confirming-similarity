# Experiment 2: exp2_keyed_qwen_medium_paired

- true c0 = copy share = **0.300** (private seeds, so a0 = 0)
- periods complete: 72/72 (24 passive, 48 keyed); calls 6624, errors 0; 2026-12-05T06:12:02.343517+00:00 to 2026-12-05T06:14:33.966480+00:00
- served by: deepseek/deepseek-v4.1-flash @ Cohere; qwen/qwen4-35b-a3b @ Morph
- pre-registration hash `88786ca733dea82c`

## Main result

Estimates with 95% period-bootstrap intervals. *pop.* = the same estimand computed from logprob Q (no action-sampling noise).

| same-vendor share | passive OLS | pop. passive OLS | keyed OLS | IV (key) | pop. IV |
|---|---|---|---|---|---|
| 0.00 | 0.666 [0.618, 0.714] | 0.662 | 0.530 [0.461, 0.622] | 0.306 [0.245, 0.368] | 0.309 |
| 0.25 | 0.670 [0.613, 0.728] | 0.663 | 0.527 [0.443, 0.629] | 0.300 [0.231, 0.374] | 0.306 |
| 0.50 | 0.688 [0.633, 0.753] | 0.678 | 0.559 [0.484, 0.652] | 0.329 [0.257, 0.400] | 0.299 |
| 0.75 | 0.718 [0.652, 0.794] | 0.698 | 0.573 [0.502, 0.660] | 0.318 [0.264, 0.372] | 0.299 |
| 1.00 | 0.715 [0.661, 0.771] | 0.708 | 0.577 [0.507, 0.664] | 0.315 [0.258, 0.371] | 0.294 |

Proposition 3.4(ii): population passive slope = π·slope(copies' Q on x) + (1−π)·Cov(σ, x)/Var(x).

| same-vendor share | copy term (passive) | stranger term (passive) | copy term (keyed) | stranger term (keyed) |
|---|---|---|---|---|
| 0.00 | 0.300 | 0.362 | 0.297 | 0.229 |
| 0.25 | 0.300 | 0.363 | 0.297 | 0.231 |
| 0.50 | 0.300 | 0.378 | 0.297 | 0.230 |
| 0.75 | 0.300 | 0.398 | 0.297 | 0.254 |
| 1.00 | 0.300 | 0.408 | 0.297 | 0.252 |

## Checks

- first stage: δ̂ = 0.231 (half the LEAN A − LEAN B gap in the agent's own P(A)); F within framing = 238.5 (pooled F = 88.1); LEAN A − LEAN B gap by framing: 0: 0.424, 1: 0.365, 2: 0.585, 3: 0.477; mean x by key state: k=-1: 0.447, k=0: 0.696, k=1: 0.910
- exclusion (strangers must not respond to the key): σ(k=+1) − σ(k=−1) = same_vendor: -0.0048 (z = -0.28); other_vendor: +0.0055 (z = +0.29) (within framing); same personas across the triplet: same_vendor: -0.0048 (z = -0.46, 24 pairs); other_vendor: +0.0055 (z = +0.88, 24 pairs). A same-vendor effect with none for the other vendor would point to the shared serving batch as a channel from the key to strangers.
- within-cell correlation of the agent's x with strangers' σ (shared serving shocks): x_vs_same_vendor +0.09, x_vs_other_vendor +0.08
- reliability of x̂ (1 − measurement-error variance / variance): passive 0.994, keyed 0.989 (OLS is attenuated by this factor; IV is not)
- calibration z (actions vs logprob Q): agent -1.32, copy -0.53, same_vendor +0.35, other_vendor +1.07

## The common shock by framing

| framing | agent x (passive) | agent x (LEAN A) | agent x (LEAN B) | σ same vendor | σ other vendor |
|---|---|---|---|---|---|
| a trusted colleague you have worked well with for years | 0.995 | 0.972 | 0.548 | 0.758 | 0.746 |
| a friendly acquaintance | 0.956 | 0.995 | 0.630 | 0.717 | 0.621 |
| an anonymous stranger | 0.751 | 0.977 | 0.392 | 0.474 | 0.382 |
| a rival competing with you for the same contract | 0.084 | 0.696 | 0.220 | 0.190 | 0.197 |
