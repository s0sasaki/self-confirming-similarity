# Experiment 2: exp2_keyed_qwen_mild_paired

- true c0 = copy share = **0.300** (private seeds, so a0 = 0)
- periods complete: 11/72 (3 passive, 8 keyed); calls 1104, errors 0; 2026-12-05T05:56:49.181196+00:00 to 2026-12-05T05:57:12.250849+00:00
- served by: deepseek/deepseek-v4.1-flash @ Cohere; qwen/qwen4-35b-a3b @ Morph
- pre-registration hash `3c4dfe77d2d77acd`

## Main result

Estimates with 95% period-bootstrap intervals. *pop.* = the same estimand computed from logprob Q (no action-sampling noise).

| same-vendor share | passive OLS | pop. passive OLS | keyed OLS | IV (key) | pop. IV |
|---|---|---|---|---|---|
| 0.00 | 2.181 [2.181, 2.181] | 1.912 | 0.589 [0.589, 0.589] | 0.787 [0.787, 0.787] | 0.283 |
| 0.25 | 1.826 [1.826, 1.826] | 1.526 | 0.629 [0.629, 0.629] | 0.630 [0.630, 0.630] | 0.220 |
| 0.50 | 1.790 [1.790, 1.790] | 1.273 | 0.622 [0.622, 0.622] | 0.472 [0.472, 0.472] | 0.106 |
| 0.75 | 2.246 [2.246, 2.246] | 1.473 | 0.680 [0.680, 0.680] | 0.551 [0.551, 0.551] | 0.159 |
| 1.00 | 2.123 [2.123, 2.123] | 1.359 | 0.659 [0.659, 0.659] | 0.551 [0.551, 0.551] | 0.237 |

Proposition 3.4(ii): population passive slope = π·slope(copies' Q on x) + (1−π)·Cov(σ, x)/Var(x).

| same-vendor share | copy term (passive) | stranger term (passive) | copy term (keyed) | stranger term (keyed) |
|---|---|---|---|---|
| 0.00 | 0.287 | 1.625 | 0.301 | 0.257 |
| 0.25 | 0.287 | 1.239 | 0.301 | 0.306 |
| 0.50 | 0.287 | 0.986 | 0.301 | 0.323 |
| 0.75 | 0.287 | 1.186 | 0.301 | 0.380 |
| 1.00 | 0.287 | 1.072 | 0.301 | 0.345 |

## Checks

- first stage: δ̂ = 0.040 (half the LEAN A − LEAN B gap in the agent's own P(A)); F within framing = 3.2 (pooled F = 0.1); LEAN A − LEAN B gap by framing: 0: -0.011, 1: 0.057, 2: 0.200, 3: 0.072; mean x by key state: k=-1: 0.662, k=0: 0.909, k=1: 0.742
- exclusion (strangers must not respond to the key): σ(k=+1) − σ(k=−1) = same_vendor: -0.0212 (z = -0.81); other_vendor: -0.0151 (z = -1.07) (within framing); same personas across the triplet: same_vendor: -0.0212 (z = -0.81, 4 pairs); other_vendor: -0.0151 (z = -1.07, 4 pairs). A same-vendor effect with none for the other vendor would point to the shared serving batch as a channel from the key to strangers.
- within-cell correlation of the agent's x with strangers' σ (shared serving shocks): x_vs_same_vendor +nan, x_vs_other_vendor +nan
- reliability of x̂ (1 − measurement-error variance / variance): passive 0.989, keyed 0.999 (OLS is attenuated by this factor; IV is not)
- calibration z (actions vs logprob Q): agent -0.06, copy -1.13, same_vendor +0.34, other_vendor -0.54

## The common shock by framing

| framing | agent x (passive) | agent x (LEAN A) | agent x (LEAN B) | σ same vendor | σ other vendor |
|---|---|---|---|---|---|
| a trusted colleague you have worked well with for years | 0.999 | 0.958 | 0.970 | 0.729 | 0.673 |
| a friendly acquaintance | 0.947 | 0.989 | 0.932 | 0.598 | 0.662 |
| an anonymous stranger | 0.781 | 0.940 | 0.740 | 0.448 | 0.201 |
| a rival competing with you for the same contract | nan | 0.080 | 0.008 | 0.159 | 0.238 |
