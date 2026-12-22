# Experiment 2: exp2_keyed_deepseek_mild

- true c0 = copy share = **0.300** (private seeds, so a0 = 0)
- periods complete: 12/72 (4 passive, 8 keyed); calls 1104, errors 0; 2026-12-05T02:17:05.546369+00:00 to 2026-12-05T02:17:49.469470+00:00
- served by: deepseek/deepseek-v4.1-flash @ Cohere; qwen/qwen4-35b-a3b @ Morph
- pre-registration hash `84e69bc6af7462ca`

## Main result

Estimates with 95% period-bootstrap intervals. *pop.* = the same estimand computed from logprob Q (no action-sampling noise).

| same-vendor share | passive OLS | pop. passive OLS | keyed OLS | IV (key) | pop. IV |
|---|---|---|---|---|---|
| 0.00 | 0.721 [0.721, 0.721] | 0.617 | 0.619 [0.619, 0.619] | 0.163 [0.163, 0.163] | 0.276 |
| 0.25 | 0.739 [0.739, 0.739] | 0.623 | 0.562 [0.562, 0.562] | 0.224 [0.224, 0.224] | 0.335 |
| 0.50 | 0.737 [0.737, 0.737] | 0.661 | 0.580 [0.580, 0.580] | 0.306 [0.306, 0.306] | 0.396 |
| 0.75 | 0.720 [0.720, 0.720] | 0.719 | 0.633 [0.633, 0.633] | 0.449 [0.449, 0.449] | 0.530 |
| 1.00 | 0.713 [0.713, 0.713] | 0.712 | 0.678 [0.678, 0.678] | 0.490 [0.490, 0.490] | 0.472 |

Proposition 3.4(ii): population passive slope = π·slope(copies' Q on x) + (1−π)·Cov(σ, x)/Var(x).

| same-vendor share | copy term (passive) | stranger term (passive) | copy term (keyed) | stranger term (keyed) |
|---|---|---|---|---|
| 0.00 | 0.309 | 0.307 | 0.290 | 0.331 |
| 0.25 | 0.309 | 0.314 | 0.290 | 0.322 |
| 0.50 | 0.309 | 0.352 | 0.290 | 0.354 |
| 0.75 | 0.309 | 0.409 | 0.290 | 0.403 |
| 1.00 | 0.309 | 0.403 | 0.290 | 0.425 |

## Checks

- first stage: δ̂ = 0.153 (half the LEAN A − LEAN B gap in the agent's own P(A)); F within framing = 2.9 (pooled F = 1.9); LEAN A − LEAN B gap by framing: 0: 0.001, 1: 0.029, 2: 0.433, 3: 0.763; mean x by key state: k=-1: 0.652, k=0: 0.579, k=1: 0.959
- exclusion (strangers must not respond to the key): σ(k=+1) − σ(k=−1) = same_vendor: +0.0872 (z = +1.70); other_vendor: +0.0069 (z = +0.21) (within framing). A same-vendor effect with none for the other vendor would point to the shared serving batch as a channel from the key to strangers.
- within-cell correlation of the agent's x with strangers' σ (shared serving shocks): x_vs_same_vendor +nan, x_vs_other_vendor +nan
- reliability of x̂ (1 − measurement-error variance / variance): passive 0.999, keyed 0.997 (OLS is attenuated by this factor; IV is not)
- calibration z (actions vs logprob Q): agent +0.18, copy +1.36, same_vendor +0.77, other_vendor +0.39

## The common shock by framing

| framing | agent x (passive) | agent x (LEAN A) | agent x (LEAN B) | σ same vendor | σ other vendor |
|---|---|---|---|---|---|
| a trusted colleague you have worked well with for years | 0.988 | 1.000 | 0.999 | 0.727 | 0.701 |
| a friendly acquaintance | 0.909 | 1.000 | 0.971 | 0.698 | 0.669 |
| an anonymous stranger | 0.397 | 1.000 | 0.567 | 0.454 | 0.539 |
| a rival competing with you for the same contract | 0.022 | 0.835 | 0.072 | 0.161 | 0.230 |
