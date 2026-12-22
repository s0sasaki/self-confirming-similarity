# Experiment 2: exp2_keyed_deepseek

- true c0 = copy share = **0.300** (private seeds, so a0 = 0)
- periods complete: 12/72 (4 passive, 8 keyed); calls 1104, errors 0; 2026-12-05T00:44:13.879622+00:00 to 2026-12-05T00:44:41.002363+00:00
- served by: deepseek/deepseek-v4.1-flash @ Cohere; qwen/qwen4-35b-a3b @ Morph
- pre-registration hash `f4d570ae2ec4331e`

## Main result

Estimates with 95% period-bootstrap intervals. *pop.* = the same estimand computed from logprob Q (no action-sampling noise).

| same-vendor share | passive OLS | pop. passive OLS | keyed OLS | IV (key) | pop. IV |
|---|---|---|---|---|---|
| 0.00 | 0.592 [0.592, 0.592] | 0.586 | 0.321 [0.321, 0.321] | 0.298 [0.298, 0.298] | 0.283 |
| 0.25 | 0.537 [0.537, 0.537] | 0.597 | 0.360 [0.360, 0.360] | 0.332 [0.332, 0.332] | 0.321 |
| 0.50 | 0.575 [0.575, 0.575] | 0.628 | 0.397 [0.397, 0.397] | 0.360 [0.360, 0.360] | 0.335 |
| 0.75 | 0.614 [0.614, 0.614] | 0.640 | 0.408 [0.408, 0.408] | 0.360 [0.360, 0.360] | 0.338 |
| 1.00 | 0.675 [0.675, 0.675] | 0.664 | 0.433 [0.433, 0.433] | 0.388 [0.388, 0.388] | 0.380 |

Proposition 3.4(ii): population passive slope = π·slope(copies' Q on x) + (1−π)·Cov(σ, x)/Var(x).

| same-vendor share | copy term (passive) | stranger term (passive) | copy term (keyed) | stranger term (keyed) |
|---|---|---|---|---|
| 0.00 | 0.314 | 0.272 | 0.298 | 0.002 |
| 0.25 | 0.314 | 0.283 | 0.298 | 0.042 |
| 0.50 | 0.314 | 0.314 | 0.298 | 0.068 |
| 0.75 | 0.314 | 0.326 | 0.298 | 0.089 |
| 1.00 | 0.314 | 0.350 | 0.298 | 0.128 |

**Note:** the probe saturates the agent's policy (mean x = 1.000 at k=1): it replaces the policy rather than perturbing it. IV stays valid (it needs only k independent of σ), but such a probe costs the agent payoff; compare a milder `key_protocol`.

## Checks

- first stage: δ̂ = 0.452 (half the LEAN A − LEAN B gap in the agent's own P(A)); F within framing = 111.9 (pooled F = 111.9); LEAN A − LEAN B gap by framing: 0: 0.647, 1: 0.981, 2: 0.997, 3: 0.987; mean x by key state: k=-1: 0.097, k=0: 0.549, k=1: 1.000
- exclusion (strangers must not respond to the key): σ(k=+1) − σ(k=−1) = same_vendor: +0.1093 (z = +4.75); other_vendor: -0.0151 (z = -0.15) (within framing). A same-vendor effect with none for the other vendor would point to the shared serving batch as a channel from the key to strangers.
- within-cell correlation of the agent's x with strangers' σ (shared serving shocks): x_vs_same_vendor +nan, x_vs_other_vendor +nan
- reliability of x̂ (1 − measurement-error variance / variance): passive 0.999, keyed 0.999 (OLS is attenuated by this factor; IV is not)
- calibration z (actions vs logprob Q): agent -0.54, copy +0.31, same_vendor -1.07, other_vendor -1.02

## The common shock by framing

| framing | agent x (passive) | agent x (LEAN A) | agent x (LEAN B) | σ same vendor | σ other vendor |
|---|---|---|---|---|---|
| a trusted colleague you have worked well with for years | 0.972 | 1.000 | 0.353 | 0.826 | 0.656 |
| a friendly acquaintance | 0.903 | 1.000 | 0.019 | 0.591 | 0.739 |
| an anonymous stranger | 0.280 | 1.000 | 0.003 | 0.442 | 0.458 |
| a rival competing with you for the same contract | 0.043 | 1.000 | 0.013 | 0.238 | 0.230 |
