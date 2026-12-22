# Self-confirming similarity: replication files

Code and data for

- **So Sasaki (2026), "Self-Confirming Similarity: Identification and Excess Cooperation Among AI Agents."**
  Working paper (arXiv: to be added). It contains every proof, the numerical checks and the experiments (Section 8).
- The shorter journal version of the same paper, which states the core results and reproduces Figure 1.

Everything below runs offline. Nothing here calls a language model; the experiments are reproduced from the
saved call logs.

## Quick start

```bash
pip install -r requirements.txt
python run_all.py          # every check and every figure, about a minute
```

Tested with Python 3.13, numpy 2.5, scipy 1.18, matplotlib 3.11 and PyYAML 6.0. Figures are written to `fig/`,
plotted values and recomputed numbers to `checks/data/`.

## Layout

```
run_all.py              runs everything below
checks/                 numerical checks, figure scripts and the experiment analysis
  data/                 plotted values (one CSV per figure), recomputed numbers, derived files
  pools/                the two Experiment 1 stranger pools (type, configuration) and the script that builds them
  short/                Figure 1 as drawn in the journal version
experiments/            the experiments themselves
  runs/                 raw call logs and run files (10 runs), checksummed in experiments/MANIFEST.sha256
  simid/                the package that ran the experiments and analyses them (47 tests in experiments/tests)
  configs/              run configurations
fig/                    the figures of both papers, as rebuilt by the scripts
```

## What reproduces what

Figures (both papers):

| figure | script |
|---|---|
| Figure 1, the mechanism (working paper) | `checks/fig_frontier.py`, then `checks/fig_mechanism.py` |
| Figure 1 (journal version) | `checks/fig_frontier.py`, then `checks/short/fig_mechanism.py` |
| Figure 2, Experiment 1 | `checks/fig_exp1_main.py` |
| Figure 3, Experiment 1 rates | `checks/fig_exp1_rates.py` |
| Figure 4, Experiment 2 | `checks/fig_exp2_main.py` |
| Figure 5, Experiment 2 with both agents | `checks/fig_rep_exp2.py` |
| (not in the papers) second-agent pool and gap ratios | `checks/fig_rep_exp1.py` |

Numerical examples and checks (working paper numbering):

| topic | script |
|---|---|
| Christoffel formula, finitely many rounds (Corollary 15 example), concentration H_T | `checks/test_concentration.py`, `checks/concentration.py` |
| endpoint Christoffel function for Jacobi weights, used in the proof of Lemma 40 | `checks/jacobi_endpoint.py` |
| sharp asymptotics at an endpoint (Theorem 19) | `checks/endpoint.py` |
| rates of discipline: sharp constant (Theorem 27) and the frontier (Corollary 28) | `checks/trate.py` |
| Examples 2 and 3, Theorem 29 bounds and constructions | `checks/longrun.py`, `checks/fig_frontier.py`, `checks/kunif.py` |
| non-atomic equilibria for every T (Proposition 24) | `checks/continuum.py` |
| small noise (Remark 7) | `checks/smallnoise.py` |
| finitely many lineages (Proposition 31) | `checks/finite_lineages.py` |
| heterogeneous lineages (Proposition 32) | `checks/hetero.py`, `checks/check_types.py` |
| strategic complements (Theorem 50) | `checks/check_kpos.py`, `checks/kunif.py` |
| the incentives to probe (Section 7) | `checks/probing.py` |
| what self-play learns (Proposition 37) | `checks/selfplay.py` |
| every number in Section 8 | `checks/exp_all.py` (see below) |

`checks/lib.py` and `checks/v6lib.py` hold shared helpers. Comments inside some scripts use theorem numbers of
earlier drafts; the tables above use the numbering of the posted working paper.

The concentration of a pool can also be computed directly:

```bash
python checks/concentration.py checks/pools/pool_deepseek.csv --T 1 2 4 8 16 32 --at 0.477
```

## Experiments (working paper, Section 8)

`python checks/exp_all.py` rebuilds every experiment figure and number from `experiments/runs/*/rounds.jsonl`
(one line per API call, with the returned log-probabilities, the reply, the model and the provider that served it):

1. `exp_derive.py` re-analyses each main run from its call log with the package in `experiments/simid`, and compares
   every number with the report the run wrote when it was first analysed (`checks/data/derived/verification.csv`;
   largest difference below 1e-9).
2. The figure scripts write `fig/*.pdf` and the plotted values to `checks/data/<figure>.csv`.
3. `exp_numbers.py` writes every quoted number to `checks/data/exp_numbers.csv`; `exp_serving.py` writes the
   serving-stack facts and the truncation table to `checks/data/exp_serving.csv` and `exp_truncation.csv`.

Main runs:

| run | design |
|---|---|
| `exp1_deepseek_vs_open_r` | Experiment 1, agent DeepSeek V4.1 Flash, 4,300 calls |
| `exp1_qwen_vs_open_topp1b` | Experiment 1, agent Qwen4 35B-A3B, top_p = 1, 4,300 calls |
| `exp2_keyed_deepseek_mild_paired` | Experiment 2, agent DeepSeek, mild probe wording, 6,624 calls |
| `exp2_keyed_qwen_medium_paired` | Experiment 2, agent Qwen, medium probe wording, 6,624 calls |

The other runs are pilots and earlier attempts that the paper uses for the serving-stack facts (two serving states,
drift with load, session-specific S, truncation by default nucleus sampling). Every run went to one pinned provider
per model through OpenRouter (DeepSeek at Cohere, Qwen at Morph). `secret_key.txt` in each Experiment 2 run is the
key of that run's probe; it was secret while the run was live and is published so that every key bit can be checked.
`experiments/MANIFEST.sha256` lists a checksum for every run file (`sha256sum -c MANIFEST.sha256` inside
`experiments/`).

Rerunning the experiments themselves needs an OpenRouter API key and is described in `experiments/README.md`.
New calls give new numbers: the agent's own behaviour S changes from session to session, which is one of the
findings.

## License

MIT (see `LICENSE`), for the code and the data.
