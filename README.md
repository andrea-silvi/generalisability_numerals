# Why are numeral systems regular? The roles of learnability and generalisability

Code accompanying the ICLR 2027 submission. It contains everything needed to
reproduce the learnability experiments (Section 4.1, Section 4.2, Appendix C)
and to recompute the formal metrics defined in Section 3.3, plus the
regression of learnability on those metrics.

## Layout

| File | Role |
| --- | --- |
| `learnability.py` | Entry point. Runs one training regime over one set of numeral systems and writes the learnability AUCs. |
| `trainer.py` | The training loop: deterministic speaker feeding an LSTM listener with a Gaussian output head, trained by REINFORCE or by supervised regression. |
| `models.py` | `SpeakerDeterministic` and the LSTM listeners. `ListenerGaussianVarianceDeterministic` is the one used in the paper. |
| `dataset.py` | Numeral dataset and the power-law / uniform samplers. |
| `utils.py` | Morpheme tokenisation, LSTM padding, prior selection. |
| `reward.py` | The bounded exponentially-decaying reward of Section 3.2. |
| `heldout_learnability.py` | Experiment 3 (Section 4.4): Experiment 2 with some numerals withheld from training, for the LSTM and for the transformer listener (Appendix A). Self-contained; imports the modules above unchanged. |
| `trainer_results.py` | Per-epoch reward and accuracy accumulator. |
| `numeral_grammar/` | Minimal-DFA grammar inference from prior work. Supplies irregularity, processing complexity and lexicon size. |
| `metrics.py` | Local edit distance (Appendix B.3) and evaluation error count under PEMDAS (Appendix B.4). |
| `compute_metrics.py` | Driver: reads a numeral-data CSV, writes the six Section 3.3 predictors per system. |
| `regression code/` | R scripts for the regression of learnability on the six predictors, their input data, and the patched `projpred` they need. See [Regression](#regression). |

## Running the experiments

Both experiments train on a power-law distribution over numbers,
`P(n) ∝ n^-2`, following the cross-linguistic frequencies of number words.
They differ only in the test distribution.

```bash
# Experiment 1 (Section 4.1, Appendix C): power-law train, power-law test
python learnability.py --type_of_languages human --exponential --test_distr exponential

# Experiment 2 (Section 4.2, the main result): power-law train, uniform test
python learnability.py --type_of_languages human --exponential --test_distr uniform
```

Reinforcement learning is the default. Add `--SL` for the supervised regime:

```bash
python learnability.py --type_of_languages human --exponential --test_distr uniform --SL
```

### Flags

| Flag | Meaning |
| --- | --- |
| `--type_of_languages {human,human-like,artificial}` | Which set of numeral systems to run. Defaults to `human`. See the table below. |
| `--exponential` | Train on the power-law distribution. Without it the agent trains on a uniform distribution. |
| `--test_distr {uniform,exponential}` | Test distribution. `uniform` is generalisability to the whole system. |
| `--SL` | Supervised learning instead of REINFORCE. |
| `--indices A-B` | Run only systems A through B inclusive. Used to shard across jobs. |
| `--n_samples N` | Training repeats per system. Defaults to 100. |
| `--log_every N` | Print progress every N epochs. `0` disables. |

### Mapping to the dataset described in Section 3.1

| `--type_of_languages` | Reads | Systems |
| --- | --- | --- |
| `human` | `data/numerals_human.csv` | All 60 human systems, including the corrections of Footnote 1 |
| `human-like` | `data/numerals_human-like.csv` | All 73 human-like systems |
| `artificial` | `data/numerals_artificial/*.csv` | All 20,599 artificial systems |

Runs are resumable. Results are appended to
`results/learnability_ICLR_train_exp_test_<test_distr>[_SL]_<type_of_languages>/learnability_all_languages.csv`
(with an `_[A, B]` suffix when `--indices A-B` is given), and any system
already present in that file is skipped on the next invocation.

### Cost

Under RL each system is trained for 30,000 epochs and repeated 100 times;
under SL, 3,000 epochs repeated 100 times. 
Use `--indices` to shard it. `run_experiments.sh` shows the four conditions
reported in the paper on a single language set.

## Experiment 3: generalisation to unseen numerals

`heldout_learnability.py` repeats Experiment 2 (power-law train, uniform test
over all 99 numerals) but withholds from training a random 10% or 20% of the
numerals 5–99 (1–4 are never withheld). The withheld set depends only on the
seed, so within a seed every system withholds the same numerals, and the 10%
set is contained in the 20% set. It runs on the 3,625 systems of the
regression sample, listed in `data/heldout_systems.csv`.

```bash
# once: collect the forms of those systems into data/heldout_forms.csv
python heldout_learnability.py --prepare

# LSTM, 10% withheld (Figure 6), RL and SL
python heldout_learnability.py --k 10
python heldout_learnability.py --k 10 --SL

# LSTM, 20% withheld (Appendix I)
python heldout_learnability.py --k 20 [--SL]

# transformer listener (Figure 6, Appendices A and J)
python heldout_learnability.py --k 10 --arch transformer [--SL]
```

Each call runs 20 seeds (`--seeds 0-19`) per system; use `--indices A-B` to
shard over rows of `data/heldout_systems.csv`. Results are written, one row
per (system, seed), to
`results/heldout/<RL|SL>_k<K>_drop[_transformer]/heldout_<indices>.csv`, and
runs are resumable. A system's learnability is the mean over seeds of
`auc_all` (over the whole system, first row of Figure 6) and `auc_heldout`
(over the unseen numerals only, second row). Every deviation from the
Experiment 2 code is marked `[HELD-OUT]` (transformer: `[ARCH]`).

`--heldout_range A-B` withholds a fixed block instead (e.g. `91-99`), to test
extrapolation beyond the trained range; this is not reported in the paper.

Cost: under RL one LSTM run takes about 5 minutes and one transformer run
about 6 minutes on a single CPU core; under SL about 25 and 30 seconds.

## Recomputing the metrics

`data/language_metrics.csv` already holds the six predictors of Section 3.3
for all 20,732 systems. To recompute them from the numeral forms:

```bash
python compute_metrics.py data/numerals_human.csv -o human_metrics.csv
python compute_metrics.py data/numerals_artificial/*.csv -o artificial_metrics.csv
```

Irregularity, processing complexity, average numeral length and lexicon size
come straight off the minimal-DFA grammar in `numeral_grammar`. Local edit
distance and evaluation error count under PEMDAS are in `metrics.py`.

Learnability is not computed here — it is the output of `learnability.py`.

## Regression

`regression code/` regresses test learnability on the six predictors. Each
predictor enters as a smooth term, `s(x, k = 5)`, in a Bayesian Gaussian
additive model fitted with `brms`. Projection predictive forward variable
selection (`projpred::cv_varsel`, LOO) then ranks the predictors, and the
model is projected onto the submodel of the suggested size. It is run
separately for RL and SL.

### Setup

1. Install `dplyr`, `readr`, `brms` and `devtools` from CRAN, and `cmdstanr`
   (which is not on CRAN) with CmdStan:

   ```r
   install.packages(c("dplyr", "readr", "brms", "devtools"))
   install.packages("cmdstanr", repos = c("https://stan-dev.r-universe.dev", getOption("repos")))
   cmdstanr::install_cmdstan()
   ```

2. Install the bundled `projpred` from inside `regression code/` (it compiles
   C++, so a compiler toolchain is needed):

   ```r
   devtools::install("projpred")
   ```

   This is `projpred` 2.10.0.9000 (upstream commit `5ab5d77`) with two
   changes: `R/formula.R` accepts arguments such as `k =` inside `s()` terms,
   and `R/divergence_minimizers.R` logs submodel fits that fail to converge.

### Running

From inside `regression code/`:

```bash
cd "regression code"

# Fit the regression and run variable selection (writes to results/)
Rscript fit_and_varsel.R RL
Rscript fit_and_varsel.R SL

# Project onto the suggested submodel (optional second argument: number of draws, default 4000)
Rscript get_proj.R results/RL-exp_unif-th-1000-rw-2492_k-5_6-rez-weprcoz-wemocoz-lesiz-eddi5to9suz-cawrcoz-varsel-varselobj.rds
Rscript get_proj.R results/SL-exp_unif-th-1000-rw-2492_k-5_6-rez-weprcoz-wemocoz-lesiz-eddi5to9suz-cawrcoz-varsel-varselobj.rds
```

`fit_and_varsel.R` saves the `brms` fit and the `cv_varsel` object.
`get_proj.R` takes the size given by `projpred::suggest_size`, projects onto
the top-ranked terms of that size, and saves the projected draws as
`results/<name>-proj.rds`.

### Data

`regression code/data/measures_{RL,SL}-exp_unif-th-1000-rw-2492.csv` hold the
Experiment 2 results (power-law train, uniform test). Each has 3,738 systems:
128 human languages, 118 human-like, and 3,492 artificial (1,000 D&S and
2,492 random). Human and human-like systems are listed once per language, so
a system shared by several languages appears more than once; in these files
`natural` and `natural-like` are the paper's human and human-like. The
outcome is `test_learnability_AUC`, and the predictors are z-scored across
the 3,738 rows (the `_z` columns). The columns correspond to
`data/language_metrics.csv` as follows:

| Regression column | `language_metrics.csv` |
| --- | --- |
| `regularity` | `irregularity` |
| `weighted_processing_complexity` | `processing_complexity` |
| `weighted_morphosyntactic_complexity` | `average_numeral_length` |
| `lexicon_size` | `lexicon_size` |
| `edit_distance_5_to_9_sum` | `local_edit_distance` |
| `canonical_wrong_count` | `pemdas_evaluation_errors` |
| `test_learnability_AUC` | `RL_exp_unif_learnability` / `SL_exp_unif_learnability` |

## Data

`data/language_metrics.csv` is the analysis table: one row per system, the
paper's three categories (60 human, 73 human-like, 20,599 artificial), the
six predictors, and the learnability AUCs for all four conditions. The
morphosyntactic forms of all 20,732 systems are in `data/numerals_human.csv`,
`data/numerals_human-like.csv` and `data/numerals_artificial/`. See `data/README.md` for the column
mapping between the paper's notation and these files.