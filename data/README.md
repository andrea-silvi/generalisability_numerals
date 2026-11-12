# Data

## language_metrics.csv

One row per numeral system: the paper's three categories and the six
predictors of Section 3.3, plus the learnability AUCs from all four
conditions. This is the table the analyses are run on.

| Systems | `language_type` |
| ---: | --- |
| 60 | `human` |
| 73 | `human-like` |
| 20,599 | `artificial` |
| **20,732** | **total** |

Column names follow the paper rather than the code. The mapping:

| Column | Paper | Source |
| --- | --- | --- |
| `irregularity` | Ir, Section 3.3 | `Grammar.lH('dfa')` — bits to encode the minimal DFA |
| `processing_complexity` | Section 3.3, Appendix B.2 | `Grammar.get_encoded_data_length('dfa')`, P(n) ∝ n⁻² |
| `average_numeral_length` | NL, Section 3.3 | `Grammar.get_encoded_data_length('expected_complexity')`, P(n) ∝ n⁻² |
| `lexicon_size` | Section 3.3 | `Grammar.lH('word_n')` |
| `local_edit_distance` | LD, Appendix B.3 | `metrics.local_edit_distance` |
| `pemdas_evaluation_errors` | EEC, Section 3.3 and Appendix B.4 | `metrics.pemdas_evaluation_errors` |
| `{RL,SL}_exp_{exp,unif}_learnability` | L, Section 3.3 | area under the test-accuracy curve |

`exp_exp` is Experiment 1 (power-law train, power-law test); `exp_unif` is
Experiment 2 (power-law train, uniform test). Every system has 99 numerals,
so `pemdas_evaluation_errors` runs from 0 to 99.

Two notes on names carried over from the source data. What the code calls
`regularity` is the *ir*regularity of Section 3.3 — higher means less
regular — and is renamed here accordingly. What the code calls
`morphosyntactic_complexity` is average numeral length.

## heldout_systems.csv

The 3,625 unique systems of the regression sample (Section 4.3), used in
Experiment 3 (Section 4.4): `language`, `language_set` and
`n_regression_rows`, the number of rows the system has in the regression
data (113 systems appear more than once there). `heldout_learnability.py
--prepare` collects their forms from the files below into
`heldout_forms.csv`, which is not shipped.

## numerals_human.csv, numerals_human-like.csv, numerals_artificial/

The morphosyntactic forms: one row per (system, number) with columns
`language`, `numeral`, `number`, `language_type`. `numeral` is a plain
string of morphemes joined by the combinators `+ - * ⊖`, which are written out
even where they are null morphemes in the spoken form (e.g. `10*2+1`). Some
human and human-like forms also contain parentheses or spaces; both are
ignored when the numeral is tokenised. Numbers run 1 to 99.

The forms of all 20,732 systems are included. The artificial systems are
split by source over several files, each under GitHub's 50 MB limit, and
`learnability.py` reads them all together.

| File | Systems |
| --- | ---: |
| `numerals_human.csv` | 60 |
| `numerals_human-like.csv` | 73 |
| `numerals_artificial/ds_optimal.csv` | 1,701 |
| `numerals_artificial/ds_intermediate_{1..5}.csv` | 8,898 |
| `numerals_artificial/random_sampled_{1,2}.csv` | 10,000 |

`ds_optimal` are the optimal systems of Denić & Szymanik (2024),
`ds_intermediate` the systems from the intermediate steps of their
optimisation, and `random_sampled` the systems sampled by Prasertsom et al.
(2026) (Section 3.1).
