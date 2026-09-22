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
| `processing_complexity` | Section 3.3, Appendix A.2 | `Grammar.get_encoded_data_length('dfa')`, P(n) ∝ n⁻² |
| `average_numeral_length` | NL, Section 3.3 | `Grammar.get_encoded_data_length('expected_complexity')`, P(n) ∝ n⁻² |
| `lexicon_size` | Section 3.3 | `Grammar.lH('word_n')` |
| `local_edit_distance` | LD, Appendix A.3 | `metrics.local_edit_distance` |
| `pemdas_evaluation_errors` | EEC, Section 3.3 and Appendix A.4 | `metrics.pemdas_evaluation_errors` |
| `{RL,SL}_exp_{exp,unif}_learnability` | L, Section 3.3 | area under the test-accuracy curve |

`exp_exp` is Experiment 1 (power-law train, power-law test); `exp_unif` is
Experiment 2 (power-law train, uniform test). Every system has 99 numerals,
so `pemdas_evaluation_errors` runs from 0 to 99.

Two notes on names carried over from the source data. What the code calls
`regularity` is the *ir*regularity of Section 3.3 — higher means less
regular — and is renamed here accordingly. What the code calls
`morphosyntactic_complexity` is average numeral length.

## numerals_{human,human-like,artificial}.csv

The morphosyntactic forms: one row per (system, number) with columns
`language`, `numeral`, `number`, `language_type`. `numeral` is a plain
string of morphemes joined by the combinators `+ - * ⊖`, which are written out
even where they are null morphemes in the spoken form (e.g. `10*2+1`). Some
human and human-like forms also contain parentheses or spaces; both are
ignored when the numeral is tokenised. Numbers run 1 to 99.

| File | Systems | Coverage |
| --- | ---: | --- |
| `numerals_human.csv` | 60 | complete |
| `numerals_human-like.csv` | 55 | of 73 |
| `numerals_artificial.csv` | 392 | of 20,599 |

All 60 human systems are present, so the human results reproduce end to end.
The artificial forms are a sample: the full set is ~330 MB and is distributed
separately. `language_metrics.csv` covers all 20,732 systems regardless, so
every analysis in the paper can be rerun from it without the forms.
