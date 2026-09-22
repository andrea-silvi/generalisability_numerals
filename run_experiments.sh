#!/usr/bin/env bash
# The four conditions reported in the paper, on one set of numeral systems.
# Pass a different --type_of_languages to sweep the rest of the dataset.
set -euo pipefail

LANGS="${1:-human}"

# Experiment 1: power-law train, power-law test (Section 4.1, Appendix B)
python -u learnability.py --type_of_languages "$LANGS" --exponential --test_distr exponential
python -u learnability.py --type_of_languages "$LANGS" --exponential --test_distr exponential --SL

# Experiment 2: power-law train, uniform test (Section 4.2)
python -u learnability.py --type_of_languages "$LANGS" --exponential --test_distr uniform
python -u learnability.py --type_of_languages "$LANGS" --exponential --test_distr uniform --SL
