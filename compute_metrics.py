#!/usr/bin/env python3
"""Recompute the Section 3.3 metrics for a set of numeral systems.

Reads a numeral-data CSV (columns: language, numeral, number, language_type)
and writes one row per system with the six predictors reported in the paper.

    python compute_metrics.py data/numerals_human.csv -o human_metrics.csv
    python compute_metrics.py data/numerals_artificial/*.csv -o artificial_metrics.csv

Four of the six come straight off the minimal-DFA grammar; the other two are
in metrics.py. Learnability itself is produced by learnability.py, not here.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

from metrics import local_edit_distance, pemdas_evaluation_errors
from numeral_grammar.grammar import Grammar, exp_prior

COLUMNS = [
    "language",
    "language_type",
    "irregularity",            # Ir: bits to encode the minimal DFA
    "processing_complexity",   # bits to select a path through the DFA, P(n)-weighted
    "average_numeral_length",  # NL: morphemes per numeral, P(n)-weighted
    "lexicon_size",            # unique morphemes
    "local_edit_distance",     # LD
    "pemdas_evaluation_errors",  # numerals misparsed under canonical precedence
]


def read_systems(path: Path):
    systems: dict[str, list[tuple[int, str]]] = defaultdict(list)
    types: dict[str, str] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            systems[row["language"]].append((int(row["number"]), row["numeral"]))
            types.setdefault(row["language"], row.get("language_type", ""))
    return systems, types


def metrics_for(numbered_numerals: list[tuple[int, str]]) -> dict[str, float]:
    numbered_numerals = sorted(numbered_numerals)
    numbers = [number for number, _ in numbered_numerals]
    numerals = [numeral for _, numeral in numbered_numerals]
    grammar = Grammar(numerals, prior=exp_prior, numbers=numbers)
    return {
        "irregularity": grammar.lH("dfa"),
        "processing_complexity": grammar.get_encoded_data_length(
            codingScheme="dfa", prior=exp_prior
        ),
        "average_numeral_length": grammar.get_encoded_data_length(
            codingScheme="expected_complexity", prior=exp_prior
        ),
        "lexicon_size": grammar.lH("word_n"),
        "local_edit_distance": local_edit_distance(numbered_numerals),
        "pemdas_evaluation_errors": pemdas_evaluation_errors(numbered_numerals),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="+", help="one or more numeral-data CSVs")
    parser.add_argument("-o", "--output", type=Path, default=Path("language_metrics.csv"))
    args = parser.parse_args()

    systems, types = {}, {}
    for path in args.input:
        file_systems, file_types = read_systems(path)
        systems.update(file_systems)
        types.update(file_types)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for index, (language, numbered) in enumerate(sorted(systems.items()), start=1):
            row = {"language": language, "language_type": types[language]}
            row.update(metrics_for(numbered))
            writer.writerow(row)
            print(f"  [{index}/{len(systems)}] {language}", file=sys.stderr)
    print(f"wrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
