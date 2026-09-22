"""The formal metrics of Section 3.3.

Two metrics are computed here:

  local edit distance (LD)   Appendix A.3. Mean normalised Levenshtein
                             distance between the numerals in each window of
                             n consecutive numbers, averaged over windows and
                             summed over n = 5..9.

  EEC, evaluation error      Appendix A.4. The number of numerals in a system
                             that do not evaluate to their own number when the
                             parenthesis-free morpheme sequence is read under
                             canonical arithmetic precedence.

Irregularity, processing complexity, average numeral length and lexicon size
are not computed here: they come from the minimal-DFA grammar and are read off
numeral_grammar.Grammar directly. See compute_metrics.py.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable, Sequence


# ---------------------------------------------------------------- tokenising
COMBINATORS = ("*", "+", "-", "⊖")


TOKEN_SPLITTER = re.compile("(" + "|".join(map(re.escape, COMBINATORS)) + ")")


def tokenize_numeral(numeral: str, keep_parentheses: bool = False) -> tuple[str, ...]:
    """Split one numeral into atomic symbols and combinators."""

    numeral = str(numeral)
    if not keep_parentheses:
        numeral = numeral.replace("(", "").replace(")", "")
    return tuple(part.strip() for part in TOKEN_SPLITTER.split(numeral) if part.strip())

# ------------------------------------------------------- local edit distance
def token_edit_distance(tokens_a: Sequence[Any], tokens_b: Sequence[Any]) -> int:
	"""Compute Levenshtein edit distance between two token sequences."""
	n, m = len(tokens_a), len(tokens_b)

	if n == 0:
		return m
	if m == 0:
		return n

	prev_row = list(range(m + 1))
	curr_row = [0] * (m + 1)

	for i in range(1, n + 1):
		curr_row[0] = i
		a_tok = tokens_a[i - 1]

		for j in range(1, m + 1):
			b_tok = tokens_b[j - 1]
			cost = 0 if a_tok == b_tok else 1

			curr_row[j] = min(
				prev_row[j] + 1,      # deletion
				curr_row[j - 1] + 1,  # insertion
				prev_row[j - 1] + cost,  # substitution
			)

		prev_row, curr_row = curr_row, prev_row

	return prev_row[m]


def precompute_edit_distances(numbered_numerals, normalize=True):
	"""Compute all pairwise edit distances for one language once."""
	numbered_numerals = sorted(numbered_numerals, key=lambda x: x[0])
	numbers = [number for number, _numeral in numbered_numerals]
	tokenized = [tokenize_numeral(numeral) for _number, numeral in numbered_numerals]

	distances = [[0.0 for _ in tokenized] for _ in tokenized]
	for i, tokens_i in enumerate(tokenized):
		for j in range(i + 1, len(tokenized)):
			tokens_j = tokenized[j]
			distance = token_edit_distance(tokens_i, tokens_j)
			if normalize:
				denom = max(len(tokens_i), len(tokens_j), 1)
				distance = distance / denom
			distances[i][j] = distance
			distances[j][i] = distance

	return numbers, distances


def window_edit_distances_from_matrix(numbers, distances, window_size=5, mode="adjacent"):
	"""Aggregate precomputed edit distances over consecutive numeric windows."""
	if window_size < 2:
		raise ValueError("window_size must be at least 2")
	if len(numbers) != len(distances):
		raise ValueError("numbers and distances must have the same length")

	rows = []
	for start in range(0, len(numbers) - window_size + 1):
		window_indices = range(start, start + window_size)

		if mode == "adjacent":
			pairs = zip(window_indices, range(start + 1, start + window_size))
		elif mode == "pairwise":
			pairs = combinations(window_indices, 2)
		else:
			raise ValueError("mode must be 'adjacent' or 'pairwise'")

		window_distances = [distances[i][j] for i, j in pairs]
		rows.append({
			"window_start": numbers[start],
			"window_end": numbers[start + window_size - 1],
			"window_size": window_size,
			"mode": mode,
			"mean_edit_distance": sum(window_distances) / len(window_distances),
			"sum_edit_distance": sum(window_distances),
			"max_edit_distance": max(window_distances),
		})

	return rows


def window_edit_distances(numbered_numerals, window_size=5, mode="adjacent", normalize=True):
	numbers, distances = precompute_edit_distances(
		numbered_numerals,
		normalize=normalize,
	)
	return window_edit_distances_from_matrix(
		numbers,
		distances,
		window_size=window_size,
		mode=mode,
	)

# --------------------------------------------------- canonical (PEMDAS) parse
OPERATORS = {"+", "*", "-", "⊖"}


@dataclass(frozen=True)
class ExprNode:
    symbol: str
    value: int
    left: "ExprNode | None" = None
    right: "ExprNode | None" = None
    is_nonterminal: bool = False

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None

    def size(self) -> int:
        if self.is_leaf:
            return 1
        assert self.left is not None and self.right is not None
        return 1 + self.left.size() + self.right.size()

    def canonical(self) -> str:
        if self.is_leaf:
            prefix = "N" if self.is_nonterminal else "L"
            return f"{prefix}({self.symbol}:{self.value})"
        assert self.left is not None and self.right is not None
        return (
            f"({self.symbol}:{self.value} "
            f"{self.left.canonical()} {self.right.canonical()})"
        )


@dataclass
class ParseResult:
    tree: ExprNode | None
    parse_count_for_target: int
    full_value_count: int
    status: str


def is_integer_token(token: str) -> bool:
    try:
        int(token)
    except ValueError:
        return False
    return True


def apply_operator(operator: str, left: int, right: int) -> int | None:
    if operator == "+":
        return left + right
    if operator == "*":
        return left * right
    if operator == "-":
        return left - right
    if operator == "⊖":
        return right - left
    return None


def build_singleton_lexicon(
    numbered_tokens: Iterable[tuple[int, tuple[str, ...]]],
) -> dict[str, set[int]]:
    """Use one-token forms as candidate token meanings."""

    lexicon: dict[str, set[int]] = defaultdict(set)
    for number, tokens in numbered_tokens:
        if len(tokens) == 1 and tokens[0] not in OPERATORS:
            lexicon[tokens[0]].add(number)
    return lexicon


def leaf_candidate_values(
    token: str,
    singleton_lexicon: dict[str, set[int]],
    target_if_singleton: int | None,
    max_abs_value: int,
    use_numeric_token_values: bool,
) -> set[int]:
    values = set(singleton_lexicon.get(token, set()))
    if target_if_singleton is not None:
        values.add(target_if_singleton)
    if use_numeric_token_values and is_integer_token(token):
        value = int(token)
        if abs(value) <= max_abs_value:
            values.add(value)
    return values


def choose_leaf_value(
    token: str,
    singleton_lexicon: dict[str, set[int]],
    max_abs_value: int,
    use_numeric_token_values: bool,
) -> int:
    values = leaf_candidate_values(
        token,
        singleton_lexicon=singleton_lexicon,
        target_if_singleton=None,
        max_abs_value=max_abs_value,
        use_numeric_token_values=use_numeric_token_values,
    )
    if use_numeric_token_values and is_integer_token(token):
        numeric_value = int(token)
        if numeric_value in values:
            return numeric_value
    if values:
        return sorted(values, key=lambda value: (abs(value), value))[0]
    return 0


def parse_expression_with_precedence_fallback(
    tokens: tuple[str, ...],
    target: int,
    singleton_lexicon: dict[str, set[int]],
    max_abs_value: int,
    use_numeric_token_values: bool,
) -> ParseResult:
    """Build one cheap tree when exhaustive parenthesization is too expensive.

    Multiplication is reduced first, then +, -, and ? are reduced left-to-right.
    This is intentionally only a fallback: if the resulting tree does not
    evaluate to the target, the caller still gets a tree whose lexical choices
    can be charged, but the parse is counted as a failed mapping.
    """

    if not tokens:
        return ParseResult(None, 0, 0, "empty")
    if len(tokens) % 2 == 0:
        return ParseResult(None, 0, 0, "non_alternating")

    operand_tokens = tokens[0::2]
    operators = tokens[1::2]
    if any(operator not in OPERATORS for operator in operators):
        return ParseResult(None, 0, 0, "unknown_operator")

    operands = [
        ExprNode(
            token,
            choose_leaf_value(
                token,
                singleton_lexicon=singleton_lexicon,
                max_abs_value=max_abs_value,
                use_numeric_token_values=use_numeric_token_values,
            ),
        )
        for token in operand_tokens
    ]
    if not operators:
        tree = operands[0]
        if tree.value == target:
            return ParseResult(tree, 1, 1, "fallback_precedence_success")
        return ParseResult(tree, 0, 1, "fallback_precedence_mismatch")

    reduced_operands: list[ExprNode] = []
    reduced_operators: list[str] = []
    current = operands[0]
    for operator, next_operand in zip(operators, operands[1:]):
        if operator == "*":
            value = apply_operator(operator, current.value, next_operand.value)
            assert value is not None
            current = ExprNode(operator, value, current, next_operand)
        else:
            reduced_operands.append(current)
            reduced_operators.append(operator)
            current = next_operand
    reduced_operands.append(current)

    tree = reduced_operands[0]
    for operator, next_operand in zip(reduced_operators, reduced_operands[1:]):
        value = apply_operator(operator, tree.value, next_operand.value)
        assert value is not None
        tree = ExprNode(operator, value, tree, next_operand)

    if tree.value == target:
        return ParseResult(tree, 1, 1, "fallback_precedence_success")
    return ParseResult(tree, 0, 1, "fallback_precedence_mismatch")

# ------------------------------------------------------------ paper metrics
PEMDAS_SUCCESS = "fallback_precedence_success"


def local_edit_distance(numbered_numerals, window_sizes=range(5, 10)) -> float:
    """LD, as computed for the results table.

    For each window size n, D_{k,n} is the mean pairwise normalised
    Levenshtein distance among the n consecutive numerals starting at k.
    These are *summed* over the windows k, and the per-size totals are then
    *averaged* over n = 5..9.

    Note that Appendix A.3 states the two aggregation steps the other way
    round (mean over windows, sum over sizes). The order used here is the one
    that produced the reported `edit_distance_5_to_9_sum` values; because the
    predictor is standardised before modelling, the two differ by close to a
    constant factor.
    """
    numbers, distances = precompute_edit_distances(numbered_numerals, normalize=True)
    per_size = []
    for size in window_sizes:
        rows = window_edit_distances_from_matrix(
            numbers, distances, window_size=size, mode="pairwise"
        )
        per_size.append(sum(r["mean_edit_distance"] for r in rows))
    return sum(per_size) / len(per_size) if per_size else 0.0


def pemdas_evaluation_errors(numbered_numerals) -> int:
    """EEC: how many numerals fail to evaluate to their own number under PEMDAS."""
    numbered_tokens = [
        (number, tokenize_numeral(numeral, keep_parentheses=False))
        for number, numeral in numbered_numerals
    ]
    lexicon = build_singleton_lexicon(numbered_tokens)
    wrong = 0
    for number, tokens in numbered_tokens:
        result = parse_expression_with_precedence_fallback(
            tokens,
            target=number,
            singleton_lexicon=lexicon,
            max_abs_value=10_000,
            use_numeric_token_values=True,
        )
        if result.status != PEMDAS_SUCCESS:
            wrong += 1
    return wrong
