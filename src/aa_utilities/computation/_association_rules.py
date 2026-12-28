"""Parses the `rules` of `pairwise_associations` and picks the method of every pair."""

import logging
import re
from dataclasses import dataclass

from ._association_methods import (
    CATEGORICAL_CATEGORICAL,
    DEFAULT_METHODS,
    METHODS,
    NUMERIC_CATEGORICAL,
    NUMERIC_NUMERIC,
)

logger = logging.getLogger(__name__)

_TYPE_KEYS = {
    NUMERIC_NUMERIC: NUMERIC_NUMERIC,
    NUMERIC_CATEGORICAL: NUMERIC_CATEGORICAL,
    'categorical x numeric': NUMERIC_CATEGORICAL,
    CATEGORICAL_CATEGORICAL: CATEGORICAL_CATEGORICAL,
}


@dataclass(frozen=True)
class Rule:
    """One entry of `rules`: either for a type pair, or for column names matching two patterns."""

    key: str | tuple[str, str]
    value: str | tuple[str, ...] | list[str]
    methods: dict[str, str]  # type pair -> method
    type_pair: str | None = None
    patterns: tuple[re.Pattern, re.Pattern] | None = None

    def matches(self, col_a, col_b, type_pair: str, is_ordered: bool) -> bool:
        if self.patterns is None:
            return type_pair == self.type_pair
        regex_a, regex_b = self.patterns
        orientations = [(col_a, col_b)] if is_ordered else [(col_a, col_b), (col_b, col_a)]
        return any(regex_a.fullmatch(str(a)) and regex_b.fullmatch(str(b)) for a, b in orientations)


def _methods_by_type_pair(key, value) -> dict[str, str]:
    names = (value,) if isinstance(value, str) else value
    if not isinstance(names, (tuple, list)) or not names:
        raise ValueError(f'rules[{key!r}] must be a method name, or a tuple of them, got {value!r}')

    methods = {}
    for name in names:
        if not isinstance(name, str) or name not in METHODS:
            raise ValueError(f'rules[{key!r}]: unknown method {name!r}, choose from {list(METHODS)}')
        type_pair = METHODS[name][0]
        if type_pair in methods:
            raise ValueError(f'rules[{key!r}] has two methods for {type_pair} pairs: {methods[type_pair]!r}, {name!r}')
        methods[type_pair] = name
    return methods


def _compile_pattern(key, pattern: str, columns) -> re.Pattern:
    try:
        regex = re.compile(pattern)
    except re.error as error:
        raise ValueError(f'rules[{key!r}]: {pattern!r} is not a valid regular expression ({error})') from error
    # a pattern without any matching column is most likely a typo
    if not any(regex.fullmatch(str(column)) for column in columns):
        raise ValueError(f'rules[{key!r}]: pattern {pattern!r} matches no column')
    return regex


def compile_rules(rules: dict, columns_a, columns_b) -> list[Rule]:
    """Validates `rules` and keeps their order, which is their priority."""
    if not isinstance(rules, dict):
        raise ValueError(f'`rules` must be a dictionary, got {type(rules).__name__}')
    compiled = []
    for key, value in rules.items():
        methods = _methods_by_type_pair(key, value)

        if isinstance(key, str):
            type_pair = _TYPE_KEYS.get(key)
            if type_pair is None:
                raise ValueError(
                    f'Unknown type pair {key!r} in `rules`. Use one of {list(_TYPE_KEYS)}, '
                    'or a tuple of two regular expressions for column names.'
                )
            if set(methods) != {type_pair}:
                fitting = [name for name, (each, _) in METHODS.items() if each == type_pair]
                raise ValueError(
                    f'rules[{key!r}] = {value!r}: a type rule only takes a method for {type_pair} pairs, one of {fitting}'
                )
            if any(rule.type_pair == type_pair for rule in compiled):
                raise ValueError(f'`rules` has two type rules for {type_pair} pairs')
            compiled.append(Rule(key, value, methods, type_pair=type_pair))
            continue

        if not (isinstance(key, tuple) and len(key) == 2 and all(isinstance(part, str) for part in key)):
            raise ValueError(f'Keys of `rules` must be a type pair or a tuple of two regular expressions, got {key!r}')
        if any(rule.type_pair for rule in compiled):
            raise ValueError(f'rules[{key!r}] is below a type rule: rules for column names must come first')
        patterns = (_compile_pattern(key, key[0], columns_a), _compile_pattern(key, key[1], columns_b))
        compiled.append(Rule(key, value, methods, patterns=patterns))
    return compiled


def _as_literal(pattern: str) -> str:
    """Python source of a regular expression, as a raw string where that reads better."""
    if "'" in pattern or not pattern.isprintable():
        return repr(pattern)
    return f"r'{pattern}'" if '\\' in pattern else f"'{pattern}'"


def _as_key(key) -> str:
    if isinstance(key, str):
        return repr(key)
    return f'({_as_literal(key[0])}, {_as_literal(key[1])})'


def _suggest_rules(pairs: list[tuple]) -> list[tuple[tuple[str, str], str]]:
    """Rules, as (key, source code), that give exactly these (col_a, col_b, type pair) pairs their default method."""
    partners = {}
    for col_a, col_b, type_pair in pairs:
        partners.setdefault((type_pair, col_a), []).append(col_b)
    grouped = {}  # columns with the same partners share a rule
    for (type_pair, col_a), cols_b in partners.items():
        grouped.setdefault((type_pair, tuple(cols_b)), []).append(col_a)

    suggestions = []
    for (type_pair, cols_b), cols_a in grouped.items():
        key = tuple('|'.join(re.escape(str(name)) for name in names) for names in (cols_a, cols_b))
        source = f'{_as_key(key)}: {DEFAULT_METHODS[type_pair]!r}'
        suggestions.append((key, source))
    return suggestions


def _describe_misfit(rule: Rule, pairs: list[tuple], used_keys: set) -> str:
    lines = [f'rules[{_as_key(rule.key)}] = {rule.value!r} does not fit all pairs that reach it.']
    type_pairs = dict.fromkeys(type_pair for _, _, type_pair in pairs)
    for type_pair in sorted(type_pairs, key=lambda each: each not in rule.methods):
        names = ', '.join(f'{str(a)!r} x {str(b)!r}' for a, b, each in pairs if each == type_pair)
        verdict = 'fits' if type_pair in rule.methods else 'does not fit'
        lines.append(f'  {verdict} ({type_pair}): {names}')

    misfits = [pair for pair in pairs if pair[2] not in rule.methods]
    missing = [DEFAULT_METHODS[type_pair] for type_pair in type_pairs if type_pair not in rule.methods]
    kept = list(rule.methods.values()) if len(misfits) < len(pairs) else []
    proposal = tuple(kept + missing)
    lines += ['Either', f'  - change this rule to:  {_as_key(rule.key)}: {proposal[0] if len(proposal) == 1 else proposal!r}']
    suggestions = _suggest_rules(misfits)
    # a dictionary can not hold a key twice, so a rule with an existing key can not be added
    if not any(key in used_keys for key, _ in suggestions):
        lines += ['  - or add above it:', *[f'      {source}' for _, source in suggestions]]
    return '\n'.join(lines)


def assign_methods(pairs: list[tuple], rules: list[Rule], is_ordered: bool) -> list[str]:
    """Method of every (col_a, col_b, type pair): that of the first matching rule, else the default.

    Raises if a rule can not handle all pairs that reach it, and warns about rules that no pair reaches.
    """
    assigned = []
    reached = {}  # rule position -> pairs for which it is the first match
    for pair in pairs:
        position = next((i for i, rule in enumerate(rules) if rule.matches(*pair, is_ordered)), None)
        if position is None:
            assigned.append(DEFAULT_METHODS[pair[2]])
            continue
        reached.setdefault(position, []).append(pair)
        assigned.append(rules[position].methods.get(pair[2]))

    used_keys = {rule.key for rule in rules}
    problems = [
        _describe_misfit(rule, reached[position], used_keys)
        for position, rule in enumerate(rules)
        if any(type_pair not in rule.methods for _, _, type_pair in reached.get(position, []))
    ]
    if problems:
        raise ValueError('\n\n'.join(problems))

    for position, rule in enumerate(rules):
        if position not in reached:
            logger.warning('rules[%r] applies to no pair: none matches it, or earlier rules take them all.', rule.key)
    return assigned
