"""Loads the results written by `reference.R` and compares them with what `LinearModel` holds.

HEAD against R accepts no differences: numbers must agree within the relative tolerance of the case, and names,
labels, levels, order and column sets must be identical. The only normalization is R's `NA` being NaN and `Inf` being inf.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class ContrastReference:
    table: pd.DataFrame  # `broom::tidy` of the contrasts
    coefficients: pd.DataFrame  # `coef()` of the contrasts: the reference grid (predictors) and one column per contrast


@dataclass
class Reference:
    meta: dict
    coefs: pd.DataFrame | None = None
    emmeans: pd.DataFrame | None = None
    contrasts: list = field(default_factory=list)


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep='\t', na_values=['NA'], keep_default_na=False)


def load_reference(case_dir: Path) -> Reference:
    meta = json.loads((case_dir / 'meta.json').read_text())
    reference = Reference(meta=meta)
    if (case_dir / 'coefs.tsv').exists():
        reference.coefs = _read_table(case_dir / 'coefs.tsv')
    if (case_dir / 'emmeans.tsv').exists():
        reference.emmeans = _read_table(case_dir / 'emmeans.tsv')
    position = 1
    while (case_dir / f'contrasts_{position}.tsv').exists():
        reference.contrasts.append(
            ContrastReference(
                table=_read_table(case_dir / f'contrasts_{position}.tsv'),
                coefficients=_read_table(case_dir / f'contrasts_{position}_coef.tsv'),
            )
        )
        position += 1
    return reference


def same_value(actual, expected) -> bool:
    """Equality of one cell; numeric-looking values compare as numbers (a level `2` equals `2.0`)."""
    if pd.isna(actual) and pd.isna(expected):
        return True
    if pd.isna(actual) or pd.isna(expected):
        return False
    try:
        return float(actual) == float(expected)
    except (TypeError, ValueError):
        return str(actual) == str(expected)


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def compare_table(name: str, actual: pd.DataFrame, expected: pd.DataFrame, rtol: float) -> list[str]:
    """Problems found comparing every column of `expected` (R) with the same-named column of `actual`."""
    actual = actual.reset_index()
    if len(actual) != len(expected):
        return [f'{name}: {len(actual)} rows, R has {len(expected)}']

    problems = []
    for column in expected.columns:
        if column not in actual.columns:
            problems.append(f'{name}: column {column!r} is missing, columns are {list(actual.columns)}')
            continue

        wanted = expected[column]
        found = actual[column]
        if _is_numeric(wanted):
            try:
                found_values = found.to_numpy(dtype=float, na_value=np.nan)
            except (TypeError, ValueError):
                problems.append(f'{name}: column {column!r} is not numeric ({found.dtype}), R has numbers')
                continue
            try:
                np.testing.assert_allclose(found_values, wanted.to_numpy(dtype=float), rtol=rtol, atol=0, equal_nan=True)
            except AssertionError:
                with np.errstate(divide='ignore', invalid='ignore'):
                    difference = np.abs(found_values - wanted.to_numpy(dtype=float)) / np.abs(wanted.to_numpy(dtype=float))
                worst = int(np.nanargmax(np.where(np.isnan(difference), -1, difference))) if (~np.isnan(difference)).any() else 0
                problems.append(
                    f'{name}: column {column!r} differs from R beyond rtol={rtol:g} '
                    f'(row {worst}: {found_values[worst]!r} vs R {wanted.iloc[worst]!r})'
                )
        else:
            wrong = [row for row in range(len(wanted)) if not same_value(found.iloc[row], wanted.iloc[row])]
            if wrong:
                row = wrong[0]
                problems.append(
                    f'{name}: column {column!r} differs from R in {len(wrong)} row(s) (row {row}: {found.iloc[row]!r} vs R {wanted.iloc[row]!r})'
                )
    return problems


def compare_contrast_structure(name, actual, reference: ContrastReference, method, adjust, spec) -> list[str]:
    """Checks what only `LinearModel` adds: spec/method/adjust, and the `_left`/`_right`/`operator` split of labels."""
    problems = []
    for column, wanted in (('spec', spec), ('method', method), ('adjust', adjust)):
        if column not in actual.columns:
            problems.append(f'{name}: column {column!r} is missing')
        elif not (actual[column] == wanted).all():
            problems.append(f'{name}: column {column!r} is {sorted(set(actual[column]))}, expected {wanted!r}')

    n_contrast = len(reference.table)
    coefficients = reference.coefficients.iloc[:, -n_contrast:].to_numpy(dtype=float)  # one column per contrast
    grid = reference.coefficients.iloc[:, :-n_contrast]
    plus, minus = np.isclose(coefficients, 1), np.isclose(coefficients, -1)
    is_pair = ((plus.sum(axis=0) == 1) & (minus.sum(axis=0) == 1) & (plus | minus | np.isclose(coefficients, 0)).all(axis=0)).all()

    side_columns = [column for column in actual.columns if column.endswith(('_left', '_right'))]
    if not is_pair:
        # appended to contrasts that are split, these columns exist but must stay empty for these rows
        for column in side_columns + (['operator'] if 'operator' in actual.columns else []):
            if any(not pd.isna(value) and value != '' for value in actual[column]):
                problems.append(f'{name}: column {column!r} must be empty for contrasts of a level against a combination of levels')
        return problems

    for predictor in grid.columns:
        for side, mask in (('left', plus), ('right', minus)):
            column = f'{predictor}_{side}'
            if column not in actual.columns:
                problems.append(f'{name}: column {column!r} is missing')
                continue
            for contrast in range(n_contrast):
                expected_level = grid[predictor].iloc[int(np.flatnonzero(mask[:, contrast])[0])]
                if not same_value(actual[column].iloc[contrast], expected_level):
                    problems.append(f'{name}: {column!r} of contrast {contrast} is {actual[column].iloc[contrast]!r}, R compares {expected_level!r}')
    labels = reference.table['contrast']
    if 'operator' not in actual.columns:
        problems.append(f'{name}: column "operator" is missing')
    else:
        for contrast, (label, operator) in enumerate(zip(labels, actual['operator'])):
            if f' {operator} ' not in str(label) or not operator:
                problems.append(f'{name}: operator {operator!r} of contrast {contrast} is not in the R label {label!r}')
    return problems


def compare_meta(case, results, meta: dict) -> list[str]:
    problems = []
    if case.check_values:
        if results['formula'] != meta['formula']:
            problems.append(f"formula: {results['formula']!r} vs R {meta['formula']!r}")
        if results['n_observations'] != meta['n_observations']:
            problems.append(f"n_observations: {results['n_observations']} vs R {meta['n_observations']}")
        if 'n_subjects' in meta and results.get('n_subjects') != meta['n_subjects']:
            problems.append(f"n_subjects: {results.get('n_subjects')} vs R {meta['n_subjects']}")
        if 'theta' in meta and not np.isclose(results['fit_theta'], meta['theta'], rtol=case.rtol, atol=0):
            problems.append(f"fit_theta: {results['fit_theta']!r} vs R {meta['theta']!r}")
    warnings = sorted(warning.message for warning in results.get('warnings', []))
    if warnings != sorted(meta['warnings']):
        problems.append(f"warnings: {warnings} vs R {sorted(meta['warnings'])}")
    return problems


def compare_case(case, model, reference: Reference) -> list[str]:
    """All problems found comparing a finished `LinearModel` pipeline with the R reference of the same case."""
    results = model.results
    problems = compare_meta(case, results, reference.meta)

    if case.check_values:
        problems += compare_table('fit_coefs', results['fit_coefs'], reference.coefs, case.rtol)
    elif list(results['fit_coefs'].index) != list(reference.coefs['term']):
        problems.append('fit_coefs: terms differ from R')

    if case.emmeans is None:
        return problems
    problems += compare_table('ls_means', results['ls_means'], reference.emmeans, case.rtol)
    if (results['ls_means']['spec'] != ' '.join(case.emmeans.split())).any():
        problems.append("ls_means: column 'spec' does not hold the spec")

    contrasts = results['contrasts']
    if len(contrasts) != sum(len(item.table) for item in reference.contrasts):
        return problems + [f'contrasts: {len(contrasts)} rows, R has {sum(len(item.table) for item in reference.contrasts)}']
    start = 0
    for position, (spec, item) in enumerate(zip(case.contrasts, reference.contrasts), start=1):
        part = contrasts.iloc[start : start + len(item.table)]
        start += len(item.table)
        name = f'contrasts_{position} ({spec.method}, {spec.adjust})'
        problems += compare_table(name, part, item.table, case.rtol)
        problems += compare_contrast_structure(name, part, item, spec.method, spec.adjust, ' '.join(case.emmeans.split()))
    return problems
