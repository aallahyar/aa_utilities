import itertools
import logging

import numpy as np
import pandas as pd

# a more advanced version compared to `scipy.stats.false_discovery_control`
from statsmodels.stats.multitest import multipletests

from ._association_methods import (
    CATEGORICAL_CATEGORICAL,
    METHODS,
    NUMERIC_CATEGORICAL,
    NUMERIC_NUMERIC,
)
from ._association_rules import assign_methods, compile_rules

logger = logging.getLogger(__name__)

_RESULT_DTYPES = {'statistic': float, 'effect_size': float, 'p_value': float, 'n_samples': int}
_RESULT_COLUMNS = ['col_a', 'col_b', 'type_a', 'type_b', 'method', 'test', *_RESULT_DTYPES]
_NAN_POLICIES = ('raise', 'pairwise')
_DTYPES = ('numeric', 'categorical')


def _infer_dtypes(df, enforce: dict=None):
    """
    Infer numeric and categorical columns by dtype.
    Columns in `enforce` are forced to the specified type regardless of dtype.
    """
    enforce = enforce or {} # default to empty dict if None
    invalid = {col: dtype for col, dtype in enforce.items() if dtype not in _DTYPES}
    if invalid:
        raise ValueError(f'`enforced_dtypes` values must be one of {_DTYPES}, got {invalid}')

    dtypes = pd.Series([''] * len(df.columns), index=df.columns)
    for col in df.columns:
        if col in enforce:
            dtypes.at[col] = enforce[col]
        elif pd.api.types.is_bool_dtype(df[col]):  # checked before numeric, as pandas treats booleans as numeric
            dtypes.at[col] = 'categorical'
        elif pd.api.types.is_numeric_dtype(df[col]):
            dtypes.at[col] = 'numeric'
        else:
            dtypes.at[col] = 'categorical'
    return dtypes


def _as_numbers(column: pd.Series) -> pd.Series:
    """Numbers held as objects, text or categories, and dates or durations (in days), as a numeric column."""
    if column.dtype.kind == 'M':
        column = column - column.min()
    if column.dtype.kind == 'm':  # dividing keeps missing values missing, unlike a cast to integers
        return column / pd.Timedelta(days=1)
    return pd.to_numeric(column.astype(object))


def _type_pair(type_a: str, type_b: str) -> str:
    if type_a != type_b:
        return NUMERIC_CATEGORICAL
    return NUMERIC_NUMERIC if type_a == 'numeric' else CATEGORICAL_CATEGORICAL


def _join_by_index(df: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Places the columns of `other` next to those of `df`, matching rows by label."""
    for name, frame in (('df', df), ('other', other)):
        if not frame.index.is_unique:
            duplicates = frame.index[frame.index.duplicated()].unique().tolist()
            raise ValueError(f'`{name}` has duplicated index labels: {duplicates[:5]}')

    shared = df.columns.intersection(other.columns).tolist()
    if shared:
        raise ValueError(f'`df` and `other` have overlapping column names: {shared}')

    positions = other.index.get_indexer(df.index)
    if len(df) != len(other) or (positions < 0).any():
        only_df = df.index.difference(other.index).tolist()
        only_other = other.index.difference(df.index).tolist()
        raise ValueError(
            '`df` and `other` must have the same index labels. '
            f'Only in `df`: {only_df[:5]}, only in `other`: {only_other[:5]}'
        )
    return pd.concat([df, other.iloc[positions].set_axis(df.index)], axis=1)


def pairwise_associations(
    df: pd.DataFrame,
    enforced_dtypes: dict | None = None,
    *,
    other: pd.DataFrame | None = None,
    nan_policy: str = 'raise',
    rules: dict | None = None,
) -> pd.DataFrame:
    r"""
    Run pairwise association tests between variables (columns), with samples in rows.

    Parameters
    ----------
    df : pd.DataFrame
        Variables to test.
    enforced_dtypes : dict, optional
        Column name to 'numeric' or 'categorical', overriding the inferred type.
        Applies to the columns of `df` and `other`. Columns enforced as numeric are
        converted to numbers if needed (dates to days since the earliest one).
    other : pd.DataFrame, optional
        If given, each column of `df` (`col_a`) is tested against each column of
        `other` (`col_b`), instead of all unique pairs within `df`. Rows are matched
        by index label, in any order.
    nan_policy : {'raise', 'pairwise'}, default 'raise'
        What to do with missing values (NaN, None, pd.NA, NaT) in `df` or `other`.

        - `'raise'`: refuse them.
        - `'pairwise'`: decide per pair. In numeric columns the sample is left out
          of that pair only; in categorical columns they form a 'NaN' level (which
          a literal 'NaN' text in the column joins).
    rules : dict, optional
        Which method to use where it should differ from the default. Keys are:

        - a tuple of two regular expressions, which must match the whole name of
          `col_a` and `col_b` (without `other`, in either order), or
        - a type pair: 'numeric x numeric', 'numeric x categorical' (or
          'categorical x numeric') or 'categorical x categorical'.

        Values are a method name, or a tuple of names with at most one per type
        pair, of which each pair takes the one that fits. Rules apply from top to
        bottom, the first match wins, and rules for names must be listed above rules
        for types. A rule must have a fitting method for every pair that reaches it;
        a rule that no pair reaches is logged as a warning.

    Returns
    -------
    pd.DataFrame
        One row per requested pair, with columns `col_a`, `col_b`, `type_a`,
        `type_b`, `method`, `test`, `statistic`, `effect_size`, `p_value`,
        `n_samples` and `p_adj` (Benjamini-Hochberg over the pairs of this call that
        have a p-value). `method` is the name from the list below, `test` the test
        behind `statistic` and `p_value`.

        A pair is untestable if it has fewer than 5 complete samples, a constant
        variable, or a categorical variable with a different level for every sample
        (e.g., an ID). Its `test`, `statistic`, `effect_size`, `p_value` and `p_adj`
        are missing.

    Raises
    ------
    ValueError
        If `df` or `other` hold infinite values, or missing values with
        `nan_policy='raise'`; if `nan_policy`, a dtype or a method is unknown; if a
        rule does not fit all pairs that reach it, has a pattern that matches no
        column, or is for names but listed below a rule for types; if column names
        are duplicated or, with `other`, if index labels are duplicated or differ
        between the frames, or column names overlap.

    Notes
    -----
    **Methods** (the first of each group is the default)

    Two numeric variables; `effect_size` is signed, in [-1, 1]:

    - `'spearman'`: rank correlation rho.
    - `'pearson'`: linear correlation r.
    - `'pearson_robust'`: r after clipping extreme values; `statistic` and `p_value`
      are those of `'spearman'`.

    One numeric and one categorical variable; `effect_size` is in [0, 1]:

    - `'anova'`: one-way ANOVA (a t-test for two groups); the square root of the
      adjusted R2, which accounts for the number of groups.
    - `'anova_robust'`: as `'anova'` on values clipped per group; `statistic` and
      `p_value` are those of `'kruskal_wallis'`.
    - `'welch_anova'`: an ANOVA that allows unequal spread, with the effect size of
      `'anova'`. `statistic` and `p_value` are missing if a group has fewer than 5
      samples or is constant.
    - `'kruskal_wallis'`: on ranks; the square root of eta-squared(H).

    Two categorical variables; `effect_size` is in [0, 1]:

    - `'cramers_v'`: bias-corrected Cramer's V. The p-value is from Fisher's test
      (`fisher`, 2x2 tables) or the chi-square test (`chi2`). If an expected count
      is below 1 or more than 20% are below 5 (Cochran's rule), it is estimated
      from 100,000 random tables with the same margins (`chi2_montecarlo`).
      `statistic` is Pearson's chi2 without Yates' correction.

    Clipping means that values farther than 2.5 robust standard deviations (from the
    median absolute deviation) from their median are pulled back to that distance.
    With groups, each has its own median, but all share one deviation, so a small
    group that is much wider than the rest is clipped heavily.

    **Why it behaves this way**

    - `'anova'` is the default for a numeric and a categorical variable, as the usual
      question (e.g., for principal components) is how much of the variation a
      variable explains, and how far apart groups are matters. On ranks, a small
      group far from the rest scores low (0.34 versus 0.88 for 5 of 120 samples).
    - `'spearman'` is the default for two numeric variables, as a single bad sample
      can reverse Pearson's r (in simulations, a median of 0.52 became -0.80).
    - `'welch_anova'` is not a default: with 40 groups of 3 samples it gave p < 0.05
      in 52% of simulations without any difference.
    - A rule that does not fit raises, as silently using another method would give
      results that were not asked for.
    - `other` tests only the pairs of interest, so `p_adj` covers exactly those.
      Differing index labels raise, as using only the shared ones would hide sample
      ID mistakes.
    - Every requested pair gets a row, so that pivoting the results into a matrix
      loses nothing. Tests that could not run do not count in the FDR correction.
    - Missing values raise by default, so that handling them is a deliberate choice.
      Filling in a value (e.g., 0) can weaken or even reverse an association.
      `'pairwise'` avoids dropping every incomplete sample: with 20 variables that
      each miss 5% at random, only 36% of the samples are complete.
    - Infinite values have no meaningful distance to other values and often come
      from a mistake (e.g., the log of 0).
    - The rank-based eta is not rescaled to give 1 at full separation: it would no
      longer be a standard measure, and a single extreme sample could then score 1.
    - The robust methods measure spread with the median absolute deviation, which an
      extreme value hardly changes. They clip values instead of comparing medians,
      so that results stay on the same scale. Their p-values come from rank tests
      because an ANOVA on clipped values gave p < 0.001 five times too often in
      simulations (heavy-tailed data, a group of 5).
    - Cramer's V is bias-corrected because plain V is inflated by chance (about 0.3
      for unrelated variables with 12 and 4 levels in 120 samples). Yates'
      correction is left out, as it hides confounding (8 samples in a perfectly
      matched 2x2 table would score 0.75).
    - Fisher's test and the Monte Carlo p-value are used because chi-square can be
      far off for rare levels: for one sample that is rare in both variables among
      120, it gives p = 6e-8 where Fisher gives 0.008. The fixed seed gives the same
      data the same p-value.

    **Caveats on effect sizes**

    - rho, r, eta and V are not the same scale, and different methods measure
      different things, so compare cells with care and check the `method` column.
    - Types can not tell whether a pattern in `rules` picked the intended column.
    - Numeric pairs only capture monotonic (`'spearman'`) or straight-line
      (`'pearson'`, `'pearson_robust'`) trends; a U-shaped relation can score near 0.
    - A value below 1 does not rule out complete confounding. V stays below 1 if one
      variable determines another with fewer levels (e.g., site within arm).
    - The `'anova'` value reaches 1 only if all values within every group are
      identical.
    - The `'kruskal_wallis'` value stays below 1 even if the groups do not overlap.
      For two fully separated groups it is about 0.87 if they are equally large, and
      lower the more unequal they are (0.51 for 108 vs. 12 samples, 0.34 for 115
      vs. 5), however far apart they are.
    - A single sample that is rare in both variables of a 2x2 table gives V = 1.
    - With `'anova'` and `'pearson'`, one extreme value can create an association or
      hide a real one.
    - The robust methods limit the pull of an extreme sample but do not remove it,
      and can not protect groups of one or two samples, or columns in which only a
      couple of samples differ from the median.
    - A robust value describes the clipped data, so it can be large while the
      variable explains little of the actual variance (e.g., of a principal
      component dominated by one sample).

    **Caveats on p-values**

    - `'anova'` and, less so, `'kruskal_wallis'` assume a similar spread in every
      group. In simulations without a difference in means, 5 samples with 10 times
      the spread of 115 others gave p < 0.05 in 69% and 30% of runs, versus 5% with
      `'welch_anova'`. A small group that is much narrower has the opposite effect:
      real differences are missed.
    - `'welch_anova'` gives p-values that are too small with many small groups, even
      at its minimum of 5 samples: p < 0.05 in 9% of simulations without any
      difference with 12 groups of 5, and in 21% with 40.
    - With the robust methods, `p_value` (and thus `p_adj`) belongs to a rank test,
      not to the reported effect size. The two can disagree, and for a weak numeric
      pair `statistic` and `effect_size` can differ in sign.
    - A Monte Carlo p-value can not be smaller than about 1e-5.
    - `p_adj` corrects for the pairs of one call only, not across calls.

    **Missing values and run time**

    - With `nan_policy='pairwise'`, pairs can be based on different samples (see
      `n_samples`), and results can be biased if values are not missing at random.
    - Sparse tables with very many levels are slow, e.g. about 5 s for 100 x 30
      levels and 16 s for 300 x 300 levels at 5000 samples.

    Examples
    --------
    >>> import pandas as pd
    >>> from aa_utilities.computation import pairwise_associations
    >>> covariates = pd.DataFrame(
    ...     {'arm': list('AAAABBBB'), 'age': [50, 61, 47, 55, 66, 52, 58, 49]}
    ... )
    >>> components = pd.DataFrame({'PC1': [1.0, 2, 3, 4, 5, 6, 7, 8]})
    >>> result = pairwise_associations(covariates, other=components)
    >>> result[['col_a', 'col_b', 'method']].values.tolist()
    [['arm', 'PC1', 'anova'], ['age', 'PC1', 'spearman']]
    >>> rules = {
    ...     ('age', r'PC\d+'): 'pearson',
    ...     'numeric x categorical': 'kruskal_wallis',
    ... }
    >>> result = pairwise_associations(covariates, other=components, rules=rules)
    >>> result['method'].tolist()
    ['kruskal_wallis', 'pearson']
    """

    # preparations
    if nan_policy not in _NAN_POLICIES:
        raise ValueError(f'`nan_policy` must be one of {_NAN_POLICIES}, got {nan_policy!r}')
    for name, frame in (('df', df), ('other', other)):
        if frame is not None and not frame.columns.is_unique:
            duplicates = frame.columns[frame.columns.duplicated()].unique().tolist()
            raise ValueError(f'`{name}` has duplicated column names: {duplicates}')

    columns_b = df.columns if other is None else other.columns
    compiled_rules = compile_rules({} if rules is None else rules, df.columns, columns_b)

    if other is None:
        column_pairs = list(itertools.combinations(df.columns, 2))
        # creating a local copy to avoid modifying the original
        # dataframe with fillna operations below
        df = df.copy()
    else:
        column_pairs = list(itertools.product(df.columns, other.columns))
        df = _join_by_index(df, other)

    for col, dtype in (enforced_dtypes or {}).items():
        if dtype == 'numeric' and col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            try:
                df[col] = _as_numbers(df[col])
            except (ValueError, TypeError) as error:
                raise ValueError(f'`enforced_dtypes` declares {col!r} numeric, but it is not: {error}') from error

    is_infinite = df.isin([np.inf, -np.inf]).any()
    if is_infinite.any():
        raise ValueError(
            f'Infinite values in columns {is_infinite[is_infinite].index.tolist()}. '
            'Replace them before calling.'
        )
    n_missing = df.isna().sum()
    if nan_policy == 'raise' and n_missing.any():
        raise ValueError(
            f'Missing values per column: {n_missing[n_missing > 0].to_dict()}. '
            "Replace them before calling, or pass `nan_policy='pairwise'`."
        )
    dtypes = _infer_dtypes(df, enforce=enforced_dtypes)

    # all methods are settled before anything is computed, so that a wrong rule fails fast
    pairs = [(col_a, col_b, _type_pair(dtypes[col_a], dtypes[col_b])) for col_a, col_b in column_pairs]
    methods = assign_methods(pairs, compiled_rules, is_ordered=other is not None)

    # convert NaN to a category for categorical variables (if there is any NaN),
    # but keep NaN for numeric variables.
    # `astype(object)` first: a Categorical or nullable column can not take a new 'NaN' level otherwise
    for col in df.columns:
        if dtypes[col] == 'categorical' and df[col].isna().any():
            df[col] = df[col].astype(object).fillna('NaN')

    results = []
    for (col_a, col_b, type_pair), method in zip(pairs, methods):
        type_a, type_b = dtypes[col_a], dtypes[col_b]

        # only test pairs with at least 5 complete samples
        pair = df[[col_a, col_b]].dropna(how='any')
        n_samples = len(pair)
        # neither a constant nor an ID-like categorical variable carries information
        n_levels = pair.nunique()
        is_testable = (
            n_samples >= 5
            and n_levels.min() >= 2
            and not (type_a == 'categorical' and n_levels[col_a] == n_samples)
            and not (type_b == 'categorical' and n_levels[col_b] == n_samples)
        )

        # prepare a result object
        result = dict(
            col_a=col_a,
            col_b=col_b,
            type_a=type_a,
            type_b=type_b,
            method=method,
            test=np.nan,
            statistic=np.nan,
            effect_size=np.nan,
            p_value=np.nan,
            n_samples=n_samples,
        )

        if is_testable:
            first, second = pair[col_a], pair[col_b]
            # methods for a mixed pair take the numeric variable first
            if type_pair == NUMERIC_CATEGORICAL and type_a == 'categorical':
                first, second = second, first
            _, associate = METHODS[method]
            result.update(associate(first, second)._asdict())

        # collecting the result for this pair
        results.append(result)

    # results concatenation and multiple testing correction
    results_df = pd.DataFrame(results, columns=_RESULT_COLUMNS).astype(_RESULT_DTYPES)
    results_df['p_adj'] = np.nan
    has_p_value = results_df['p_value'].notna()
    if has_p_value.any():
        p_values = results_df.loc[has_p_value, 'p_value']
        results_df.loc[has_p_value, 'p_adj'] = multipletests(p_values, method='fdr_bh')[1]

    no_welch = results_df.loc[
        (results_df['method'] == 'welch_anova') & results_df['effect_size'].notna() & ~has_p_value
    ]
    if not no_welch.empty:
        logger.warning(
            'No Welch p-value, as a group has fewer than 5 samples or is constant: %s',
            list(zip(no_welch['col_a'], no_welch['col_b'])),
        )

    return results_df

