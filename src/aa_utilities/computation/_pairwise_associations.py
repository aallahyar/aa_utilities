import itertools
import re

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.stats.contingency import expected_freq

# a more advanced version compared to `scipy.stats.false_discovery_control`
from statsmodels.stats.multitest import multipletests

from ..storage import Container as C

_RESULT_DTYPES = {'statistic': float, 'effect_size': float, 'p_value': float, 'n_samples': int}
_RESULT_COLUMNS = ['col_a', 'col_b', 'type_a', 'type_b', 'method', 'test', *_RESULT_DTYPES]
_NAN_POLICIES = ('raise', 'pairwise')
_METHODS = ('rank', 'linear', 'linear_robust')
_ROBUST_LIMIT = 2.5  # in robust standard deviations from the group median
_N_RESAMPLES = 100_000
_CELLS_PER_BATCH = 1_000_000  # bounds the memory of a batch of random tables, whatever their shape


def _infer_dtypes(df, enforce: dict=None):
    """
    Infer continuous (numeric) and string columns by dtype.
    Columns in `enforce` are forced to the specified type regardless of dtype.
    """
    enforce = enforce or {} # default to empty dict if None

    dtypes = pd.Series([''] * len(df.columns), index=df.columns)
    for col in df.columns:
        if col in enforce:
            dtypes.at[col] = enforce[col]
        elif pd.api.types.is_bool_dtype(df[col]):  # checked before numeric, as pandas treats booleans as numeric
            dtypes.at[col] = 'string'  # treated as categorical, tests via chi2
        elif pd.api.types.is_numeric_dtype(df[col]):
            dtypes.at[col] = 'numeric'
        else:
            dtypes.at[col] = 'string'
    return dtypes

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


def _compile_method_rules(rules: dict, columns_a: pd.Index, columns_b: pd.Index) -> list[tuple]:
    """Validates `method_rules` and returns (regex_a, regex_b, method) in priority order."""
    compiled = []
    for key, method in rules.items():
        if not (isinstance(key, tuple) and len(key) == 2 and all(isinstance(part, str) for part in key)):
            raise ValueError(f'Keys of `method_rules` must be tuples of two regular expressions, got {key!r}')
        if method not in _METHODS:
            raise ValueError(f'Methods in `method_rules` must be one of {_METHODS}, got {method!r} for {key!r}')
        regex_a, regex_b = (re.compile(part) for part in key)
        # a pattern without any matching column is most likely a typo
        for regex, columns in ((regex_a, columns_a), (regex_b, columns_b)):
            if not any(regex.fullmatch(str(column)) for column in columns):
                raise ValueError(f'Pattern {regex.pattern!r} of `method_rules` matches no column')
        compiled.append((regex_a, regex_b, method))
    return compiled


def _resolve_method(col_a, col_b, rules: list[tuple], default: str, is_ordered: bool) -> str:
    """Method of the first rule matching the pair; without a fixed order, both orientations are tried."""
    orientations = [(col_a, col_b)] if is_ordered else [(col_a, col_b), (col_b, col_a)]
    for regex_a, regex_b, method in rules:
        if any(regex_a.fullmatch(str(a)) and regex_b.fullmatch(str(b)) for a, b in orientations):
            return method
    return default


def _clip_outliers(values: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
    """Pulls values far from their group's median back towards it, keeping the medians in place."""
    if groups is None:
        groups = np.zeros(len(values), dtype=int)
    medians = pd.Series(values).groupby(groups).transform('median').to_numpy()
    deviations = values - medians
    spread = np.abs(deviations)
    scale = 1.4826 * np.median(spread)
    if scale == 0 and spread.any():  # over half of the values sit on their median: use those that do not
        scale = 1.4826 * np.median(spread[spread > 0])
    return medians + np.clip(deviations, -_ROBUST_LIMIT * scale, _ROBUST_LIMIT * scale)


def _adjusted_eta(f_statistic: float, n_samples: int, n_groups: int) -> float:
    """Square root of the adjusted R2 of a one-way ANOVA, from its F statistic."""
    adjusted_r2 = 1 - (n_samples - 1) / (f_statistic * (n_groups - 1) + n_samples - n_groups)
    return np.sqrt(max(0.0, adjusted_r2))


def _cramers_v(chi2: float, table: np.ndarray) -> float:
    """Bias-corrected Cramer's V (Bergsma, 2013) from the uncorrected chi2; needs 2 <= rows, columns < total."""
    n_samples = table.sum()
    n_rows, n_cols = table.shape
    phi2 = max(0.0, chi2 / n_samples - (n_rows - 1) * (n_cols - 1) / (n_samples - 1))
    rows_corrected = n_rows - (n_rows - 1) ** 2 / (n_samples - 1)
    cols_corrected = n_cols - (n_cols - 1) ** 2 / (n_samples - 1)
    v = np.sqrt(phi2 / (min(rows_corrected, cols_corrected) - 1))
    return min(v, 1.0)  # rounding can push a perfect association just above 1


def _monte_carlo_p_value(table: np.ndarray) -> float:
    """P-value of Pearson's chi2 among random tables with the margins of `table`."""
    expected = expected_freq(table)
    observed_chi2 = ((table - expected) ** 2 / expected).sum()
    sampler = scipy_stats.random_table(table.sum(axis=1), table.sum(axis=0))
    rng = np.random.default_rng(seed=0)  # the same table always gets the same p-value

    n_extreme = 0
    batch_size = max(1, _CELLS_PER_BATCH // table.size)
    for n_done in range(0, _N_RESAMPLES, batch_size):
        size = min(batch_size, _N_RESAMPLES - n_done)
        sampled = sampler.rvs(size, random_state=rng).reshape(size, *table.shape)
        sampled_chi2 = ((sampled - expected) ** 2 / expected).sum(axis=(1, 2))
        # the tolerance keeps ties that differ only by rounding
        n_extreme += (sampled_chi2 >= observed_chi2 * (1 - 1e-12)).sum()
    return (n_extreme + 1) / (_N_RESAMPLES + 1)


def _test_contingency(table: np.ndarray) -> tuple[str, float, float]:
    """Returns the name of the test used, Pearson's chi2 and the p-value."""
    chi2, asymptotic_p_value, _, expected = scipy_stats.chi2_contingency(table, correction=False)
    if table.shape == (2, 2):
        return 'fisher', chi2, scipy_stats.fisher_exact(table).pvalue
    # Cochran's rule for when the chi-square approximation can not be trusted
    if expected.min() < 1 or (expected < 5).mean() > 0.2:
        return 'chi2_montecarlo', chi2, _monte_carlo_p_value(table)
    return 'chi2', chi2, asymptotic_p_value


def pairwise_associations(
    df: pd.DataFrame,
    enforced_dtypes: dict | None = None,
    *,
    other: pd.DataFrame | None = None,
    nan_policy: str = 'raise',
    method: str = 'rank',
    method_rules: dict[tuple[str, str], str] | None = None,
) -> pd.DataFrame:
    """
    Run pairwise association tests between variables (columns), with samples in rows.

    Parameters
    ----------
    df : pd.DataFrame
        Variables to test.
    enforced_dtypes : dict, optional
        Column name to 'numeric' or 'string' (categorical), overriding the inferred
        type. Applies to the columns of `df` and `other`.
    other : pd.DataFrame, optional
        If given, each column of `df` (`col_a`) is tested against each column of
        `other` (`col_b`), instead of all unique pairs within `df`. Rows are matched
        by index label, in any order.
    nan_policy : {'raise', 'pairwise'}, default 'raise'
        What to do with missing values (NaN, None, pd.NA, NaT) in `df` or `other`.

        - `'raise'`: refuse them.
        - `'pairwise'`: decide per pair. In numeric columns the sample is left out
          of that pair only; in categorical columns they form a 'NaN' level.
    method : {'rank', 'linear', 'linear_robust'}, default 'rank'
        How pairs with at least one numeric variable are measured. It has no effect
        on pairs of two categorical variables.

        - `'rank'`: on ranks (Spearman, Kruskal-Wallis).
        - `'linear'`: on the values (Pearson, one-way ANOVA), so that the distance
          between groups counts. Sensitive to extreme values.
        - `'linear_robust'`: as `'linear'`, after pulling values farther than 2.5
          robust standard deviations (from the median absolute deviation) back to
          that distance from their median. Medians are taken per group for a
          categorical partner. `statistic` and `p_value` are those of `'rank'`.
    method_rules : dict, optional
        Overrides `method` for some pairs. Keys are tuples of two regular
        expressions that must match the whole name of `col_a` and `col_b`, values
        are methods. The first matching key, in dictionary order, applies. Without
        `other`, a pair matches in either order.

    Returns
    -------
    pd.DataFrame
        One row per requested pair, with columns `col_a`, `col_b`, `type_a`,
        `type_b`, `method`, `test`, `statistic`, `effect_size`, `p_value`,
        `n_samples` and `p_adj` (Benjamini-Hochberg over the pairs of this call that
        have a p-value). `method` is missing for pairs of two categorical variables.
        `statistic` and `p_value` come from `test`, `effect_size` is:

        - two numeric variables: signed rho (`rank`) or signed Pearson r (`linear`,
          and `linear_robust` on the clipped values), in [-1, 1].
        - two categorical variables (`fisher` for 2x2 tables, `chi2` or
          `chi2_montecarlo` for larger ones): bias-corrected Cramer's V, in [0, 1].
          `statistic` is Pearson's chi2 without Yates' correction.
        - one of each, in [0, 1]: `rank` gives the square root of eta-squared(H);
          `linear` the square root of the adjusted R2 of the ANOVA, which accounts
          for the number of groups; `linear_robust` the same on the clipped values.

        The p-value of a larger table is asymptotic (`chi2`) unless an expected
        count is below 1 or more than 20% are below 5 (Cochran's rule). It is then
        estimated from 100,000 random tables with the same margins
        (`chi2_montecarlo`), so it can not be smaller than about 1e-5.

        A pair is untestable if it has fewer than 5 complete samples, a constant
        variable, or a categorical variable with a different level for every sample
        (e.g., an ID). Its `statistic`, `effect_size`, `p_value` and `p_adj` are NaN.

    Raises
    ------
    ValueError
        If `df` or `other` hold infinite values, or missing values with
        `nan_policy='raise'`; if `nan_policy` or a method is unknown; if a key of
        `method_rules` is not two patterns that each match a column; if column names
        are duplicated or, with `other`, if index labels are duplicated or differ
        between the frames, or column names overlap.

    Notes
    -----
    **Why it behaves this way**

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
    - Ranks are the default, so that a few extreme values (e.g., outlying samples on
      a principal component) do not dominate. `'linear'` and `'linear_robust'` let
      the distance between groups count.
    - The rank-based eta is not rescaled to give 1 at full separation: it would no
      longer be a standard measure, and a single extreme sample could then score 1.
    - `'linear_robust'` measures spread with the median absolute deviation, which an
      extreme value hardly changes. It clips values instead of comparing medians, so
      that the result stays between 0 and 1. Its p-value comes from the rank test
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

    - rho, r, eta and V are not the same scale, so compare different kinds of pairs
      with care. With `method_rules`, the same value in two cells can mean different
      things; check the `method` column.
    - Numeric pairs only capture monotonic (`rank`) or straight-line (`linear`,
      `linear_robust`) trends; a U-shaped relation can score near 0.
    - A value below 1 does not rule out complete confounding. V stays below 1 if one
      variable determines another with fewer levels (e.g., site within arm).
    - The Kruskal-Wallis eta (`rank`) is the square root of the share of variation in
      ranks that the groups explain. It stays below 1 even if the groups do not
      overlap, because values still differ within each group, and reaches 1 only if
      all values within every group are identical. For two fully separated groups it
      is about 0.87 if they are equally large, and lower the more unequal they are
      (0.51 for 108 vs. 12 samples, 0.34 for 115 vs. 5), however far apart they are.
    - A single sample that is rare in both variables of a 2x2 table gives V = 1.
    - With `'linear'`, one extreme value can create an association or hide a real one.
    - `'linear_robust'` limits the pull of an extreme sample but does not remove it,
      and can not protect groups of one or two samples, or columns in which only a
      couple of samples differ from the median.
    - A `'linear_robust'` value describes the clipped data, so it can be large while
      the covariate explains little of the actual variance (e.g., of a PC dominated
      by one sample). Compare with `'linear'` if that share is the question.

    **Caveats on p-values**

    - The ANOVA and, less so, Kruskal-Wallis assume a similar spread in every group.
      Their p-values can be far too small if a small group is much more spread out:
      in a simulation without a difference in means, 5 samples with 10 times the
      spread of 115 others gave p < 0.05 in 66% of runs with `'linear'` and 29% with
      `'rank'`.
    - With `'linear_robust'`, `p_value` (and thus `p_adj`) belongs to the rank test,
      not to the reported effect size. The two can disagree, and for a weak numeric
      pair `statistic` and `effect_size` can differ in sign.
    - A Monte Carlo p-value (`chi2_montecarlo`) can not be smaller than about 1e-5.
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
    >>> covariates = pd.DataFrame({'arm': list('AAAABBBB')})
    >>> components = pd.DataFrame({'PC1': [1.0, 2, 3, 4, 5, 6, 7, 8]})
    >>> result = pairwise_associations(covariates, other=components)
    >>> result[['col_a', 'col_b', 'test']].values.tolist()
    [['arm', 'PC1', 'kruskal_wallis']]
    """

    # preparations
    if nan_policy not in _NAN_POLICIES:
        raise ValueError(f'`nan_policy` must be one of {_NAN_POLICIES}, got {nan_policy!r}')
    if method not in _METHODS:
        raise ValueError(f'`method` must be one of {_METHODS}, got {method!r}')
    for name, frame in (('df', df), ('other', other)):
        if frame is not None and not frame.columns.is_unique:
            duplicates = frame.columns[frame.columns.duplicated()].unique().tolist()
            raise ValueError(f'`{name}` has duplicated column names: {duplicates}')

    columns_b = df.columns if other is None else other.columns
    rules = _compile_method_rules(method_rules or {}, df.columns, columns_b)

    if other is None:
        column_pairs = itertools.combinations(df.columns, 2)
        # creating a local copy to avoid modifying the original
        # dataframe with fillna operations below
        df = df.copy()
    else:
        column_pairs = itertools.product(df.columns, other.columns)
        df = _join_by_index(df, other)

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
    
    results = []
    for col_a, col_b in column_pairs:
        
        # determine variable types for the current pair
        a_is_cat = dtypes[col_a] == 'string'
        b_is_cat = dtypes[col_b] == 'string'

        # convert NaN to a category for categorical variables (if there is any NaN), 
        # but keep NaN for numeric variables.
        # `astype(object)` first: a Categorical or nullable column can not take a new 'NaN' level otherwise
        if a_is_cat and df[col_a].isna().any():
            df[col_a] = df[col_a].astype(object).fillna('NaN')
        if b_is_cat and df[col_b].isna().any():
            df[col_b] = df[col_b].astype(object).fillna('NaN')

        # only test pairs with at least 5 complete samples
        pair = df[[col_a, col_b]].dropna(how='any')
        n_samples = len(pair)
        # neither a constant nor an ID-like categorical variable carries information
        n_levels = pair.nunique()
        is_testable = (
            n_samples >= 5
            and n_levels.min() >= 2
            and not (a_is_cat and n_levels[col_a] == n_samples)
            and not (b_is_cat and n_levels[col_b] == n_samples)
        )

        # prepare a result object 
        result = C(
            col_a=col_a,
            col_b=col_b,
            type_a=dtypes[col_a],
            type_b=dtypes[col_b],
            method=np.nan,
            test=np.nan,
            statistic=np.nan,
            effect_size=np.nan,
            p_value=np.nan,
            n_samples=n_samples,
        )

        pair_method = _resolve_method(col_a, col_b, rules, method, is_ordered=other is not None)

        # ── Continuous × Continuous: Spearman ρ or Pearson r ──────────────
        # range: -1 (perfect negative) to 1 (perfect positive), 0 means no monotonic association
        if not a_is_cat and not b_is_cat:
            test_name = 'pearson' if pair_method == 'linear' else 'spearman'
            result = result.update(method=pair_method, test=test_name)
            # if either variable is constant, correlation is undefined
            if is_testable:
                # ranks are taken on the native dtype, which a cast to float64 could change
                if pair_method == 'linear':
                    res = scipy_stats.pearsonr(pair[col_a].to_numpy(dtype=float), pair[col_b].to_numpy(dtype=float))
                else:
                    res = scipy_stats.spearmanr(pair[col_a], pair[col_b])
                effect_size = res.statistic
                if pair_method == 'linear_robust':
                    clipped_a, clipped_b = (_clip_outliers(pair[col].to_numpy(dtype=float)) for col in (col_a, col_b))
                    effect_size = scipy_stats.pearsonr(clipped_a, clipped_b).statistic
                result = result.update(
                    statistic=res.statistic,
                    effect_size=effect_size,
                    p_value=res.pvalue,
                )
        
        # ── Categorical × Categorical: χ² + Cramér's V ───────────────────
        # range: 0 (no association) to 1 (perfect association)
        elif a_is_cat and b_is_cat:
            # which test applies depends on the table, so an untestable pair keeps the generic name
            result = result.update(test='chi2')
            if is_testable:
                ct = pd.crosstab(pair[col_a], pair[col_b]).to_numpy()
                test, chi2, p_value = _test_contingency(ct)
                result = result.update(
                    test=test,
                    statistic=chi2,
                    effect_size=_cramers_v(chi2, ct),
                    p_value=p_value,
                )

        # ── Continuous × Categorical: Kruskal-Wallis or ANOVA + η ────────
        # range: η²: 0 (no association) to 1 (perfect association),
        # η = √η² is on correlation-like scale [0, 1]
        else:
            assert a_is_cat != b_is_cat, "Exactly one variable must be categorical for this test."
            cat_col = col_a if a_is_cat else col_b
            cont_col = col_b if a_is_cat else col_a

            test_name = 'anova' if pair_method == 'linear' else 'kruskal_wallis'
            result = result.update(method=pair_method, test=test_name)
            if is_testable:
                codes, levels = pd.factorize(pair[cat_col])
                k = len(levels)

                if pair_method == 'linear':
                    values = pair[cont_col].to_numpy(dtype=float)
                    statistic, p_value = scipy_stats.f_oneway(*[values[codes == code] for code in range(k)])
                    effect_size = _adjusted_eta(statistic, n_samples, k)
                else:
                    # native dtype, as for Spearman
                    groups = [pair[cont_col].values[codes == code] for code in range(k)]
                    statistic, p_value = scipy_stats.kruskal(*groups)
                    # eta-squared(H) (variance-explained scale, [0, 1])
                    eta2 = max(0.0, (statistic - k + 1) / (n_samples - k))
                    # eta = √η² converts to correlation-like scale [0, 1],
                    # comparable to Spearman |ρ| and Cramér's V
                    # this scaling is somewhat arbitrary (and not a standard convention)
                    effect_size = np.sqrt(eta2)
                    if pair_method == 'linear_robust':
                        clipped = _clip_outliers(pair[cont_col].to_numpy(dtype=float), codes)
                        f_statistic = scipy_stats.f_oneway(*[clipped[codes == code] for code in range(k)]).statistic
                        effect_size = _adjusted_eta(f_statistic, n_samples, k)
                result = result.update(
                    statistic=statistic,
                    effect_size=effect_size,
                    p_value=p_value,
                )

        # collecting the result for this pair
        results.append(result)

    # results concatenation and multiple testing correction
    results_df = pd.DataFrame(results, columns=_RESULT_COLUMNS).astype(_RESULT_DTYPES)
    results_df['p_adj'] = np.nan
    has_p_value = results_df['p_value'].notna()
    if has_p_value.any():
        p_values = results_df.loc[has_p_value, 'p_value']
        results_df.loc[has_p_value, 'p_adj'] = multipletests(p_values, method='fdr_bh')[1]

    return results_df

