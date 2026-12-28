import itertools

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.stats.contingency import expected_freq

# a more advanced version compared to `scipy.stats.false_discovery_control`
from statsmodels.stats.multitest import multipletests

from ..storage import Container as C

_RESULT_DTYPES = {'statistic': float, 'effect_size': float, 'p_value': float, 'n_samples': int}
_RESULT_COLUMNS = ['col_a', 'col_b', 'type_a', 'type_b', 'test', *_RESULT_DTYPES]
_NAN_POLICIES = ('raise', 'pairwise')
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

    Returns
    -------
    pd.DataFrame
        One row per requested pair, with columns `col_a`, `col_b`, `type_a`,
        `type_b`, `test`, `statistic`, `effect_size`, `p_value`, `n_samples` and
        `p_adj` (Benjamini-Hochberg over the pairs of this call that have a p-value).

        `effect_size` is, per `test`:

        - `spearman`: signed rho, in [-1, 1].
        - `fisher` (2x2 tables), `chi2` and `chi2_montecarlo` (larger tables):
          bias-corrected Cramer's V, in [0, 1]. `statistic` is Pearson's chi2
          without Yates' correction.
        - `kruskal_wallis`: eta, the square root of eta-squared(H), in [0, 1].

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
        `nan_policy='raise'`; if `nan_policy` is unknown; if column names are
        duplicated or, with `other`, if index labels are duplicated or differ
        between the frames, or column names overlap.

    Notes
    -----
    A single sample that is rare in both variables of a 2x2 table gives V = 1,
    so read effect sizes together with `p_adj`.

    An effect size below 1 does not rule out complete confounding. V stays below 1
    if one variable determines another with fewer levels (e.g., site within arm).

    The Kruskal-Wallis eta is the square root of the share of variation in ranks that
    the groups explain. It stays below 1 even if the groups do not overlap, because
    values still differ within each group, and reaches 1 only if all values within
    every group are identical. For two fully separated groups it is about 0.87 if
    they are equally large, and lower the more unequal they are (0.51 for 108 vs. 12
    samples, 0.34 for 115 vs. 5). How far apart the groups are does not matter.

    Ranks are used so that a few extreme values (e.g., outlying samples on a
    principal component) do not dominate the result, consistent with Spearman for
    numeric pairs. Eta is not rescaled to give 1 at full separation: it would no
    longer be a standard measure, and a single extreme sample could then score 1.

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
    for name, frame in (('df', df), ('other', other)):
        if frame is not None and not frame.columns.is_unique:
            duplicates = frame.columns[frame.columns.duplicated()].unique().tolist()
            raise ValueError(f'`{name}` has duplicated column names: {duplicates}')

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
            test=np.nan,
            statistic=np.nan,
            effect_size=np.nan,
            p_value=np.nan,
            n_samples=n_samples,
        )

        # ── Continuous × Continuous: Spearman ρ ──────────────────────────
        # range: -1 (perfect negative) to 1 (perfect positive), 0 means no monotonic association
        if not a_is_cat and not b_is_cat:
            result = result.update(test='spearman')
            # if either variable is constant, correlation is undefined
            if is_testable:
                res = scipy_stats.spearmanr(pair[col_a], pair[col_b])
                result = result.update(
                    statistic=res.statistic,
                    effect_size=res.statistic,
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

        # ── Continuous × Categorical: Kruskal-Wallis + η ────────────────
        # range: η²(H): 0 (no association) to 1 (perfect association),
        # η = √η² is on correlation-like scale [0, 1]
        # note: correlation ratio η is another option which could be more comparable to 
        # pearson r (as visualized in a heatmap)
        else:
            assert a_is_cat != b_is_cat, "Exactly one variable must be categorical for this test."
            cat_col = col_a if a_is_cat else col_b
            cont_col = col_b if a_is_cat else col_a

            result = result.update(test='kruskal_wallis')
            if is_testable:
                # generate list of groups
                groups = [
                    pair.loc[pair[cat_col] == g, cont_col].values
                    for g in pair[cat_col].unique()
                ]

                # perform Kruskal-Wallis test and calculate η effect size
                H, p_value = scipy_stats.kruskal(*groups)
                k = len(groups)
                # eta-squared(H) (variance-explained scale, [0, 1])
                eta2 = max(0.0, (H - k + 1) / (n_samples - k))
                # eta = √η² converts to correlation-like scale [0, 1],
                # comparable to Spearman |ρ| and Cramér's V
                # this scaling is somewhat arbitrary (and not a standard convention)
                result = result.update(
                    statistic=H,
                    effect_size=np.sqrt(eta2),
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

