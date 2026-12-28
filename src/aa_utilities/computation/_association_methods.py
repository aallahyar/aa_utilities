"""One function per association method of `pairwise_associations`, and the table to pick them from.

Every method takes two complete, testable columns as Series. For a numeric and a categorical
variable, the numeric one comes first.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.stats.contingency import expected_freq
from statsmodels.stats.oneway import anova_oneway

NUMERIC_NUMERIC = 'numeric x numeric'
NUMERIC_CATEGORICAL = 'numeric x categorical'
CATEGORICAL_CATEGORICAL = 'categorical x categorical'

_ROBUST_LIMIT = 2.5  # in robust standard deviations from the group median
_WELCH_MIN_GROUP_SIZE = 5
_N_RESAMPLES = 100_000
_CELLS_PER_BATCH = 1_000_000  # bounds the memory of a batch of random tables, whatever their shape


class Association(NamedTuple):
    test: str  # the test behind `statistic` and `p_value`
    statistic: float
    effect_size: float
    p_value: float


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


def _split_by_group(values, labels: pd.Series) -> list:
    codes, levels = pd.factorize(labels)
    return [values[codes == code] for code in range(len(levels))]


# ── Continuous × Continuous: Spearman ρ or Pearson r ──────────────
# range: -1 (perfect negative) to 1 (perfect positive), 0 means no monotonic (Pearson: linear) association
def _spearman(first: pd.Series, second: pd.Series) -> Association:
    # ranks are taken on the native dtype, which a cast to float64 could change
    res = scipy_stats.spearmanr(first, second)
    return Association('spearman', res.statistic, res.statistic, res.pvalue)


def _pearson(first: pd.Series, second: pd.Series) -> Association:
    res = scipy_stats.pearsonr(first.to_numpy(dtype=float), second.to_numpy(dtype=float))
    return Association('pearson', res.statistic, res.statistic, res.pvalue)


def _pearson_robust(first: pd.Series, second: pd.Series) -> Association:
    clipped = [_clip_outliers(series.to_numpy(dtype=float)) for series in (first, second)]
    return _spearman(first, second)._replace(effect_size=scipy_stats.pearsonr(*clipped).statistic)


# ── Continuous × Categorical: ANOVA or Kruskal-Wallis + η ────────
# range: η²: 0 (no association) to 1 (perfect association),
# η = √η² is on correlation-like scale [0, 1]
def _anova(values: pd.Series, labels: pd.Series) -> Association:
    groups = _split_by_group(values.to_numpy(dtype=float), labels)
    statistic, p_value = scipy_stats.f_oneway(*groups)
    n_samples, n_groups = len(values), len(groups)
    adjusted_r2 = 1 - (n_samples - 1) / (statistic * (n_groups - 1) + n_samples - n_groups)
    return Association('anova', statistic, np.sqrt(np.maximum(0.0, adjusted_r2)), p_value)  # maximum keeps NaN


def _anova_robust(values: pd.Series, labels: pd.Series) -> Association:
    clipped = _clip_outliers(values.to_numpy(dtype=float), pd.factorize(labels)[0])
    effect_size = _anova(pd.Series(clipped), labels).effect_size
    return _kruskal_wallis(values, labels)._replace(effect_size=effect_size)


def _welch_anova(values: pd.Series, labels: pd.Series) -> Association:
    groups = _split_by_group(values.to_numpy(dtype=float), labels)
    statistic, p_value = np.nan, np.nan
    # Welch weighs each group by 1 / variance, and is badly off for tiny groups
    if all(len(group) >= _WELCH_MIN_GROUP_SIZE and np.ptp(group) > 0 for group in groups):
        welch = anova_oneway(groups, use_var='unequal', welch_correction=True)
        statistic, p_value = welch.statistic, welch.pvalue
    return Association('welch_anova', statistic, _anova(values, labels).effect_size, p_value)


def _kruskal_wallis(values: pd.Series, labels: pd.Series) -> Association:
    groups = _split_by_group(values.values, labels)  # native dtype, as for Spearman
    statistic, p_value = scipy_stats.kruskal(*groups)
    n_samples, n_groups = len(values), len(groups)
    # eta-squared(H) (variance-explained scale, [0, 1])
    eta2 = np.maximum(0.0, (statistic - n_groups + 1) / (n_samples - n_groups))
    # eta = √η² converts to correlation-like scale [0, 1],
    # comparable to Spearman |ρ| and Cramér's V
    # this scaling is somewhat arbitrary (and not a standard convention)
    return Association('kruskal_wallis', statistic, np.sqrt(eta2), p_value)


# ── Categorical × Categorical: χ² + Cramér's V ───────────────────
# range: 0 (no association) to 1 (perfect association)
def _bias_corrected_v(chi2: float, table: np.ndarray) -> float:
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


def _cramers_v(first: pd.Series, second: pd.Series) -> Association:
    table = pd.crosstab(first, second).to_numpy()
    test, chi2, p_value = _test_contingency(table)
    return Association(test, chi2, _bias_corrected_v(chi2, table), p_value)


# method name -> (the type pair it applies to, the function)
METHODS: dict[str, tuple[str, Callable[[pd.Series, pd.Series], Association]]] = {
    'spearman': (NUMERIC_NUMERIC, _spearman),
    'pearson': (NUMERIC_NUMERIC, _pearson),
    'pearson_robust': (NUMERIC_NUMERIC, _pearson_robust),
    'anova': (NUMERIC_CATEGORICAL, _anova),
    'anova_robust': (NUMERIC_CATEGORICAL, _anova_robust),
    'welch_anova': (NUMERIC_CATEGORICAL, _welch_anova),
    'kruskal_wallis': (NUMERIC_CATEGORICAL, _kruskal_wallis),
    'cramers_v': (CATEGORICAL_CATEGORICAL, _cramers_v),
}
DEFAULT_METHODS = {
    NUMERIC_NUMERIC: 'spearman',
    NUMERIC_CATEGORICAL: 'anova',
    CATEGORICAL_CATEGORICAL: 'cramers_v',
}
