"""The statistics behind the methods of `pairwise_associations`."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats
from statsmodels.stats.oneway import anova_oneway

from aa_utilities.computation import pairwise_associations


def _all_pairs(method):
    return {'numeric x categorical': method}


def _effect(result, col_a, col_b):
    return result.set_index(['col_a', 'col_b']).loc[(col_a, col_b), 'effect_size']


def _table_to_frame(table):
    rows, cols = np.nonzero(table)
    counts = np.asarray(table)[rows, cols]
    return pd.DataFrame(
        {'a': np.repeat(rows, counts).astype(str), 'b': np.repeat(cols, counts).astype(str)}
    )


def test_perfectly_matched_two_level_pair_has_effect_size_one():
    df = pd.DataFrame({'batch': list('aaaabbbb'), 'arm': list('ccccdddd')})
    result = pairwise_associations(df).iloc[0]

    assert result['effect_size'] == pytest.approx(1.0)
    assert result['statistic'] == pytest.approx(8.0)  # without Yates
    assert result['p_value'] == pytest.approx(2 / 70)


def test_cramers_v_of_nested_levels_is_bias_corrected():
    site = np.arange(120) % 40
    df = pd.DataFrame({'site': site.astype(str), 'arm': (site % 2).astype(str)})

    result = pairwise_associations(df).iloc[0]

    assert result['effect_size'] == pytest.approx(0.8234, abs=1e-4)


def test_independent_many_level_columns_have_effect_size_near_zero():
    rng = np.random.default_rng(seed=42)
    df = pd.DataFrame(
        {
            'site': rng.integers(12, size=600).astype(str),
            'batch': rng.integers(4, size=600).astype(str),
        }
    )

    assert pairwise_associations(df)['effect_size'].iloc[0] < 0.1


def test_unused_categories_are_ignored():
    levels = pd.Categorical(list('ab') * 5, categories=['a', 'b', 'unused'])
    df = pd.DataFrame({'a': levels, 'b': list('xy') * 5})

    assert pairwise_associations(df)['effect_size'].iloc[0] == pytest.approx(1.0)


@pytest.mark.parametrize(
    'table, test',
    [
        ([[30, 10], [15, 25]], 'fisher'),
        ([[119, 0], [0, 1]], 'fisher'),
        ([[20, 15, 10], [10, 15, 20]], 'chi2'),
        ([[117, 0, 0], [0, 1, 1], [0, 0, 1]], 'chi2_montecarlo'),
    ],
)
def test_categorical_test_depends_on_the_table(table, test):
    result = pairwise_associations(_table_to_frame(table)).iloc[0]

    assert result['test'] == test
    reference = {
        'fisher': lambda: scipy_stats.fisher_exact(table).pvalue,
        'chi2': lambda: scipy_stats.chi2_contingency(table).pvalue,
        'chi2_montecarlo': lambda: 1 / 100_001,  # no random table is as extreme
    }[test]
    assert result['p_value'] == pytest.approx(reference())


def test_monte_carlo_p_value_agrees_with_full_enumeration():
    table = np.array([[2, 1, 0], [2, 7, 8]])
    row_totals, col_totals = table.sum(axis=1), table.sum(axis=0)
    expected = np.outer(row_totals, col_totals) / table.sum()

    exact_p_value = 0.0
    observed_chi2 = ((table - expected) ** 2 / expected).sum()
    for first in range(col_totals[0] + 1):
        for second in range(col_totals[1] + 1):
            row = np.array([first, second, row_totals[0] - first - second])
            probability = scipy_stats.multivariate_hypergeom.pmf(
                row, col_totals, row_totals[0]
            )
            candidate = np.array([row, col_totals - row])
            if ((candidate - expected) ** 2 / expected).sum() >= observed_chi2 - 1e-9:
                exact_p_value += probability

    result = pairwise_associations(_table_to_frame(table)).iloc[0]

    assert result['test'] == 'chi2_montecarlo'
    assert result['p_value'] == pytest.approx(exact_p_value, abs=0.005)
    assert result['p_value'] == pairwise_associations(_table_to_frame(table))['p_value'][0]


def test_numeric_effect_sizes_match_an_independent_calculation():
    df = pd.DataFrame(
        {
            'up': [1.0, 2, 2, 3, 5, 6, 7, 9],
            'down': [9.0, 8, 8, 6, 5, 3, 2, 1],
            'group': list('aaabbbcc'),
        }
    )
    result = pairwise_associations(df).set_index(['col_a', 'col_b'])

    rho = scipy_stats.spearmanr(df['up'], df['down']).statistic
    assert rho < -0.9
    assert result.loc[('up', 'down'), 'effect_size'] == pytest.approx(rho)

    groups = [values for _, values in df.groupby('group')['up']]
    h_statistic = scipy_stats.kruskal(*groups).statistic
    eta = np.sqrt((h_statistic - 3 + 1) / (8 - 3))
    assert eta > 0.5
    ranked = pairwise_associations(df, rules=_all_pairs('kruskal_wallis'))
    assert _effect(ranked, 'up', 'group') == pytest.approx(eta)


@pytest.mark.parametrize('n_levels', [3, 40, 1500])
def test_monte_carlo_memory_does_not_grow_with_the_table(monkeypatch, n_levels):
    requested = []
    make_sampler = scipy_stats.random_table

    class FirstBatchSeen(Exception):
        pass

    def recording_sampler(row_totals, col_totals):
        sampler = make_sampler(row_totals, col_totals)

        def rvs(size, **kwargs):
            requested.append((size, size * len(row_totals) * len(col_totals)))
            raise FirstBatchSeen  # the first batch is the largest; no need to sample

        sampler.rvs = rvs
        return sampler

    monkeypatch.setattr(scipy_stats, 'random_table', recording_sampler)
    levels = np.repeat(np.arange(n_levels), 2).astype(str)

    with pytest.raises(FirstBatchSeen):
        pairwise_associations(pd.DataFrame({'a': levels, 'b': levels}))

    size, n_cells = requested[0]
    assert size == 1 or n_cells <= 1_000_000


@pytest.mark.parametrize('batch_size', [7, 99_999])  # the latter leaves one table
def test_monte_carlo_draws_every_table_in_uneven_batches(monkeypatch, batch_size):
    df = _table_to_frame([[2, 1, 0], [2, 7, 8]])
    in_one_batch = pairwise_associations(df)['p_value'][0]

    sizes = []
    make_sampler = scipy_stats.random_table

    def recording_sampler(row_totals, col_totals):
        sampler = make_sampler(row_totals, col_totals)
        draw = sampler.rvs

        def rvs(size, **kwargs):
            sizes.append(size)
            return draw(size, **kwargs)

        sampler.rvs = rvs
        return sampler

    monkeypatch.setattr(scipy_stats, 'random_table', recording_sampler)
    monkeypatch.setattr(
        'aa_utilities.computation.association_test._methods._CELLS_PER_BATCH', 6 * batch_size
    )
    in_small_batches = pairwise_associations(df)['p_value'][0]

    assert sum(sizes) == 100_000
    assert max(sizes) == batch_size and sizes[-1] == 100_000 % batch_size
    assert in_small_batches == pytest.approx(in_one_batch, abs=0.005)


def test_pearson_and_anova_match_independent_calculations():
    rng = np.random.default_rng(seed=42)
    group = np.repeat(['a', 'b', 'c'], [20, 15, 5])
    df = pd.DataFrame({'x': rng.normal(size=40), 'group': group})
    df['y'] = df['x'] + rng.normal(size=40) + (group == 'b')

    result = pairwise_associations(df, rules={'numeric x numeric': 'pearson'})
    result = result.set_index(['col_a', 'col_b'])

    pearson = scipy_stats.pearsonr(df['x'], df['y'])
    assert result.loc[('x', 'y'), 'test'] == 'pearson'
    assert result.loc[('x', 'y'), 'effect_size'] == pytest.approx(pearson.statistic)
    assert result.loc[('x', 'y'), 'p_value'] == pytest.approx(pearson.pvalue)

    means = df.groupby('group')['y'].transform('mean')
    r_squared = ((means - df['y'].mean()) ** 2).sum() / ((df['y'] - df['y'].mean()) ** 2).sum()
    anova = scipy_stats.f_oneway(*[values for _, values in df.groupby('group')['y']])
    row = result.loc[('group', 'y')]
    assert row['statistic'] == pytest.approx(anova.statistic)
    assert row['p_value'] == pytest.approx(anova.pvalue)
    assert row['effect_size'] == pytest.approx(np.sqrt(1 - (1 - r_squared) * 39 / 37))


def test_anova_counts_the_distance_between_groups():
    rng = np.random.default_rng(seed=42)
    df = pd.DataFrame(
        {
            'batch': np.repeat(['a', 'b', 'far'], [60, 60, 5]),
            'PC1': rng.normal(size=125) + np.repeat([0, 0.5, 40], [60, 60, 5]),
        }
    )

    ranked = pairwise_associations(df, rules=_all_pairs('kruskal_wallis'))
    assert _effect(ranked, 'batch', 'PC1') < 0.5
    for method in ('anova', 'anova_robust', 'welch_anova'):
        result = pairwise_associations(df, rules=_all_pairs(method))
        assert _effect(result, 'batch', 'PC1') > 0.95


def test_anova_of_unrelated_many_level_groups_is_near_zero():
    rng = np.random.default_rng(seed=42)
    df = pd.DataFrame(
        {'site': rng.integers(40, size=600).astype(str), 'PC1': rng.normal(size=600)}
    )

    for method in ('anova', 'anova_robust'):
        assert pairwise_associations(df, rules=_all_pairs(method))['effect_size'][0] < 0.15


def test_robust_methods_resist_one_extreme_value():
    rng = np.random.default_rng(seed=3)
    group = np.repeat(['a', 'b'], 60)
    values = rng.normal(size=120) + 2 * (group == 'b')
    covariate = values + rng.normal(scale=0.5, size=120)
    values[0] = 30
    df = pd.DataFrame({'group': group, 'PC1': values, 'age': covariate})

    plain = pairwise_associations(df, rules={'numeric x numeric': 'pearson'})
    robust = pairwise_associations(
        df, rules={'numeric x numeric': 'pearson_robust', 'numeric x categorical': 'anova_robust'}
    )
    ranked = pairwise_associations(df, rules=_all_pairs('kruskal_wallis'))

    assert _effect(plain, 'group', 'PC1') < 0.3
    assert _effect(robust, 'group', 'PC1') > 0.6
    assert _effect(plain, 'PC1', 'age') < 0.5
    assert _effect(robust, 'PC1', 'age') > 0.8
    # their p-values are those of the rank tests
    columns = ['test', 'statistic', 'p_value', 'p_adj']
    pd.testing.assert_frame_equal(robust[columns], ranked[columns])


def test_pearson_robust_copes_with_a_zero_median_absolute_deviation():
    df = pd.DataFrame({'dose': [0] * 34 + [1] * 6})

    result = pairwise_associations(
        df.assign(copy=df['dose']), rules={'numeric x numeric': 'pearson_robust'}
    )

    assert result['effect_size'][0] == pytest.approx(1.0)


def test_welch_anova_matches_statsmodels():
    rng = np.random.default_rng(seed=42)
    group = np.repeat(['a', 'b', 'c'], [40, 25, 6])
    df = pd.DataFrame({'group': group, 'PC1': rng.normal(size=71) * np.repeat([1, 2, 6], [40, 25, 6])})

    welch = pairwise_associations(df, rules=_all_pairs('welch_anova')).iloc[0]
    reference = anova_oneway(
        [values for _, values in df.groupby('group')['PC1']], use_var='unequal', welch_correction=True
    )

    assert welch['test'] == 'welch_anova'
    assert welch['statistic'] == pytest.approx(reference.statistic)
    assert welch['p_value'] == pytest.approx(reference.pvalue)
    assert welch['effect_size'] == pairwise_associations(df)['effect_size'][0]


@pytest.mark.parametrize(
    'values',
    [np.arange(24.0), np.r_[np.arange(12.0), np.ones(12)]],
    ids=['small-group', 'constant-group'],
)
def test_welch_anova_without_p_value_keeps_the_effect_size(values, package_log):
    sizes = [20, 4] if values[-1] != 1 else [12, 12]
    df = pd.DataFrame({'group': np.repeat(['a', 'b'], sizes), 'PC1': values})

    result = pairwise_associations(df, rules=_all_pairs('welch_anova')).iloc[0]

    assert result[['statistic', 'p_value', 'p_adj']].isna().all()
    assert result['effect_size'] > 0
    assert "No Welch p-value" in package_log.text


@pytest.mark.parametrize(
    'values',
    [
        np.random.default_rng(seed=42).normal(size=120).astype('float32'),
        2**60 + np.arange(120, dtype=np.int64),
    ],
    ids=['float32', 'large-int64'],
)
def test_rank_tests_use_the_native_dtype(values):
    group = np.repeat(list('abc'), 40)
    order = np.arange(120)
    df = pd.DataFrame({'x': values, 'order': order, 'group': group})

    result = pairwise_associations(df, rules=_all_pairs('kruskal_wallis'))
    result = result.set_index(['col_a', 'col_b'])

    spearman = scipy_stats.spearmanr(values, order).statistic
    kruskal = scipy_stats.kruskal(*[values[group == level] for level in 'abc']).statistic
    # assert_equal: with integers this large, SciPy gives NaN for Kruskal-Wallis
    np.testing.assert_equal(result.loc[('x', 'order'), 'statistic'], spearman)
    np.testing.assert_equal(result.loc[('x', 'group'), 'statistic'], kruskal)


def test_pearson_robust_limits_a_bad_sample_in_mostly_zero_columns():
    rng = np.random.default_rng(seed=7)
    df = pd.DataFrame({'x': np.zeros(120), 'y': np.zeros(120)})
    for column in df:
        df.loc[rng.choice(120, 40, replace=False), column] = rng.integers(1, 5, size=40)

    effects = []
    for bad_value in (1e3, 1e9):
        df.loc[0] = bad_value
        result = pairwise_associations(df, rules={'numeric x numeric': 'pearson_robust'})
        effects.append(result['effect_size'][0])

    assert effects[0] == pytest.approx(effects[1])  # how bad the value is does not matter
    assert abs(effects[1]) < 0.4  # Pearson r of the raw values is 1
