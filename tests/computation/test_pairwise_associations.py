import logging

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats
from statsmodels.stats.oneway import anova_oneway

from aa_utilities.computation import pairwise_associations


def _all_pairs(method):
    return {'numeric x categorical': method}


@pytest.fixture
def covariates():
    rng = np.random.default_rng(seed=42)
    sample_ids = [f's{i}' for i in range(40)]
    return pd.DataFrame(
        {
            'age': rng.normal(size=40),
            'sex': rng.choice(['f', 'm'], size=40),
            'site': rng.choice(['x', 'y', 'z'], size=40),
        },
        index=sample_ids,
    )


@pytest.fixture
def components(covariates):
    rng = np.random.default_rng(seed=1)
    return pd.DataFrame(
        rng.normal(size=(40, 2)), columns=['PC1', 'PC2'], index=covariates.index
    )


def test_other_tests_every_column_against_every_other_column(covariates, components):
    result = pairwise_associations(covariates, other=components)

    pairs = list(zip(result['col_a'], result['col_b']))
    assert pairs == [(a, b) for a in covariates for b in components]


def test_other_gives_the_same_statistics_as_a_single_frame(covariates, components):
    merged = pairwise_associations(covariates.join(components))
    split = pairwise_associations(covariates, other=components)

    columns = ['col_a', 'col_b', 'test', 'statistic', 'effect_size', 'p_value']
    expected = split[columns].merge(merged[columns], on=['col_a', 'col_b', 'test'])
    assert len(expected) == len(split)
    for name in ('statistic', 'effect_size', 'p_value'):
        np.testing.assert_allclose(expected[f'{name}_x'], expected[f'{name}_y'])
    np.testing.assert_allclose(
        split['p_adj'], scipy_stats.false_discovery_control(split['p_value'])
    )


def test_other_is_matched_by_index_label(covariates, components):
    aligned = pairwise_associations(covariates, other=components)
    shuffled = pairwise_associations(covariates, other=components.iloc[::-1])

    pd.testing.assert_frame_equal(aligned, shuffled)


@pytest.mark.parametrize(
    'change, message',
    [
        (lambda other: other.iloc[1:], 'same index labels'),
        (lambda other: other.rename(index={'s0': 'unknown'}), 'same index labels'),
        (lambda other: other.rename(index={'s0': 's1'}), 'duplicated index labels'),
        (lambda other: other.rename(columns={'PC1': 'age'}), 'overlapping'),
        (lambda other: other.rename(columns={'PC1': 'PC2'}), 'duplicated column'),
    ],
)
def test_mismatching_other_is_refused(covariates, components, change, message):
    with pytest.raises(ValueError, match=message):
        pairwise_associations(covariates, other=change(components))


def test_enforced_dtypes_apply_to_other(covariates, components):
    components = components.assign(PC1=np.arange(40) % 3)
    result = pairwise_associations(
        covariates, enforced_dtypes={'PC1': 'categorical'}, other=components
    ).set_index(['col_a', 'col_b'])

    assert result.loc[('sex', 'PC1'), 'test'] == 'chi2'
    assert result.loc[('sex', 'PC1'), 'type_b'] == 'categorical'


def test_unknown_enforced_dtype_is_refused(covariates):
    with pytest.raises(ValueError, match='enforced_dtypes'):
        pairwise_associations(covariates, enforced_dtypes={'site': 'string'})


def test_constant_column_gives_nan_rows_and_leaves_other_p_adj(covariates):
    before = pairwise_associations(covariates).set_index(['col_a', 'col_b'])
    after = pairwise_associations(covariates.assign(constant=0.1))
    after = after.set_index(['col_a', 'col_b'])

    untested = after.xs('constant', level='col_b')
    assert len(untested) == 3
    assert untested[['statistic', 'effect_size', 'p_value', 'p_adj']].isna().all(axis=None)
    pd.testing.assert_series_equal(after.loc[before.index, 'p_adj'], before['p_adj'])


@pytest.mark.parametrize(
    'columns',
    [
        {'a': [f'id{i}' for i in range(10)], 'b': np.arange(10.0)},
        {'a': [f'id{i}' for i in range(10)], 'b': list('xy') * 5},
        {'a': list('xy') * 2, 'b': np.arange(4.0)},
        {'a': [None] * 10, 'b': list('xy') * 5},
    ],
    ids=['id-vs-numeric', 'id-vs-category', 'too-few-samples', 'all-missing'],
)
def test_untestable_pair_keeps_its_row(columns):
    result = pairwise_associations(pd.DataFrame(columns), nan_policy='pairwise')

    assert len(result) == 1
    assert result[['test', 'effect_size', 'p_value', 'p_adj']].isna().all(axis=None)
    assert result['method'].notna().all()


def test_no_pairs_keeps_the_result_columns(covariates):
    result = pairwise_associations(covariates[['age']])

    assert result.empty
    assert {'col_a', 'col_b', 'effect_size', 'p_value', 'p_adj'} <= set(result)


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


def test_infinite_values_are_refused(covariates, components):
    components.iloc[0, 0] = -np.inf

    for nan_policy in ('raise', 'pairwise'):
        with pytest.raises(ValueError, match=r"Infinite values in columns \['PC1'\]"):
            pairwise_associations(covariates, other=components, nan_policy=nan_policy)


def test_missing_values_are_refused_by_default(covariates, components):
    covariates.loc['s0', ['age', 'sex']] = None
    components.iloc[:3, 1] = np.nan

    with pytest.raises(ValueError, match=r"'age': 1, 'sex': 1, 'PC2': 3"):
        pairwise_associations(covariates, other=components)


def test_unknown_nan_policy_is_refused(covariates):
    with pytest.raises(ValueError, match='nan_policy'):
        pairwise_associations(covariates, nan_policy='omit')


def test_pairwise_nan_policy(covariates):
    covariates.iloc[:4, 0] = np.nan  # age
    covariates.iloc[4:10, 1] = None  # sex

    result = pairwise_associations(covariates, nan_policy='pairwise')
    result = result.set_index(['col_a', 'col_b'])

    assert result.loc[('age', 'sex'), 'n_samples'] == 36
    assert result.loc[('sex', 'site'), 'n_samples'] == 40
    assert result.loc[('sex', 'site'), 'test'] != 'fisher'  # 'NaN' is a third level


def _table_to_frame(table):
    rows, cols = np.nonzero(table)
    counts = np.asarray(table)[rows, cols]
    return pd.DataFrame(
        {'a': np.repeat(rows, counts).astype(str), 'b': np.repeat(cols, counts).astype(str)}
    )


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
        'aa_utilities.computation._association_methods._CELLS_PER_BATCH', 6 * batch_size
    )
    in_small_batches = pairwise_associations(df)['p_value'][0]

    assert sum(sizes) == 100_000
    assert max(sizes) == batch_size and sizes[-1] == 100_000 % batch_size
    assert in_small_batches == pytest.approx(in_one_batch, abs=0.005)


def _effect(result, col_a, col_b):
    return result.set_index(['col_a', 'col_b']).loc[(col_a, col_b), 'effect_size']


def test_default_methods_follow_the_types(covariates, components):
    result = pairwise_associations(covariates.join(components))
    methods = result.set_index(['col_a', 'col_b'])[['method', 'test']]

    assert methods.loc[('age', 'PC1')].tolist() == ['spearman', 'spearman']
    assert methods.loc[('age', 'sex')].tolist() == ['anova', 'anova']
    assert methods.loc[('sex', 'site'), 'method'] == 'cramers_v'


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


def _methods(result):
    return result.set_index(['col_a', 'col_b'])['method'].to_dict()


def test_first_matching_rule_wins_and_a_tuple_value_follows_the_types(covariates, components):
    result = pairwise_associations(
        covariates,
        other=components,
        rules={
            ('sex', 'PC1'): 'anova_robust',
            ('.*', 'PC1'): ('welch_anova', 'pearson'),
            'categorical x numeric': 'kruskal_wallis',
        },
    )

    assert _methods(result) == {
        ('age', 'PC1'): 'pearson',
        ('age', 'PC2'): 'spearman',
        ('sex', 'PC1'): 'anova_robust',
        ('sex', 'PC2'): 'kruskal_wallis',
        ('site', 'PC1'): 'welch_anova',
        ('site', 'PC2'): 'kruskal_wallis',
    }


def test_a_rule_is_only_checked_against_the_pairs_that_reach_it(covariates, components):
    result = pairwise_associations(
        covariates, other=components, rules={('age', '.*'): 'pearson', ('.*', '.*'): 'anova'}
    )

    assert set(result.loc[result['col_a'] != 'age', 'method']) == {'anova'}


def test_a_rule_that_does_not_fit_every_pair_raises_with_usable_suggestions():
    rng = np.random.default_rng(seed=42)
    covariates = pd.DataFrame(
        {
            'sex': rng.choice(['f', 'm'], size=30),
            'study site': rng.choice(['x', 'y'], size=30),
            'age': rng.normal(size=30),
            'body mass': rng.normal(size=30),
            'dose.mg': rng.normal(size=30),
            "patient's (kg)": rng.normal(size=30),
        }
    )
    components = pd.DataFrame(rng.normal(size=(30, 2)), columns=['PC1', 'PC 2'])

    with pytest.raises(ValueError) as caught:
        pairwise_associations(covariates, other=components, rules={('.*', '.*'): 'anova'})
    message = str(caught.value)

    assert "fits (numeric x categorical): 'sex' x 'PC1', 'sex' x 'PC 2', 'study site' x 'PC1'" in message
    assert "does not fit (numeric x numeric): 'age' x 'PC1'" in message
    assert "'body mass' x 'PC 2'" in message and "'dose.mg' x 'PC1'" in message

    # both ways out that the message offers must work when pasted
    lines = message.splitlines()
    changed = next(line for line in lines if 'change this rule to:' in line).split('to:', 1)[1]
    added = [line.strip() for line in lines[lines.index('  - or add above it:') + 1 :]]
    for source in (f'{{{changed}}}', '{' + ', '.join(added) + ", ('.*', '.*'): 'anova'}"):
        result = pairwise_associations(covariates, other=components, rules=eval(source))
        assert set(result.loc[result['type_a'] == 'numeric', 'method']) == {'spearman'}
        assert set(result.loc[result['type_a'] == 'categorical', 'method']) == {'anova'}


def test_suggested_rules_do_not_capture_pairs_that_fit():
    rng = np.random.default_rng(seed=42)
    covariates = pd.DataFrame({'age': rng.normal(size=20), 'sex': list('fm') * 10})
    others = pd.DataFrame({'PC1': rng.normal(size=20), 'arm': list('aabb') * 5})

    with pytest.raises(ValueError) as caught:
        pairwise_associations(covariates, other=others, rules={('.*', '.*'): 'anova'})
    lines = str(caught.value).splitlines()
    added = [line.strip() for line in lines[lines.index('  - or add above it:') + 1 :]]

    source = '{' + ', '.join(added) + ", ('.*', '.*'): 'anova'}"
    result = pairwise_associations(covariates, other=others, rules=eval(source))
    assert _methods(result) == {
        ('age', 'PC1'): 'spearman',
        ('age', 'arm'): 'anova',
        ('sex', 'PC1'): 'anova',
        ('sex', 'arm'): 'cramers_v',
    }


def test_a_rule_that_fits_no_pair_raises_without_suggesting_a_repeated_key(covariates, components):
    with pytest.raises(ValueError, match="change this rule to:  .*: 'spearman'") as caught:
        pairwise_associations(covariates, other=components, rules={('age', 'PC1'): 'anova'})

    assert 'add above' not in str(caught.value)


def test_all_misfitting_rules_are_reported_at_once(covariates, components):
    with pytest.raises(ValueError) as caught:
        pairwise_associations(
            covariates, other=components, rules={('age', 'PC1'): 'anova', ('sex', 'PC1'): 'pearson'}
        )

    assert str(caught.value).count('does not fit all pairs') == 2


def test_a_rule_that_no_pair_reaches_warns(covariates, components, package_log):
    pairwise_associations(
        covariates,
        other=components,
        rules={('age', '.*'): 'pearson', ('age', 'PC1'): 'spearman'},
    )

    warnings = [record for record in package_log.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "('age', 'PC1')" in warnings[0].getMessage()


def test_name_rules_match_the_whole_name_and_keep_the_order_with_other(covariates, components):
    components = components.rename(columns={'PC2': 'PC10'})

    result = pairwise_associations(covariates, other=components, rules={('age', 'PC1'): 'pearson'})
    assert _methods(result)[('age', 'PC10')] == 'spearman'

    with pytest.raises(ValueError, match='matches no column'):
        pairwise_associations(covariates, other=components, rules={('PC1', 'age'): 'pearson'})


def test_name_rules_match_in_either_order_within_one_frame(covariates):
    for key in (('age', 'sex'), ('sex', 'age')):
        result = pairwise_associations(covariates, rules={key: 'kruskal_wallis'})
        assert _methods(result)[('age', 'sex')] == 'kruskal_wallis'
        assert _methods(result)[('age', 'site')] == 'anova'


@pytest.mark.parametrize(
    'rules, message',
    [
        ({('age', 'sex'): 'linear'}, 'unknown method'),
        ({('age', 'sex'): []}, 'must be a method name'),
        ({('age', 'sex'): ('anova', 'welch_anova')}, 'two methods'),
        ({'age': 'anova'}, 'Unknown type pair'),
        ({('age',): 'anova'}, 'tuple of two'),
        ({('agee', 'sex'): 'anova'}, 'matches no column'),
        ({('age(', 'sex'): 'anova'}, 'not a valid regular expression'),
        ({'numeric x numeric': 'anova'}, 'only takes a method'),
        ({'numeric x numeric': ('pearson', 'anova')}, 'only takes a method'),
        ({'numeric x categorical': 'anova', 'categorical x numeric': 'anova'}, 'two type rules'),
        ({'numeric x categorical': 'anova', ('age', 'sex'): 'anova'}, 'must come first'),
        ([('age', 'sex', 'anova')], 'must be a dictionary'),
    ],
)
def test_invalid_rules_are_refused(covariates, rules, message):
    with pytest.raises(ValueError, match=message):
        pairwise_associations(covariates, rules=rules)


@pytest.mark.parametrize(
    'column',
    [
        pd.Series(np.arange(20), dtype=object),
        pd.Series([str(i) for i in range(20)]),
        pd.Series(pd.Categorical(np.arange(20))),
        pd.Series(pd.date_range('2026-01-01', periods=20)),
        pd.Series(pd.to_timedelta(np.arange(20), unit='h')),
    ],
    ids=['object', 'text', 'categorical', 'dates', 'durations'],
)
def test_columns_enforced_as_numeric_are_converted(column):
    df = pd.DataFrame({'age': column, 'PC1': np.arange(20.0), 'group': list('aaaaabbbbb') * 2})
    before = df.copy()

    result = pairwise_associations(df, enforced_dtypes={'age': 'numeric'})
    expected = pairwise_associations(df.assign(age=np.arange(20.0)))

    np.testing.assert_allclose(result['effect_size'], expected['effect_size'])
    pd.testing.assert_frame_equal(df, before)


def test_missing_dates_stay_missing_when_enforced_as_numeric():
    dates = pd.Series(pd.date_range('2026-01-01', periods=20))
    dates.iloc[:3] = pd.NaT
    df = pd.DataFrame({'date': dates, 'PC1': np.arange(20.0)})

    result = pairwise_associations(df, enforced_dtypes={'date': 'numeric'}, nan_policy='pairwise')

    assert result['n_samples'][0] == 17


@pytest.mark.parametrize(
    'values, message',
    [(['1', '2', 'three'] * 4, "'age' numeric, but it is not"), (['1', 'inf'] * 6, 'Infinite values')],
)
def test_text_that_can_not_be_enforced_as_numeric_is_refused(values, message):
    df = pd.DataFrame({'age': values, 'PC1': np.arange(12.0)})

    with pytest.raises(ValueError, match=message):
        pairwise_associations(df, enforced_dtypes={'age': 'numeric'})


def test_nullable_columns_with_missing_values():
    df = pd.DataFrame(
        {
            'count': pd.array([1, 2, None, 4, 5, 6, 7, 8], dtype='Int64'),
            'score': pd.array([2, 1, 3, None, 5, 7, 6, 8], dtype='Int64'),
            'flag': pd.array([True, False, None] * 2 + [True, False], dtype='boolean'),
            'group': list('xy') * 4,
        }
    )

    assert pairwise_associations(df, nan_policy='pairwise')['p_value'].notna().all()


def test_categorical_column_with_missing_values_does_not_crash():
    df = pd.DataFrame(
        {
            'a': pd.Categorical(['a', None, 'b', 'a', 'b', 'a']),
            'b': [1, 2, 3, 4, 5, 6.0],
            'c': list('xyxyxy'),
        }
    )
    result = pairwise_associations(df, nan_policy='pairwise')
    assert len(result) == 3


def test_boolean_columns_are_tested_as_categorical():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            'flag_a': rng.random(40) > 0.5,
            'flag_b': rng.random(40) > 0.5,
            'value': rng.normal(size=40),
        }
    )
    result = pairwise_associations(df).set_index(['col_a', 'col_b'])

    assert result.loc[('flag_a', 'flag_b'), 'test'] == 'fisher'
    assert result.loc[('flag_a', 'value'), 'test'] == 'anova'
