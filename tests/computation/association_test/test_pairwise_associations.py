"""Which pairs `pairwise_associations` tests, and what it returns for them."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from aa_utilities.computation import pairwise_associations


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


def test_default_methods_follow_the_types(covariates, components):
    result = pairwise_associations(covariates.join(components))
    methods = result.set_index(['col_a', 'col_b'])[['method', 'test']]

    assert methods.loc[('age', 'PC1')].tolist() == ['spearman', 'spearman']
    assert methods.loc[('age', 'sex')].tolist() == ['anova', 'anova']
    assert methods.loc[('sex', 'site'), 'method'] == 'cramers_v'
