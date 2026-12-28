"""What `pairwise_associations` accepts as data, and how it reads it."""

import numpy as np
import pandas as pd
import pytest

from aa_utilities.computation import pairwise_associations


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
