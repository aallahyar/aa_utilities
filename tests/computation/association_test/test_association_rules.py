"""The `rules` of `pairwise_associations`."""

import logging

import numpy as np
import pandas as pd
import pytest

from aa_utilities.computation import pairwise_associations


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
