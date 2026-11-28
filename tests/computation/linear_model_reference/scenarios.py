"""Datasets and analyses (cases) used to compare `LinearModel` with plain R, see `reference.R`.

Every dataset is generated from a fixed seed, written to a TSV file, and read by both sides, so R and
`LinearModel` always see the same numbers. Column names follow ADaM (USUBJID, TRT01P, AVISIT, AVAL, BASE, CHG, ...).
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ARM_EFFECT = {'Placebo': 0.0, 'Low': 1.0, 'High': 2.2}
VISITS = ['Week 4', 'Week 8', 'Week 12', 'Week 24']  # not alphabetical, on purpose


# ----- datasets -----


def _arms(n_per_arm):
    return np.repeat(list(ARM_EFFECT), n_per_arm)


def cross_normal():
    """One row per subject: three arms, normal (`Y`) and log-normal (`AVAL`) responses, a baseline, and covariates."""
    rng = np.random.default_rng(101)
    n = 120
    arm = _arms(n // 3)
    effect = np.array([ARM_EFFECT[a] for a in arm])
    sex = rng.choice(['F', 'M'], n)
    male = sex == 'M'
    age = rng.normal(55, 10, n).round(1)
    base = np.exp(rng.normal(np.log(50), 0.3, n))
    aval = base * np.exp(-0.1 * effect + rng.normal(0, 0.25, n))
    return pd.DataFrame(
        {
            'USUBJID': [f'S{i:03d}' for i in range(n)],
            'TRT01P': arm,
            'SEX': sex,
            'REGION': rng.choice(['EUR', 'NAM', 'APAC'], n),
            'SMOKER': rng.random(n) < 0.3,
            'AGE': age,
            'BASE': base,
            'AVAL': aval,
            'CHG': aval - base,
            'PCHG': 100 * (aval - base) / base,
            'Y': 10 + effect * (1 + 0.5 * male) + 0.05 * age + 1.5 * male + rng.normal(0, 2, n),
        }
    )


def cross_normal_categorical():
    """`cross_normal` with the arm declared as a categorical: the declared order (Placebo first) is the R order."""
    df = cross_normal()
    df['TRT01P'] = pd.Categorical(df['TRT01P'], categories=['Placebo', 'Low', 'High'])
    return df


def cross_dtypes():
    """`cross_normal` with every pandas dtype that reaches R differently, and missing covariate values."""
    rng = np.random.default_rng(7)
    df = cross_normal()
    age = pd.array(df['AGE'].round().astype(int), dtype='Int64')
    age[rng.choice(len(df), 6, replace=False)] = pd.NA
    return df.assign(
        TRT01P=pd.Categorical(df['TRT01P'], categories=['High', 'Placebo', 'Low']),
        SEX=df['SEX'].astype('string'),
        AGE=age,
        SMOKER=df['SMOKER'].astype('boolean'),
    )


def cross_binary():
    """Binary response (and a binary baseline status) for three arms."""
    rng = np.random.default_rng(202)
    n = 240
    arm = _arms(n // 3)
    effect = np.array([ARM_EFFECT[a] for a in arm])
    base_resp = (rng.random(n) < 0.3).astype(int)
    age = rng.normal(55, 10, n).round(1)
    logit = -0.8 + 0.7 * effect + 0.9 * base_resp + 0.01 * (age - 55)
    return pd.DataFrame(
        {
            'USUBJID': [f'S{i:03d}' for i in range(n)],
            'TRT01P': arm,
            'SEX': rng.choice(['F', 'M'], n),
            'AGE': age,
            'BASE_RESP': base_resp,
            'RESP': (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int),
        }
    )


def _counts(theta, seed):
    rng = np.random.default_rng(seed)
    n = 300
    arm = _arms(n // 3)
    effect = np.array([ARM_EFFECT[a] for a in arm])
    exposure = rng.uniform(0.4, 1.2, n)
    prior = rng.poisson(1.0, n)
    mean = exposure * np.exp(0.3 - 0.3 * effect + 0.15 * prior)
    return pd.DataFrame(
        {
            'USUBJID': [f'S{i:03d}' for i in range(n)],
            'TRT01P': arm,
            'REGION': rng.choice(['EUR', 'NAM', 'APAC'], n),
            'PRIOR': prior,
            'TMEXRISK': exposure,
            'EXACN': rng.poisson(rng.gamma(shape=theta, scale=mean / theta)),
        }
    )


def cross_count():
    return _counts(theta=4.0, seed=303)


def count_overdispersed():
    return _counts(theta=1.0, seed=304)


def long_normal():
    """Repeated measures: two arms, four visits (a categorical in declared order), correlated residuals."""
    rng = np.random.default_rng(404)
    n_subject = 60
    arm = np.repeat(['Placebo', 'Active'], n_subject // 2)
    base = np.exp(rng.normal(np.log(50), 0.25, n_subject))
    age = rng.normal(55, 10, n_subject).round(1)
    sex = rng.choice(['F', 'M'], n_subject)
    covariance = 0.15**2 * 0.6 ** np.abs(np.subtract.outer(range(4), range(4)))  # AR(1) between visits
    noise = rng.multivariate_normal(np.zeros(4), covariance, size=n_subject)
    rows = []
    for i in range(n_subject):
        for visit_index, visit in enumerate(VISITS):
            drop = -0.08 * (visit_index + 1) * (arm[i] == 'Active')
            aval = base[i] * np.exp(drop + noise[i, visit_index])
            rows.append((f'S{i:03d}', arm[i], visit, base[i], age[i], sex[i], aval))
    df = pd.DataFrame(rows, columns=['USUBJID', 'TRT01P', 'AVISIT', 'BASE', 'AGE', 'SEX', 'AVAL'])
    df['CHG'] = df['AVAL'] - df['BASE']
    df['AVISIT'] = pd.Categorical(df['AVISIT'], categories=VISITS)
    return df


def long_dropout():
    """`long_normal` where 15 subjects drop out at a random visit (missing at random: all later visits are gone)."""
    rng = np.random.default_rng(505)
    df = long_normal()
    last_visit = {subject: rng.integers(1, 3) for subject in rng.choice(df['USUBJID'].unique(), 15, replace=False)}
    visit_index = df['AVISIT'].cat.codes
    drop = df['USUBJID'].map(last_visit).notna() & (visit_index > df['USUBJID'].map(last_visit).fillna(99))
    return df.loc[~drop].reset_index(drop=True)


def odd_levels():
    """Level names that stress TSV files and contrast labels: comma, quotes, tab, digits, accents, an operator."""
    rng = np.random.default_rng(606)
    levels = ['Arm, A', 'Arm "B"', 'Arm\tC', '10 mg', 'Éa', 'X / Y']
    arm = np.repeat(levels, 12)
    return pd.DataFrame({'ARM': arm, 'Y': np.arange(len(levels)).repeat(12) * 0.7 + rng.normal(0, 1, len(arm))})


def missing_values():
    """Missing values in the response, a numeric covariate and a factor."""
    rng = np.random.default_rng(707)
    n = 100
    arm = rng.choice(list(ARM_EFFECT), n).astype(object)
    effect = np.array([ARM_EFFECT[a] for a in arm])
    df = pd.DataFrame(
        {
            'TRT01P': arm,
            'SEX': rng.choice(['F', 'M'], n).astype(object),
            'AGE': rng.normal(55, 10, n),
            'Y': 5 + effect + rng.normal(0, 1.5, n),
        }
    )
    for column, count in (('Y', 6), ('AGE', 5), ('SEX', 4), ('TRT01P', 3)):
        df.loc[rng.choice(n, count, replace=False), column] = None
    return df.assign(AGE=df['AGE'].astype(float), Y=df['Y'].astype(float))


def empty_cell():
    """Two factors where one combination (arm B at visit V3) was never observed."""
    rng = np.random.default_rng(808)
    rows = [(a, v) for a in 'AB' for v in ('V1', 'V2', 'V3') if (a, v) != ('B', 'V3') for _ in range(10)]
    df = pd.DataFrame(rows, columns=['TRT', 'VISIT'])
    return df.assign(Y=rng.normal(size=len(df)) + (df['TRT'] == 'B') * 0.8)


def separation():
    """A predictor that separates the outcome perfectly, which makes R's `glm` warn."""
    x = np.arange(40, dtype=float)
    return pd.DataFrame({'x': x, 'y': (x >= 20).astype(int)})


DATASETS = {
    function.__name__: function
    for function in (
        cross_normal,
        cross_normal_categorical,
        cross_dtypes,
        cross_binary,
        cross_count,
        count_overdispersed,
        long_normal,
        long_dropout,
        odd_levels,
        missing_values,
        empty_cell,
        separation,
    )
}


# ----- cases -----


@dataclass(frozen=True)
class Contrast:
    method: str
    adjust: str = 'none'


@dataclass(frozen=True)
class Case:
    name: str
    dataset: str
    model: str  # lm, logistic, negbin or mmrm
    formula: str
    references: dict = field(default_factory=dict)  # factor -> reference level, as given to `set_reference`
    ci: float = 0.95
    no_fit_ci: bool = False  # fit with `ci=None` (logistic only)
    exponentiate: bool = True  # negbin only
    emmeans: str | None = None
    scale: str = 'link'
    emm_kws: dict = field(default_factory=dict)
    contrasts: tuple = ()
    rtol: float = 1e-8
    check_values: bool = True  # False: compare only that the same warnings are raised (unstable estimates)


PLACEBO = {'TRT01P': 'Placebo'}
ADJUSTED = 'Y ~ TRT01P + AGE + SEX + REGION + SMOKER'
MMRM_US = 'us(AVISIT | USUBJID)'
MMRM_RTOL = 1e-6  # the optimizer of `mmrm` is iterative

CASES = [
    # linear models: normal response
    Case('lm_one_factor', 'cross_normal', 'lm', 'Y ~ TRT01P', PLACEBO, emmeans='TRT01P',
         contrasts=(Contrast('revpairwise'), Contrast('pairwise'), Contrast('eff'), Contrast('del.eff'))),
    Case('lm_adjusted_with_multiplicity', 'cross_normal', 'lm', ADJUSTED, PLACEBO, emmeans='TRT01P',
         contrasts=(Contrast('trt.vs.ctrl', 'dunnettx'), Contrast('pairwise', 'tukey'),
                    Contrast('revpairwise', 'bonferroni'), Contrast('revpairwise', 'holm'))),
    Case('lm_interaction_within_sex', 'cross_normal', 'lm', 'Y ~ TRT01P * SEX', PLACEBO, emmeans='TRT01P | SEX',
         contrasts=(Contrast('revpairwise'),)),
    Case('lm_interaction_crossed', 'cross_normal', 'lm', 'Y ~ TRT01P * SEX', PLACEBO, emmeans='TRT01P:SEX',
         contrasts=(Contrast('pairwise'),)),
    Case('lm_ci_90', 'cross_normal', 'lm', 'Y ~ TRT01P', PLACEBO, ci=0.90, emmeans='TRT01P',
         contrasts=(Contrast('revpairwise'),)),
    Case('lm_ci_99', 'cross_normal', 'lm', 'Y ~ TRT01P', PLACEBO, ci=0.99, emmeans='TRT01P',
         contrasts=(Contrast('revpairwise'),)),
    # change from baseline, on the absolute, percent and log (ratio) scales
    Case('lm_absolute_change_from_baseline', 'cross_normal', 'lm', 'CHG ~ BASE + TRT01P', PLACEBO, emmeans='TRT01P',
         contrasts=(Contrast('revpairwise'),)),
    Case('lm_percent_change_from_baseline', 'cross_normal', 'lm', 'PCHG ~ BASE + TRT01P + AGE', PLACEBO,
         emmeans='TRT01P', contrasts=(Contrast('revpairwise'),)),
    Case('lm_lognormal_link_scale', 'cross_normal', 'lm', 'log(AVAL) ~ log(BASE) + TRT01P', PLACEBO, emmeans='TRT01P',
         contrasts=(Contrast('revpairwise'),)),
    Case('lm_lognormal_response_scale', 'cross_normal', 'lm', 'log(AVAL) ~ log(BASE) + TRT01P', PLACEBO,
         emmeans='TRT01P', scale='response', contrasts=(Contrast('revpairwise'),)),
    # input types, missing values and awkward level names
    Case('lm_categorical_arm_keeps_declared_order', 'cross_normal_categorical', 'lm', 'Y ~ TRT01P + SEX',
         emmeans='TRT01P', contrasts=(Contrast('revpairwise'),)),
    Case('lm_mixed_pandas_dtypes', 'cross_dtypes', 'lm', 'Y ~ TRT01P + AGE + SEX + SMOKER + REGION',
         emmeans='TRT01P', contrasts=(Contrast('pairwise'),)),
    Case('lm_missing_values', 'missing_values', 'lm', 'Y ~ TRT01P + AGE + SEX', {'TRT01P': 'Placebo'},
         emmeans='TRT01P', contrasts=(Contrast('revpairwise'),)),
    Case('lm_odd_level_names', 'odd_levels', 'lm', 'Y ~ ARM', emmeans='ARM', contrasts=(Contrast('pairwise'),)),
    Case('lm_empty_cell', 'empty_cell', 'lm', 'Y ~ TRT * VISIT', emmeans='TRT | VISIT',
         contrasts=(Contrast('pairwise'),)),
    # logistic regression: responder rates
    Case('logistic_probability_scale', 'cross_binary', 'logistic', 'RESP ~ TRT01P', PLACEBO, emmeans='TRT01P',
         scale='response', contrasts=(Contrast('pairwise'),)),
    Case('logistic_logit_scale', 'cross_binary', 'logistic', 'RESP ~ TRT01P', PLACEBO, emmeans='TRT01P',
         contrasts=(Contrast('revpairwise'),)),
    Case('logistic_adjusted_for_baseline_status', 'cross_binary', 'logistic', 'RESP ~ BASE_RESP + TRT01P + AGE + SEX',
         PLACEBO, emmeans='TRT01P', scale='response', contrasts=(Contrast('revpairwise'),)),
    Case('logistic_bias_at_baseline', 'cross_binary', 'logistic', 'BASE_RESP ~ TRT01P', PLACEBO, emmeans='TRT01P',
         scale='response', contrasts=(Contrast('revpairwise'),)),
    Case('logistic_without_confidence_intervals', 'cross_binary', 'logistic', 'RESP ~ TRT01P', PLACEBO, no_fit_ci=True),
    Case('logistic_with_separation', 'separation', 'logistic', 'y ~ x', check_values=False),
    # negative binomial regression: exacerbation rates with exposure
    Case('negbin_rate_ratio', 'cross_count', 'negbin', 'EXACN ~ offset(log(TMEXRISK)) + TRT01P', PLACEBO,
         emmeans='TRT01P', scale='response', emm_kws={'offset': 'log(1)'}, contrasts=(Contrast('revpairwise'),)),
    Case('negbin_covariates_on_log_scale', 'cross_count', 'negbin',
         'EXACN ~ offset(log(TMEXRISK)) + TRT01P + REGION + PRIOR', PLACEBO, exponentiate=False, emmeans='TRT01P',
         contrasts=(Contrast('revpairwise'),)),
    Case('negbin_strong_overdispersion', 'count_overdispersed', 'negbin', 'EXACN ~ offset(log(TMEXRISK)) + TRT01P',
         PLACEBO, emmeans='TRT01P', scale='response', emm_kws={'offset': 'log(1)'}, contrasts=(Contrast('pairwise'),)),
    # mixed models for repeated measures
    Case('mmrm_change_unstructured', 'long_normal', 'mmrm', f'CHG ~ BASE + TRT01P * AVISIT + {MMRM_US}',
         {'TRT01P': 'Placebo'}, emmeans='TRT01P | AVISIT', contrasts=(Contrast('revpairwise'),), rtol=MMRM_RTOL),
    Case('mmrm_with_covariates_crossed', 'long_normal', 'mmrm', f'CHG ~ BASE + AGE + SEX + TRT01P * AVISIT + {MMRM_US}',
         {'TRT01P': 'Placebo'}, emmeans='TRT01P:AVISIT', contrasts=(Contrast('pairwise'),), rtol=MMRM_RTOL),
    Case('mmrm_lognormal', 'long_normal', 'mmrm', f'log(AVAL) ~ log(BASE) + TRT01P * AVISIT + {MMRM_US}',
         {'TRT01P': 'Placebo'}, emmeans='TRT01P | AVISIT', contrasts=(Contrast('revpairwise'),), rtol=MMRM_RTOL),
    Case('mmrm_compound_symmetry', 'long_normal', 'mmrm', 'CHG ~ BASE + TRT01P * AVISIT + cs(AVISIT | USUBJID)',
         {'TRT01P': 'Placebo'}, emmeans='TRT01P | AVISIT', contrasts=(Contrast('revpairwise'),), rtol=MMRM_RTOL),
    Case('mmrm_with_dropout', 'long_dropout', 'mmrm', f'CHG ~ BASE + TRT01P * AVISIT + {MMRM_US}',
         {'TRT01P': 'Placebo'}, emmeans='TRT01P | AVISIT', contrasts=(Contrast('revpairwise'),), rtol=MMRM_RTOL),
]
CASES_BY_NAME = {case.name: case for case in CASES}


# ----- files read by reference.R -----


def describe_columns(df):
    """Type of each column as R must read it, and the factor levels that were declared (None: R's own order)."""
    columns = {}
    for name, series in df.items():
        if isinstance(series.dtype, pd.CategoricalDtype):
            columns[name] = {'type': 'factor', 'levels': [str(level) for level in series.cat.categories]}
        elif pd.api.types.is_bool_dtype(series):
            columns[name] = {'type': 'logical', 'levels': None}
        elif pd.api.types.is_integer_dtype(series):
            columns[name] = {'type': 'integer', 'levels': None}
        elif pd.api.types.is_float_dtype(series):
            columns[name] = {'type': 'numeric', 'levels': None}
        else:
            columns[name] = {'type': 'factor', 'levels': None}  # strings: R sorts the levels (`as.factor`)
    return columns


def write_inputs(workdir: Path):
    """Writes the datasets (TSV, quoted where needed) and `spec.json` that `reference.R` reads."""
    (workdir / 'data').mkdir(parents=True, exist_ok=True)
    datasets = {}
    for name, make in DATASETS.items():
        df = make()
        df.to_csv(workdir / 'data' / f'{name}.tsv', sep='\t', index=False, na_rep='NA')
        datasets[name] = {'columns': describe_columns(df)}
    spec = {'datasets': datasets, 'cases': [asdict(case) for case in CASES]}
    (workdir / 'spec.json').write_text(json.dumps(spec, indent=1))
