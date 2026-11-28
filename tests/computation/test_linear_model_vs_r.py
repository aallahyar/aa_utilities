"""`LinearModel` against plain R.

`linear_model_reference/reference.R` fits every case of `linear_model_reference/scenarios.py` directly in R (no `RSpace`,
no `LinearModel`) on the same data, and each test runs the same analysis through `LinearModel` and compares everything:
coefficients, marginal means, contrasts, sample sizes, theta, formula and the warnings raised.
"""

import dataclasses
import shutil
import subprocess
from pathlib import Path

import pytest

from linear_model_reference import compare, scenarios

REFERENCE_SCRIPT = Path(__file__).parent / 'linear_model_reference' / 'reference.R'


@pytest.fixture(scope='session')
def reference_dir(tmp_path_factory, skip_unless_ci):
    rscript = shutil.which('Rscript')
    if rscript is None:
        skip_unless_ci('Rscript is not available')
    workdir = tmp_path_factory.mktemp('linear_model_reference')
    scenarios.write_inputs(workdir)
    run = subprocess.run([rscript, str(REFERENCE_SCRIPT), str(workdir)], capture_output=True, text=True)
    if run.returncode != 0:
        pytest.fail(f'reference.R failed:\n{run.stderr[-3000:]}')
    return workdir / 'out'


@pytest.fixture
def model(rspace, skip_unless_ci):
    from aa_utilities.computation.modeling import LinearModel

    try:
        return LinearModel(space=rspace)
    except RuntimeError as exc:
        skip_unless_ci(f'R packages needed by LinearModel are unavailable: {exc}')


def run_pipeline(model, case, df):
    """Runs a case the way a user would: data, reference levels, fit, marginal means, then each set of contrasts."""
    model.set_data(df)
    if case.references:
        model.set_reference(case.references)
    fit_and_analyze(model, case)


def fit_and_analyze(model, case):
    """The part of a case that starts at the fit, for models whose data is already set."""
    fit_step(model, case)
    emmeans_step(model, case)
    contrasts_step(model, case)


def fit_step(model, case):
    fit = getattr(model, f'fit_{case.model}')
    extra = {'exponentiate': case.exponentiate} if case.model == 'negbin' else {}
    fit(case.formula, ci=None if case.no_fit_ci else case.ci, **extra)


def emmeans_step(model, case):
    if case.emmeans is not None:
        model.add_emmeans(case.emmeans, scale=case.scale, ci=case.ci, emm_kws=case.emm_kws)


def contrasts_step(model, case):
    if case.emmeans is not None:
        for position, contrast in enumerate(case.contrasts):
            model.add_contrasts(method=contrast.method, ci=case.ci, adjust=contrast.adjust, append=position > 0)


@pytest.mark.parametrize('case', scenarios.CASES, ids=lambda case: case.name)
def test_matches_plain_r(case, model, reference_dir):
    reference = compare.load_reference(reference_dir / case.name)
    assert reference.meta['error'] is None, f"R failed on this case: {reference.meta['error']}"

    run_pipeline(model, case, scenarios.DATASETS[case.dataset]())

    problems = compare.compare_case(case, model, reference)
    assert not problems, '\n'.join(problems)


def check(case, model, reference_dir):
    reference = compare.load_reference(reference_dir / case.name)
    problems = compare.compare_case(case, model, reference)
    assert not problems, f'{case.name}:\n' + '\n'.join(problems)


# ----- several fits in a row: results must always belong to the latest fit, never to an earlier one -----


def test_refitting_never_feeds_an_old_fit_into_new_marginal_means(model, reference_dir):
    from aa_utilities.computation.modeling import StaleResultError

    first = scenarios.CASES_BY_NAME['lm_adjusted_with_multiplicity']
    second = scenarios.CASES_BY_NAME['lm_absolute_change_from_baseline']  # same data and reference level
    model.set_data(scenarios.DATASETS[first.dataset]())
    model.set_reference(first.references)

    fit_and_analyze(model, first)
    check(first, model, reference_dir)

    model.fit_lm(second.formula)  # the marginal means of the first fit are now stale
    assert 'ls_means' not in model.results
    with pytest.raises(StaleResultError):
        model.add_contrasts()

    fit_and_analyze(model, second)
    check(second, model, reference_dir)
    fit_and_analyze(model, first)  # and back again
    check(first, model, reference_dir)


def test_models_of_different_kinds_one_after_another_in_one_r_session(rspace, reference_dir):
    from aa_utilities.computation.modeling import LinearModel

    sequence = ['lm_one_factor', 'negbin_rate_ratio', 'mmrm_change_unstructured', 'logistic_probability_scale', 'lm_one_factor']
    for name in sequence:
        case = scenarios.CASES_BY_NAME[name]
        model = LinearModel(space=rspace)  # a new model every time, sharing the R session
        run_pipeline(model, case, scenarios.DATASETS[case.dataset]())
        check(case, model, reference_dir)


# ----- results that must not depend on how the same data is presented -----


@pytest.mark.parametrize('name', ['lm_adjusted_with_multiplicity', 'negbin_rate_ratio', 'mmrm_change_unstructured'])
def test_row_order_does_not_matter(name, model, reference_dir):
    case = scenarios.CASES_BY_NAME[name]
    shuffled = scenarios.DATASETS[case.dataset]().sample(frac=1, random_state=0)
    run_pipeline(model, case, shuffled)
    check(case, model, reference_dir)


def test_marginal_means_do_not_depend_on_the_reference_level(model, reference_dir):
    case = scenarios.CASES_BY_NAME['lm_one_factor']
    for reference_level in ('Placebo', 'High'):
        variant = dataclasses.replace(case, references={'TRT01P': reference_level})
        run_pipeline(model, variant, scenarios.DATASETS[case.dataset]())
        means = model.results.ls_means.sort_index()
        if reference_level == 'Placebo':
            check(case, model, reference_dir)
            expected = means
        else:
            problems = compare.compare_table('ls_means', means, expected.reset_index(), case.rtol)
            assert not problems, '\n'.join(problems)


# ----- several models alive at once in one R session: each keeps its own data, fit, means and contrasts -----


def test_two_models_alive_at_once_each_match_r(rspace, reference_dir):
    from aa_utilities.computation.modeling import LinearModel

    cases = [scenarios.CASES_BY_NAME['negbin_rate_ratio'], scenarios.CASES_BY_NAME['mmrm_change_unstructured']]
    models = [LinearModel(space=rspace) for _ in cases]
    for model, case in zip(models, cases):
        model.set_data(scenarios.DATASETS[case.dataset]())
        model.set_reference(case.references)

    # interleaved on purpose: every step of one model happens between steps of the other
    for step in (fit_step, emmeans_step, contrasts_step):
        for model, case in reversed(list(zip(models, cases))):
            step(model, case)
    for model, case in zip(models, cases):
        check(case, model, reference_dir)

    fit_step(models[0], cases[0])  # refitting one model leaves the other one untouched
    assert 'ls_means' not in models[0].results
    check(cases[1], models[1], reference_dir)
    emmeans_step(models[0], cases[0])
    contrasts_step(models[0], cases[0])
    check(cases[0], models[0], reference_dir)
