import logging
import numbers
import re
import uuid
from collections.abc import Mapping

import numpy as np
import pandas as pd

from ...storage import Container

logger = logging.getLogger(__name__)


class StaleResultError(RuntimeError):
    """An upstream R object (data, fit, ...) is no longer the one a downstream step was built from."""


# R-side registry of what a `LinearModel` created, kept in its own R environment (`home`): variable name ->
# list(token, ref), where `ref` is the object itself. `identical(ref, <current object>)` is a pointer comparison while
# nothing changed (R does not copy on assignment), and detects a variable that was re-assigned or modified in R since
# it was registered. The functions are defined once in the global environment and take the environment they act on.
_REGISTRY_SOURCE = r"""
.__aa_init <- function(home) {
    if (!exists(".__aa_token", envir = home, inherits = FALSE)) {
        assign(".__aa_token", new.env(parent = emptyenv()), envir = home)
    }
    invisible(NULL)
}

.__aa_stamp <- function(home, name, token) {
    ref <- get(name, envir = home, inherits = FALSE)  # not inherits: `data` must not resolve to utils::data
    assign(name, list(token = token, ref = ref), envir = get(".__aa_token", envir = home, inherits = FALSE))
    invisible(NULL)
}

.__aa_unstamp <- function(home, name) {
    registry <- get(".__aa_token", envir = home, inherits = FALSE)
    if (exists(name, envir = registry, inherits = FALSE)) rm(list = name, envir = registry)
    invisible(NULL)
}

.__aa_check <- function(home, name, token) {
    if (!exists(name, envir = home, inherits = FALSE)) return("deleted")
    registry <- get(".__aa_token", envir = home, inherits = FALSE)
    if (!exists(name, envir = registry, inherits = FALSE)) return("missing")
    entry <- get(name, envir = registry)
    if (!identical(entry$token, token)) return("other_token")
    if (!identical(entry$ref, get(name, envir = home, inherits = FALSE))) return("modified")
    "ok"
}
"""


_R_NAME = re.compile(r'[A-Za-z.][A-Za-z0-9._]*')  # used with `fullmatch`: `$` would let a trailing newline through
_EMMEANS_SCALES = frozenset({'link', 'response'})
# `emmeans` adjustments: its own (tukey, ...) plus those of `stats::p.adjust`
_ADJUST_METHODS = frozenset(
    {'none', 'tukey', 'scheffe', 'sidak', 'bonferroni', 'dunnettx', 'mvt', 'holm', 'hochberg', 'hommel', 'fdr', 'BH', 'BY'}
)
# arguments of `emmeans::emmeans()` that `LinearModel.add_emmeans` sets itself
_EMMEANS_RESERVED = frozenset({'object', 'specs', 'spec', 'type', 'level'})


def _r_value(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return 'TRUE' if value else 'FALSE'
    if isinstance(value, numbers.Real):
        if not np.isfinite(value):
            raise ValueError(f'Non-finite number {value!r} can not be passed to R.')
        return str(int(value)) if isinstance(value, numbers.Integral) else f'{float(value):.17g}'
    if isinstance(value, str):
        if not value.strip():
            raise ValueError('An empty string is not an R expression.')
        return value.strip()
    if isinstance(value, (list, tuple, np.ndarray)):
        return 'c(' + ', '.join(_r_value(item) for item in value) + ')'
    raise TypeError(f'Can not pass a value of type {type(value).__name__} to R.')


def _r_arguments(kws) -> str:
    """Renders a dict as R named arguments, e.g. `', rg.limit = 100000, offset = log(100)'`.

    Strings are R expressions and taken verbatim; numbers, bools and lists of them are converted; `None` is skipped.
    """
    if not isinstance(kws, Mapping):
        raise TypeError(f'Expected a dict of R arguments, got {type(kws).__name__}.')
    rendered = []
    for key, value in kws.items():
        if not _R_NAME.fullmatch(str(key)):
            raise ValueError(f'{key!r} is not a valid R argument name.')
        if value is not None:
            rendered.append(f', {key} = {_r_value(value)}')
    return ''.join(rendered)


def _normalize_spec(spec) -> str:
    return ' '.join(str(spec).split())


def _prepare_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Returns a copy of `df` without unused categories, and the names of its ordered categorical columns."""
    df = df.copy()
    ordered_columns = []
    for col in df.select_dtypes(include='category').columns:
        df[col] = df[col].cat.remove_unused_categories()
        if df[col].cat.ordered:
            ordered_columns.append(col)
    return df, ordered_columns


class LinearModel:
    # stage -> (R variable, upstream stage, what to run to recreate it). Each stage is built from its upstream one.
    _STAGES = {
        'data': ('data', None, '`set_data()`'),
        'fit': ('fit', 'data', 'a `fit_*()` method'),
        'emmeans': ('LSmeans', 'fit', '`add_emmeans()`'),
        'contrasts': ('emm_diff', 'emmeans', '`add_contrasts()`'),
    }
    _STALE_REASONS = {
        'missing': 'was not created by this LinearModel in its R environment',
        'other_token': 'was replaced in R outside of this LinearModel',
        'modified': 'was modified or re-assigned in R outside of this LinearModel',
        'deleted': 'no longer exists in the R session',
    }

    def __init__(self, space=None):
        """A model of its own: its `data`, `fit`, marginal means and contrasts live in a private R environment.

        Args:
            space (RSpace, optional): The R session to use (a new one if omitted). The model works in a child of it
                (`self.R`, see `RSpace.child()`), so several models can share one session without touching each other's
                variables. Read or run R code on the model's objects through `self.R`, not through `space`.
        """
        if space is None:
            try:
                from ...wrappers import RSpace
            except ImportError as exc:
                raise ImportError('LinearModel needs the `rpy2` package to create its own `RSpace`.') from exc
            space = RSpace()
        self.R = space.child()
        self._lineage = {}  # stage -> (token, token of the upstream stage when it was created)
        self._emmeans_spec = None  # `spec` of the current marginal means, recorded on the contrasts made from them

        self.R("""
            library(tidyverse)
            
            # Not needed as we refer to functions with ::
            # library(broom)
            # library(emmeans)
            # library(mmrm)
            # library(MASS) # Modern Applied Statistics with S
            
            # sets the width of the output terminal window
            options(width=180)

            # check package availability
            if (!requireNamespace("broom", quietly=TRUE)) stop("Package 'broom' is not installed.")
            if (!requireNamespace("emmeans", quietly=TRUE)) stop("Package 'emmeans' is not installed.")
            if (!requireNamespace("mmrm", quietly=TRUE)) stop("Package 'mmrm' is not installed.")
        """)
        self.R.ro.r(_REGISTRY_SOURCE)
        self._r_registry('.__aa_init')

        self.results = Container(
            # is_factored=False,
        )
        self.results._pp.display_width = 175

    # ------------------------------------------------------------------
    # Lineage: every stage gets a token, recorded here and in the R-side registry. A downstream step first checks
    # that the R objects it needs are still the ones this LinearModel created, and refuses to use them otherwise.
    # ------------------------------------------------------------------
    @property
    def lineage(self):
        """Current token of each stage (`data`, `fit`, `emmeans`, `contrasts`) that holds a valid result."""
        return {stage: token for stage, (token, _) in self._lineage.items()}

    def _r_registry(self, function, *args):
        return self.R.ro.r[function](self.R.env, *args)

    def _stamp(self, stage):
        variable, upstream, _ = self._STAGES[stage]
        token = uuid.uuid4().hex[:8]
        self._r_registry('.__aa_stamp', variable, token)
        self._lineage[stage] = (token, self._lineage[upstream][0] if upstream else None)

    def _forget(self, stage):
        entry = self._lineage.pop(stage, None)
        if entry is not None:  # a stage this model never registered must not touch the R registry
            self._r_registry('.__aa_unstamp', self._STAGES[stage][0])

    def _r_status(self, stage):
        return str(self._r_registry('.__aa_check', self._STAGES[stage][0], self._lineage[stage][0])[0])

    def _verify(self, stage):
        """Raises `StaleResultError` unless `stage` and everything upstream of it are still what this model created."""
        chain = []
        while stage is not None:
            chain.insert(0, stage)
            stage = self._STAGES[stage][1]

        for position, current in enumerate(chain):
            variable, upstream, restart = self._STAGES[current]
            if current not in self._lineage:
                raise StaleResultError(f'There is no valid `{variable}` yet. Run {restart}.')

            token, upstream_token = self._lineage[current]
            if upstream is not None and self._lineage[upstream][0] != upstream_token:
                raise StaleResultError(
                    f'`{variable}` was built from a `{self._STAGES[upstream][0]}` that has since changed. '
                    f'Run {restart} again.'
                )

            status = self._r_status(current)
            if status == 'ok':
                continue
            is_target = position == len(chain) - 1
            if current == 'data' and is_target and status in ('missing', 'modified'):
                # edited by hand in R: adopt it, the results built from the previous data are invalidated
                logger.warning(f'`data` {self._STALE_REASONS[status]}; using its current content.')
                self._restamp_data()
                continue
            raise StaleResultError(f'`{variable}` {self._STALE_REASONS[status]}. Run {restart} again.')

    def _restamp_data(self):
        self.clear_results(fit=True)
        self._stamp('data')

    @staticmethod
    def _r_level(ci):
        """Confidence level as R source, without rounding (`:0.2f` would turn 0.954 into 0.95)."""
        if not 0 < ci < 1:
            raise ValueError(f'`ci` must be between 0 and 1, got {ci!r}')
        return f'{ci:.10g}'

    @staticmethod  # the function does not need the instantiated object
    def get_dummy(n=500, n_visit=5, seed=42):
        # prepare a dummy data
        rng = np.random.default_rng(seed=seed)
        n_subj = n // n_visit

        dummy_df = (
            pd.DataFrame()
            .assign(
                idx=range(n),
                # SUBJID=lambda df: df.idx.map(lambda i: f'S{i % n_subj:04}'),
                SUBJID=np.repeat(range(n_subj), n_visit),
                USUBJID=np.repeat([f'S{si:04}' for si in range(n_subj)], n_visit),
                TRT01P=lambda df: np.where(df.USUBJID.str[-1].astype(int) % 2 == 0, 'Placebo', 'Treatment'),
                # TRT01P=lambda df: np.where(df.idx % 2 == 0, 'Placebo', 'Treatment'),
                VISIT_idx=np.tile(range(n_visit), n // n_visit),
                AVISIT=lambda df: df.VISIT_idx.map(lambda vi: f'Week {vi}'),

                # BASE=rng.normal(loc=1000, scale=500, size=n).astype(int),
                # BASE=lambda df: rng.lognormal(5, 0.25, size=len(df)),
                BASE=lambda df: df.groupby('USUBJID')['idx'].transform(lambda g: rng.normal(loc=1000, scale=500)).astype(int), # one random baseline draw per subject, broadcast across all of that subject's visits
                AVAL=lambda df: df.BASE - df.BASE * (df.VISIT_idx / 10) * np.where(df.TRT01P == 'Placebo', 0.5, 1),
                # AVAL=lambda df: np.where(df.TRT01P == 'Placebo', rng.lognormal(df.VISIT_idx, 0.3), rng.lognormal(df.VISIT_idx + 0.0, 0.3)),
                CHANGE=lambda df: df.AVAL - df.BASE,
            )
            .assign(
                # BASE=lambda df: df.groupby('USUBJID').BASE.transform(lambda g: g.iat[0]),
                # AVAL=lambda df: np.where(df.AVISIT == 'V0', df.BASE, df.BASE + df.visit_idx + rng.uniform(0, 0.05, size=n)),
                # AVAL=lambda df: np.where(df.AVISIT == 'V0', df.BASE, df.BASE * np.exp(1) + rng.uniform(0, 10.1, size=n)),
                # AVAL=lambda df: np.where(df.AVISIT == 'V0', df.BASE, df.BASE + df.visit_idx + rng.uniform(0, 0.05, size=n)),
                # CHG=lambda df: df.AVAL - df.BASE,
                # log_change=lambda df: np.log(df.AVAL) - np.log(df.BASE),
            )
            .assign(
                # AVAL=lambda df: df.AVAL + np.where((df.TRT01P == 'Placebo') | df.AVISIT == 'V0', 0, 1),
            )
        )
        return dummy_df

    # @classmethod # used when other methods/variables of the Class are needed
    def set_data(self, df, factorize=True):
        """Sends `df` to R as `data`.

        Categorical columns become R factors with their declared category order (the first category is
        R's default reference level) and without unused categories. Missing values stay `NA`.
        Ordered categoricals are kept ordered, which makes R use polynomial contrasts (see the warning below).

        Args:
            df (pd.DataFrame): The data to be modeled.
            factorize (bool): Whether to also convert string columns to factors (alphabetical level order).
        """
        df, ordered_columns = _prepare_categoricals(df)
        if ordered_columns:
            logger.warning(
                f'Ordered categorical column(s) {ordered_columns} reach R as ordered factors: R fits them with '
                f'polynomial contrasts, so `fit_coefs` holds trend terms (`.L`, `.Q`, ...) instead of level-vs-reference '
                f'differences, and `set_reference()` is not applicable. Estimated marginal means are unaffected. '
                f'Use `ordered=False` for treatment contrasts.'
            )
        self.R['data'] = df
        if factorize:
            self._factorize_in_r()
        self._restamp_data()

        self.results['n_samples'] = len(df)

    def _factorize_in_r(self, columns: list[str] = None):
        if columns is None:  # Factorize all columns of type object (string)
            self.R("""
                data <- data %>% mutate(across(where(is.character), as.factor))
            """)
        else:
            self.R['to_factor'] = self.R.ro.StrVector(columns)
            self.R("""
                data <- data %>% mutate(across(to_factor, as.factor))
            """)

    # @staticmethod # used when no other methods/variables of the Class are needed
    def factorize(self, columns: list[str] = None):
        self._verify('data')
        self._factorize_in_r(columns)
        self._restamp_data()

    def set_reference(self, references: dict):
        # example: {'TRT01P': 'Placebo', 'AVISIT': 'Week 0'}
        self._verify('data')
        self.R['factor_references'] = self.R.ro.ListVector(references)
        try:
            self._set_reference_in_r()
        except Exception:
            if self._r_status('data') != 'ok':  # failed halfway: some factors were already re-leveled
                self._restamp_data()
            raise
        self._restamp_data()  # the data changed, so a fit made on it is no longer valid

    def _set_reference_in_r(self):
        self.R("""
            for (factor_name in names(factor_references)) {
                if (factor_name %in% colnames(data)){
                    ref <- factor_references[[factor_name]]
                    if (is.ordered(data[[factor_name]])) {
                        stop(sprintf("Cannot set a reference level for the ordered factor '%s': ordered factors use polynomial contrasts.", factor_name))
                    }
                    if (is.factor(data[[factor_name]])) {
                        data[[factor_name]] <- relevel(data[[factor_name]], ref = ref)
                    } else {
                        data[[factor_name]] <- relevel(factor(data[[factor_name]], ordered = FALSE), ref = ref)
                    }
                }
            }
        """)

    def clear_results(self, fit=False, emmeans=False, contrasts=False):
        if fit:
            for key in ('fit_coefs', 'n_observations', 'n_subjects', 'fit_theta', 'formula', 'model_name', 'warnings'):
                self.results.pop(key, None)
            self._forget('fit')
            self.clear_results(emmeans=True)
        if emmeans:
            self.results.pop('ls_means', None)
            self.results.pop('predictors', None)
            self._emmeans_spec = None
            self._forget('emmeans')
            self.clear_results(contrasts=True)
        if contrasts:
            self.results.pop('contrasts', None)
            self._forget('contrasts')

    def close(self, collect_garbage=True):
        """Frees the R objects of this model (data, fit, marginal means, contrasts) right away.

        `results` is kept as it is (plain pandas objects), but every step that needs the R objects (`fit_*`,
        `add_emmeans`, ...) refuses to run until `set_data()` is called again. Dropping the model (`del model`) frees the
        same objects; this is for releasing memory while the model is still referenced, e.g., when fitting many models.

        Args:
            collect_garbage (bool): Also run R's garbage collector, so the memory is returned immediately.
        """
        self._lineage.clear()
        self._emmeans_spec = None
        self.R.ro.r['rm'](list=self.R.ro.r['ls'](self.R.env, all_names=True), envir=self.R.env)
        self._r_registry('.__aa_init')  # the registry was removed with everything else; `set_data()` needs it
        if collect_garbage:
            self.R.ro.r['gc']()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def get_model_formula(self):
        """Formula of the current fit; refused if the R `fit` is no longer the one this model created."""
        self._verify('fit')
        return self.results['formula']

    def _read_model_formula(self):
        self.R("""
            # chatgpt: deparse is more reliable than capture.output(print(...))
            # model_formula <- capture.output(print(formula(fit)))
            model_formula <- deparse(formula(fit))
        """)
        if isinstance(self.R['model_formula'], (str,)):
            formula = self.R['model_formula']
        else:
            formula = ' '.join(line.strip() for line in self.R['model_formula'])
        return formula

    def fit_lm(self, formula, ci=0.95):
        level = self._r_level(ci)
        self._verify('data')
        self.clear_results(fit=True)

        with self.R.capture_warnings() as warnings:
            # e.g., formula = 'TRT01P'
            self.R(f"""
                fit <- lm(
                    formula = {formula},
                    data = data,
                )
            """)

            # collect result
            self.R(f"""
            fit_coefs <- broom::tidy(fit, conf.int = TRUE, conf.level = {level})
            n_observations <- nobs(fit)
            """)
        self.results.setdefault('warnings', []).extend(warnings)
        self.results['model_name'] = 'lm'
        self.results['formula'] = self._read_model_formula()
        self.results['n_observations'] = int(self.R['n_observations'])
        self.results['fit_coefs'] = self.R['fit_coefs'].set_index('term')
        self._stamp('fit')

    def fit_logistic(self, formula, ci=0.95):
        if ci is None:
            broom_params = 'conf.int = FALSE'
        else:
            broom_params = f'conf.int = TRUE, conf.level = {self._r_level(ci)}'
        self._verify('data')
        self.clear_results(fit=True)

        with self.R.capture_warnings() as warnings:
            self.R(f"""
                fit <- glm(
                    formula = {formula}, 
                    # other options: family=gaussian(link = "identity") or gaussian(link = "log")
                    family = binomial(link = "logit"), 
                    data = data
                )
            """)

            # collect result
            self.R(f"""
                n_observations <- nobs(fit)
                fit_coefs <- broom::tidy(fit, {broom_params})
            """)
        self.results.setdefault('warnings', []).extend(warnings)
        self.results['model_name'] = 'logistic'
        self.results['formula'] = self._read_model_formula()
        self.results['n_observations'] = int(self.R['n_observations'])
        self.results['fit_coefs'] = self.R['fit_coefs'].set_index('term')
        self._stamp('fit')

    def fit_mmrm(self, formula, ci=0.95):
        """
        Having BASE on the right-hand side: Considers that higher/lower baseline values may have a different effect on Response.
        formula = 'Response ~ BASE + TRT01P + AVISIT + TRT01P:AVISIT + us(AVISIT | USUBJID) + confounders'
        """
        level = self._r_level(ci)
        self._verify('data')
        self.clear_results(fit=True)
        with self.R.capture_warnings() as warnings:
            self.R(f"""
            fit <- mmrm::mmrm(
                formula = {formula},
                data = data,
                method = "Kenward-Roger"
            )
            """)

            # collect result
            self.R("""
                n_observations <- mmrm::component(fit)[['n_obs']]
                n_subjects <- mmrm::component(fit)[['n_subjects']]
            """)

            # Extract coefficients, statistics and confidence intervals at specified level
            self.R(f"""
            coef_df <- as.data.frame(summary(fit)$coefficients)
            conf_df <- as.data.frame(confint(fit, level = {level}))
            """)
        self.results.setdefault('warnings', []).extend(warnings)
        assert self.R['coef_df'].index.equals(self.R['conf_df'].index), (
            'Mismatch in coefficient indices between coef_df and conf_df.'
        )
        assert self.R['conf_df'].shape[1] == 2, 'conf_df should have exactly two columns for confidence intervals.'
        fit_coefs = (
            self.R['coef_df']
            .assign(
                **{
                    'conf.low': self.R['conf_df'].iloc[:, 0],
                    'conf.high': self.R['conf_df'].iloc[:, 1],
                }
            )
            .rename(
                columns={
                    'Estimate': 'estimate',
                    'Std. Error': 'std.error',
                    't value': 'statistic',
                    'Pr(>|t|)': 'p.value',
                }
            )
            .rename_axis(index='term')[['estimate', 'std.error', 'df', 'conf.low', 'conf.high', 'statistic', 'p.value']]
        )

        self.results['model_name'] = 'mmrm'
        self.results['formula'] = self._read_model_formula()
        self.results['n_observations'] = int(self.R['n_observations'])
        self.results['n_subjects'] = int(self.R['n_subjects'])
        self.results['fit_coefs'] = fit_coefs
        self._stamp('fit')

    def fit_negbin(self, formula, exponentiate=True, ci=0.95):
        """Fits a negative binomial regression model using the MASS::glm.nb function in R.
        The mean-variance relation is Var(Y) = μ + μ²/θ, so larger θ means less overdispersion.

        Parameters:
            formula (str): The model formula as a string.
                E.g., ``'EXACN ~ offset(log(TMEXRISK)) + TRT01P'``.
            exponentiate (bool): Whether to exponentiate the coefficients (to get incidence rate ratios).
            ci (float): Confidence interval level (e.g., 0.95 for 95% CI).
        """
        level = self._r_level(ci)
        self._verify('data')
        self.clear_results(fit=True)
        self.R['exponentiate'] = exponentiate

        with self.R.capture_warnings() as warnings:
            self.R(f"""
                fit <- MASS::glm.nb(
                    formula = {formula},
                    data = data,
                    link = log
                )
            """)

            # collect result
            self.R(f"""
            summary_fit <- summary(fit)
            fit_theta <- summary_fit$theta
            # fit_theta_se  <- summary_fit$SE.theta
            fit_coefs <- broom::tidy(fit, conf.int = TRUE, conf.level = {level}, exponentiate = exponentiate)
            n_observations <- nobs(fit)
            """)
        self.results.setdefault('warnings', []).extend(warnings)
        self.results['model_name'] = 'negative_binomial'
        self.results['formula'] = self._read_model_formula()
        self.results['n_observations'] = int(self.R['n_observations'])
        self.results['fit_theta'] = float(self.R['fit_theta'])
        self.results['fit_coefs'] = self.R['fit_coefs'].set_index('term')
        self._stamp('fit')

    def add_emmeans(self, spec, scale='link', ci=0.95, emm_kws=None):
        """Adds estimated marginal means (EMMs, or least-squares means) of the current fit to `self.results.ls_means`.

        Args:
            spec (str): Right-hand side of the `emmeans` specification, e.g. `'TRT01P'`, `'TRT01P * AVISIT'` or
                `'TRT01P | AVISIT'`. It is recorded in the `spec` column of `ls_means` and of the contrasts made
                from these means.
            scale (str): `'link'` (linear predictor scale) or `'response'` (back-transformed, e.g. probabilities).
            ci (float): Confidence level.
            emm_kws (dict, optional): Further arguments of `emmeans::emmeans()`. Strings are R expressions, numbers
                and bools are converted, `None` is skipped, e.g. `{'offset': 'log(100)', 'rg.limit': 200000}`.
                `rg.limit` is 100000 unless given.
        """
        # lm: spec = 'TRT01P'
        # mmrm: spec = 'TRT01P:AVISIT'

        # """ example for changing reference grid to response scale before calculating the contrasts
        # model <- lm(log(conc) ~ source + factor(percent), data = emmeans::pigs)
        # ls.means <- emmeans::emmeans(model, spec = ~ source, type='response')
        # print(ls.means)
        #  source response   SE df lower.CL upper.CL
        #  fish       29.8 1.09 23     27.6     32.1
        #  soy        39.1 1.47 23     36.2     42.3
        #  skim       44.6 1.75 23     41.1     48.3

        # ls.means <- emmeans::regrid(ls.means, transform = "response")
        # pw_diff <- emmeans::contrast(ls.means, method="revpairwise", type='link', adjust='none')
        # print(pw_diff)
        #  contrast    estimate   SE df t.ratio p.value
        #  soy - fish      9.34 1.85 23   5.063  <.0001
        #  skim - fish    14.76 2.08 23   7.098  <.0001
        #  skim - soy      5.41 2.23 23   2.424  0.0236
        # """

        # clean up old `results`, if any
        level = self._r_level(ci)
        if isinstance(emm_kws, str):
            raise TypeError("`emm_kws` must be a dict, e.g. {'offset': 'log(100)'}, not an R code string.")
        if scale not in _EMMEANS_SCALES:
            raise ValueError(f'`scale` must be one of {sorted(_EMMEANS_SCALES)}, got {scale!r}')
        spec = _normalize_spec(spec)
        kws = {'rg.limit': 100000} | dict(emm_kws or {})
        if reserved := _EMMEANS_RESERVED & {str(key) for key in kws}:
            raise ValueError(f'`emm_kws` can not contain {sorted(reserved)}: `add_emmeans` sets them itself.')
        extra_arguments = _r_arguments(kws)
        self._verify('fit')
        self.clear_results(emmeans=True)

        with self.R.capture_warnings() as warnings:
            self.R(f"""
                # type:
                #   * "response": # Estimates are back-transformed to the response scale (e.g., probabilities if you fit a logistic model). Note that only back-transforms when it can detect the outcome came from a recognized link/transform (e.g. `log(y) ~`) written directly in the model formula, or a GLM family/link). Otherwise, it works as `link`
                #   * "link" :    # Estimates are shown on the linear predictor scale. For example, you see logits for logistic regression.
                LSmeans <- emmeans::emmeans(fit, spec = ~ {spec}, type="{scale}", level = {level}{extra_arguments})
                LSmeans_td <- broom::tidy(LSmeans, conf.int = TRUE, conf.level = {level})
                # print(LSmeans_td)
                
                LSmeans_attrs <- attributes(LSmeans)
                predictors <- LSmeans_attrs$roles$predictors
            """)
        self.results.setdefault('warnings', []).extend(warnings)
        if isinstance(self.R['predictors'], str):
            predictors = [self.R['predictors']]
        else:
            predictors = self.R['predictors'].tolist()
        self.results['predictors'] = predictors
        ls_means = self.R['LSmeans_td'].set_index(predictors)
        ls_means.insert(0, 'spec', spec)
        self.results['ls_means'] = ls_means
        self._emmeans_spec = spec
        self._stamp('emmeans')

    def add_contrasts(self, method='revpairwise', ci=0.95, adjust='none', append=False):
        """
        method: any `emmeans` contrast method, e.g. "revpairwise", "pairwise", "trt.vs.ctrl", "eff", "del.eff"
        eff: compare each level with the average over all
        del.eff: compare each level with average over all other levels
        adjust: multiplicity adjustment of the p-values and confidence intervals, one of
        `'none'` (default), `'tukey'`, `'dunnettx'`, `'bonferroni'`, `'holm'`, `'sidak'`, `'scheffe'`, `'mvt'`,
        `'hochberg'`, `'hommel'`, `'fdr'`, `'BH'` or `'BY'`. The `p.value` column holds the adjusted p-values.
        (`'mvt'` uses Monte Carlo integration, so it is not reproducible.)
        Contrasts operate on the scale of the emmeans object's reference grid.
        If emmeans(type='response') was called, contrasts are on the response scale
        (e.g., ratios for log-link models, named A / B). P-values remain unchanged.

        The `spec` of the marginal means, the `method` and the `adjust` are recorded in columns of the same
        names, so contrasts of several methods/adjustments on the same marginal means can be collected with
        `append=True`.

        If every contrast compares exactly one level combination with another (e.g., `pairwise`, `revpairwise`,
        `trt.vs.ctrl`), the single `contrast` label index is additionally split into per-side predictor columns
        (named `{predictor}_left`/`{predictor}_right`, per the emmeans spec order), plus an `operator`
        column (e.g., `-` or `/`) -- this enables `get_contrast()`. The raw contrast label is the index.
        Predictors the contrasts are conditioned on (`spec='group | visit'`) are not part of the
        label, but still get their `_left`/`_right` columns (equal on both sides).
        Other methods (e.g. `eff`/`del.eff`, which compare a level against a combination of
        several others) keep only their raw label, since they aren't a clean one-vs-one split.
        """
        level = self._r_level(ci)
        if not _R_NAME.fullmatch(str(method)):
            raise ValueError(f'{method!r} is not a valid `emmeans` contrast method name.')
        if adjust not in _ADJUST_METHODS:
            raise ValueError(f'`adjust` must be one of {sorted(_ADJUST_METHODS)}, got {adjust!r}')
        self._verify('emmeans')
        if not append:
            self.clear_results(contrasts=True)
        
        with self.R.capture_warnings() as warnings:
            self.R(f"""
                # `pairs()` is a special case of `contrast()`
                # emm_diff <- pairs(LSmeans, adjust = "none", reverse = TRUE)
                emm_diff <- emmeans::contrast(LSmeans, method="{method}", adjust = "{adjust}")
                emm_diff_td <- broom::tidy(emm_diff, conf.int = TRUE, conf.level = {level})
                # broom names the p-value `adj.p.value` when an adjustment was applied
                if ("adj.p.value" %in% names(emm_diff_td)) {{
                    emm_diff_td <- dplyr::rename(emm_diff_td, p.value = adj.p.value)
                }}
                # for models with an offset, broom returns `null.value` as a matrix column, which rpy2 can not convert
                emm_diff_td <- emm_diff_td %>% dplyr::mutate(dplyr::across(dplyr::where(is.matrix), as.vector))
                # print(emm_diff_td, width = Inf, n = Inf)
            """)

            contrasts_df = self._expand_contrasts(self.R['emm_diff_td'].set_index('contrast'))
        self.results.setdefault('warnings', []).extend(warnings)
        for position, (column, value) in enumerate((('spec', self._emmeans_spec), ('method', method), ('adjust', adjust))):
            contrasts_df.insert(position, column, value)

        if append:
            if 'contrasts' not in self.results:  # initialize an empty DataFrame, if it does not exist
                self.results['contrasts'] = pd.DataFrame()

            self.results['contrasts'] = pd.concat(
                [
                    self.results['contrasts'],
                    contrasts_df,
                ],
                axis=0,
                ignore_index=False,
            )
        else:
            self.results['contrasts'] = contrasts_df
        self._stamp('contrasts')

    def _expand_contrasts(self, contrasts_df):
        """Split each one-vs-one contrast label into per-side predictor levels.

        Uses the contrast object's own linear coefficients (`emmeans::coef(emm_diff)`)
        to identify, for each contrast, which reference-grid row(s) it compares
        (positive vs. negative coefficient), rather than parsing the label text.

        Returns `contrasts_df` unchanged unless every contrast has exactly one +1 and one -1 coefficient
        (and zeros otherwise), i.e. compares one level combination with another (`pairwise`, `trt.vs.ctrl`, ...).
        """

        # predictors are cached on `self.results` by `add_emmeans`
        predictors = self.results.predictors

        # get the linear coefficients for each contrast from the emmeans object
        self.R("""
            # one column per contrast (in the same order as emm_diff_td$contrast) holding
            # the linear coefficient applied to each reference-grid row (`c.1`, `c.2`, ...)
            # (coef.emmGrid is an S3 method registered by emmeans but not exported,
            # so it must be called via the base generic rather than emmeans::coef)
            contrast_coefs <- as.data.frame(coef(emm_diff), check.names = FALSE)
            # predictors the contrasts are conditioned on (`spec = ~ a | b`) are not part of the contrast labels
            contrast_by <- emm_diff@misc$by.vars
            if (is.null(contrast_by)) contrast_by <- character(0)
        """)
        by = self.R['contrast_by']
        by_vars = [by] if isinstance(by, str) else list(by)
        grid = (
            self.R['contrast_coefs']
            .set_index(predictors)
            .T
        )
        assert len(grid) == len(contrasts_df), (
            'Mismatch between number of contrasts in coef(emm_diff) and emm_diff_td.'
        )
        values = grid.to_numpy(dtype=float)
        plus, minus = np.isclose(values, 1), np.isclose(values, -1)
        is_pair = (plus.sum(axis=1) == 1) & (minus.sum(axis=1) == 1) & (plus | minus | np.isclose(values, 0)).all(axis=1)
        if not is_pair.all():
            return contrasts_df  # e.g. `eff`: a level against a combination of levels keeps only its raw label

        def label_text(levels):
            # how emmeans writes one side of a label: factor levels as they are, numeric ones prefixed by the name
            return ' '.join(
                str(level) if isinstance(level, str) else f'{name}{level:g}'
                for name, level in zip(predictors, levels)
                if name not in by_vars
            )

        # get individual predictor levels for each side of the contrast (object dtype keeps numeric levels numeric)
        comb1 = pd.DataFrame(data='', columns=predictors, index=contrasts_df.index, dtype=object)
        comb2 = pd.DataFrame(data='', columns=predictors, index=contrasts_df.index, dtype=object)
        operators = pd.DataFrame(data='', columns=['operator'], index=contrasts_df.index)
        # positions, not labels: repeated labels (e.g., the same comparison within several visits) are common
        for position, label in enumerate(contrasts_df.index):
            preds1 = grid.columns[plus[position]]
            preds2 = grid.columns[minus[position]]
            comb1.iloc[position, :] = preds1[0]
            comb2.iloc[position, :] = preds2[0]
            label = str(label)
            left, right = label_text(comb1.iloc[position].tolist()), label_text(comb2.iloc[position].tolist())
            # emmeans wraps a side in parentheses when its level contains an operator character, e.g. `(A / B) - (C / D)`
            for side_left, side_right in ((left, right), (f'({left})', f'({right})')):
                if label.startswith(side_left) and label.endswith(side_right) and len(side_left) + len(side_right) <= len(label):
                    operators.iloc[position, 0] = label[len(side_left):len(label) - len(side_right)].strip()
                    break
            else:
                if match := re.search(r'\s([-/])\s', label):  # unexpected label format
                    operators.iloc[position, 0] = match.group(1)
        expanded = pd.concat([
            contrasts_df, 
            comb1.add_suffix('_left'), 
            operators, 
            comb2.add_suffix('_right'),
        ], axis=1)

        return expanded

        # extracting details per Arm and Timepoint
        # self.R['pw_diff_td'].contrast.str.extract(
        #     r'^(?P<Arm>Teze 210 mg Q4W|Placebo)' # named groups
        #     r'.*(Week \d+)'
        #     r' - (Teze 210 mg Q4W|Placebo)'
        #     r'.*(Week \d+)'
        # )

    def get_contrast(self, factor, levels, context=None, *, method=None, adjust=None):
        """Looks up a single pairwise contrast from `self.results.contrasts`.

        Args:
            factor (str): the predictor whose two levels are being compared (must be one
                of the predictors in the fitted `contrast_spec`, e.g. 'group').
            levels (tuple): `(level_new, level_ref)` -- the two levels of `factor` being
                compared, in the same order as the underlying contrast (matching
                `revpairwise`'s "new / old" or "new - old" convention).
            context (dict, optional): additional predictor -> value pairs that must be
                held fixed (equal on both sides of the contrast), e.g.
                `{'AVISIT': 'Week 24', 'arm_abbr': 'TzH'}`. Use `None` (default) or `{}`
                when there are no other contrasted factors (e.g. a single-factor model).
            method, adjust (str, optional): only consider contrasts made with this `add_contrasts` method and
                adjustment. Needed when contrasts of several of them were collected with `append=True` and the
                same comparison appears more than once.
        Returns:
            pandas.Series: the single matching row of `self.results.contrasts` (with all
                of its columns, e.g. `estimate`, `conf.low`, `conf.high`, `statistic`,
                `p.value`), or `None` if that combination wasn't estimated (e.g. a sparse
                cell that doesn't appear in the data).

        Raises:
            ValueError: if `factor` or a `context` key isn't a predictor that was actually
                expanded into `self.results.contrasts` (e.g. a typo, or the contrasts were
                fit with a non-one-vs-one method such as `eff`/`del.eff`, which are never
                expanded -- see `add_contrasts`). Also raised if `factor` is also present
                in `context`, or if more than one row matches (indicating an ambiguous
                contrast specification).

        Example:
            # single-factor model (e.g. a cross-sectional comparison with no other
            # contrasted factors)
            model.get_contrast(factor='group', levels=('High', 'Low'))

            # multi-factor interaction model (e.g. arm_abbr * group * AVISIT), scoped to
            # one specific visit and one specific arm panel
            model.get_contrast(
                factor='group', levels=('ADO', 'ADL'),
                context={'AVISIT': 'Week 24', 'arm_abbr': 'TzH'},
            )
        """
        if context is None:
            context = {}
        if factor in context:
            raise ValueError(f'`factor` ({factor!r}) must not also appear in `context`.')

        contrasts = self.results.contrasts
        level_new, level_ref = levels

        # factor must differ between the two sides; every context entry must be equal
        # on both sides (i.e. "held fixed") -- both expressed the same way below so a
        # single loop can build the mask and validate column names uniformly.
        comparisons = {factor: (level_new, level_ref)} | {k: (v, v) for k, v in context.items()}

        mask = pd.Series(True, index=contrasts.index)
        for col, (val_left, val_right) in comparisons.items():
            if f'{col}_left' not in contrasts.columns:
                raise ValueError(
                    f'{col!r} is not a contrasted predictor. Available predictors: '
                    f'{self.results.predictors!r}. (Note: contrasts are only expanded for '
                    f'one-vs-one methods -- see add_contrasts().)'
                )
            mask &= (contrasts[f'{col}_left'] == val_left) & (contrasts[f'{col}_right'] == val_right)

        for column, wanted in (('method', method), ('adjust', adjust)):
            if wanted is not None:
                mask &= contrasts[column] == wanted

        matches = contrasts.loc[mask]
        if len(matches) == 0:
            return None
        if len(matches) > 1:
            raise ValueError(
                f'Ambiguous contrast match for factor={factor!r}, levels={levels}, context={context}; '
                f'pass `method` or `adjust` to choose among {len(matches)} matches.'
            )
        return matches.iloc[0]

    def __repr__(self):
        out = 'LinearModel'
        meta = []
        if 'model_name' in self.results:
            meta.append(f'model_name={self.results["model_name"]}')
        if 'formula' in self.results:
            meta.append(f'formula={self.results["formula"]}')
        if len(meta) != 0:
            out += '(' + ', '.join(meta) + ')'
        return out
