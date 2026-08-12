from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class MethodFamily(StrEnum):
    DESCRIPTIVE = "descriptive"
    FREQUENTIST = "frequentist"
    BAYESIAN = "bayesian"
    CAUSAL = "causal"
    TIME_SERIES = "time_series"
    SURVIVAL = "survival"
    MULTILEVEL = "multilevel"
    META_ANALYSIS = "meta_analysis"
    SPATIAL = "spatial"
    SIGNAL = "signal_processing"
    MACHINE_LEARNING = "machine_learning"
    ROBUSTNESS = "robustness"


@dataclass(frozen=True)
class MethodSpec:
    name: str
    family: MethodFamily
    purpose: str
    assumptions: tuple[str, ...]
    minimum_diagnostics: tuple[str, ...]
    alternatives: tuple[str, ...] = ()


METHODS: dict[str, MethodSpec] = {}


def _add(
    name: str,
    family: MethodFamily,
    purpose: str,
    assumptions: tuple[str, ...],
    diagnostics: tuple[str, ...],
    alternatives: tuple[str, ...] = (),
) -> None:
    METHODS[name] = MethodSpec(name, family, purpose, assumptions, diagnostics, alternatives)


_add(
    "welch_t",
    MethodFamily.FREQUENTIST,
    "two-group mean comparison",
    ("independent observations",),
    ("effect size", "CI", "outliers"),
    ("mann_whitney", "permutation_test"),
)
_add(
    "paired_t",
    MethodFamily.FREQUENTIST,
    "paired mean comparison",
    ("paired observations",),
    ("paired differences", "CI"),
    ("wilcoxon_signed_rank",),
)
_add(
    "linear_regression",
    MethodFamily.FREQUENTIST,
    "conditional mean modelling",
    ("linearity", "independent errors"),
    ("residuals", "heteroskedasticity", "influence", "collinearity"),
    ("robust_regression", "GAM"),
)
_add(
    "logistic_regression",
    MethodFamily.FREQUENTIST,
    "binary outcome modelling",
    ("independent observations", "correct link"),
    ("calibration", "separation", "discrimination"),
    ("penalized_logistic",),
)
_add(
    "bootstrap",
    MethodFamily.ROBUSTNESS,
    "sampling uncertainty without parametric SE formula",
    ("representative resampling unit",),
    ("resample unit", "seed", "interval method"),
)
_add(
    "permutation_test",
    MethodFamily.ROBUSTNESS,
    "randomization-based null test",
    ("exchangeability under null",),
    ("permutation scheme", "Monte Carlo error"),
)
_add(
    "hierarchical_model",
    MethodFamily.MULTILEVEL,
    "partial pooling across grouped observations",
    ("exchangeability conditional on hierarchy",),
    ("group counts", "random-effect distribution", "posterior/predictive checks"),
    ("GEE", "fixed_effects"),
)
_add(
    "bayesian_regression",
    MethodFamily.BAYESIAN,
    "posterior inference for regression parameters",
    ("likelihood adequate", "priors declared"),
    ("prior predictive", "R-hat", "ESS", "posterior predictive"),
)
_add(
    "difference_in_differences",
    MethodFamily.CAUSAL,
    "policy/intervention effect from treated/control trends",
    ("parallel trends", "no anticipation"),
    ("pre-trends", "event study", "placebo timing"),
    ("synthetic_control", "matching"),
)
_add(
    "instrumental_variables",
    MethodFamily.CAUSAL,
    "effect identification using exogenous instrument",
    ("relevance", "exclusion", "independence"),
    ("first-stage strength", "overidentification if applicable", "weak-IV robust inference"),
)
_add(
    "regression_discontinuity",
    MethodFamily.CAUSAL,
    "local effect at assignment cutoff",
    ("continuity", "no precise manipulation"),
    ("density test", "bandwidth sensitivity", "covariate balance"),
)
_add(
    "doubly_robust_ate",
    MethodFamily.CAUSAL,
    "ATE from outcome and propensity models",
    ("ignorability", "positivity"),
    ("overlap", "balance", "nuisance cross-fitting"),
    ("TMLE", "matching"),
)
_add(
    "interrupted_time_series",
    MethodFamily.TIME_SERIES,
    "intervention effect in longitudinal series",
    ("stable measurement", "modelled autocorrelation"),
    ("ACF", "seasonality", "placebo dates"),
)
_add(
    "arima",
    MethodFamily.TIME_SERIES,
    "forecast stationary/differenced time series",
    ("residual stationarity",),
    ("ACF/PACF", "residual whiteness", "rolling validation"),
    ("state_space",),
)
_add(
    "state_space",
    MethodFamily.TIME_SERIES,
    "latent dynamic process inference",
    ("state/observation model adequacy",),
    ("innovations", "identifiability", "smoothing diagnostics"),
)
_add(
    "cox_ph",
    MethodFamily.SURVIVAL,
    "hazard-ratio estimation with censoring",
    ("proportional hazards", "noninformative censoring"),
    ("Schoenfeld residuals", "influential cases"),
    ("AFT", "time_varying_cox"),
)
_add(
    "random_effects_meta_analysis",
    MethodFamily.META_ANALYSIS,
    "pool heterogeneous study effects",
    ("commensurable estimands",),
    ("tau2", "I2", "influence", "publication bias sensitivity"),
)
_add(
    "spatial_regression",
    MethodFamily.SPATIAL,
    "regression with spatial dependence",
    ("spatial structure specified",),
    ("Moran residuals", "variogram", "spatial CV"),
)
_add(
    "fft_spectral",
    MethodFamily.SIGNAL,
    "frequency-domain signal characterization",
    ("sampling adequate",),
    ("window/leakage", "Nyquist", "spectral uncertainty"),
)
_add(
    "cross_validation",
    MethodFamily.MACHINE_LEARNING,
    "out-of-sample predictive evaluation",
    ("split reflects deployment",),
    ("leakage", "group/time split", "uncertainty across folds"),
)


def recommend_methods(
    *,
    randomized: bool = False,
    longitudinal: bool = False,
    grouped: bool = False,
    binary_outcome: bool = False,
    causal: bool = False,
    cutoff_assignment: bool = False,
    instrument_available: bool = False,
) -> tuple[MethodSpec, ...]:
    names: list[str] = []
    if causal and cutoff_assignment:
        names.append("regression_discontinuity")
    elif causal and instrument_available:
        names.append("instrumental_variables")
    elif causal and longitudinal:
        names.append("difference_in_differences")
    elif causal:
        names.append("doubly_robust_ate")
    elif binary_outcome:
        names.append("logistic_regression")
    else:
        names.append("linear_regression")
    if grouped:
        names.append("hierarchical_model")
    if longitudinal:
        names.append("state_space")
    if randomized:
        names.append("permutation_test")
    return tuple(METHODS[n] for n in dict.fromkeys(names))


# v0.4 specialist-depth additions
for _args in [
    (
        "one_way_anova",
        MethodFamily.FREQUENTIST,
        "multi-group mean comparison",
        ("independent observations", "approximately normal residuals", "homoscedasticity"),
        ("Levene test", "effect size", "post-hoc multiplicity"),
        ("kruskal_wallis",),
    ),
    (
        "kruskal_wallis",
        MethodFamily.FREQUENTIST,
        "rank-based multi-group comparison",
        ("independent observations",),
        ("epsilon squared", "pairwise post-hoc"),
        ("one_way_anova",),
    ),
    (
        "chi_square",
        MethodFamily.FREQUENTIST,
        "association between categorical variables",
        ("independent counts", "adequate expected counts"),
        ("expected counts", "Cramer's V"),
        ("fisher_exact",),
    ),
    (
        "poisson_glm",
        MethodFamily.FREQUENTIST,
        "count/rate outcome modelling",
        ("count process", "log link", "mean-variance adequacy"),
        ("dispersion", "influence", "zero inflation"),
        ("negative_binomial",),
    ),
    (
        "quantile_regression",
        MethodFamily.ROBUSTNESS,
        "conditional quantile modelling",
        ("independent observations",),
        ("quantile sensitivity", "bootstrap SE"),
        ("linear_regression",),
    ),
    (
        "cluster_robust_ols",
        MethodFamily.ROBUSTNESS,
        "regression with clustered dependence",
        ("independent clusters",),
        ("cluster count", "small-cluster correction"),
        ("hierarchical_model",),
    ),
    (
        "propensity_ipw",
        MethodFamily.CAUSAL,
        "ATE via inverse probability weighting",
        ("conditional exchangeability", "positivity", "correct propensity model"),
        ("overlap", "effective sample size", "balance"),
        ("doubly_robust_ate", "TMLE"),
    ),
    (
        "propensity_matching",
        MethodFamily.CAUSAL,
        "ATT via matched propensity scores",
        ("conditional exchangeability", "positivity"),
        ("balance", "match rate", "caliper sensitivity"),
        ("propensity_ipw",),
    ),
    (
        "double_machine_learning",
        MethodFamily.CAUSAL,
        "cross-fitted doubly robust causal estimation",
        ("conditional exchangeability", "positivity"),
        ("cross-fitting", "nuisance diagnostics", "overlap"),
        ("TMLE",),
    ),
    (
        "tmle",
        MethodFamily.CAUSAL,
        "targeted maximum likelihood ATE",
        ("conditional exchangeability", "positivity"),
        ("clever covariate", "nuisance fit", "influence curve"),
        ("double_machine_learning",),
    ),
    (
        "synthetic_control",
        MethodFamily.CAUSAL,
        "comparative case-study intervention effect",
        ("convex-hull comparability", "no anticipation"),
        ("pre-treatment RMSPE", "placebo units", "weight concentration"),
        ("difference_in_differences",),
    ),
]:
    if _args[0] not in METHODS:
        _add(*_args)
for _args in [
    (
        "robust_regression",
        MethodFamily.ROBUSTNESS,
        "Huber robust linear regression",
        ("independent observations",),
        ("scale", "influence", "residuals"),
        ("linear_regression",),
    ),
    (
        "negative_binomial",
        MethodFamily.FREQUENTIST,
        "overdispersed count regression",
        ("count outcome", "log link"),
        ("dispersion", "zero inflation", "influence"),
        ("poisson_glm",),
    ),
    (
        "gee",
        MethodFamily.MULTILEVEL,
        "population-averaged correlated outcome regression",
        ("clustered observations",),
        ("working correlation", "cluster count", "robust SE"),
        ("hierarchical_model",),
    ),
    (
        "holt_winters",
        MethodFamily.TIME_SERIES,
        "level/trend/seasonal forecasting",
        ("stable seasonal structure",),
        ("rolling error", "residuals", "seasonality"),
        ("arima",),
    ),
    (
        "periodogram",
        MethodFamily.SIGNAL,
        "spectral density and dominant frequency",
        ("sampling rate known", "sufficient record length"),
        ("window/leakage", "frequency resolution"),
        ("fft_spectral",),
    ),
    (
        "morans_i",
        MethodFamily.SPATIAL,
        "global spatial autocorrelation",
        ("weights matrix meaningful",),
        ("weight sensitivity", "permutation reference"),
        ("spatial_regression",),
    ),
    (
        "multiple_imputation",
        MethodFamily.ROBUSTNESS,
        "missing-data uncertainty propagation",
        ("imputation model adequate", "missingness mechanism considered"),
        ("missingness pattern", "between-imputation variance"),
        ("complete_case",),
    ),
    (
        "mediation",
        MethodFamily.CAUSAL,
        "decompose total effect into direct/indirect components",
        ("sequential ignorability",),
        ("mediator-outcome confounding", "sensitivity"),
        ("interventional_effects",),
    ),
    (
        "event_study",
        MethodFamily.CAUSAL,
        "dynamic effects around treatment timing",
        ("parallel trends", "no anticipation"),
        ("pretrend", "reference period", "simultaneous inference"),
        ("difference_in_differences",),
    ),
]:
    if _args[0] not in METHODS:
        _add(*_args)

# v0.5 specialist-parity additions
for _args in [
    (
        "wilcoxon_signed_rank",
        MethodFamily.FREQUENTIST,
        "paired nonparametric location comparison",
        ("paired observations", "symmetric difference distribution for median interpretation"),
        ("zero differences", "effect size", "paired visualization"),
        ("paired_t",),
    ),
    (
        "friedman_test",
        MethodFamily.FREQUENTIST,
        "nonparametric repeated-measures comparison across >=3 conditions",
        ("matched blocks",),
        ("post-hoc multiplicity", "effect size"),
        ("repeated_measures_anova",),
    ),
    (
        "mixed_effects_linear",
        MethodFamily.MULTILEVEL,
        "linear mixed-effects modelling with partial pooling",
        ("conditional independence given random effects", "random-effect structure adequate"),
        ("convergence", "random-effect variance", "residuals"),
        ("gee", "cluster_robust_ols"),
    ),
    (
        "kaplan_meier",
        MethodFamily.SURVIVAL,
        "nonparametric survival function estimation",
        ("independent/noninformative censoring",),
        ("risk table", "censoring pattern", "confidence bands"),
        ("cox_ph",),
    ),
    (
        "bca_bootstrap",
        MethodFamily.ROBUSTNESS,
        "bias-corrected accelerated bootstrap interval",
        ("representative resampling unit",),
        ("bootstrap replicates", "jackknife acceleration", "seed"),
        ("bootstrap",),
    ),
    (
        "holm_adjustment",
        MethodFamily.ROBUSTNESS,
        "family-wise error control with Holm step-down correction",
        ("valid marginal p-values",),
        ("hypothesis family declaration",),
        ("bonferroni",),
    ),
    (
        "benjamini_yekutieli",
        MethodFamily.ROBUSTNESS,
        "false-discovery-rate control under arbitrary dependence",
        ("valid marginal p-values",),
        ("hypothesis family declaration", "adjusted q-values"),
        ("benjamini_hochberg",),
    ),
    (
        "g_computation",
        MethodFamily.CAUSAL,
        "parametric standardization/g-formula ATE",
        ("consistency", "conditional exchangeability", "positivity", "correct outcome model"),
        ("outcome model diagnostics", "overlap", "alternative estimators"),
        ("doubly_robust_ate", "tmle"),
    ),
    (
        "overlap_weighting",
        MethodFamily.CAUSAL,
        "causal effect in the empirical overlap population",
        ("consistency", "conditional exchangeability", "propensity model adequate"),
        ("propensity overlap", "effective sample size", "weighted balance"),
        ("propensity_ipw",),
    ),
    (
        "causal_identification",
        MethodFamily.CAUSAL,
        "DAG-based identification before estimation",
        ("declared DAG is acyclic and scientifically defensible",),
        (
            "d-separation",
            "minimal adjustment sets",
            "forbidden descendants",
            "front-door candidates",
        ),
        (),
    ),
    (
        "negative_control_test",
        MethodFamily.CAUSAL,
        "detect residual confounding/bias using negative controls",
        ("negative control shares bias structure but not causal pathway",),
        ("target-zero estimate", "confidence interval"),
        ("placebo_test",),
    ),
    (
        "heterogeneous_dr_effects",
        MethodFamily.CAUSAL,
        "doubly robust subgroup treatment-effect estimation",
        ("conditional exchangeability", "positivity", "predeclared subgroups"),
        ("subgroup sample size", "overlap", "multiplicity"),
        ("causal_forest",),
    ),
]:
    if _args[0] not in METHODS:
        _add(*_args)

# v0.5 econometric/heterogeneity parity additions
for _args in [
    (
        "panel_fixed_effects",
        MethodFamily.CAUSAL,
        "two-way fixed-effects panel estimation",
        (
            "strict exogeneity conditional on fixed effects",
            "TWFE weighting scientifically appropriate",
        ),
        ("clustered SE", "unit/time counts", "heterogeneous-treatment warning"),
        ("staggered_group_time_did",),
    ),
    (
        "staggered_group_time_did",
        MethodFamily.CAUSAL,
        "group-time ATT with not-yet-treated controls",
        ("parallel trends by cohort", "no anticipation"),
        ("pre-treatment placebo cells", "cohort-time support", "aggregation weights"),
        ("difference_in_differences",),
    ),
    (
        "bartik_iv",
        MethodFamily.CAUSAL,
        "shift-share/Bartik instrumental-variable estimation",
        ("shock/share exogeneity as justified", "exclusion", "relevance"),
        ("first stage", "shock/share diagnostics", "leave-one-out sensitivity"),
        ("instrumental_variables",),
    ),
    (
        "bunching_estimation",
        MethodFamily.CAUSAL,
        "excess-mass estimation near a kink/notch",
        ("smooth counterfactual density", "no unrelated density shock at cutoff"),
        ("bin-width sensitivity", "polynomial sensitivity", "excluded-region sensitivity"),
        ("regression_discontinuity",),
    ),
    (
        "fuzzy_rd",
        MethodFamily.CAUSAL,
        "local IV effect under incomplete treatment compliance at a cutoff",
        ("continuity", "no manipulation", "exclusion", "monotonicity"),
        ("first-stage discontinuity", "bandwidth sensitivity", "density/covariate checks"),
        ("regression_discontinuity",),
    ),
    (
        "orthogonal_cate_forest",
        MethodFamily.CAUSAL,
        "cross-fitted forest estimation of heterogeneous treatment effects",
        ("conditional exchangeability", "positivity", "stable nuisance learning"),
        ("cross-fitting", "overlap", "CATE stability", "honest holdout evaluation"),
        ("heterogeneous_dr_effects",),
    ),
]:
    if _args[0] not in METHODS:
        _add(*_args)

# v0.5 specialized-statistics breadth additions (faithfully named; approximations are explicit).
for _args in [
    (
        "latent_class_binary",
        MethodFamily.MULTILEVEL,
        "Bernoulli latent-class modelling for binary indicators",
        ("local independence conditional on class", "class count justified"),
        ("multiple starts", "BIC", "posterior classification uncertainty"),
        ("finite_mixture_regression",),
    ),
    (
        "finite_mixture_regression",
        MethodFamily.MULTILEVEL,
        "finite mixture of linear regressions",
        ("component-specific Gaussian residual model", "mixture identifiability"),
        ("multiple starts", "BIC", "responsibility uncertainty"),
        ("latent_class_binary",),
    ),
    (
        "specification_curve",
        MethodFamily.ROBUSTNESS,
        "predeclared multiverse/specification-curve analysis",
        ("specification set scientifically defensible",),
        ("full coefficient curve", "sign stability", "multiplicity/context"),
        ("multiverse_analysis",),
    ),
    (
        "bayesian_logistic_laplace",
        MethodFamily.BAYESIAN,
        "Bayesian logistic regression with Gaussian prior and Laplace approximation",
        ("posterior approximately Gaussian near mode", "prior declared"),
        ("convergence", "posterior SD", "sensitivity to prior"),
        ("full_mcmc_logistic",),
    ),
    (
        "pca",
        MethodFamily.DESCRIPTIVE,
        "principal-component dimension reduction",
        ("linear variance structure meaningful",),
        ("explained variance", "loading stability", "scaling choice"),
        ("factor_analysis",),
    ),
    (
        "partial_least_squares",
        MethodFamily.MACHINE_LEARNING,
        "supervised latent-component regression",
        ("deployment split representative",),
        ("cross-validation", "component sensitivity", "prediction error"),
        ("regularized_regression",),
    ),
    (
        "spline_additive_regression",
        MethodFamily.MACHINE_LEARNING,
        "nonlinear additive spline prediction with regularization",
        ("smooth additive structure useful",),
        ("cross-validation", "knot sensitivity", "residuals"),
        ("GAM",),
    ),
    (
        "observed_path_model",
        MethodFamily.MULTILEVEL,
        "observed-variable path analysis via equation system",
        (
            "equation-specific identification",
            "no omitted confounding for causal path interpretation",
        ),
        ("equation diagnostics", "indirect-effect uncertainty"),
        ("SEM",),
    ),
]:
    if _args[0] not in METHODS:
        _add(*_args)

# v0.6 depth additions
for _args in [
    (
        "multinomial_logit",
        MethodFamily.FREQUENTIST,
        "nominal multi-category outcome modelling",
        ("independent observations", "IIA considered"),
        ("class support", "calibration", "IIA sensitivity"),
        ("multinomial_probit",),
    ),
    (
        "ordinal_logit",
        MethodFamily.FREQUENTIST,
        "ordered outcome modelling",
        ("proportional odds", "independent observations"),
        ("parallel-slopes check", "category support"),
        ("partial_proportional_odds",),
    ),
    (
        "zero_inflated_poisson",
        MethodFamily.FREQUENTIST,
        "zero-inflated count modelling",
        ("separate structural-zero process", "count process adequate"),
        ("zero fit", "dispersion", "convergence"),
        ("negative_binomial",),
    ),
    (
        "factor_analysis",
        MethodFamily.MULTILEVEL,
        "latent-factor exploratory measurement model",
        ("continuous approximately factorable indicators",),
        ("factor count", "loading stability", "uniqueness"),
        ("pca",),
    ),
    (
        "rubins_rules",
        MethodFamily.ROBUSTNESS,
        "pool multiply-imputed estimates and uncertainty",
        ("proper imputations", "same estimand"),
        ("within/between variance", "fraction missing information"),
        ("multiple_imputation",),
    ),
    (
        "holm_bonferroni",
        MethodFamily.ROBUSTNESS,
        "strong FWER multiplicity control",
        ("valid marginal p-values",),
        ("number of hypotheses", "adjusted p-values"),
        ("benjamini_yekutieli",),
    ),
    (
        "benjamini_yekutieli",
        MethodFamily.ROBUSTNESS,
        "FDR control under arbitrary dependence",
        ("valid marginal p-values",),
        ("adjusted p-values", "dependency rationale"),
        ("benjamini_hochberg",),
    ),
    (
        "kaplan_meier_curve",
        MethodFamily.SURVIVAL,
        "nonparametric survival estimation",
        ("independent/noninformative censoring",),
        ("numbers at risk", "censoring", "confidence intervals"),
        ("cox_ph",),
    ),
    (
        "logrank_test",
        MethodFamily.SURVIVAL,
        "two-group survival-curve comparison",
        ("independent groups", "noninformative censoring"),
        ("events", "numbers at risk", "PH sensitivity"),
        ("cox_ph",),
    ),
    (
        "calibration_metrics",
        MethodFamily.MACHINE_LEARNING,
        "probabilistic prediction calibration evaluation",
        ("probabilities correspond to deployment distribution",),
        ("Brier", "log loss", "ECE", "calibration plot"),
        ("cross_validation",),
    ),
    (
        "nested_cross_validation",
        MethodFamily.MACHINE_LEARNING,
        "leakage-resistant model-selection/performance estimation",
        ("outer split represents deployment",),
        ("outer-fold variability", "all preprocessing nested"),
        ("cross_validation",),
    ),
    (
        "rosenbaum_bounds",
        MethodFamily.CAUSAL,
        "matched-pair hidden-bias sensitivity analysis",
        ("matched design", "bounded treatment odds bias"),
        ("Gamma curve", "sign-test bounds"),
        ("e_value",),
    ),
    (
        "simex_measurement_error",
        MethodFamily.CAUSAL,
        "measurement-error sensitivity/correction under classical error",
        ("classical additive measurement error", "error variance known/estimated"),
        ("lambda curve", "error-SD sensitivity"),
        ("validation_substudy",),
    ),
    (
        "selection_bias_grid",
        MethodFamily.CAUSAL,
        "selection/unmeasured-bias factor stress test",
        ("risk-ratio bias-factor parameterization",),
        ("bias grid", "tipping point"),
        ("e_value",),
    ),
    (
        "negative_control_battery",
        MethodFamily.CAUSAL,
        "falsify identification assumptions with negative controls/placebos",
        ("negative controls scientifically valid",),
        ("treatment NC", "outcome NC", "placebo timing"),
        ("placebo_test",),
    ),
]:
    if _args[0] not in METHODS:
        _add(*_args)
