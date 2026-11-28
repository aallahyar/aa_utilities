# Plain-R reference for `LinearModel`: fits every case of `scenarios.py` the way an analyst would write it in R,
# and stores the results for the comparison. Nothing here goes through `RSpace` or `LinearModel`.
#
# usage: Rscript reference.R <workdir>      (<workdir> holds `spec.json` and `data/*.tsv`, written by scenarios.py)

args <- commandArgs(trailingOnly = TRUE)
workdir <- args[1]

suppressPackageStartupMessages({
    library(jsonlite)
    library(emmeans)
    library(mmrm) # registers its `emmeans` extension
})

spec <- fromJSON(file.path(workdir, "spec.json"), simplifyVector = FALSE)
dir.create(file.path(workdir, "out"), showWarnings = FALSE)

read_dataset <- function(name) {
    columns <- spec$datasets[[name]]$columns
    classes <- vapply(columns, function(column) if (column$type == "factor") "character" else column$type, "")
    df <- read.delim(
        file.path(workdir, "data", paste0(name, ".tsv")),
        sep = "\t", quote = "\"", na.strings = "NA", stringsAsFactors = FALSE,
        colClasses = classes, check.names = FALSE, fileEncoding = "UTF-8"
    )
    for (column_name in names(columns)) {
        column <- columns[[column_name]]
        if (column$type != "factor") next
        df[[column_name]] <- if (is.null(column$levels)) factor(df[[column_name]]) else factor(df[[column_name]], levels = unlist(column$levels))
    }
    df
}

write_table <- function(df, path) {
    for (column_name in names(df)) { # broom returns `null.value` of offset models as a matrix column
        if (is.matrix(df[[column_name]])) df[[column_name]] <- as.vector(df[[column_name]])
    }
    write.table(df, path, sep = "\t", row.names = FALSE, quote = TRUE, na = "NA", qmethod = "double", fileEncoding = "UTF-8")
}

fit_model <- function(case, df, formula) {
    switch(case$model,
        lm = lm(formula, data = df),
        logistic = glm(formula, family = binomial(link = "logit"), data = df),
        negbin = MASS::glm.nb(formula, data = df, link = log),
        mmrm = mmrm::mmrm(formula, data = df, method = "Kenward-Roger"),
        stop("unknown model: ", case$model)
    )
}

coefficient_table <- function(case, fit, ci) {
    if (case$model == "mmrm") {
        summary_table <- summary(fit)$coefficients
        bounds <- confint(fit, level = ci)
        return(data.frame(
            term = rownames(summary_table), estimate = summary_table[, "Estimate"], std.error = summary_table[, "Std. Error"],
            df = summary_table[, "df"], statistic = summary_table[, "t value"], p.value = summary_table[, "Pr(>|t|)"],
            conf.low = bounds[, 1], conf.high = bounds[, 2], row.names = NULL
        ))
    }
    tidy_args <- if (is.null(ci)) list(conf.int = FALSE) else list(conf.int = TRUE, conf.level = ci)
    if (case$model == "negbin") tidy_args$exponentiate <- isTRUE(case$exponentiate)
    as.data.frame(do.call(broom::tidy, c(list(fit), tidy_args)))
}

run_case <- function(case) {
    case_dir <- file.path(workdir, "out", case$name)
    dir.create(case_dir, showWarnings = FALSE)
    meta <- list(error = NULL)
    seen_warnings <- character(0)

    outcome <- tryCatch(
        withCallingHandlers({
            df <- read_dataset(case$dataset)
            for (factor_name in names(case$references)) df[[factor_name]] <- relevel(df[[factor_name]], ref = case$references[[factor_name]])
            formula <- as.formula(case$formula)
            fit_ci <- if (isTRUE(case$no_fit_ci)) NULL else case$ci

            fit <- fit_model(case, df, formula)
            meta$formula <- paste(trimws(deparse(formula(fit))), collapse = " ")
            meta$n_observations <- if (case$model == "mmrm") mmrm::component(fit)[["n_obs"]] else nobs(fit)
            if (case$model == "mmrm") meta$n_subjects <- mmrm::component(fit)[["n_subjects"]]
            if (case$model == "negbin") meta$theta <- summary(fit)$theta
            write_table(coefficient_table(case, fit, fit_ci), file.path(case_dir, "coefs.tsv"))

            if (!is.null(case$emmeans)) {
                emm_args <- list(fit, specs = as.formula(paste("~", case$emmeans)), type = case$scale, level = case$ci, rg.limit = 100000)
                for (key in names(case$emm_kws)) {
                    value <- case$emm_kws[[key]]
                    emm_args[[key]] <- if (is.character(value)) eval(parse(text = value)) else value
                }
                emm <- do.call(emmeans::emmeans, emm_args)
                write_table(as.data.frame(broom::tidy(emm, conf.int = TRUE, conf.level = case$ci)), file.path(case_dir, "emmeans.tsv"))

                for (position in seq_along(case$contrasts)) {
                    contrast_spec <- case$contrasts[[position]]
                    contrast <- emmeans::contrast(emm, method = contrast_spec$method, adjust = contrast_spec$adjust)
                    table <- as.data.frame(broom::tidy(contrast, conf.int = TRUE, conf.level = case$ci))
                    # broom calls the p-value `adj.p.value` once an adjustment is applied; emmeans itself keeps `p.value`
                    names(table)[names(table) == "adj.p.value"] <- "p.value"
                    write_table(table, file.path(case_dir, sprintf("contrasts_%d.tsv", position)))
                    write_table(as.data.frame(coef(contrast), check.names = FALSE), file.path(case_dir, sprintf("contrasts_%d_coef.tsv", position)))
                }
            }
            "ok"
        }, warning = function(w) {
            seen_warnings <<- c(seen_warnings, conditionMessage(w))
            invokeRestart("muffleWarning")
        }),
        error = function(e) conditionMessage(e)
    )
    if (!identical(outcome, "ok")) meta$error <- outcome
    meta$warnings <- as.list(seen_warnings)
    write_json(meta, file.path(case_dir, "meta.json"), auto_unbox = TRUE, null = "null", digits = NA)
}

for (case in spec$cases) {
    cat("reference:", case$name, "\n")
    run_case(case)
}
