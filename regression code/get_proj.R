#!/usr/bin/env Rscript

library(projpred)

args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 1) {
  stop("Usage: Rscript get_proj.R <varsel_path> [ndraws]")
}

varsel_path <- args[1]
ndraws <- if (length(args) >= 2) as.integer(args[2]) else 4000

if (!file.exists(varsel_path)) {
  stop("File not found: ", varsel_path)
}

message("Loading varsel object from: ", varsel_path)
vs <- readRDS(varsel_path)

message("Getting suggested size...")
size <- projpred::suggest_size(vs)

if (is.na(size)) {
  stop("suggest_size returned NA for: ", varsel_path)
}

if (size == vs$nterms_max) {
  warning("suggest_size returned nterms_max (", size, ") which likely means ",
          "the criterion could not be met. Proceeding with nterms_max = ", size)
}

predictor_terms <- vs$search_path$predictor_ranking[seq_len(size)]

if (length(predictor_terms) == 0) {
  stop("No predictor terms extracted for size ", size, " in: ", varsel_path)
}

message("Selected ", size, " terms: ", paste(predictor_terms, collapse = ", "))
message("Running project() with ndraws = ", ndraws, "...")

submodel <- project(vs,
                    predictor_terms = predictor_terms,
                    refit_prj = TRUE,
                    ndraws = ndraws)

out_path <- file.path(
  'results',
  paste0(tools::file_path_sans_ext(basename(varsel_path)), "-proj.rds")
)

message("Stripping fit objects to reduce file size...")
saveRDS(list(
  draws = as.matrix(submodel),
  predictor_terms = submodel$predictor_terms,
  wdraws_prj = submodel$wdraws_prj,
  const_wdraws_prj = submodel$const_wdraws_prj,
  outdmin = lapply(submodel$outdmin, function(fit_s) {
    fit_s$call <- NULL
    fit_s$model <- NULL
    fit_s$residuals <- NULL
    fit_s$fitted.values <- NULL
    fit_s$y <- NULL
    fit_s$weights <- NULL
    fit_s$prior.weights <- NULL
    fit_s$hat <- NULL
    fit_s$R <- NULL
    fit_s
  })
), out_path)

message("Saved to: ", out_path)