library(dplyr)
library(readr)
library(brms)

task <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(task %in% c("RL", "SL"))

data_file <- paste0("data/measures_", task, "-exp_unif-th-1000-rw-2492.csv")

df <- read_csv(data_file)

fit_norm <- df %>%
  brm(
    test_learnability_AUC ~
      s(regularity_z, k=5) +
      s(weighted_processing_complexity_z, k=5) +
      s(weighted_morphosyntactic_complexity_z, k=5) +
      s(lexicon_size_z, k=5) +
      s(edit_distance_5_to_9_sum_z, k=5) +
      s(canonical_wrong_count_z, k=5),
    data = .,
    file = paste0(
      "results/", task,
      "-exp_unif-th-1000-rw-2492_k-5_6-rez-weprcoz-wemocoz-lesiz-eddi5to9suz-cawrcoz-varsel"
    ),
    family = gaussian(),
    seed = 182319,
    chains = 4,
    cores = 4,
    control = list(max_treedepth = 15, adapt_delta = 0.999),
    backend = "cmdstanr"
  )

varsel_obj <- projpred::cv_varsel(
  fit_norm,
  method = "forward",
  cv_method = "loo",
  seed = 42234,
  nterms_max = 6,
  verbose = 4,
  validate_search = FALSE,
  control = mgcv::gam.control(maxit=600)
)

saveRDS(
  varsel_obj,
  file = paste0(
    "results/", task,
    "-exp_unif-th-1000-rw-2492_k-5_6-rez-weprcoz-wemocoz-lesiz-eddi5to9suz-cawrcoz-varsel-varselobj.rds"
  )
)
