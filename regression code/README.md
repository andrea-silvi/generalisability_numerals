# Steps to refit the regression

1. Install `dplyr`, `readr` and `brms` from CRAN, and `cmdstanr` from https://stan-dev.r-universe.dev (it is not on CRAN), then run `cmdstanr::install_cmdstan()`.
2. Install `projpred` from the local directory provided here with `devtools`. This is a minimally modified version of `projpred` that allows for setting explicit `k`.
3. Run `fit_and_varsel.R` with either `SL` and `RL` as its sole argument to get the fit regression and variable selection objects.
4. Run `get_proj.R` on the `-varselobj` files to get projected estimates.
