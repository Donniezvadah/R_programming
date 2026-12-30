source(file.path(rprojroot::find_root("_quarto.yml"), "assets/theme.R"))
hmm_dir <- file.path(rprojroot::find_root("_quarto.yml"), "hmm/code")
knitr::read_chunk(file.path(hmm_dir, "hmm_core.R"))
source(file.path(rprojroot::find_root("_quarto.yml"), "assets/read_chunks.R"))
read_slash_chunks(file.path(hmm_dir, "hmm_samplers.cpp"))
read_slash_chunks(file.path(hmm_dir, "hmm.stan"))
source(file.path(hmm_dir, "hmm_core.R"))
Rcpp::sourceCpp(file.path(hmm_dir, "hmm_samplers.cpp"))
x <- earthquakes$count; n <- length(x)
# working-scale draws -> natural-scale data frame for the two-state model
as_natural <- function(d) data.frame(lambda1 = exp(d[, 1]), lambda2 = exp(d[, 2]),
                                     gamma12 = plogis(d[, 3]), gamma21 = plogis(d[, 4]))
par_lab <- c(lambda1 = "lambda[1]", lambda2 = "lambda[2]", gamma12 = "gamma[12]", gamma21 = "gamma[21]")
long <- function(df) data.frame(iter = rep(seq_len(nrow(df)), ncol(df)),
  par = factor(rep(names(df), each = nrow(df)), names(par_lab), par_lab), value = unlist(df, use.names = FALSE))
