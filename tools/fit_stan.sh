#!/usr/bin/env bash
# Fit hmm/code/hmm.stan with CmdStan and save the summary used in hmm/08-hmc.qmd.
# Usage: CMDSTAN=/path/to/cmdstan bash tools/fit_stan.sh   (run from the project root)
set -euo pipefail
work=$(mktemp -d); cp hmm/code/hmm.stan "$work/hmm.stan"
Rscript -e 'source("hmm/code/hmm_core.R"); cat(jsonlite::toJSON(list(n = 107, m = 2, x = earthquakes$count), auto_unbox = TRUE))' > "$work/data.json"
make -C "$CMDSTAN" "$work/hmm"
for c in 1 2 3 4; do
  "$work/hmm" sample num_warmup=1000 num_samples=2000 random seed=2025 id=$c data file="$work/data.json" output file="$work/out$c.csv" refresh=0
done
Rscript -e '
  f <- commandArgs(TRUE); d <- lapply(f, read.csv, comment.char = "#")
  p <- c("lambda.1", "lambda.2", "G.1.2", "G.2.1")
  a <- posterior::as_draws_array(aperm(simplify2array(lapply(d, \(v) as.matrix(v[p]))), c(1, 3, 2)))
  s <- as.data.frame(posterior::summarise_draws(a, "mean", "sd", "rhat", "ess_bulk"))
  cat("divergences:", sum(sapply(d, \(v) sum(v$divergent__))), "\n"); print(s)
  write.csv(s, "hmm/code/stan_summary.csv", row.names = FALSE)' "$work"/out[1-4].csv
