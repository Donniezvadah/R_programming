# Installs what the site needs to re-run its code. Reading or publishing the site needs none of this.
pkgs <- c("Rcpp", "RcppArmadillo", "RcppParallel", "ggplot2", "patchwork", "ragg", "systemfonts", "scales",
          "rprojroot", "knitr", "rmarkdown", "bench", "posterior", "loo", "bridgesampling", "mvtnorm", "testthat",
          "jsonlite", "MASS", "forecast", "tseries", "lmtest", "kableExtra", "dplyr", "viridis", "extrafont", "gridExtra")
install.packages(setdiff(pkgs, rownames(installed.packages())))
install.packages("rcpp/gibbslm", repos = NULL, type = "source")
