#' Bayesian linear regression by Gibbs sampling
#'
#' Independent normal priors on the coefficients and an inverse-gamma prior on
#' the error variance.
#'
#' @param formula,data A model formula and a data frame, as in [stats::lm()].
#' @param n_iter,warmup Number of draws to keep and to discard.
#' @param prior_sd Prior standard deviation of every coefficient.
#' @param a,b Shape and rate of the inverse-gamma prior on the error variance.
#' @return An object of class `gibbs_lm`: a list with a matrix `beta` and a
#'   vector `sigma` of posterior draws.
#' @examples
#' fit <- gibbs_lm(mpg ~ wt, mtcars, n_iter = 500, prior_sd = 100)
#' fit
#' @export
gibbs_lm <- function(
  formula,
  data,
  n_iter = 4000,
  warmup = 500,
  prior_sd = 10,
  a = 2,
  b = 1
) {
  mf <- stats::model.frame(formula, data)
  X <- stats::model.matrix(formula, mf)
  y <- stats::model.response(mf)
  stopifnot(
    "the response must be numeric" = is.numeric(y),
    "n_iter must be a positive whole number" = length(n_iter) == 1 &&
      n_iter >= 1 &&
      n_iter == round(n_iter),
    "warmup must be zero or more" = length(warmup) == 1 && warmup >= 0,
    "prior_sd, a and b must be positive" = prior_sd > 0 && a > 0 && b > 0
  )
  out <- gibbs_lm_cpp(
    X,
    as.numeric(y),
    as.integer(n_iter),
    as.integer(warmup),
    prior_sd,
    a,
    b
  )
  colnames(out$beta) <- colnames(X)
  out$sigma <- as.vector(out$sigma)
  out$call <- match.call()
  structure(out, class = "gibbs_lm")
}

#' @export
summary.gibbs_lm <- function(object, prob = 0.95, ...) {
  d <- cbind(object$beta, sigma = object$sigma)
  q <- c((1 - prob) / 2, (1 + prob) / 2)
  t(apply(d, 2, function(v) {
    c(mean = mean(v), sd = stats::sd(v), stats::quantile(v, q))
  }))
}

#' @export
print.gibbs_lm <- function(x, digits = 3, ...) {
  cat("Bayesian linear regression,", nrow(x$beta), "draws\n\n")
  print(round(summary(x), digits))
  invisible(x)
}
