test_that("a vague prior recovers least squares", {
  set.seed(1)
  fit <- gibbs_lm(mpg ~ wt + hp, mtcars, n_iter = 20000, prior_sd = 1000)
  ols <- lm(mpg ~ wt + hp, mtcars)
  mc_error <- 5 * apply(fit$beta, 2, sd) / sqrt(20000)
  expect_true(all(abs(colMeans(fit$beta) - coef(ols)) < mc_error))
})

test_that("a tight prior dominates the data", {
  set.seed(1)
  fit <- gibbs_lm(mpg ~ wt, mtcars, prior_sd = 1e-4)
  expect_true(all(abs(colMeans(fit$beta)) < 1e-3))
})

test_that("results are reproducible and inputs are untouched", {
  before <- mtcars
  set.seed(2)
  a <- gibbs_lm(mpg ~ wt, mtcars, n_iter = 50)
  set.seed(2)
  b <- gibbs_lm(mpg ~ wt, mtcars, n_iter = 50)
  expect_identical(a$beta, b$beta)
  expect_identical(before, mtcars)
})

test_that("bad input is refused", {
  expect_error(gibbs_lm(mpg ~ wt, mtcars, n_iter = -1), "n_iter")
  expect_error(gibbs_lm(mpg ~ wt, mtcars, prior_sd = 0), "positive")
})
