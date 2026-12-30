# hmm_core.R: a Poisson hidden Markov model in plain R
# Notation: x = observations, m = number of states, n = length(x)
#   lambda = state means, Gamma = transition matrix, delta = initial distribution

## ---- data ----
earthquakes <- data.frame(
  year = 1900:2006,
  count = c(
    13, 14, 8, 10, 16, 26, 32, 27, 18, 32, 36, 24, 22, 23, 22, 18, 25, 21, 21, 14,
    8, 11, 14, 23, 18, 17, 19, 20, 22, 19, 13, 26, 13, 14, 22, 24, 21, 22, 26, 21,
    23, 24, 27, 41, 31, 27, 35, 26, 28, 36, 39, 21, 17, 22, 17, 19, 15, 34, 10, 15,
    22, 18, 15, 20, 15, 22, 19, 16, 30, 27, 29, 23, 20, 16, 21, 21, 25, 16, 18, 15,
    18, 14, 10, 15, 8, 15, 6, 11, 8, 7, 18, 16, 13, 12, 13, 20, 15, 16, 12, 18, 15,
    16, 13, 15, 16, 11, 11
  )
)

## ---- stationary ----
stationary_dist <- function(Gamma) {
  m <- nrow(Gamma)
  solve(t(diag(m) - Gamma + 1), rep(1, m))
}

## ---- simulate ----
simulate_hmm <- function(n, lambda, Gamma, delta = stationary_dist(Gamma)) {
  m <- length(lambda)
  z <- integer(n)
  z[1] <- sample.int(m, 1, prob = delta)
  for (t in seq_len(n)[-1]) {
    z[t] <- sample.int(m, 1, prob = Gamma[z[t - 1], ])
  }
  list(z = z, x = rpois(n, lambda[z]))
}

## ---- loglik-naive ----
loglik_naive <- function(x, lambda, Gamma, delta) {
  alpha <- delta * dpois(x[1], lambda)
  for (t in seq_along(x)[-1]) {
    alpha <- drop(alpha %*% Gamma) * dpois(x[t], lambda)
  }
  log(sum(alpha))
}

## ---- forward ----
# phi[t, j] = Pr(z_t = j | x_1..x_t);  log_c[t] = log p(x_t | x_1..x_{t-1})
forward <- function(x, lambda, Gamma, delta) {
  n <- length(x)
  m <- length(lambda)
  phi <- matrix(0, n, m)
  log_c <- numeric(n)
  pred <- delta # one-step-ahead state probabilities
  for (t in seq_len(n)) {
    lp <- if (is.na(x[t])) rep(0, m) else dpois(x[t], lambda, log = TRUE)
    k <- max(lp) # log-sum-exp guard
    w <- pred * exp(lp - k)
    phi[t, ] <- w / sum(w)
    log_c[t] <- k + log(sum(w))
    pred <- drop(phi[t, ] %*% Gamma)
  }
  list(phi = phi, log_c = log_c, loglik = sum(log_c))
}

## ---- backward ----
# u[t, j]   = Pr(z_t = j | all x);   V[i, j] = expected number of i -> j moves
smooth_states <- function(x, lambda, Gamma, delta) {
  f <- forward(x, lambda, Gamma, delta)
  n <- length(x)
  m <- length(lambda)
  u <- f$phi
  V <- matrix(0, m, m)
  for (t in (n - 1):1) {
    pred <- drop(f$phi[t, ] %*% Gamma) # Pr(z_{t+1} | x_1..x_t)
    ratio <- u[t + 1, ] / pred
    xi <- (f$phi[t, ] * Gamma) * rep(ratio, each = m)
    V <- V + xi
    u[t, ] <- rowSums(xi)
  }
  list(u = u, V = V, phi = f$phi, loglik = f$loglik)
}

## ---- viterbi ----
viterbi <- function(x, lambda, Gamma, delta) {
  n <- length(x)
  m <- length(lambda)
  lp <- outer(x, lambda, dpois, log = TRUE)
  lG <- log(Gamma)
  score <- log(delta) + lp[1, ]
  back <- matrix(0L, n, m)
  for (t in 2:n) {
    cand <- score + lG # cand[i, j]: best path ending i, then i -> j
    back[t, ] <- max.col(t(cand), ties.method = "first")
    score <- cand[cbind(back[t, ], 1:m)] + lp[t, ]
  }
  z <- integer(n)
  z[n] <- which.max(score)
  for (t in (n - 1):1) {
    z[t] <- back[t + 1, z[t + 1]]
  }
  z
}

## ---- transforms ----
# working parameters: eta = log(lambda), tau_ij = log(gamma_ij / gamma_ii), i != j
to_working <- function(lambda, Gamma) {
  m <- length(lambda)
  tau <- log(Gamma / diag(Gamma))
  c(log(lambda), if (m > 1) t(tau)[!diag(m)]) # off-diagonals, row by row
}
to_natural <- function(w, m) {
  lambda <- exp(w[seq_len(m)])
  G <- diag(m)
  if (m > 1) {
    tG <- t(G)
    tG[!diag(m)] <- exp(w[-seq_len(m)])
    G <- t(tG)
  }
  list(lambda = lambda, Gamma = G / rowSums(G))
}

## ---- start-values ----
start_values <- function(x, m) {
  q <- quantile(x, (2 * seq_len(m) - 1) / (2 * m), names = FALSE)
  G <- matrix(0.1 / max(m - 1, 1), m, m)
  diag(G) <- if (m > 1) 0.9 else 1
  list(lambda = pmax(q, 0.1), Gamma = G)
}

## ---- direct-ml ----
fit_direct <- function(x, m, stationary = FALSE, start = start_values(x, m)) {
  nll <- function(w) {
    p <- to_natural(w, m)
    d <- if (stationary) stationary_dist(p$Gamma) else rep(1 / m, m)
    -forward(x, p$lambda, p$Gamma, d)$loglik
  }
  o <- nlm(nll, to_working(start$lambda, start$Gamma), hessian = TRUE, iterlim = 500)
  c(
    to_natural(o$estimate, m),
    list(loglik = -o$minimum, w = o$estimate, hessian = o$hessian, code = o$code)
  )
}

## ---- em ----
fit_em <- function(
  x,
  m,
  start = start_values(x, m),
  delta = rep(1 / m, m),
  tol = 1e-8,
  max_iter = 2000
) {
  lambda <- start$lambda
  Gamma <- start$Gamma
  trace <- numeric(0)
  for (iter in seq_len(max_iter)) {
    s <- smooth_states(x, lambda, Gamma, delta) # E step
    trace <- c(trace, s$loglik)
    lambda <- colSums(s$u * x) / colSums(s$u) # M step: weighted means
    Gamma <- s$V / rowSums(s$V) # M step: normalised counts
    if (iter > 1 && diff(tail(trace, 2)) < tol) break
  }
  list(lambda = lambda, Gamma = Gamma, loglik = tail(trace, 1), trace = trace)
}

## ---- cavi ----
fit_vb <- function(x, m, a = 2, b = 0.1, conc = 1, tol = 1e-9, max_iter = 2000) {
  n <- length(x)
  delta <- rep(1 / m, m)
  s0 <- start_values(x, m)
  A <- rep(1, m) * a
  B <- rep(b, m) # Gamma(A, B) for each lambda
  s <- smooth_states(x, s0$lambda, s0$Gamma, delta) # initial responsibilities
  elbo <- numeric(0)
  kl_gamma <- function(A, B) {
    sum(
      (A - a) *
        digamma(A) -
        lgamma(A) +
        lgamma(a) +
        a * (log(B) - log(b)) +
        A * (b - B) / B
    )
  }
  kl_dir <- function(D) {
    sum(apply(D, 1, function(d) {
      lgamma(sum(d)) -
        sum(lgamma(d)) -
        lgamma(m * conc) +
        m * lgamma(conc) +
        sum((d - conc) * (digamma(d) - digamma(sum(d))))
    }))
  }
  for (iter in seq_len(max_iter)) {
    A <- a + colSums(s$u * x)
    B <- b + colSums(s$u) # q(lambda_j) = Gamma(A_j, B_j)
    D <- conc + s$V # q(Gamma_i)  = Dirichlet(D_i)
    # geometric-mean parameters fed back to forward-backward
    log_lam <- digamma(A) - log(B)
    G_tilde <- exp(digamma(D) - digamma(rowSums(D)))
    logp <- outer(x, log_lam) - rep(A / B, each = n) - lgamma(x + 1)
    s <- smooth_generic(logp, G_tilde, delta)
    elbo <- c(elbo, s$loglik - kl_gamma(A, B) - kl_dir(D))
    if (iter > 1 && abs(diff(tail(elbo, 2))) < tol) break
  }
  list(
    A = A,
    B = B,
    D = D,
    elbo = elbo,
    u = s$u,
    lambda = A / B,
    Gamma = D / rowSums(D)
  )
}

## ---- smooth-generic ----
# forward-backward for arbitrary log emissions and sub-stochastic transitions
smooth_generic <- function(logp, G, delta) {
  n <- nrow(logp)
  m <- ncol(logp)
  al <- matrix(0, n, m)
  be <- matrix(1, n, m)
  cc <- numeric(n)
  k <- apply(logp, 1, max)
  P <- exp(logp - k)
  a <- delta * P[1, ]
  cc[1] <- sum(a)
  al[1, ] <- a / cc[1]
  for (t in 2:n) {
    a <- drop(al[t - 1, ] %*% G) * P[t, ]
    cc[t] <- sum(a)
    al[t, ] <- a / cc[t]
  }
  V <- matrix(0, m, m)
  for (t in (n - 1):1) {
    e <- P[t + 1, ] * be[t + 1, ]
    be[t, ] <- drop(G %*% e) / cc[t + 1]
    V <- V + (al[t, ] %o% e) * G / cc[t + 1]
  }
  list(u = al * be, V = V, loglik = sum(log(cc) + k))
}
