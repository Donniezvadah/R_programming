// ---- hmm-stan ----
data {
  int<lower=1> n;
  int<lower=1> m;
  array[n] int<lower=0> x;
}
parameters {
  positive_ordered[m] lambda;          // the ordering removes label switching
  array[m] simplex[m] G;               // rows of the transition matrix
}
transformed parameters {
  matrix[m, n] log_p;                  // log emission probabilities
  matrix[m, m] Gamma;
  for (j in 1:m) {
    for (t in 1:n) log_p[j, t] = poisson_lpmf(x[t] | lambda[j]);
    Gamma[j] = to_row_vector(G[j]);
  }
}
model {
  lambda ~ gamma(2, 0.1);
  for (i in 1:m) G[i] ~ dirichlet(rep_vector(1, m));
  target += hmm_marginal(log_p, Gamma, rep_vector(1.0 / m, m));
}
generated quantities {
  array[n] int z = hmm_latent_rng(log_p, Gamma, rep_vector(1.0 / m, m));   // FFBS
}
