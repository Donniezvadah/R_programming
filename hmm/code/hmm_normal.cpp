// hmm_normal.cpp: Gibbs sampler for an HMM with normal emissions
// mu_j ~ N(0, s0^2), sigma_j^2 ~ InvGamma(a, b), row i of Gamma ~ Dirichlet(A_i.)
// States are reported in increasing order of sigma.
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
using arma::mat;
using arma::rowvec;
using arma::uvec;
using arma::vec;

// ---- normal-shared ----
double forward_filter(const mat& lp, const mat& G, mat& phi) {
  const arma::uword n = lp.n_rows, m = lp.n_cols;
  rowvec pred(m);
  pred.fill(1.0 / m);
  double ll = 0.0;
  for (arma::uword t = 0; t < n; ++t) {
    const double k = lp.row(t).max();
    const rowvec w = pred % arma::exp(lp.row(t) - k);
    const double s = arma::accu(w);
    phi.row(t) = w / s;
    ll += k + std::log(s);
    pred = phi.row(t) * G;
  }
  return ll;
}
inline arma::uword draw_index(const rowvec& p) {
  double u = R::unif_rand() * arma::accu(p);
  for (arma::uword j = 0; j + 1 < p.n_elem; ++j) {
    u -= p[j];
    if (u < 0) return j;
  }
  return p.n_elem - 1;
}
double ffbs(const mat& lp, const mat& G, mat& phi, uvec& z) {
  const arma::uword n = lp.n_rows;
  const double ll = forward_filter(lp, G, phi);
  z[n - 1] = draw_index(phi.row(n - 1));
  for (arma::uword t = n - 1; t-- > 0;)
    z[t] = draw_index(phi.row(t) % G.col(z[t + 1]).t());
  return ll;
}

// ---- normal-emission ----
mat log_emission(const vec& y, const vec& mu, const vec& s2) {
  mat lp(y.n_elem, mu.n_elem);
  for (arma::uword j = 0; j < mu.n_elem; ++j)
    lp.col(j) = -0.5 * (std::log(2.0 * M_PI * s2[j]) + arma::square(y - mu[j]) / s2[j]);
  return lp;
}

// ---- normal-gibbs ----
// [[Rcpp::export]]
Rcpp::List hmm_gibbs_normal(const arma::vec& y, const arma::mat& A, int n_iter,
                            int warmup, double s0 = 1.0, double a = 2.5,
                            double b = 1.0) {
  const arma::uword n = y.n_elem, m = A.n_rows;
  const double p0 = 1.0 / (s0 * s0);
  vec mu(m, arma::fill::zeros), s2(m);
  for (arma::uword j = 0; j < m; ++j)
    s2[j] = arma::var(y) * std::pow(4.0, R::runif(-1, 1));  // scattered starts
  mat G = A;
  G.each_col() /= arma::sum(A, 1);
  mat phi(n, m), mu_out(n_iter, m), sd_out(n_iter, m), occ(n, m, arma::fill::zeros);
  arma::cube G_out(m, m, n_iter);
  vec ll(n_iter);
  uvec z(n);

  for (int it = -warmup; it < n_iter; ++it) {
    if ((it & 63) == 0) Rcpp::checkUserInterrupt();
    const double loglik = ffbs(log_emission(y, mu, s2), G, phi, z);  // 1. states

    vec cnt(m, arma::fill::zeros), sum(m, arma::fill::zeros), ss(m, arma::fill::zeros);
    mat N(m, m, arma::fill::zeros);
    for (arma::uword t = 0; t < n; ++t) {
      cnt[z[t]] += 1.0;
      sum[z[t]] += y[t];
      if (t > 0) N(z[t - 1], z[t]) += 1.0;
    }
    for (arma::uword j = 0; j < m; ++j) {  // 2. means
      const double prec = p0 + cnt[j] / s2[j];
      mu[j] = R::rnorm(sum[j] / s2[j] / prec, 1.0 / std::sqrt(prec));
    }
    for (arma::uword t = 0; t < n; ++t) ss[z[t]] += std::pow(y[t] - mu[z[t]], 2);
    for (arma::uword j = 0; j < m; ++j)  // 3. variances
      s2[j] = 1.0 / R::rgamma(a + 0.5 * cnt[j], 1.0 / (b + 0.5 * ss[j]));
    for (arma::uword i = 0; i < m; ++i) {  // 4. transition rows
      for (arma::uword j = 0; j < m; ++j) G(i, j) = R::rgamma(A(i, j) + N(i, j), 1.0);
      G.row(i) /= arma::accu(G.row(i));
    }
    if (it >= 0) {  // store, sorted by volatility
      const uvec o = arma::sort_index(s2);
      uvec rank(m);
      for (arma::uword j = 0; j < m; ++j) rank[o[j]] = j;
      mu_out.row(it) = vec(mu.elem(o)).t();
      sd_out.row(it) = arma::sqrt(vec(s2.elem(o))).t();
      G_out.slice(it) = G.submat(o, o);
      ll[it] = loglik;
      for (arma::uword t = 0; t < n; ++t) occ(t, rank[z[t]]) += 1.0;
    }
  }
  return Rcpp::List::create(
      Rcpp::_["mu"] = mu_out, Rcpp::_["sd"] = sd_out, Rcpp::_["Gamma"] = G_out,
      Rcpp::_["occupancy"] = occ / n_iter, Rcpp::_["loglik"] = ll);
}

// ---- normal-predict ----
// One-step-ahead predictions, averaged over posterior draws.
// Returns log p(y_t | past), the predictive distribution function at y_t,
// and the predictive probability of each state.
// [[Rcpp::export]]
Rcpp::List hmm_predict_normal(const arma::vec& y, const arma::mat& mu,
                              const arma::mat& sd, const arma::cube& G) {
  const arma::uword n = y.n_elem, m = mu.n_cols, S = mu.n_rows;
  vec dens(n, arma::fill::zeros), cdf(n, arma::fill::zeros);
  mat state(n, m, arma::fill::zeros);
  for (arma::uword s = 0; s < S; ++s) {
    const vec m_s = mu.row(s).t(), v_s = arma::square(sd.row(s)).t();
    const mat lp = log_emission(y, m_s, v_s);
    rowvec pred(m);
    pred.fill(1.0 / m);
    for (arma::uword t = 0; t < n; ++t) {
      const rowvec w = pred % arma::exp(lp.row(t));
      const double c = arma::accu(w);
      dens[t] += c;
      state.row(t) += pred;
      for (arma::uword j = 0; j < m; ++j)
        cdf[t] += pred[j] * R::pnorm(y[t], m_s[j], sd(s, j), 1, 0);
      pred = (w / c) * G.slice(s);
    }
  }
  return Rcpp::List::create(Rcpp::_["log_score"] = arma::log(dens / S),
                            Rcpp::_["cdf"] = cdf / S, Rcpp::_["state"] = state / S);
}
