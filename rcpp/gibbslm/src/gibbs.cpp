#include <RcppArmadillo.h>

// Draw from N(Q^{-1} h, Q^{-1}) with one Cholesky factorisation
static arma::vec rnorm_canonical(const arma::mat& Q, const arma::vec& h) {
  const arma::mat U = arma::chol(Q);
  const arma::vec w = arma::solve(arma::trimatl(U.t()), h);
  return arma::solve(arma::trimatu(U), w + arma::randn<arma::vec>(h.n_elem));
}

// [[Rcpp::export]]
Rcpp::List gibbs_lm_cpp(const arma::mat& X, const arma::vec& y, int n_iter, int warmup,
                        double prior_sd, double a, double b) {
  const arma::uword n = X.n_rows, p = X.n_cols;
  const arma::mat XtX = X.t() * X;
  const arma::mat P0 = arma::eye(p, p) / (prior_sd * prior_sd);
  const arma::vec Xty = X.t() * y;
  const double yty = arma::dot(y, y);
  arma::mat beta_out(n_iter, p);
  arma::vec sigma_out(n_iter);
  double s2 = arma::var(y);

  for (int i = -warmup; i < n_iter; ++i) {
    if ((i & 1023) == 0) Rcpp::checkUserInterrupt();
    const arma::vec beta = rnorm_canonical(XtX / s2 + P0, Xty / s2);
    const double rss = yty - 2.0 * arma::dot(beta, Xty) + arma::dot(beta, XtX * beta);
    s2 = 1.0 / R::rgamma(a + 0.5 * n, 1.0 / (b + 0.5 * rss));
    if (i >= 0) {
      beta_out.row(i) = beta.t();
      sigma_out[i] = std::sqrt(s2);
    }
  }
  return Rcpp::List::create(Rcpp::_["beta"] = beta_out, Rcpp::_["sigma"] = sigma_out);
}
