// hmm_samplers.cpp: Bayesian estimation of a Poisson HMM in C++
// Prior: lambda_j ~ Gamma(a, b) (shape, rate), row i of Gamma ~ Dirichlet(conc, ..., conc)
// The initial distribution is fixed at 1/m.
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
using arma::mat;
using arma::rowvec;
using arma::uvec;
using arma::vec;

// ---- cpp-forward ----
// log p(x_t | state j) for every t and j. log(x!) is kept so values match R.
mat log_emission(const vec& x, const vec& lambda) {
  mat lp(x.n_elem, lambda.n_elem);
  for (arma::uword j = 0; j < lambda.n_elem; ++j)
    lp.col(j) = x * std::log(lambda[j]) - lambda[j] - arma::lgamma(x + 1.0);
  return lp;
}

// Scaled forward filter. Fills phi (n x m) and returns the log-likelihood.
double forward_filter(const mat& lp, const mat& G, mat& phi) {
  const arma::uword n = lp.n_rows, m = lp.n_cols;
  rowvec pred(m);
  pred.fill(1.0 / m);
  double ll = 0.0;
  for (arma::uword t = 0; t < n; ++t) {
    const double k = lp.row(t).max();
    rowvec w = pred % arma::exp(lp.row(t) - k);
    const double s = arma::accu(w);
    phi.row(t) = w / s;
    ll += k + std::log(s);
    pred = phi.row(t) * G;
  }
  return ll;
}

// [[Rcpp::export]]
double hmm_loglik(const arma::vec& x, const arma::vec& lambda, const arma::mat& G) {
  mat phi(x.n_elem, lambda.n_elem);
  return forward_filter(log_emission(x, lambda), G, phi);
}

// ---- cpp-target ----
struct Prior {
  double a, b, conc;
};

void unpack(const vec& w, arma::uword m, vec& lambda, mat& G) {
  lambda = arma::exp(w.head(m));
  G.eye(m, m);
  arma::uword k = m;
  for (arma::uword i = 0; i < m; ++i) {
    for (arma::uword j = 0; j < m; ++j)
      if (i != j) G(i, j) = std::exp(w[k++]);
    G.row(i) /= arma::accu(G.row(i));
  }
}

// log posterior on the working scale, Jacobian included, up to a constant
double log_post(const vec& w, const vec& x, arma::uword m, const Prior& p, mat& phi) {
  vec lambda;
  mat G;
  unpack(w, m, lambda, G);
  if (!lambda.is_finite() || !G.is_finite() || G.min() <= 0.0) return R_NegInf;
  return forward_filter(log_emission(x, lambda), G, phi) + p.a * arma::accu(w.head(m)) -
         p.b * arma::accu(lambda) + p.conc * arma::accu(arma::log(G));
}

// [[Rcpp::export]]
double hmm_log_post(const arma::vec& w, const arma::vec& x, int m, double a = 2,
                    double b = 0.1, double conc = 1) {
  mat phi(x.n_elem, m);
  return log_post(w, x, m, Prior{a, b, conc}, phi);
}

// ---- cpp-mh ----
// Random-walk Metropolis with covariance adaptation during warm-up only.
// [[Rcpp::export]]
Rcpp::List hmm_mh(const arma::vec& x, arma::vec w, int n_iter, int warmup, int m,
                  double a = 2, double b = 0.1, double conc = 1, double scale = 0.1,
                  bool adapt = true,
                  Rcpp::Nullable<Rcpp::NumericMatrix> shape = R_NilValue) {
  const Prior prior{a, b, conc};
  const arma::uword d = w.n_elem;
  mat phi(x.n_elem, m), draws(n_iter, d), L(d, d, arma::fill::eye);
  if (shape.isNotNull())
    L = Rcpp::as<mat>(shape.get());  // optional Cholesky factor to start from
  vec lp_trace(n_iter), mean = w;
  mat S(d, d, arma::fill::eye);
  double log_s = std::log(scale), lp = log_post(w, x, m, prior, phi);
  int accepted = 0;

  for (int i = -warmup; i < n_iter; ++i) {
    if ((i & 1023) == 0) Rcpp::checkUserInterrupt();
    const vec prop = w + std::exp(log_s) * (L * arma::randn<vec>(d));
    const double lp_prop = log_post(prop, x, m, prior, phi);
    const double alpha = std::exp(std::min(0.0, lp_prop - lp));
    if (R::unif_rand() < alpha) {
      w = prop;
      lp = lp_prop;
      if (i >= 0) ++accepted;
    }

    if (i < 0 && adapt) {  // learn step size and shape, then freeze
      const double k = i + warmup + 1.0, g = std::pow(k, -0.6);
      log_s += g * (alpha - 0.30);
      const vec dev = w - mean;
      mean += g * dev;
      S += g * (dev * dev.t() - S);
      if (static_cast<int>(k) % 100 == 0)
        L = arma::chol(S + 1e-6 * arma::eye(d, d), "lower");
    }
    if (i >= 0) {
      draws.row(i) = w.t();
      lp_trace[i] = lp;
    }
  }
  return Rcpp::List::create(Rcpp::_["draws"] = draws, Rcpp::_["lp"] = lp_trace,
                            Rcpp::_["accept"] = double(accepted) / n_iter,
                            Rcpp::_["scale"] = std::exp(log_s));
}

// ---- cpp-ffbs ----
inline arma::uword draw_index(const rowvec& p) {
  double u = R::unif_rand() * arma::accu(p);
  for (arma::uword j = 0; j + 1 < p.n_elem; ++j) {
    u -= p[j];
    if (u < 0) return j;
  }
  return p.n_elem - 1;
}

// Forward filtering, backward sampling: one exact draw from p(z | x, theta)
void ffbs(const mat& lp, const mat& G, mat& phi, uvec& z) {
  const arma::uword n = lp.n_rows;
  forward_filter(lp, G, phi);
  z[n - 1] = draw_index(phi.row(n - 1));
  for (arma::uword t = n - 1; t-- > 0;)
    z[t] = draw_index(phi.row(t) % G.col(z[t + 1]).t());
}

// ---- cpp-gibbs ----
// [[Rcpp::export]]
Rcpp::List hmm_gibbs(const arma::vec& x, arma::vec lambda, arma::mat G, int n_iter,
                     int warmup, double a = 2, double b = 0.1, double conc = 1) {
  const arma::uword n = x.n_elem, m = lambda.n_elem;
  mat phi(n, m), lam_out(n_iter, m), occupancy(n, m, arma::fill::zeros);
  arma::cube G_out(m, m, n_iter);
  uvec z(n);

  for (int it = -warmup; it < n_iter; ++it) {
    if ((it & 255) == 0) Rcpp::checkUserInterrupt();

    // 1. states | parameters
    ffbs(log_emission(x, lambda), G, phi, z);

    // sufficient statistics of the completed data
    vec total(m, arma::fill::zeros), count(m, arma::fill::zeros);
    mat N(m, m, arma::fill::zeros);
    for (arma::uword t = 0; t < n; ++t) {
      total[z[t]] += x[t];
      count[z[t]] += 1.0;
      if (t > 0) N(z[t - 1], z[t]) += 1.0;
    }
    // 2. lambda_j | states ~ Gamma(a + total_j, b + count_j)   (R::rgamma takes scale)
    for (arma::uword j = 0; j < m; ++j)
      lambda[j] = R::rgamma(a + total[j], 1.0 / (b + count[j]));
    // 3. row i of Gamma | states ~ Dirichlet(conc + N_i.)
    for (arma::uword i = 0; i < m; ++i) {
      for (arma::uword j = 0; j < m; ++j) G(i, j) = R::rgamma(conc + N(i, j), 1.0);
      G.row(i) /= arma::accu(G.row(i));
    }
    if (it >= 0) {
      lam_out.row(it) = lambda.t();
      G_out.slice(it) = G;
      for (arma::uword t = 0; t < n; ++t) occupancy(t, z[t]) += 1.0;
    }
  }
  return Rcpp::List::create(Rcpp::_["lambda"] = lam_out, Rcpp::_["Gamma"] = G_out,
                            Rcpp::_["occupancy"] = occupancy / n_iter);
}

// ---- cpp-gradient ----
// Fisher's identity: the score is the expected complete-data score.
double log_post_grad(const vec& w, const vec& x, arma::uword m, const Prior& p,
                     mat& phi, vec& grad) {
  vec lambda;
  mat G;
  unpack(w, m, lambda, G);
  if (!lambda.is_finite() || !G.is_finite() || G.min() <= 0.0) return R_NegInf;
  const arma::uword n = x.n_elem;
  const double ll = forward_filter(log_emission(x, lambda), G, phi);

  rowvec u = phi.row(n - 1);  // smoothed probabilities at t = n
  vec occ = u.t(), tot = x[n - 1] * u.t();
  mat V(m, m, arma::fill::zeros);
  for (arma::uword t = n - 1; t-- > 0;) {
    const rowvec ratio = u / (phi.row(t) * G);
    mat xi = G;
    xi.each_col() %= phi.row(t).t();
    xi.each_row() %= ratio;
    V += xi;
    u = arma::sum(xi, 1).t();
    occ += u.t();
    tot += x[t] * u.t();
  }
  grad.head(m) = tot - occ % lambda + p.a - p.b * lambda;
  arma::uword k = m;
  for (arma::uword i = 0; i < m; ++i) {
    const double row = arma::accu(V.row(i)) + m * p.conc;
    for (arma::uword j = 0; j < m; ++j)
      if (i != j) grad[k++] = V(i, j) + p.conc - G(i, j) * row;
  }
  return ll + p.a * arma::accu(w.head(m)) - p.b * arma::accu(lambda) +
         p.conc * arma::accu(arma::log(G));
}

// [[Rcpp::export]]
arma::vec hmm_grad(const arma::vec& w, const arma::vec& x, int m, double a = 2,
                   double b = 0.1, double conc = 1) {
  mat phi(x.n_elem, m);
  vec g(w.n_elem);
  log_post_grad(w, x, m, Prior{a, b, conc}, phi, g);
  return g;
}

// ---- cpp-hmc ----
// HMC with a diagonal metric and dual-averaging step size (Hoffman and Gelman, 2014).
// [[Rcpp::export]]
Rcpp::List hmm_hmc(const arma::vec& x, arma::vec w, int n_iter, int warmup, int m,
                   double a = 2, double b = 0.1, double conc = 1, double path = 1.5,
                   double target = 0.80) {
  const Prior prior{a, b, conc};
  const arma::uword d = w.n_elem;
  mat phi(x.n_elem, m), draws(n_iter, d);
  vec g(d), g_new(d), var(d, arma::fill::ones), mean = w, m2(d, arma::fill::zeros);
  vec energy(n_iter);
  double lp = log_post_grad(w, x, m, prior, phi, g);
  double eps = 0.05, log_eps_bar = 0.0, h_bar = 0.0, mu = std::log(10 * eps);
  int adapt_t = 0, seen = 0, divergences = 0;
  double acc_sum = 0;
  long grads = 0;

  for (int i = -warmup; i < n_iter; ++i) {
    Rcpp::checkUserInterrupt();
    const vec sd = arma::sqrt(var);  // inverse mass = posterior variance
    vec q = w, r = arma::randn<vec>(d) / sd;
    g_new = g;
    const double H0 = -lp + 0.5 * arma::accu(arma::square(r % sd));
    // jitter the path length so that trajectories never lock into a period
    const int L = std::min(
        200, std::max(1, int(std::ceil(path * (0.5 + R::unif_rand()) / eps))));
    double lp_new = lp;
    for (int l = 0; l < L; ++l) {  // leapfrog
      r += 0.5 * eps * g_new;
      q += eps * (var % r);
      lp_new = log_post_grad(q, x, m, prior, phi, g_new);
      ++grads;
      if (!std::isfinite(lp_new)) break;
      r += 0.5 * eps * g_new;
    }
    const double H1 = -lp_new + 0.5 * arma::accu(arma::square(r % sd));
    const double dH = H0 - H1;
    const double alpha = std::isfinite(dH) ? std::exp(std::min(0.0, dH)) : 0.0;
    if (i >= 0 && !(dH > -1000)) ++divergences;
    if (R::unif_rand() < alpha) {
      w = q;
      lp = lp_new;
      g = g_new;
    }

    if (i < 0) {
      // dual averaging of the step size
      ++adapt_t;
      const double eta = 1.0 / (adapt_t + 10.0);
      h_bar = (1 - eta) * h_bar + eta * (target - alpha);
      const double log_eps = mu - std::sqrt(double(adapt_t)) / 0.05 * h_bar;
      const double kap = std::pow(adapt_t, -0.75);
      log_eps_bar = kap * log_eps + (1 - kap) * log_eps_bar;
      eps = std::exp(log_eps);
      const int phase = i + warmup;
      if (phase > warmup / 10) {  // Welford running variance
        ++seen;
        const vec dev = w - mean;
        mean += dev / seen;
        m2 += dev % (w - mean);
      }
      if (phase == warmup / 2) {  // switch to the learned metric
        var = m2 / (seen - 1.0);
        mu = std::log(10 * 0.2);
        eps = 0.2;
        adapt_t = 0;
        h_bar = 0;
        log_eps_bar = 0;
      }
      if (i == -1) eps = std::exp(log_eps_bar);
    } else {
      draws.row(i) = w.t();
      acc_sum += alpha;
      energy[i] = H0;
    }
  }
  return Rcpp::List::create(
      Rcpp::_["draws"] = draws, Rcpp::_["accept"] = acc_sum / n_iter,
      Rcpp::_["eps"] = eps, Rcpp::_["divergences"] = divergences,
      Rcpp::_["gradients"] = double(grads), Rcpp::_["energy"] = energy);
}

// ---- cpp-particle ----
// Bootstrap particle filter with systematic resampling.
// Returns an unbiased estimate of p(x | theta), on the log scale.
// [[Rcpp::export]]
double hmm_pf(const arma::vec& x, const arma::vec& lambda, const arma::mat& G, int N) {
  const arma::uword n = x.n_elem, m = lambda.n_elem;
  const mat lp = log_emission(x, lambda);
  std::vector<arma::uword> z(N), z_new(N);
  std::vector<double> wt(N);
  double ll = 0.0;
  for (int i = 0; i < N; ++i) z[i] = std::min<arma::uword>(m - 1, R::unif_rand() * m);
  for (arma::uword t = 0; t < n; ++t) {
    // propagate
    if (t > 0)
      for (int i = 0; i < N; ++i) z[i] = draw_index(G.row(z[i]));
    // weight
    const double k = lp.row(t).max();
    double s = 0.0;
    for (int i = 0; i < N; ++i) {
      wt[i] = std::exp(lp(t, z[i]) - k);
      s += wt[i];
    }
    if (s <= 0.0) return R_NegInf;
    ll += k + std::log(s / N);
    // resample (systematic)
    double u = R::unif_rand() / N, cum = wt[0] / s;
    int j = 0;
    for (int i = 0; i < N; ++i) {
      while (u > cum && j < N - 1) cum += wt[++j] / s;
      z_new[i] = z[j];
      u += 1.0 / N;
    }
    z.swap(z_new);
  }
  return ll;
}

// ---- cpp-pmmh ----
// Particle marginal Metropolis-Hastings (Andrieu, Doucet and Holenstein, 2010)
// [[Rcpp::export]]
Rcpp::List hmm_pmmh(const arma::vec& x, arma::vec w, const arma::mat& prop_chol,
                    int n_iter, int N, int m, double a = 2, double b = 0.1,
                    double conc = 1) {
  const arma::uword d = w.n_elem;
  mat draws(n_iter, d);
  int accepted = 0;
  auto target = [&](const vec& v) {
    vec lambda;
    mat G;
    unpack(v, m, lambda, G);
    return hmm_pf(x, lambda, G, N) + a * arma::accu(v.head(m)) -
           b * arma::accu(lambda) + conc * arma::accu(arma::log(G));
  };
  double lp = target(w);
  for (int i = 0; i < n_iter; ++i) {
    if ((i & 63) == 0) Rcpp::checkUserInterrupt();
    const vec prop = w + prop_chol * arma::randn<vec>(d);
    const double lp_prop = target(prop);  // the stored lp is never refreshed
    if (std::log(R::unif_rand()) < lp_prop - lp) {
      w = prop;
      lp = lp_prop;
      ++accepted;
    }
    draws.row(i) = w.t();
  }
  return Rcpp::List::create(Rcpp::_["draws"] = draws,
                            Rcpp::_["accept"] = double(accepted) / n_iter);
}

// ---- cpp-smc ----
// Tempered SMC sampler (Del Moral, Doucet and Jasra, 2006): moves N parameter
// vectors from the prior to the posterior and estimates log p(x | m) on the way.
// It works on lambda_1 < ... < lambda_m, so labels cannot switch and the
// evidence needs no m! correction.
// [[Rcpp::export]]
Rcpp::List hmm_smc(const arma::vec& x, int m, int N, int moves = 10, double keep = 0.5,
                   double a = 2, double b = 0.1, double conc = 1) {
  const arma::uword d = m * m;
  mat W(d, N), phi(x.n_elem, m);
  vec ll(N), lp(N);  // log-likelihood and log prior

  auto evaluate = [&](const vec& w, double& loglik, double& logprior) {
    vec lambda;
    mat G;
    unpack(w, m, lambda, G);
    logprior = R_NegInf;
    loglik = R_NegInf;
    for (int j = 1; j < m; ++j)
      if (lambda[j] <= lambda[j - 1]) return;
    if (!lambda.is_finite() || !G.is_finite() || G.min() <= 0.0) return;
    logprior = a * arma::accu(w.head(m)) - b * arma::accu(lambda) +
               conc * arma::accu(arma::log(G));
    loglik = forward_filter(log_emission(x, lambda), G, phi);
  };

  for (int i = 0; i < N; ++i) {  // particles from the (sorted) prior
    vec lambda(m), w(d);
    mat G(m, m);
    for (double& l : lambda) l = R::rgamma(a, 1.0 / b);
    w.head(m) = arma::log(arma::sort(lambda));
    for (double& g : G) g = R::rgamma(conc, 1.0);
    arma::uword k = m;
    for (int r = 0; r < m; ++r)
      for (int j = 0; j < m; ++j)
        if (r != j) w[k++] = std::log(G(r, j) / G(r, r));
    W.col(i) = w;
    evaluate(w, ll[i], lp[i]);
  }

  double t = 0.0, log_Z = 0.0, scale = 2.38 / std::sqrt(double(d));
  std::vector<double> temps{0.0}, acc_rate;
  Rcpp::List path;  // the means at every temperature, for plotting
  auto snapshot = [&] {
    path.push_back(Rcpp::wrap(mat(arma::exp(W.head_rows(m)).t())));
  };
  snapshot();
  while (t < 1.0) {
    Rcpp::checkUserInterrupt();
    auto ess = [&](double step) {
      const vec v = arma::exp(step * (ll - ll.max()));
      return std::pow(arma::accu(v), 2) / arma::accu(arma::square(v));
    };
    double step = 1.0 - t;  // largest step that keeps enough particles alive
    if (ess(step) < keep * N) {
      double lo = 0.0, hi = step;
      for (int k = 0; k < 60; ++k) {
        step = 0.5 * (lo + hi);
        (ess(step) < keep * N ? hi : lo) = step;
      }
    }
    vec v = arma::exp(step * (ll - ll.max()));
    log_Z += step * ll.max() + std::log(arma::mean(v));
    t = (t + step > 1.0 - 1e-10) ? 1.0 : t + step;
    temps.push_back(t);

    v /= arma::accu(v);  // systematic resampling
    uvec idx(N);
    double u = R::unif_rand() / N, cum = v[0];
    int j = 0;
    for (int i = 0; i < N; ++i) {
      while (u > cum && j < N - 1) cum += v[++j];
      idx[i] = j;
      u += 1.0 / N;
    }
    W = mat(W.cols(idx));
    ll = vec(ll.elem(idx));
    lp = vec(lp.elem(idx));

    const mat C = arma::cov(W.t()) + 1e-8 * arma::eye(d, d);
    const mat L = arma::chol(C, "lower");  // random-walk moves at the new temperature
    for (int s = 0; s < moves; ++s) {
      int accepted = 0;
      for (int i = 0; i < N; ++i) {
        const vec prop = W.col(i) + scale * (L * arma::randn<vec>(d));
        double l1, p1;
        evaluate(prop, l1, p1);
        if (std::log(R::unif_rand()) < t * (l1 - ll[i]) + p1 - lp[i]) {
          W.col(i) = prop;
          ll[i] = l1;
          lp[i] = p1;
          ++accepted;
        }
      }
      const double r = double(accepted) / N;
      scale *= std::exp(0.5 * (r - 0.25));
      acc_rate.push_back(r);
    }
    snapshot();
  }
  return Rcpp::List::create(Rcpp::_["draws"] = mat(W.t()),
                            Rcpp::_["log_evidence"] = log_Z,
                            Rcpp::_["temperatures"] = temps,
                            Rcpp::_["accept"] = acc_rate, Rcpp::_["path"] = path);
}
