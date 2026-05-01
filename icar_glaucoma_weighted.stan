// icar_glaucoma_weighted.stan
// Spatial-longitudinal ICAR model with anatomically-weighted adjacency
// w_ij = exp(-delta * Z_ij) where Z_ij is the arc dissimilarity between
// locations i and j based on optic disc entry angle

data {
  int<lower=1> n;                // number of spatial locations (52)
  int<lower=1> T;                // number of visits (5)
  int<lower=1> N;                // total observations = n * T
  int<lower=0> n_edges;          // number of edges in adjacency graph
  array[n_edges] int<lower=1, upper=n> node1;  // node1[k] ~ node2[k]
  array[n_edges] int<lower=1, upper=n> node2;
  array[N] int<lower=1, upper=n> loc_id;       // location index per obs
  array[N] int<lower=1, upper=T> visit_id;     // visit index per obs
  vector[N] Y;                   // TD values (outcome)
  vector[T] X;                   // time values (years from baseline)
  vector[n_edges] Z_ij;          // arc dissimilarity for each edge (scaled by 100)
}

transformed data {
  real X_bar = mean(X);
  vector[T] X_centered = X - X_bar;
}

parameters {
  real alpha_star;               // centered intercept
  real beta;                     // global slope (dB/year)
  real<lower=0> sigma;           // residual SD
  real<lower=0> tau0;            // scale for spatial intercept effects
  real<lower=0> tau1;            // scale for spatial slope effects
  real<lower=0> delta;           // dissimilarity parameter
  vector[n] z0;                  // standardized spatial intercept effects
  vector[n] z1;                  // standardized spatial slope effects
}

transformed parameters {
  vector[n] theta0 = tau0 * z0;          // spatial intercept deviations
  vector[n] theta1 = tau1 * z1;          // spatial slope deviations
  vector[n_edges] w_ij = exp(-delta * Z_ij);  // edge weights in (0,1)
}

model {
  // --- Likelihood ---
  vector[N] mu;
  for (k in 1:N) {
    mu[k] = alpha_star
            + beta * X_centered[visit_id[k]]
            + theta0[loc_id[k]]
            + theta1[loc_id[k]] * X[visit_id[k]];
  }
  Y ~ normal(mu, sigma);

  // --- Weighted ICAR prior on z0 (spatial intercepts) ---
  // f(z0) propto exp(-0.5 * sum_edges w_ij * (z0_i - z0_j)^2)
  target += -0.5 * dot_product(w_ij, square(z0[node1] - z0[node2]));
  sum(z0) ~ normal(0, 0.001 * n);   // soft sum-to-zero constraint

  // --- Weighted ICAR prior on z1 (spatial slopes) ---
  target += -0.5 * dot_product(w_ij, square(z1[node1] - z1[node2]));
  sum(z1) ~ normal(0, 0.001 * n);   // soft sum-to-zero constraint

  // --- Population-level priors ---
  alpha_star ~ normal(0, 3);
  beta       ~ normal(0, 3);
  sigma      ~ normal(0, 3);     // half-normal (sigma declared lower=0)
  tau0       ~ normal(0, 3);     // half-normal
  tau1       ~ normal(0, 3);     // half-normal
  delta      ~ normal(0, 1);     // half-normal as per exam instructions
}

generated quantities {
  // Recover uncentered intercept
  real alpha = alpha_star - beta * X_bar;

  // Location-specific progression
  vector[n] progression = beta + theta1;

  // Posterior predictive samples and log-likelihood (for PPC and LOO)
  vector[N] Y_pred;
  vector[N] log_lik;
  for (k in 1:N) {
    real mu_k = alpha_star
                + beta * X_centered[visit_id[k]]
                + theta0[loc_id[k]]
                + theta1[loc_id[k]] * X[visit_id[k]];
    Y_pred[k]  = normal_rng(mu_k, sigma);
    log_lik[k] = normal_lpdf(Y[k] | mu_k, sigma);
  }
}
