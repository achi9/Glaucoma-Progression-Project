// icar_glaucoma.stan
// Spatial-longitudinal ICAR model for glaucoma visual field data
// Two ICAR processes: one for location-specific intercepts (theta0),
// one for location-specific slopes (theta1)

data {
  int<lower=1> n;               // number of spatial locations (52)
  int<lower=1> T;               // number of visits used in fitting (5)
  int<lower=1> N;               // total observations = n * T
  int<lower=0> n_edges;         // number of edges in adjacency graph
  array[n_edges] int<lower=1, upper=n> node1;  // node1[k] ~ node2[k]
  array[n_edges] int<lower=1, upper=n> node2;
  array[N] int<lower=1, upper=n> loc_id;       // location index for each obs
  array[N] int<lower=1, upper=T> visit_id;     // visit index for each obs
  vector[N] Y;                  // TD values (outcome)
  vector[T] X;                  // time values (years from baseline), length T
}

transformed data {
  // Center time covariate: X_bar computed over all N observations
  // Since each time value repeats n times, X_bar = mean(X)
  real X_bar = mean(X);
  vector[T] X_centered = X - X_bar;
}

parameters {
  real alpha_star;              // centered intercept
  real beta;                    // global slope (dB/year)
  real<lower=0> sigma;          // residual SD
  real<lower=0> tau0;           // scale for spatial intercept effects
  real<lower=0> tau1;           // scale for spatial slope effects
  vector[n] z0;                 // standardized spatial intercept effects
  vector[n] z1;                 // standardized spatial slope effects
}

transformed parameters {
  vector[n] theta0 = tau0 * z0;   // spatial intercept deviations
  vector[n] theta1 = tau1 * z1;   // spatial slope deviations
}

model {
  //  Likelihood 
  // mu_it = alpha_star + beta * X_centered[t] + theta0[i] + theta1[i] * X[t]
  // Note: theta1[i] multiplies the UNcentered X 
  vector[N] mu;
  for (k in 1:N) {
    mu[k] = alpha_star
            + beta * X_centered[visit_id[k]]
            + theta0[loc_id[k]]
            + theta1[loc_id[k]] * X[visit_id[k]];
  }
  Y ~ normal(mu, sigma);

  // ICAR prior on z0 (spatial intercepts) 
  target += -0.5 * dot_self(z0[node1] - z0[node2]);
  sum(z0) ~ normal(0, 0.001 * n);   // soft sum-to-zero constraint

  //  ICAR prior on z1 (spatial slopes) 
  target += -0.5 * dot_self(z1[node1] - z1[node2]);
  sum(z1) ~ normal(0, 0.001 * n);   // soft sum-to-zero constraint

  // Population-level priors
  alpha_star ~ normal(0, 3);
  beta       ~ normal(0, 3);
  sigma      ~ normal(0, 3);        // half-normal (sigma declared lower=0)
  tau0       ~ normal(0, 3);        // half-normal
  tau1       ~ normal(0, 3);        // half-normal
}

generated quantities {
  // Recover uncentered intercept: alpha = alpha_star - beta * X_bar
  real alpha = alpha_star - beta * X_bar;

  // Location-specific progression: beta + theta1[i]
  vector[n] progression = beta + theta1;

  // Posterior predictive samples and log-likelihood (for PPC and LOO)
  vector[N] Y_pred;
  vector[N] log_lik;
  for (k in 1:N) {
    real mu_k = alpha_star
                + beta * X_centered[visit_id[k]]
                + theta0[loc_id[k]]
                + theta1[loc_id[k]] * X[visit_id[k]];
    Y_pred[k] = normal_rng(mu_k, sigma);
    log_lik[k] = normal_lpdf(Y[k] | mu_k, sigma);
  }
}
