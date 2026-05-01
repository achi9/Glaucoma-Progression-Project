###Load packages
library(tidyverse)
library(rstan)
library(bayesplot)
library(loo)
library(knitr)
options(mc.cores = 4)

###Load data
exam2_data <- readRDS(file = "exam2_data.RDS")

###Exercise 1
location_map <- unique(exam2_data[, c("location", "x", "y")])
dist_matrix <- as.matrix(dist(location_map[, c("x", "y")]))
W <- ifelse(dist_matrix == 6, 1, 0)
neighbor_pairs <- which(W == 1, arr.ind = TRUE)
neighbor_pairs_lower <- neighbor_pairs[neighbor_pairs[,1] < neighbor_pairs[,2], ]
n_edges <- nrow(neighbor_pairs_lower)
node1 <- neighbor_pairs_lower[,1]
node2 <- neighbor_pairs_lower[,2]
cat("Number of edges:", n_edges, "\n")
cat("Number of nodes1:", node1, "\n")
cat("Number of nodes2:", node2, "\n")
###Exercise 2
dat_5 <- exam2_data %>% filter(visit <= 5) %>% arrange(location, visit)

stan_data <- list(
  n       = 52,
  T       = 5,
  N       = nrow(dat_5),
  n_edges = n_edges,
  node1   = node1,
  node2   = node2,
  loc_id  = dat_5$location,
  visit_id = dat_5$visit,
  Y       = dat_5$td,
  X       = sort(unique(dat_5$time))  # length-5 vector of visit times
)
X_visits <- sort(unique(dat_5$time)) 
icar_model<-stan_model("icar_glaucoma.stan")
fit<-sampling(
  icar_model,
  data =stan_data,
  iter    = 4000,
  warmup  = 2000,
  chains  = 4,
  refresh = 0,
  pars    = c("z0", "z1"),  
  include = FALSE,
  control = list(adapt_delta = 0.95)
  
)
print(fit,pars=c("alpha_star", "alpha", "beta", "sigma", "tau0", "tau1"))
#Rhat=1-> this is ideal so no convergence concerns.
#n_eff: the effective sample size looks good too
#overall sampler has converged
rstan::traceplot(fit, pars = c("alpha_star", "alpha", "beta", "sigma", "tau0", "tau1"))
#I feel the traceplots look good with the right caterpillar fuzziness
###Exercise 3
ols_mean_slope <- function(Y_mat, X) {
  # Y_mat: n x T matrix, X: length-T vector
  slopes <- apply(Y_mat, 1, function(y) coef(lm(y ~ X))[2])
  mean(slopes)
}

# Observed test statistic
Y_obs_mat <- matrix(dat_5$td, nrow = 52, ncol = 5, byrow = FALSE)
t_obs <- ols_mean_slope(Y_obs_mat, X_visits)
cat("Observed mean OLS slope:", round(t_obs, 4), "\n")

Y_pred_draws <- extract(fit, "Y_pred")$Y_pred   # draws x N matrix
n_draws      <- 100
idx          <- sample(nrow(Y_pred_draws), n_draws)

t_rep <- sapply(idx, function(i) {
  Y_rep_mat <- matrix(Y_pred_draws[i, ], nrow = 52, ncol = 5, byrow = FALSE)
  ols_mean_slope(Y_rep_mat, X_visits)
})

ppc_stat(
  y    = dat_5$td,
  yrep = Y_pred_draws[idx, ],
  stat = function(y) {
    Y_mat <- matrix(y, nrow = 52, ncol = 5, byrow = FALSE)
    ols_mean_slope(Y_mat, X_visits)
  }
)
#The observed test statistic T(y) falls near the center of the posterior predictive distribution
#model generates  datasets with mean OLS slopes consistent with the observed data, suggesting adequate model fit
###Exercise 4
#extracting posterior beta values from the fitted model
beta_draws<-extract(fit,"beta")$beta
cat("  Posterior mean:    ", round(mean(beta_draws), 4), "\n")
cat("  95% Credible interval: [",
    round(quantile(beta_draws, 0.025), 4), ",",
    round(quantile(beta_draws, 0.975), 4), "]\n")
#Statistically non-significant->the 95% interval contains 0 there is no statistically meaningful evidence of global progression after five visits
#Clinically non-sginificant->The point estimate is slightly positive. A mean of +0.07 dB/year would technically suggest slight improvement, which is not clinically plausible for glaucoma 
###Exercise 5
progression_draws <- extract(fit, "progression")$progression  # draws x 52

progression_mean <- colMeans(progression_draws)

data.frame(
  x    = exam2_data$x[exam2_data$visit == 1],
  y    = exam2_data$y[exam2_data$visit == 1],
  mean = progression_mean
) %>%
  ggplot(aes(x = x, y = y, fill = mean)) +
  geom_tile() +
  coord_fixed() +
  scale_fill_gradient2(
    low      = "blue",
    mid      = "white",
    high     = "red",
    midpoint = 0,
    name     = "dB/year"
  ) +
  labs(title = "Posterior mean location-specific progression (β + theta_₁ᵢ)") +
  theme(
    panel.grid      = element_blank(),
    axis.title      = element_blank(),
    axis.text       = element_blank(),
    axis.ticks      = element_blank(),
    panel.background = element_blank(),
    plot.background  = element_blank()
  )
#blue = negative (progression/worsening), red = positive (improvement/no decline), white = near zero.
#Strong negative progression is observed in the extreme left centre; we have two deep blue squares indicating a value between -8 to -12 db/year->rapid vision loss
#stabilty in the disease progression or no progression almost elsewhere
#this figure reveals a spatially concentrated region of rapid vision loss in the left-center of the visual field
###Exercise 6
p_prog <- colMeans(progression_draws < 0)

map_base <- data.frame(
  x = exam2_data$x[exam2_data$visit == 1],
  y = exam2_data$y[exam2_data$visit == 1]
)

p1 <- bind_cols(map_base, data.frame(prob = p_prog)) %>%
  ggplot(aes(x = x, y = y, fill = prob)) +
  geom_tile() + coord_fixed() +
  scale_fill_gradient(low = "grey", high = "darkblue", limits = c(0,1),
                      name = "P(β+θ₁ᵢ<0)") +
  labs(title = "Posterior probability of progression") +
  theme(panel.grid=element_blank(), axis.title=element_blank(),
        axis.text=element_blank(), axis.ticks=element_blank(),
        panel.background=element_blank(), plot.background=element_blank())
p2 <- bind_cols(map_base, data.frame(sig = as.numeric(p_prog > 0.95))) %>%
  ggplot(aes(x = x, y = y, fill = factor(sig))) +
  geom_tile() + coord_fixed() +
  scale_fill_manual(values = c("0" = "grey", "1" = "darkblue"),
                    labels = c("No", "Yes"), name = "P > 0.95") +
  labs(title = "Locations with P(progression) > 0.95") +
  theme(panel.grid=element_blank(), axis.title=element_blank(),
        axis.text=element_blank(), axis.ticks=element_blank(),
        panel.background=element_blank(), plot.background=element_blank())

gridExtra::grid.arrange(p1, p2, ncol = 2)
#in plot 1 posterior probability of progression almost there are a lot of purple regions as compared to the right plot
#Deep navy->left center probability close to 1.0 — the model is nearly certain these locations are progressing
#Right map -> high confidence threshold map
#Only 2–3 locations in the left-center clear the 95% bar. Everything else is gray 
# the difference between the two maps indicates that much of the visual field shows moderate probability of decline (~0.6–0.75) but doesn't reach the 95% threshold. This is a direct result of having only 5 visits: the signal is there spatially but uncertainty is still high.
#Yes, eye progressed within the first five visits but only in a localized region: The posterior probability maps provide stronger evidence of progression than the global beta alone. While most locations show moderate posterior probability of decline, only 2–3 locations in the left-center region exceed the 95% threshold
###Exercise 7
X_visit10 <- exam2_data$time[exam2_data$visit == 10][1]
X_bar      <- mean(X_visits)

alpha_star_draws <- extract(fit, "alpha_star")$alpha_star
beta_draws       <- extract(fit, "beta")$beta
theta0_draws     <- extract(fit, "theta0")$theta0   # draws x 52
theta1_draws     <- extract(fit, "theta1")$theta1
sigma_draws      <- extract(fit, "sigma")$sigma

n_post <- length(alpha_star_draws)
# Posterior predictive mean at visit 10 for each location
mu_10_draws <- matrix(NA, nrow = n_post, ncol = 52)
for (i in 1:52) {
  mu_10_draws[, i] <- alpha_star_draws +
    beta_draws * (X_visit10 - X_bar) +
    theta0_draws[, i] +
    theta1_draws[, i] * X_visit10
}

# Draw Y_pred for visit 10
Y_pred_10 <- matrix(rnorm(n_post * 52, mu_10_draws, sigma_draws), nrow = n_post)
pred_mean_10 <- colMeans(Y_pred_10)

# Observed at visit 10
obs_10 <- exam2_data %>% filter(visit == 10) %>% arrange(location)

p_obs <- bind_cols(map_base, data.frame(td = obs_10$td)) %>%
  ggplot(aes(x = x, y = y, fill = td)) +
  geom_tile() + coord_fixed() +
  scale_fill_gradient2(low="blue", mid="white", high="red", midpoint=0,
                       limits=c(-35,5), name="TD (dB)") +
  labs(title = "Observed TD at visit 10") +
  theme(panel.grid=element_blank(), axis.title=element_blank(),
        axis.text=element_blank(), axis.ticks=element_blank(),
        panel.background=element_blank(), plot.background=element_blank())

p_pred <- bind_cols(map_base, data.frame(td = pred_mean_10)) %>%
  ggplot(aes(x = x, y = y, fill = td)) +
  geom_tile() + coord_fixed() +
  scale_fill_gradient2(low="blue", mid="white", high="red", midpoint=0,
                       limits=c(-35,5), name="TD (dB)") +
  labs(title = "Posterior predictive mean TD at visit 10") +
  theme(panel.grid=element_blank(), axis.title=element_blank(),
        axis.text=element_blank(), axis.ticks=element_blank(),
        panel.background=element_blank(), plot.background=element_blank())

gridExtra::grid.arrange(p_obs, p_pred, ncol = 2)

#p_obs on the left -> Deep blue left-center: severe vision loss reaching ~−30 dB, exactly where Exercises 5 and 6 identified rapid progression
#Moderate purple mid-field: surrounding locations showing intermediate loss, damage has spread outward from the core
#Light pink/white right side: near-normal vision, these locations remained stable over time
#p_pred on the right-> Left-center purpilish region: the model correctly identifies this as the most affected area, but substantially underestimates severity 
#we can see pinkish/skin color patches scattered across the field->model predicts slight improvement in severral locations that are mildly negative. This a result of noisy positive slopes estimated from only 5 visits being extrapolated noisy positive slopes estimated from only 5 visits being extrapolated 
#the performance suffered as there was Extrapolation over 5 visits. The model was trained on visits 1 through 5 and must predict visit 10 

###Exercise 8
degree_map <- unique(exam2_data[, c("location", "degree")]) %>%
  arrange(location)
degrees <- degree_map$degree

# Circular arc distance scaled by 100
arc_dist <- function(a, b) {
  diff_abs <- abs(a - b)
  min(diff_abs, 360 - max(a, b) + min(a, b)) / 100
}

Z_ij <- mapply(function(i, j) arc_dist(degrees[i], degrees[j]), node1, node2)

cat("Mean Z_ij:", round(mean(Z_ij), 4), "\n")

###Exercise 9
stan_data_weighted <- c(
  stan_data,
  list(Z_ij = Z_ij)
)

icar_weighted_model <- stan_model("icar_glaucoma_weighted.stan")

fit_w <- sampling(
  icar_weighted_model,
  data    = stan_data_weighted,
  iter    = 4000,
  warmup  = 2000,
  chains  = 4,
  refresh = 0,
  pars    = c("z0", "z1"),
  include = FALSE,
  control = list(adapt_delta = 0.95)
)

print(fit_w, pars = c("alpha_star", "alpha", "beta", "sigma", "tau0", "tau1", "delta"))
rstan::traceplot(fit_w, pars = c("alpha_star", "alpha", "beta", "sigma", "tau0", "tau1", "delta"))
#the Rhat value is 1 for all except tau0, but after visualising the traceplots that has a fuzzy caterpillar pattern it seems like the sample has converged.
###Exercise 10
delta_draws <- extract(fit_w, "delta")$delta
# Find edge indices for (19,20) and (19,27)
edge_19_20 <- which((node1 == 19 & node2 == 20) | (node1 == 20 & node2 == 19))
edge_19_27 <- which((node1 == 19 & node2 == 27) | (node1 == 27 & node2 == 19))

w_19_20 <- exp(-delta_draws * Z_ij[edge_19_20])
w_19_27 <- exp(-delta_draws * Z_ij[edge_19_27])

par(mfrow = c(1, 2))
hist(w_19_20, breaks = 50, main = "Posterior of w(19,20)",
     xlab = "w_ij", col = "steelblue", border = "yellow", xlim = c(0,1))
hist(w_19_27, breaks = 50, main = "Posterior of w(19,27)",
     xlab = "w_ij", col = "coral", border = "yellow", xlim = c(0,1))
par(mfrow = c(1, 1))

cat("w(19,20) — Z_ij:", round(Z_ij[edge_19_20], 4),
    " | posterior mean:", round(mean(w_19_20), 4), "\n")
cat("w(19,27) — Z_ij:", round(Z_ij[edge_19_27], 4),
    " | posterior mean:", round(mean(w_19_27), 4), "\n")
#the value of w_i_j is very small for node 19 and 27(posterior mean: 1e-04)
#For node 19 and 27-> the arc dissimilarity/Z_i_j is so huge close to maximum 180 degrees that despite being geometricaly close/neighbors  they are anatomically very dissimilar
#In contrast to node 19 and 20-> the Z_i_j is small which means they might be similar anatomically along with being geometric neighbours
###Exercise 11
alpha_star_w <- extract(fit_w, "alpha_star")$alpha_star
beta_w       <- extract(fit_w, "beta")$beta
theta0_w     <- extract(fit_w, "theta0")$theta0
theta1_w     <- extract(fit_w, "theta1")$theta1
sigma_w      <- extract(fit_w, "sigma")$sigma

n_post_w <- length(alpha_star_w)

mu_10_w <- matrix(NA, nrow = n_post_w, ncol = 52)
for (i in 1:52) {
  mu_10_w[, i] <- alpha_star_w +
    beta_w * (X_visit10 - X_bar) +
    theta0_w[, i] +
    theta1_w[, i] * X_visit10
}

Y_pred_10_w    <- matrix(rnorm(n_post_w * 52, mu_10_w, sigma_w), nrow = n_post_w)
pred_mean_10_w <- colMeans(Y_pred_10_w)

lim <- c(-35, 5)

p_orig <- bind_cols(map_base, data.frame(td = pred_mean_10)) %>%
  ggplot(aes(x=x, y=y, fill=td)) + geom_tile() + coord_fixed() +
  scale_fill_gradient2(low="blue", mid="white", high="red",
                       midpoint=0, limits=lim, name="TD (dB)") +
  labs(title="Original ICAR") +
  theme(panel.grid=element_blank(), axis.title=element_blank(),
        axis.text=element_blank(), axis.ticks=element_blank(),
        panel.background=element_blank(), plot.background=element_blank())

p_weighted <- bind_cols(map_base, data.frame(td = pred_mean_10_w)) %>%
  ggplot(aes(x=x, y=y, fill=td)) + geom_tile() + coord_fixed() +
  scale_fill_gradient2(low="blue", mid="white", high="red",
                       midpoint=0, limits=lim, name="TD (dB)") +
  labs(title="Weighted ICAR") +
  theme(panel.grid=element_blank(), axis.title=element_blank(),
        axis.text=element_blank(), axis.ticks=element_blank(),
        panel.background=element_blank(), plot.background=element_blank())

p_diff <- bind_cols(map_base, data.frame(diff = pred_mean_10_w - pred_mean_10)) %>%
  ggplot(aes(x=x, y=y, fill=diff)) + geom_tile() + coord_fixed() +
  scale_fill_gradient2(low="blue", mid="white", high="red",
                       midpoint=0, name="Δ TD (dB)") +
  labs(title="Difference (weighted − original)") +
  theme(panel.grid=element_blank(), axis.title=element_blank(),
        axis.text=element_blank(), axis.ticks=element_blank(),
        panel.background=element_blank(), plot.background=element_blank())

gridExtra::grid.arrange(p_orig, p_weighted, p_diff, ncol = 3)

#the original ICAR and the weighted ICAR look very similar. Both identify that the centre extreme left region is most affected and the right side is relatively stabler
#The only small difference i can observe is on the upper left region of the weighter ICAR is white indicating the value 0 db while in the original ICAR it is slightly more pink
#The red patches on the difference map indicates weighted ICAR predicts higher TD (less severe), while for blue the weighted ICAR predicts lower TD (more severe).
###Exercise 12

log_lik_orig     <- extract(fit,   "log_lik")$log_lik
log_lik_weighted <- extract(fit_w, "log_lik")$log_lik

loo_orig     <- loo(log_lik_orig)
loo_weighted <- loo(log_lik_weighted)

print(loo_orig)
print(loo_weighted)
loo_compare(loo_orig, loo_weighted)
#LOO-IC for the original ICAR model is 1196.0 and for the weighted ICAR model is 1194.6, a difference of 1.4 elpd units with a standard error of 3.3.
#the difference is well within one standard error, there is no meaningful evidence that the weighted adjacency model predicts out-of-sample data better than the original












