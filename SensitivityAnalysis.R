# S2.1 Case study
library(rstan)

chains <- 4
cores  <- 4
iter   <- 40000
warmup <- 20000
plan <- data.frame(
  Model = rep(c("U", "C"), times = 3),
  control = rep(c("base", "d95", "d99"), each = 2),
  adapt_delta = rep(c(0.80, 0.95, 0.99), each = 2),
  max_treedepth = rep(c(10, 12, 12), each = 2),
  seed = c(40001011, 40001012, 50001011, 50001012, 60001011, 60001012),
  stringsAsFactors = FALSE
)

# 2. Case data
data_u <- list(
  N_unblind = 3,
  y_trt  = c(8, 3, 16), N_trt  = c(236, 203, 163),
  y_ctrl = c(0, 1, 4), N_ctrl = c(118, 102, 81),
  fixed_prior_sd = 5, re_prior_scale = 1
)

data_c <- data_u
data_c$N_blind <- 4
data_c$y_total <- c(5, 6, 2, 7)
data_c$N_total <- c(307, 582, 68, 307)
data_c$r <- c(1/2, 1/2, 1/2, 2/3)

# Unblinded-only model
unblinded_model <- "
data {
  int<lower=1> N_unblind;
  array[N_unblind] int<lower=0> y_trt;
  array[N_unblind] int<lower=0> N_trt;
  array[N_unblind] int<lower=0> y_ctrl;
  array[N_unblind] int<lower=0> N_ctrl;
  real<lower=0> fixed_prior_sd;
  real<lower=0> re_prior_scale;
}
transformed data {
  int N_studies = N_unblind;
}
parameters {
  real beta0;
  real beta1;
  vector<lower=0>[2] sigma;
  real z_rho;
  matrix[N_studies, 2] z;
}
transformed parameters {
  real rho = tanh(z_rho);
  matrix[2,2] Sigma;
  matrix[2,2] L_cov;
  matrix[N_studies,2] b;
  Sigma[1,1] = square(sigma[1]);
  Sigma[2,2] = square(sigma[2]);
  Sigma[1,2] = rho * sigma[1] * sigma[2];
  Sigma[2,1] = Sigma[1,2];
  L_cov = cholesky_decompose(Sigma);
  for (i in 1:N_studies)
    b[i,] = (L_cov * to_vector(z[i,]))';
}
model {
  beta0 ~ normal(0, fixed_prior_sd);
  beta1 ~ normal(0, fixed_prior_sd);
  sigma ~ normal(0, re_prior_scale);
  z_rho ~ normal(0, 1);
  to_vector(z) ~ normal(0, 1);
  for (i in 1:N_unblind) {
    y_ctrl[i] ~ binomial_logit(N_ctrl[i], beta0 + b[i,1]);
    y_trt[i] ~ binomial_logit(N_trt[i], beta1 + b[i,2]);
  }
}
generated quantities {
  real C = 16 * sqrt(3) / (15 * pi());
  real denom_ctrl = sqrt(1 + square(C * sigma[1]));
  real denom_trt = sqrt(1 + square(C * sigma[2]));
  real p_ctrl_overall = inv_logit(beta0 / denom_ctrl);
  real p_trt_overall = inv_logit(beta1 / denom_trt);
  real RD = p_trt_overall - p_ctrl_overall;
  real RR_overall = p_trt_overall / p_ctrl_overall;
  vector[N_studies] p_ctrl_i;
  vector[N_studies] p_trt_i;
  vector[N_studies] RR_i;
  for (i in 1:N_studies) {
    p_ctrl_i[i] = inv_logit(beta0 + b[i,1]);
    p_trt_i[i] = inv_logit(beta1 + b[i,2]);
    RR_i[i] = p_trt_i[i] / p_ctrl_i[i];
  }
}
"

# Combined model
combined_model <- "
data {
  int<lower=1> N_unblind;
  int<lower=1> N_blind;
  array[N_unblind] int<lower=0> y_trt;
  array[N_unblind] int<lower=0> N_trt;
  array[N_unblind] int<lower=0> y_ctrl;
  array[N_unblind] int<lower=0> N_ctrl;
  array[N_blind] int<lower=0> y_total;
  array[N_blind] int<lower=0> N_total;
  array[N_blind] real<lower=0,upper=1> r;
  real<lower=0> fixed_prior_sd;
  real<lower=0> re_prior_scale;
}
transformed data {
  int N_studies = N_unblind + N_blind;
}
parameters {
  real beta0;
  real beta1;
  vector<lower=0>[2] sigma;
  real z_rho;
  matrix[N_studies, 2] z;
}
transformed parameters {
  real rho = tanh(z_rho);
  matrix[2,2] Sigma;
  matrix[2,2] L_cov;
  matrix[N_studies,2] b;
  Sigma[1,1] = square(sigma[1]);
  Sigma[2,2] = square(sigma[2]);
  Sigma[1,2] = rho * sigma[1] * sigma[2];
  Sigma[2,1] = Sigma[1,2];
  L_cov = cholesky_decompose(Sigma);
  for (i in 1:N_studies)
    b[i,] = (L_cov * to_vector(z[i,]))';
}
model {
  beta0 ~ normal(0, fixed_prior_sd);
  beta1 ~ normal(0, fixed_prior_sd);
  sigma ~ normal(0, re_prior_scale);
  z_rho ~ normal(0, 1);
  to_vector(z) ~ normal(0, 1);
  for (i in 1:N_unblind) {
    y_ctrl[i] ~ binomial_logit(N_ctrl[i], beta0 + b[i,1]);
    y_trt[i] ~ binomial_logit(N_trt[i], beta1 + b[i,2]);
  }
  for (j in 1:N_blind) {
    int i = N_unblind + j;
    real p_mix = r[j] * inv_logit(beta1 + b[i,2])
                 + (1-r[j]) * inv_logit(beta0 + b[i,1]);
    y_total[j] ~ binomial(N_total[j], p_mix);
  }
}
generated quantities {
  real C = 16 * sqrt(3) / (15 * pi());
  real denom_ctrl = sqrt(1 + square(C * sigma[1]));
  real denom_trt = sqrt(1 + square(C * sigma[2]));
  real p_ctrl_overall = inv_logit(beta0 / denom_ctrl);
  real p_trt_overall = inv_logit(beta1 / denom_trt);
  real RD = p_trt_overall - p_ctrl_overall;
  real RR_overall = p_trt_overall / p_ctrl_overall;
  vector[N_studies] p_ctrl_i;
  vector[N_studies] p_trt_i;
  vector[N_studies] RR_i;
  for (i in 1:N_studies) {
    p_ctrl_i[i] = inv_logit(beta0 + b[i,1]);
    p_trt_i[i] = inv_logit(beta1 + b[i,2]);
    RR_i[i] = p_trt_i[i] / p_ctrl_i[i];
  }
}
"

# model fits
sm_u <- stan_model(model_code = unblinded_model, auto_write = FALSE)
fit_u <- list()

for (i in which(plan$Model == "U")) {
  p <- plan[i, ]

  fit_u[[p$control]] <- sampling(
    sm_u, data = data_u, seed = p$seed, chains = chains, cores = cores,
    iter = iter, warmup = warmup, refresh = 0,
    control = list(adapt_delta = p$adapt_delta, max_treedepth = p$max_treedepth)
  )
}
sm_c <- stan_model(model_code = combined_model, auto_write = FALSE)
fit_c <- list()

for (i in which(plan$Model == "C")) {
  p <- plan[i, ]

  fit_c[[p$control]] <- sampling(
    sm_c, data = data_c, seed = p$seed, chains = chains, cores = cores,
    iter = iter, warmup = warmup, refresh = 0,
    control = list(adapt_delta = p$adapt_delta, max_treedepth = p$max_treedepth)
  )
}

settings <- c("base", "d95", "d99")
pars <- c("beta0", "beta1", "sigma", "z_rho", "z", "rho", "RD", "p_ctrl_overall", "p_trt_overall")
draws_u <- list()
draws_c <- list()

for (setting in settings) {
  draws_u[[setting]] <- rstan::extract(fit_u[[setting]], pars = pars, permuted = FALSE, inc_warmup = FALSE)
  draws_c[[setting]] <- rstan::extract(fit_c[[setting]], pars = pars, permuted = FALSE, inc_warmup = FALSE)
}

rd_draws <- list()
results <- data.frame()
for (i in seq_len(nrow(plan))) {
  p <- plan[i, ]
  if (p$Model == "U") {
    draws <- draws_u[[p$control]]
    sp <- get_sampler_params(fit_u[[p$control]], inc_warmup = FALSE)
  } else {
    draws <- draws_c[[p$control]]
    sp <- get_sampler_params(fit_c[[p$control]], inc_warmup = FALSE)
  }
  vars <- dimnames(draws)[[3]]
  pd <- data.frame(parameter = vars, rhat = NA_real_, ess_bulk = NA_real_, ess_tail = NA_real_)
  for (j in seq_along(vars)) {
    x <- draws[, , j]
    pd$rhat[j] <- posterior::rhat(x)
    pd$ess_bulk[j] <- posterior::ess_bulk(x)
    pd$ess_tail[j] <- posterior::ess_tail(x)
  }

  rd <- draws[, , "RD"]
  rd_draws[[paste(p$control, p$Model, sep = "_")]] <- rd
  ci <- quantile(as.vector(rd), c(0.025, 0.975), names = FALSE)
  prob <- mean(rd > 0)
  sampler <- do.call(rbind, sp)
  divergences <- sum(sampler[, "divergent__"])
  depth_hits <- sum(sampler[, "treedepth__"] >= p$max_treedepth)

  results <- rbind(results, data.frame(
    Model = p$Model, adapt_delta = p$adapt_delta, max_treedepth = p$max_treedepth,
    divergences = divergences, treedepth_hits = depth_hits,
    rhat_max = max(pd$rhat), ess_bulk_min = min(pd$ess_bulk),
    ess_tail_min = min(pd$ess_tail), posterior_mean = mean(rd),
    lower = ci[1], upper = ci[2], prob_RD_gt0 = prob
  ))
}

# diagnostic and Table S3
print(results, row.names = FALSE, digits = 7)

# strict bounds
cat(sprintf("R-hat < %.3f\n", (floor(max(results$rhat_max) * 1000) + 1)/1000))
cat("Bulk and tail ESS >", (ceiling(min(results$ess_bulk_min, results$ess_tail_min)/100) - 1) * 100, "\n")
cat("Treedepth hits:", sum(results$treedepth_hits), "\n")

base <- results[results$adapt_delta == 0.80, ]
tuned <- results[results$adapt_delta > 0.80, ]
base <- base[match(tuned$Model, base$Model), ]

changes <- c(
  "Mean RD" = max(abs(tuned$posterior_mean - base$posterior_mean)),
  "95% CrI endpoints" = max(abs(tuned$lower - base$lower), abs(tuned$upper - base$upper)),
  "Pr(RD > 0)" = max(abs(tuned$prob_RD_gt0 - base$prob_RD_gt0))
)
cat("Maximum absolute changes:\n")
for (i in seq_along(changes)) {
  cat(sprintf("%s < %.4f\n", names(changes)[i],
              (floor(round(changes[i], 12) * 10000) + 1) / 10000))
}

for (tau in c(0.80, 0.90, 0.95)) {
  cat(sprintf("Signal classifications unchanged at %.2f: %s\n", tau,
              all((tuned$prob_RD_gt0 > tau) == (base$prob_RD_gt0 > tau))))
}

main <- results[results$adapt_delta == 0.80, ]
main$RD <- sprintf("%.3f", main$posterior_mean)
main$CrI <- sprintf("(%.3f, %.3f)", main$lower, main$upper)
main$Pr <- sprintf("%.3f", main$prob_RD_gt0)
strict <- results[results$adapt_delta == 0.99, ]
strict <- strict[match(main$Model, strict$Model), ]
table_s3 <- data.frame(
  Model = main$Model,
  "Mean RD 0.80" = main$RD,
  "Mean RD 0.99" = sprintf("%.4f", strict$posterior_mean),
  "95% CrI 0.80" = main$CrI,
  "95% CrI 0.99" = sprintf("(%.4f, %.4f)", strict$lower, strict$upper),
  "Pr(RD > 0) 0.80" = main$Pr,
  "Pr(RD > 0) 0.99" = sprintf("%.4f", strict$prob_RD_gt0),
  check.names = FALSE
)
print(table_s3, row.names = FALSE, right = FALSE)

# figure 1
models <- c("U", "C")
model_labels <- c(U = "Unblinded-only", C = "Combined")
setting_labels <- c(base = "adapt_delta = 0.80", d95 = "adapt_delta = 0.95",
                    d99 = "adapt_delta = 0.99")

rd_limits <- list()
for (model in models) {
  values <- unlist(rd_draws[paste(settings, model, sep = "_")],
                   use.names = FALSE)
  limits <- range(values)
  padding <- max(diff(limits) * 0.03, 0.001)
  rd_limits[[model]] <- limits + c(-padding, padding)
}

plot_every <- 1

chain_colors <- c("#0072B2", "#D55E00", "#009E73", "#CC79A7")
n_chains <- max(vapply(rd_draws, ncol, integer(1)))
chain_colors <- rep(chain_colors, length.out = n_chains)

layout(rbind(c(1, 1), c(2, 3), c(4, 5), c(6, 7)),
       widths = c(1, 1), heights = c(1.0, 3, 3, 3))

plot_cex <- min(1, dev.size("in")/c(12, 10.5))

par(mar = c(0, 0, 0, 0), oma = c(0.4, 0.4, 0.2, 0.2),
    cex = plot_cex, family = "sans")


plot.new()
plot.window(xlim = c(0, 1), ylim = c(0, 1),
            xaxs = "i", yaxs = "i")

text(0.5, 0.86, "Posterior RD traces", cex = 1.25, font = 2)

legend(x = 0.5, y = 0.53, xjust = 0.5, yjust = 0.5,
       legend = paste("Chain", seq_len(n_chains)),
       col = chain_colors, lty = 1, lwd = 1.5, horiz = TRUE,
       bty = "n", cex = 0.95)

text(c(0.25, 0.75), c(0.13, 0.13),
     labels = unname(model_labels[models]),
     font = 2, cex = 1.15)

par(mar = c(4.4, 5.6, 2.0, 1.2), mgp = c(3.4, 0.9, 0),
    cex = plot_cex, cex.axis = 0.9, cex.lab = 1, cex.main = 1,
    las = 1, tcl = -0.25)

for (setting in settings) {
  for (model in models) {
    rd <- rd_draws[[paste(setting, model, sep = "_")]]
    iterations <- seq.int(1, nrow(rd), by = plot_every)
    
    matplot(iterations, rd[iterations, , drop = FALSE],
            type = "l", lty = 1, lwd = 0.4,
            col = adjustcolor(chain_colors[seq_len(ncol(rd))],
                              alpha.f = 0.65),
            ylim = rd_limits[[model]],
            xlab = "Post-warmup iteration", ylab = "",
            main = unname(setting_labels[setting]))
    
    mtext("RD", side = 2, line = 3.6, las = 0, cex = plot_cex)
    abline(h = 0, col = "grey45", lty = 2)
  }
}

par(mfrow = c(1, 1))