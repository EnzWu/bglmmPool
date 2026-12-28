library(rstan)
library(forestplot)
library(grid)
studies <- read.csv(file.choose())
studies <- read.csv("CaseData.csv")

is_blinded <- is.na(studies$NumCtrl) & is.na(studies$NumTrtm)
unblinded <- studies[!is_blinded, ]
blinded <- studies[is_blinded, ]
r_unblinded <- unblinded$AllocationRatio / (1 + unblinded$AllocationRatio)
n_trt <- round(unblinded$SampleSize * r_unblinded)
n_ctrl <- unblinded$SampleSize - n_trt

# Unblinded study data
data_u <- list(
  N_unblind = nrow(unblinded),
  N_trt = n_trt,
  N_ctrl = n_ctrl,
  y_trt = unblinded$NumTrtm,
  y_ctrl = unblinded$NumCtrl,
  fixed_prior_sd = 5,
  re_prior_scale = 1
)

# Combined study data
data_c <- c(data_u, list(
  N_blind = nrow(blinded),
  N_total = blinded$SampleSize,
  y_total = blinded$NumPooled,
  r = blinded$AllocationRatio / (1 + blinded$AllocationRatio)
))

# Stan models
unblinded_model <- "
// Bivariate logistic-normal model for the case study.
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
  // Separate intercepts: beta0 for control, beta1 for treatment.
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

combined_model <- "
// Bivariate logistic-normal model for the case study.
data {
  int<lower=1> N_unblind;
  int<lower=0> N_blind;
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
  // Separate intercepts: beta0 for control, beta1 for treatment.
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
  if (N_blind > 0) {
    for (j in 1:N_blind) {
      int i = N_unblind + j;
      real p_mix = r[j] * inv_logit(beta1 + b[i,2])
                   + (1-r[j]) * inv_logit(beta0 + b[i,1]);
      y_total[j] ~ binomial(N_total[j], p_mix);
    }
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

# Fit both models
fit_u <- stan(model_code = unblinded_model, data = data_u, seed = 43,
              chains = 4, iter = 40000, warmup = 20000)
fit_c <- stan(model_code = combined_model, data = data_c, seed = 43,
              chains = 4, iter = 40000, warmup = 20000)

# Summarize the posterior draws and sampler diagnostics
fits <- list("Unblinded only" = fit_u, "Combined" = fit_c)
result_rows <- list()

for (model in names(fits)) {
  fit <- fits[[model]]
  draws <- rstan::extract(fit, pars = c("p_ctrl_overall", "p_trt_overall", "RD"))
  rd <- draws$RD
  interval <- quantile(rd, c(0.025, 0.975), names = FALSE)
  prob <- mean(rd > 0)
  
  sampler <- rstan::get_sampler_params(fit, inc_warmup = FALSE)
  divergences <- 0
  post_warmup <- 0
  
  for (chain in sampler) {
    divergences <- divergences + sum(chain[, "divergent__"])
    post_warmup <- post_warmup + nrow(chain)
  }
  
  result_rows[[model]] <- data.frame(
    model = model,
    control_risk = mean(draws$p_ctrl_overall),
    treatment_risk = mean(draws$p_trt_overall),
    RD_mean = mean(rd),
    RD_median = median(rd),
    RD_lower = interval[1],
    RD_upper = interval[2],
    Pr_RD_gt_0 = prob,
    exceed_080 = prob > 0.80,
    exceed_090 = prob > 0.90,
    exceed_095 = prob > 0.95,
    divergences = divergences,
    post_warmup = post_warmup
  )
}

results <- rbind(result_rows[["Unblinded only"]], result_rows[["Combined"]])
print(results, row.names = FALSE, digits = 4)


pars <- c("p_ctrl_i", "p_trt_i", "p_ctrl_overall", "p_trt_overall")
u <- rstan::extract(fit_u, pars = pars)
cfit <- rstan::extract(fit_c, pars = pars)
ctrl_u <- cbind(u$p_ctrl_i, u$p_ctrl_overall)
trt_u  <- cbind(u$p_trt_i, u$p_trt_overall)
ctrl_c <- cbind(cfit$p_ctrl_i, cfit$p_ctrl_overall)
trt_c  <- cbind(cfit$p_trt_i, cfit$p_trt_overall)
blue <- "#4472C4"
red  <- "#C0392B"
fmt  <- "%.3f[%.3f, %.3f]"
probs <- c(0.025, 0.975)
txt <- fpTxtGp(label = gpar(fontsize = 9), ticks = gpar(fontsize = 9),
               xlab = gpar(fontsize = 9))

# figure 9
trt9 <- cbind(colMeans(trt_u),  t(apply(trt_u,  2, quantile, probs)))
ctrl9 <- cbind(colMeans(ctrl_u), t(apply(ctrl_u, 2, quantile, probs)))

# pool counts 
yt <- c(data_u$y_trt,  sum(data_u$y_trt))
nt <- c(data_u$N_trt,  sum(data_u$N_trt))
yc <- c(data_u$y_ctrl, sum(data_u$y_ctrl))
nc <- c(data_u$N_ctrl, sum(data_u$N_ctrl))
crude_t <- cbind(yt/nt, NA_real_, NA_real_)
crude_c <- cbind(yc/nc, NA_real_, NA_real_)
for (i in 1:4) {
  crude_t[i, 2:3] <- binom.test(yt[i], nt[i])$conf.int
  crude_c[i, 2:3] <- binom.test(yc[i], nc[i])$conf.int
}

tbl9 <- cbind(
  c("Study", as.character(unblinded$Study), "Overall"),
  c("Control Arm Event\nRate & 95% CrI", paste0("BGLMM ", sprintf(fmt, ctrl9[,1], ctrl9[,2], ctrl9[,3]),
           "\nCrude ", sprintf(fmt, crude_c[,1], crude_c[,2], crude_c[,3]))),
  c("Treatment Arm Event\nRate & 95% CrI", paste0("BGLMM ", sprintf(fmt, trt9[,1], trt9[,2], trt9[,3]),
           "\nCrude ", sprintf(fmt, crude_t[,1], crude_t[,2], crude_t[,3])))
)

mean9 <- 100 * rbind(NA, cbind(trt9[,1], ctrl9[,1], crude_t[,1], crude_c[,1]))
lower9 <- 100 * rbind(NA, cbind(trt9[,2], ctrl9[,2], crude_t[,2], crude_c[,2]))
upper9 <- 100 * rbind(NA, cbind(trt9[,3], ctrl9[,3], crude_t[,3], crude_c[,3]))
cols9 <- c(blue, red, blue, red)

grid.newpage()
fig9 <- forestplot(
  labeltext = tbl9, mean = mean9, lower = lower9, upper = upper9,
  is.summary = c(TRUE, FALSE, FALSE, FALSE, TRUE),
  col = fpColors(box = cols9, lines = cols9, summary = cols9, zero = "grey45"),
  lty.ci = c(1, 1, 2, 2), lwd.ci = 1.4, boxsize = 0.03,
  align = c("l", "l", "l"), colgap = unit(2, "mm"),
  zero = 0, clip = c(0, 22), xticks = seq(0, 22, 2),
  xlab = "Event rate (%)", txt_gp = txt, new_page = FALSE
)
print(fig9)
upViewport(0)
x9 <- unit(0.5, "npc") + unit(c(-45, -20.5, 1.5, 28.5), "mm")
grid.segments(x9, 0.95, x9 + unit(5, "mm"), 0.95,
              gp = gpar(col = c("grey40", "grey40", blue, red),
                        lty = c(1, 2, 1, 1), lwd = 2))
grid.text(c("BGLMM", "Crude", "Treatment", "Control"),
          x9 + unit(7.3, "mm"), 0.95, just = "left", gp = gpar(fontsize = 8))

# figure 10
trt10 <- cbind(colMeans(trt_c),  t(apply(trt_c,  2, quantile, probs)))
ctrl10 <- cbind(colMeans(ctrl_c), t(apply(ctrl_c, 2, quantile, probs)))
study <- c("Study", as.character(unblinded$Study), as.character(blinded$Study), "Overall")

tbl10 <- cbind( study,
  c("Overall Event Rate &\n95% CrI for Control Arm", sprintf(fmt, ctrl10[,1], ctrl10[,2], ctrl10[,3])),
  c("Overall Event Rate &\n95% CrI for Treatment Arm", sprintf(fmt, trt10[,1], trt10[,2], trt10[,3]))
)

mean10 <- 100 * rbind(NA, cbind(trt10[,1], ctrl10[,1]))
lower10 <- 100 * rbind(NA, cbind(trt10[,2], ctrl10[,2]))
upper10 <- 100 * rbind(NA, cbind(trt10[,3], ctrl10[,3]))
cols <- c(blue, red)
study_lty <- c(1, 1, 1, 1, 3, 3, 3, 3, 1)
summary_rows <- c(TRUE, rep(FALSE, 7), TRUE)

grid.newpage()
fig10 <- forestplot(
  labeltext = tbl10, mean = mean10, lower = lower10, upper = upper10,
  is.summary = summary_rows, boxsize = 0.08,
  col = fpColors(box = cols, lines = cols, summary = cols, zero = "grey45"),
  lty.ci = study_lty, lwd.ci = 1.4,
  align = c("l", "l", "l"), colgap = unit(2, "mm"),
  zero = 0, clip = c(0, 15), xticks = seq(0, 15, 2.5),
  xlab = "Event rate (%)", txt_gp = txt, new_page = FALSE
)
print(fig10)
upViewport(0)
x10 <- unit(0.5, "npc") + unit(c(-47, -20, 3.5, 30.5), "mm")
grid.segments(x10, 0.97, x10 + unit(5, "mm"), 0.97,
              gp = gpar(col = c("grey40", "grey40", blue, red), lty = c(1, 3, 1, 1), lwd = 2))
grid.text(c("Unblinded", "Blinded", "Treatment", "Control"),
          x10 + unit(7.3, "mm"), 0.97, just = "left", gp = gpar(fontsize = 8))

# figure 11
rd_c <- trt_c - ctrl_c
rd_u <- trt_u - ctrl_u
combined <- cbind(colMeans(rd_c), t(apply(rd_c, 2, quantile, probs)))
unb <- matrix(NA_real_, nrow = 8, ncol = 3)
unb[c(1:3, 8), ] <- cbind(colMeans(rd_u), t(apply(rd_u, 2, quantile, probs)))

combined_label <- sprintf(fmt, combined[,1], combined[,2], combined[,3])
unb_label <- sprintf(fmt, unb[,1], unb[,2], unb[,3])
unb_label[4:7] <- "/"

tbl11 <- cbind(
  study,
  c("Risk Difference & 95% CrI\n(Combined BGLMM)", gsub("-0.000", "0.000", combined_label, fixed = TRUE)),
  c("Risk Difference & 95% CrI\n(Unblinded BGLMM)", gsub("-0.000", "0.000", unb_label, fixed = TRUE))
)

mean11 <- 100 * rbind(NA, cbind(combined[,1], unb[,1]))
lower11 <- 100 * rbind(NA, cbind(combined[,2], unb[,2]))
upper11 <- 100 * rbind(NA, cbind(combined[,3], unb[,3]))

grid.newpage()
fig11 <- forestplot(
  labeltext = tbl11, mean = mean11, lower = lower11, upper = upper11,
  is.summary = summary_rows, boxsize = 0.08,
  col = fpColors(box = cols, lines = cols, summary = cols, zero = "grey45"),
  lty.ci = study_lty, lwd.ci = 1.4,
  align = c("l", "c", "c"), colgap = unit(2, "mm"),
  zero = 0, clip = c(-5, 17.5), xticks = seq(-5, 17.5, 2.5),
  xlab = "Risk difference (%)", txt_gp = txt, new_page = FALSE
)
print(fig11)
upViewport(0)
x11 <- unit(0.5, "npc") + unit(c(-68, -33, -1.5, 37), "mm")
grid.segments(x11, 0.98, x11 + unit(5, "mm"), 0.98,
              gp = gpar(col = c("grey40", "grey40", blue, red),
                        lty = c(1, 3, 1, 1), lwd = 2))
grid.text(c("Unblinded Study", "Blinded Study", "Combined BGLMM", "Unblinded BGLMM"),
          x11 + unit(7.3, "mm"), 0.98, just = "left", gp = gpar(fontsize = 8))
