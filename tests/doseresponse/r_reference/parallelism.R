# Reference values for tests/doseresponse/test_parallelism.py (base R only).
# Run: Rscript tests/doseresponse/r_reference/parallelism.R
dose <- rep(c(0.5,1,2,4,8,16,32,64), each = 3)
ref <- c(10.096,13.026,12.624,19.483,12.114,9.755,20.093,21.614,21.273,33.457,32.739,40.490,
         55.447,51.942,52.853,75.317,80.436,71.295,91.020,90.662,86.128,95.956,94.120,95.263)
tst <- c(13.794,17.269,9.962,20.593,14.149,15.596,15.077,17.696,23.737,28.794,31.056,35.355,
         47.506,43.451,45.928,62.630,66.176,66.874,80.303,82.013,74.289,84.663,86.269,87.392)
d <- data.frame(x = c(dose, dose), y = c(ref, tst), g = rep(1:2, each = 24))
ll4 <- function(x, b, c, d, le) c + (d - c) / (1 + exp(-b * (log(x) - le)))
full <- nls(y ~ ll4(x, b[g], c[g], d[g], le[g]), data = d,
            start = list(b = c(1.4, 1.3), c = c(10, 10), d = c(100, 95), le = log(c(8, 11))),
            control = nls.control(tol = 1e-7, maxiter = 2000, minFactor = 1e-12))
par <- nls(y ~ ll4(x, b, c, d, le - lrp * (g == 2)), data = d,
           start = list(b = 1.3, c = 10, d = 95, le = log(8), lrp = log(8 / 11)),
           control = nls.control(tol = 1e-7, maxiter = 2000, minFactor = 1e-12))
a <- anova(par, full)
cat(sprintf("F=%.8g df1=%d df2=%d p=%.8g\n", a$`F value`[2], a$Df[2], a$Res.Df[2], a$`Pr(>F)`[2]))
cat(sprintf("rss_full=%.8g rss_par=%.8g\n", deviance(full), deviance(par)))
th <- coef(full); V <- vcov(full); q <- qt(0.95, df.residual(full))
g <- numeric(8); g[1] <- -th[2] / th[1]^2; g[2] <- 1 / th[1]   # order b1 b2 c1 c2 d1 d2 le1 le2
sr <- th[2] / th[1]; se <- sqrt(t(g) %*% V %*% g)
cat(sprintf("slope_ratio=%.8g ci=%.8g,%.8g\n", sr, sr - q * se, sr + q * se))
for (k in list(c(3, 4, "bottom"), c(5, 6, "top"))) {
  i <- as.integer(k[1]); j <- as.integer(k[2]); g <- numeric(8); g[i] <- -1; g[j] <- 1
  est <- th[j] - th[i]; se <- sqrt(t(g) %*% V %*% g)
  cat(sprintf("%s_difference=%.8g ci=%.8g,%.8g\n", k[3], est, est - q * se, est + q * se))
}
lrp <- coef(par)["lrp"]; se <- sqrt(vcov(par)["lrp", "lrp"]); q <- qt(0.975, df.residual(par))
cat(sprintf("rp=%.8g ci=%.8g,%.8g\n", exp(lrp), exp(lrp - q * se), exp(lrp + q * se)))
cat(sprintf("par_b=%.8g par_c=%.8g par_d=%.8g par_ec50=%.8g\n", coef(par)[1], coef(par)[2], coef(par)[3], exp(coef(par)[4])))
