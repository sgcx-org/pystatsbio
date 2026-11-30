# Reference values for tests/variance_components/test_estimate.py.
# Needs only base R + the recommended package nlme.
library(nlme)
y <- c(99.285,100.439,100.111,99.708,99.191,99.602,101.281,101.800,101.416,102.887,101.707,102.330,
       98.872,98.190,98.032,99.167,98.919,98.579,100.697,100.163,100.619,100.284,100.681,101.080,
       100.871,101.465,100.523,100.487,99.949,100.581,100.768,100.630,100.594,100.717,100.759,99.439)
d <- data.frame(y = y, day = factor(rep(1:6, each = 6)), run = factor(rep(rep(1:2, each = 3), 6)))
reml <- function(dd) {
  m <- lme(y ~ 1, random = ~ 1 | day / run, data = dd, method = "REML",
           control = lmeControl(tolerance = 1e-10, msTol = 1e-10))
  # full precision (VarCorr() prints only ~7 digits): relative covariances x sigma^2
  rel <- sapply(as.matrix(m$modelStruct$reStruct), function(M) M[1, 1])
  v <- c(rel["day"], rel["run"], 1) * m$sigma^2
  cat(sprintf("reml day=%.10g run=%.10g resid=%.10g loglik=%.12g\n", v[1], v[2], v[3], logLik(m)))
}
reml(d)
a <- summary(aov(y ~ day / run, data = d))[[1]]; ms <- a$`Mean Sq`; df <- a$Df
vday <- (ms[1] - ms[2]) / 6; vrun <- (ms[2] - ms[3]) / 3; ve <- ms[3]
tot <- vday + vrun + ve; cf <- c(1 / 6, 1 / 3 - 1 / 6, 1 - 1 / 3)
dft <- tot^2 / sum((cf * ms)^2 / df)
cat(sprintf("anova day=%.8g run=%.8g resid=%.8g dft=%.8g\n", vday, vrun, ve, dft))
cat(sprintf("rep_ci=%.8g,%.8g ip_ci=%.8g,%.8g\n", sqrt(df[3] * ve / qchisq(.975, df[3])),
            sqrt(df[3] * ve / qchisq(.025, df[3])), sqrt(dft * tot / qchisq(.975, dft)),
            sqrt(dft * tot / qchisq(.025, dft))))
# unbalanced: drop 5 observations
reml(d[-c(2, 9, 10, 20, 33), ])
