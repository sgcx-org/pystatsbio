# Reference values for tests/process_control/ (base R only).
# Limits use the published table constants (Montgomery, Appendix VI) rather than
# re-deriving them, so they check the Python formulas independently.
x <- c(10.00,10.52,10.37,10.36,10.81,9.40,9.69,9.34,9.95,10.50,9.99,10.25,9.04,10.07,9.55,
       10.89,10.44,10.47,9.97,10.31,10.33,9.83,9.75,9.94,9.70,9.70,9.86,9.64,10.38,9.20,
       10.41,9.69,9.73,9.32,9.93,9.88,10.10,9.73,10.05,10.91)
d2int <- function(n) integrate(function(x) 1 - pnorm(x)^n - pnorm(x, lower.tail = FALSE)^n, -Inf, Inf, rel.tol = 1e-12)$value
c4f <- function(n) sqrt(2 / (n - 1)) * exp(lgamma(n / 2) - lgamma((n - 1) / 2))
cat(sprintf("d2: %s\n", paste(sprintf("%.10g", sapply(c(2, 5, 10, 25), d2int)), collapse = " ")))
cat(sprintf("c4: %s\n", paste(sprintf("%.10g", sapply(c(2, 5, 10, 25), c4f)), collapse = " ")))
mr <- abs(diff(x)); mrbar <- mean(mr)
# I-MR: E2 = 2.660, D4(2) = 3.267
cat(sprintf("imr: cl=%.10g lcl=%.10g ucl=%.10g mr_cl=%.10g mr_ucl=%.10g\n",
            mean(x), mean(x) - 2.660 * mrbar, mean(x) + 2.660 * mrbar, mrbar, 3.267 * mrbar))
g <- matrix(x, ncol = 5, byrow = TRUE); xb <- rowMeans(g); R <- apply(g, 1, function(r) diff(range(r)))
S <- apply(g, 1, sd)
# X-bar R, n = 5: A2 = 0.577, D3 = 0, D4 = 2.114
cat(sprintf("xr: lcl=%.10g ucl=%.10g r_cl=%.10g r_ucl=%.10g\n", mean(xb) - 0.577 * mean(R),
            mean(xb) + 0.577 * mean(R), mean(R), 2.114 * mean(R)))
# X-bar S, n = 5: A3 = 1.427, B3 = 0, B4 = 2.089
cat(sprintf("xs: lcl=%.10g ucl=%.10g s_cl=%.10g s_ucl=%.10g\n", mean(xb) - 1.427 * mean(S),
            mean(xb) + 1.427 * mean(S), mean(S), 2.089 * mean(S)))
# capability, individuals, LSL 8.5, USL 11.5
sw <- mrbar / d2int(2); so <- sd(x); n <- length(x); m <- mean(x)
pp <- 3 / (6 * so); ppk <- min(m - 8.5, 11.5 - m) / (3 * so); z <- qnorm(0.975)
cat(sprintf("cap: cp=%.10g cpk=%.10g pp=%.10g ppk=%.10g\n", 3 / (6 * sw), min(m - 8.5, 11.5 - m) / (3 * sw), pp, ppk))
cat(sprintf("cap: pp_ci=%.10g,%.10g ppk_ci=%.10g,%.10g\n", pp * sqrt(qchisq(0.025, n - 1) / (n - 1)),
            pp * sqrt(qchisq(0.975, n - 1) / (n - 1)), ppk - z * sqrt(1 / (9 * n) + ppk^2 / (2 * (n - 1))),
            ppk + z * sqrt(1 / (9 * n) + ppk^2 / (2 * (n - 1)))))
cat(sprintf("cap: ppm=%.10g sw_p=%.10g\n", 1e6 * (pnorm((8.5 - m) / so) + pnorm((11.5 - m) / so, lower.tail = FALSE)),
            shapiro.test(x)$p.value))
cat(sprintf("cap_sub: cp=%.10g\n", 3 / (6 * mean(S) / c4f(5))))
