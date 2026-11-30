# Reference values for tests/tolerance/test_interval.py (base R only).
k1 <- function(n, P, g) qt(g, n - 1, ncp = qnorm(P) * sqrt(n)) / sqrt(n)
conf2 <- function(k, n, P) {
  r <- function(x) uniroot(function(r) pnorm(x + r) - pnorm(x - r) - P, c(0, 50), tol = 1e-14)$root
  f <- function(x) sapply(x, function(xx) pchisq((n - 1) * r(xx)^2 / k^2, n - 1, lower.tail = FALSE) * exp(-n * xx^2 / 2))
  sqrt(2 * n / pi) * integrate(f, 0, 10 / sqrt(n), rel.tol = 1e-12, abs.tol = 1e-14)$value
}
k2 <- function(n, P, g) uniroot(function(k) conf2(k, n, P) - g, c(qnorm((1 + P) / 2), 20), tol = 1e-13)$root
for (a in list(c(10, .90, .95), c(10, .99, .95), c(30, .95, .99), c(100, .99, .95), c(5, .95, .90)))
  cat(sprintf("n=%d P=%g g=%g k1=%.10g k2=%.10g\n", a[1], a[2], a[3], k1(a[1], a[2], a[3]), k2(a[1], a[2], a[3])))
# nonparametric: two-sided [X(r), X(n-r+1)], one-sided [X(r), inf)
np2 <- function(n, P) sapply(1:(n %/% 2), function(r) pbeta(P, n - 2 * r + 1, 2 * r, lower.tail = FALSE))
np1 <- function(n, P) sapply(1:n, function(r) pbeta(P, n - r + 1, r, lower.tail = FALSE))
cat("np2 n=100 P=.90:", sprintf("%.10g", np2(100, .90)[1:6]), "\n")
cat("np1 n=100 P=.90:", sprintf("%.10g", np1(100, .90)[1:8]), "\n")
cat("np2 n=59 P=.95:", sprintf("%.10g", np2(59, .95)[1:2]), " n=93:", sprintf("%.10g", np2(93, .95)[1]), "\n")
