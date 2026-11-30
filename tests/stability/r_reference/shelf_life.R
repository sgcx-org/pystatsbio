# Reference values for tests/stability/test_shelf_life.py (base R only).
# Run: Rscript tests/stability/r_reference/shelf_life.R
q1e <- function(month, y, batch, lower = NA, upper = NA, conf = 0.95, alpha = 0.25) {
  batch <- factor(batch, levels = unique(batch))
  sep <- lm(y ~ 0 + batch + batch:month); com <- lm(y ~ 0 + batch + month); pool <- lm(y ~ month)
  ps <- anova(com, sep)$`Pr(>F)`[2]; fs <- anova(com, sep)$F[2]
  if (ps < alpha) { fit <- sep; name <- "separate"; fi <- NA; pi <- NA } else {
    a <- anova(pool, com); fi <- a$F[2]; pi <- a$`Pr(>F)`[2]
    if (pi < alpha) { fit <- com; name <- "common_slope" } else { fit <- pool; name <- "pooled" }
  }
  two <- !is.na(lower) && !is.na(upper)
  q <- qt(if (two) 1 - (1 - conf) / 2 else conf, df.residual(fit))
  cat(sprintf("model=%s F_slope=%.8g p_slope=%.8g F_int=%.8g p_int=%.8g q=%.8g\n", name, fs, ps, fi, pi, q))
  for (b in levels(batch)) {
    margin <- function(t) {
      p <- predict(fit, data.frame(month = t, batch = factor(b, levels = levels(batch))), se.fit = TRUE)
      g <- c(if (!is.na(lower)) p$fit - q * p$se.fit - lower, if (!is.na(upper)) upper - p$fit - q * p$se.fit)
      min(g)
    }
    grid <- seq(0, 20 * max(month), length.out = 4001); v <- sapply(grid, margin)
    j <- which(v < 0)[1]
    cr <- if (is.na(j)) Inf else uniroot(margin, grid[c(j - 1, j)], tol = 1e-12)$root
    cat(sprintf("  %s crossing=%.8g\n", b, cr))
  }
  cat(sprintf("  sigma=%.8g df=%d\n", summary(fit)$sigma, df.residual(fit)))
}
demo <- read.csv(commandArgs(TRUE)[1])
cat("demo lower 95\n"); q1e(demo$month, demo$potency_pct_label_claim, demo$lot, lower = 95)
cat("demo 90-105\n"); q1e(demo$month, demo$potency_pct_label_claim, demo$lot, lower = 90, upper = 105)
m <- rep(rep(c(0, 3, 6, 9, 12, 18), each = 2), 3); b <- rep(c("A", "B", "C"), each = 12)
y1 <- c(101.07,100.82,100.41,99.70,100.73,100.50,99.54,99.92,99.30,99.01,98.64,98.19,98.88,98.72,98.71,98.52,98.29,97.89,97.69,97.34,97.49,97.27,96.42,96.44,100.15,100.77,100.77,99.48,98.99,99.07,99.44,99.20,99.08,98.95,97.87,97.90)
y2 <- c(100.07,99.82,99.41,98.70,99.73,99.50,98.54,98.92,98.30,98.01,97.64,97.19,99.88,99.72,99.71,99.52,99.29,98.89,98.69,98.34,98.49,98.27,97.42,97.44,99.65,100.27,100.27,98.98,98.49,98.57,98.94,98.70,98.58,98.45,97.37,97.40)
cat("common-slope lower 95\n"); q1e(m, y1, b, lower = 95)
cat("pooled lower 95\n"); q1e(m, y2, b, lower = 95)
