# Reference values for tests/equivalence/test_tost.py (base R only).
x <- c(98.2, 101.4, 99.7, 100.9, 97.8, 100.3, 99.1, 102.0, 98.9, 100.6)
y <- c(99.5, 100.8, 101.9, 100.2, 99.0, 102.3, 100.7, 101.1, 99.8, 101.6, 100.4, 102.8)
xp <- c(10.2, 11.5, 9.8, 12.1, 10.9, 11.3, 10.4, 12.6)
yp <- c(10.0, 11.9, 9.5, 12.4, 11.2, 11.0, 10.9, 12.2)
show <- function(tag, lo, hi) {
  cat(sprintf("%s t_lo=%.8g p_lo=%.8g t_hi=%.8g p_hi=%.8g df=%.8g ci=%.8g,%.8g\n", tag,
              lo$statistic, lo$p.value, hi$statistic, hi$p.value, lo$parameter,
              lo$conf.int[1], hi$conf.int[2]))
}
show("welch", t.test(x, y, mu = -2, alternative = "greater", conf.level = 0.95),
              t.test(x, y, mu = 2, alternative = "less", conf.level = 0.95))
show("pooled", t.test(x, y, mu = -2, alternative = "greater", var.equal = TRUE),
               t.test(x, y, mu = 2, alternative = "less", var.equal = TRUE))
show("paired", t.test(xp, yp, mu = -0.5, alternative = "greater", paired = TRUE),
               t.test(xp, yp, mu = 0.5, alternative = "less", paired = TRUE))
show("one", t.test(x, mu = 98, alternative = "greater"), t.test(x, mu = 102, alternative = "less"))
lx <- log(x); ly <- log(y)
lo <- t.test(lx, ly, mu = log(0.98), alternative = "greater"); hi <- t.test(lx, ly, mu = log(1/0.98), alternative = "less")
cat(sprintf("ratio est=%.8g ci=%.8g,%.8g p_lo=%.8g p_hi=%.8g\n", exp(mean(lx) - mean(ly)),
            exp(lo$conf.int[1]), exp(hi$conf.int[2]), lo$p.value, hi$p.value))
