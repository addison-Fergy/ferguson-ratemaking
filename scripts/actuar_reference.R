# Reference values from the R package actuar, used by tests/test_actuar_crosscheck.py.
# Regenerate: Rscript scripts/actuar_reference.R > tests/data/actuar_reference.json
suppressMessages(library(actuar))
num <- function(x) sprintf("%.15g", x)
vec <- function(x) paste0("[", paste(num(x), collapse = ", "), "]")
limits <- c(100000, 250000, 500000, 1000000, 2000000, 5000000)
deds <- c(250, 500, 1000, 2500, 5000)
cat("{\n")
cat('  "limits": ', vec(limits), ",\n", sep = "")
cat('  "deductibles": ', vec(deds), ",\n", sep = "")
cat('  "lognormal": {"meanlog": 10, "sdlog": 1.5, "lev": ', vec(levlnorm(limits, 10, 1.5)),
    ', "lev_ded": ', vec(levlnorm(deds, 10, 1.5)), ', "mean": ', num(mlnorm(1, 10, 1.5)), "},\n", sep = "")
cat('  "pareto": {"shape": 2.5, "scale": 150000, "lev": ', vec(levpareto(limits, 2.5, 150000)),
    ', "lev_ded": ', vec(levpareto(deds, 2.5, 150000)), ', "mean": ', num(mpareto(1, 2.5, 150000)), "},\n", sep = "")
cat('  "weibull": {"shape": 0.7, "scale": 40000, "lev": ', vec(levweibull(limits, 0.7, 40000)),
    ', "lev_ded": ', vec(levweibull(deds, 0.7, 40000)), ', "mean": ', num(mweibull(1, 0.7, 40000)), "},\n", sep = "")
data(dental)
cat('  "dental": {"x": ', vec(dental), ', "limits": ', vec(c(100, 500, 1000, 1500)),
    ', "elev": ', vec(elev(dental)(c(100, 500, 1000, 1500))), "},\n", sep = "")
data(hachemeister)
fit <- cm(~state, hachemeister, ratios = ratio.1:ratio.12, weights = weight.1:weight.12)
cat('  "hachemeister": {"ratios": [', paste(apply(as.matrix(hachemeister[, 2:13]), 1, vec), collapse = ", "),
    '], "weights": [', paste(apply(as.matrix(hachemeister[, 14:25]), 1, vec), collapse = ", "),
    '], "collective": ', num(fit$means$portfolio), ', "vhm": ', num(fit$unbiased[["portfolio"]]),
    ', "epv": ', num(fit$unbiased[["state"]]), ', "state_means": ', vec(fit$means$state),
    ', "credibility": ', vec(fit$cred), ', "premiums": ', vec(predict(fit)), "}\n", sep = "")
cat("}\n")
