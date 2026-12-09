# Reference results from R's qcc package (Scrucca), used by tests/test_subgroup_charts.py and test_xbar_s.py.
# Regenerate (writes tests/fixtures/qcc_reference.json):
#   docker run --rm -v "$PWD/tests/fixtures:/work" -w /work <image with R and qcc> Rscript qcc_reference.R
# Data: pistonrings (Montgomery, Introduction to SQC, Example 6.1) and orangejuice (Example 7.1), as shipped with qcc.
suppressMessages(library(qcc))

num <- function(x) ifelse(is.na(x), "null", formatC(x, digits = 17, format = "g"))
vec <- function(x) paste0("[", paste(num(as.numeric(x)), collapse = ","), "]")
obj <- function(...) { kv <- list(...); paste0("{", paste(sprintf('"%s":%s', names(kv), unlist(kv)), collapse = ","), "}") }

xbar_case <- function(groups, method) {
  q <- qcc(groups, type = "xbar", std.dev = method, plot = FALSE)
  obj(values = paste0("[", paste(apply(groups, 1, vec), collapse = ","), "]"),
      sizes = vec(q$sizes), statistics = vec(q$statistics), center = num(q$center), std_dev = num(q$std.dev),
      lcl = vec(q$limits[, "LCL"]), ucl = vec(q$limits[, "UCL"]))
}
s_case <- function(groups, method) {
  q <- qcc(groups, type = "S", std.dev = method, plot = FALSE)
  obj(statistics = vec(q$statistics), center = num(q$center), std_dev = num(q$std.dev),
      lcl = vec(q$limits[, "LCL"]), ucl = vec(q$limits[, "UCL"]))
}
r_case <- function(groups) {
  q <- qcc(groups, type = "R", plot = FALSE)
  obj(statistics = vec(q$statistics), center = num(q$center), std_dev = num(q$std.dev),
      lcl = vec(q$limits[, "LCL"]), ucl = vec(q$limits[, "UCL"]))
}
p_case <- function(counts, sizes) {
  q <- qcc(counts, sizes = sizes, type = "p", plot = FALSE)
  obj(counts = vec(counts), sizes = vec(sizes), statistics = vec(q$statistics), center = num(q$center),
      lcl = vec(q$limits[, "LCL"]), ucl = vec(q$limits[, "UCL"]))
}
capability_case <- function(q, lsl, usl) {
  pc <- process.capability(q, spec.limits = c(lsl, usl))
  i <- pc$indices[, "Value"]
  obj(lsl = num(lsl), usl = num(usl), center = num(q$center), std_dev = num(q$std.dev),
      cp = num(i["Cp"]), cpl = num(i["Cp_l"]), cpu = num(i["Cp_u"]), cpk = num(i["Cp_k"]))
}

data(pistonrings)
rings <- with(pistonrings, qcc.groups(diameter, sample))[1:25, ]
rings_variable <- rings
rings_variable[cbind(c(2, 5, 5, 9, 12, 12, 17, 21, 24, 24), c(5, 4, 5, 1, 2, 5, 3, 5, 1, 2))] <- NA

data(orangejuice)
juice <- subset(orangejuice, trial)
juice_sizes <- 40 + 10 * (seq_len(nrow(juice)) %% 3)  # 50, 60, 40, ... (counts stay below every size)

# process.capability draws a histogram; send it to a null device
pdf(NULL)
rings_uwave_r <- qcc(rings, type = "xbar", std.dev = "UWAVE-R", plot = FALSE)
rings_uwave_sd <- qcc(rings, type = "xbar", std.dev = "UWAVE-SD", plot = FALSE)
individuals <- pistonrings$diameter[1:40]
individuals_mr <- qcc(individuals, type = "xbar.one", std.dev = "MR", plot = FALSE)

cat(obj(
  r_version = sprintf('"%s"', R.version.string), qcc_version = sprintf('"%s"', packageVersion("qcc")),
  d2 = vec(qcc.options("exp.R.unscaled")[1:25]), d3 = vec(qcc.options("se.R.unscaled")[1:25]),
  xbar_fixed_uwave = xbar_case(rings, "UWAVE-R"), xbar_fixed_mvlue = xbar_case(rings, "MVLUE-R"),
  r_fixed = r_case(rings),
  xbar_fixed_uwave_sd = xbar_case(rings, "UWAVE-SD"), xbar_fixed_mvlue_sd = xbar_case(rings, "MVLUE-SD"),
  xbar_fixed_rmsdf = xbar_case(rings, "RMSDF"),
  xbar_variable_uwave_sd = xbar_case(rings_variable, "UWAVE-SD"),
  xbar_variable_mvlue_sd = xbar_case(rings_variable, "MVLUE-SD"), xbar_variable_rmsdf = xbar_case(rings_variable, "RMSDF"),
  s_fixed_uwave_sd = s_case(rings, "UWAVE-SD"), s_fixed_rmsdf = s_case(rings, "RMSDF"),
  s_variable_uwave_sd = s_case(rings_variable, "UWAVE-SD"),
  xbar_variable_uwave = xbar_case(rings_variable, "UWAVE-R"), xbar_variable_mvlue = xbar_case(rings_variable, "MVLUE-R"),
  p_fixed = p_case(juice$D, juice$size), p_variable = p_case(juice$D, juice_sizes),
  capability_xbar_r = capability_case(rings_uwave_r, 73.95, 74.05),
  capability_xbar_r_usl = capability_case(rings_uwave_r, NA, 74.05),
  capability_xbar_s = capability_case(rings_uwave_sd, 73.97, 74.06),
  individuals = vec(individuals),
  capability_xmr = capability_case(individuals_mr, 73.97, 74.04),
  capability_xmr_lsl = capability_case(individuals_mr, 73.97, NA)
), file = "qcc_reference.json")
