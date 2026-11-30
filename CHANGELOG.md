# Changelog

## 4.1.0

- New `stability` module: `shelf_life()` estimates ICH Q1E shelf life from
  long-term stability data. It tests batch poolability (equal slopes, then
  equal intercepts, at the Q1E 0.25 level, each against the larger model's
  MSE), fits the most pooled model not rejected (`'separate'`,
  `'common_slope'` or `'pooled'`), and finds the earliest month at which any
  batch's confidence bound of the mean crosses the specification —
  one-sided at `conf_level` for one limit, two-sided when both limits are
  given. The estimate is capped at the Q1E extrapolation limit
  `min(2 × data span, span + 12)` and `limited_by` says which applied (never
  silent). `ShelfLifeSolution.confidence_bounds()` returns the fitted line and
  bounds for plotting. Coefficient covariance is reconstructed in pystatsbio
  (`stability/_ancova.py`). Matches base R `lm()`/`anova()`/
  `predict(se.fit=TRUE)` to 1e-6 relative on all three model paths.

- New `doseresponse.parallelism()`: two-curve LL.4 parallelism assessment
  (USP <1032>/<1034>). Reports the extra-sum-of-squares F-test of the
  parallel model (shared hill/bottom/top) against separate curves; 1 − 2α
  confidence intervals for the slope ratio and the bottom/top differences,
  judged against user-supplied `equivalence_margins` (no defaults); and the
  relative potency under the parallel model, `ec50_ref / ec50_test`, with a
  log-scale Wald interval. Both models are fitted jointly with a pooled
  variance and Gauss-Newton covariance (`doseresponse/_joint.py`). Matches
  base R `nls()` + `anova()` to 1e-6; F-test size 4.9% and RP-interval
  coverage 94.4% in a 1,000-replicate null simulation.

- New `equivalence` module: `tost()` — two one-sided tests for equivalence
  of means; one-sample, paired and two-sample (Welch default, or pooled)
  designs, on the difference or ratio (log) scale. Margins are required
  keyword arguments. Matches base R `t.test()` run as two one-sided tests.

- New `tolerance` module: `tolerance_interval()` with exact normal-theory
  k-factors (`k_one_sided()`: non-central t; `k_two_sided()`: Odeh/Owen
  integral by 256-node Gauss-Legendre quadrature) and distribution-free
  order-statistic intervals. When n is too small for a nonparametric
  coverage/confidence pair it raises and states the minimum n. k-factors
  match base R (`qt(ncp=)`, `integrate()`) to 1e-8 and the published
  Odeh/Owen tables.

- New `process_control` module: `control_chart()` (individuals/moving
  range, X-bar/R, X-bar/S; Phase I estimated or Phase II given
  `center`/`sigma`) with all eight Nelson run rules and out-of-limit checks
  on the dispersion chart; `capability()` for Cp, Cpk, Pp, Ppk with a
  chi-square interval for Pp, a Bissell interval for Ppk, expected ppm
  nonconforming, and a Shapiro-Wilk warning when normality is doubtful; and
  the chart constants `c4()`, `d2()` (exact) and `d3()` (tabulated).
  Limits match the published A2/A3/D4/B4/E2 constants; rule 1 false-alarm
  rate 0.27% on 200,000 in-control points.

- New `variance_components` module: `variance_components()` estimates fully
  nested random-effects variance components for assay precision
  (repeatability and intermediate precision, ICH Q2) by REML (via
  `pystatistics.mixed.lmm`, balanced or not) or the balanced ANOVA
  estimator, which also gives an exact repeatability-SD interval and a
  Satterthwaite intermediate-precision interval. Negative moment estimates
  are truncated to zero with a warning and kept in `raw_variance`. Matches
  R `nlme::lme()` to 5e-6 and `aov()` mean squares to 1e-7.

- `batch_auc` now runs on Apple Silicon GPUs (MPS) with torch >= 2.13:
  `backend='gpu'` uses MPS instead of raising `RuntimeError`, and
  `backend='auto'` picks MPS (float32) over the CPU on MPS-only machines.
  PyTorch 2.13 replaced the MPSGraph-routed `scatter_add_` — the op the
  old prohibition was built on (~150 ms/call, ~20 s end-to-end for 5,000
  markers) — with native Metal kernels; re-benchmarked end-to-end
  2026-08-12 on an M2 Max (torch 2.13.0), MPS is 2.6–67x FASTER than the
  CPU across 100–20,000 markers × 500–1,155 samples (e.g. 5,000×500:
  0.012 s vs 0.67 s CPU), and matches the CPU float64 reference at the
  `GPU_FP32` tier (rtol=1e-4, atol=1e-5) on AUC and DeLong SE in every
  grid cell, including heavily tied data. On torch < 2.13, `'gpu'` still
  raises (now naming the installed torch and the >= 2.13 requirement)
  and `'auto'` still routes to CPU — gated by a local
  `_mps_native_kernels()` predicate in `pystatsbio/diagnostic/_batch.py`.
  `_batch_auc_gpu` takes the device type from the resolved backend
  instead of hardcoding CUDA, and casts to float32 host-side before
  transfer (MPS has no float64). Measurement details and gate rationale:
  `docs/GPU_BACKEND_NOTES.md`.

- `gee(backend='gpu')` now works on Apple Silicon (MPS). Two defects
  made the GEE GPU backend crash on every MPS machine even though it
  was written to support MPS float32 (it explicitly rejects only
  MPS + fp64): (1) the independence-IRLS initialization in
  `pystatsbio/gee/backends/gpu_fit.py` used `torch.linalg.lstsq`,
  which has never been implemented on MPS (`NotImplementedError`
  through torch 2.13) — on non-CUDA devices the weighted least squares
  now solves the normal equations `X'WX beta = X'Wz` by Cholesky (SPD
  for full-rank X; CUDA keeps QR-based `lstsq` unchanged); (2) the
  return path cast results to float64 on-device, which MPS cannot
  represent — results now transfer to host first and widen there
  (numerically identical on CUDA; fp32→fp64 widening is exact).
  Validated on an M2 Max (torch 2.13.0): MPS matches the CPU float64
  reference within the `GPU_FP32` tier (rtol=1e-4, atol=1e-5; observed
  coefficient/robust-SE deviations ~1e-8) at n up to 20,000.
  Disclosure: MPS is ~12x SLOWER than the CPU end-to-end at every
  shape tested (e.g. n=20,000, p=11: 3.2 s vs 0.25 s) because the fit
  loop is bound by batched `torch.linalg.solve`, still slow on Metal —
  explicit `backend='gpu'` honors the device request (useful for
  MPS-resident DataSource pipelines); see `docs/GPU_BACKEND_NOTES.md`.

- `gee(backend='auto')` no longer crashes on MPS-only machines. The
  dispatcher routed `'auto'` to any detected GPU, so on Apple Silicon
  it fell into the MPS path (and the `lstsq` crash above) instead of
  the documented "CUDA if present, else CPU" behavior. `'auto'` now
  never resolves to MPS for gee — matching the gee docstring and the
  core pystatistics fitting-function policy, and the right call given
  the measured MPS slowdown (unlike `batch_auc`, where a measured MPS
  win justifies its local auto-picks-MPS override).

- Docs: corrected the Apple Silicon benchmark hardware throughout — the
  measurements were taken on an M2 Max, not an M2 Ultra (including the
  2.0.0 changelog entry, "1350x slower on M2 Ultra" → "M2 Max"). Numbers
  are unchanged; only the chip name was wrong.

- Docs: fixed docstring formatting so the Sphinx API reference renders
  cleanly. Set ``napoleon_use_ivar`` so dataclass "Attributes" sections
  render as inline field lists instead of duplicate object descriptions
  (removed ~73 "duplicate object description" warnings), and escaped the
  ``1 / |RD|`` expression in ``Epi2x2Params`` so it is no longer misread
  as an undefined RST substitution. No behavior, signature, or
  documented-value changes — docstring/config formatting only. The docs
  now build warning-free under ``sphinx-build -W``.


## 4.0.3

- `pk.nca` now delegates terminal-slope (lambda_z) estimation to
  `pystatistics.regression.simple_ols` instead of `scipy.stats.linregress`
  (`pystatsbio/pk/_nca.py::_estimate_lambda_z`). Estimated lambda_z, adjusted
  R-squared, and the selected terminal window are unchanged: the adjusted
  R-squared best-fit (ARS) window-selection rule and its 1e-4 near-tie
  tolerance are preserved exactly. Requires `pystatistics>=5.1` (raised from
  `>=5.0`).
- Degenerate terminal windows in `pk.nca` are now handled through the library's
  own error type instead of depending on scipy's edge-case behaviour: a
  zero-variance window raises `LambdaZEstimationError` (fixed
  `lambda_z_n_points=`) or is skipped as a candidate (auto-select), which
  `nca()` reports as `lambda_z=None` plus an explanatory warning. This is
  defensive hardening, not a user-visible fix — duplicate time points are
  already rejected at input validation, and a flat terminal window already
  failed the existing non-negative-slope check. Previously a zero-variance
  window would have surfaced as a raw `scipy` `ValueError` escaping `nca()`.


## 4.0.2

### Summary

4.0.2 fixes defects surfaced while assembling the formal validation evidence for
4.0.1 — most importantly a silently-wrong relative potency for non-parallel
asymmetric dose-response curves, and a silent failure in NCA. It also aligns the
dose-response standard errors with R drc and implements the AUMC/MRT parameters
the docstring already advertised.

### Added

- **`pk.nca()` now computes and exposes AUMC and MRT.** `.aumc_last` (area under
  the first moment curve to the last measurable concentration), `.aumc_inf`
  (extrapolated to infinity), and `.mrt` (mean residence time = AUMC_inf/AUC_inf)
  are new `NCASolution` accessors — standard NCA parameters that the module
  docstring listed but had never actually wired into the result. They match
  `NonCompart::sNCA`'s AUMCLST/AUMCIFO/MRTEVIFO to ~1e-13.
  (`pystatsbio/pk/_nca.py`, `pystatsbio/pk/_common.py`)
- **`DoseResponseSolution` exposes the parameter covariance matrix** as `.cov`.

### Changed

- **Dose-response standard errors now use the observed-information covariance,
  matching R drc.** `fit_drm` coefficient SEs, the `ec50()` delta-method SE, and
  the `relative_potency()` Fieller interval previously used the Gauss-Newton
  covariance `s²(JᵀJ)⁻¹`; they now use `s²(½H)⁻¹` (the inverse scaled RSS
  Hessian), which is exactly what `drc::drm()`/`drc::ED()` report. The two are
  asymptotically equivalent but differed by up to ~11% on the Hill-slope SE for
  the log-logistic family (and ~1% on the EC50 CI width); coefficient SEs now
  agree with drc's `summary()` to <1% and the EC50 SE to <4e-4. This is a small
  user-visible change to the reported uncertainties (the point estimates are
  unchanged). (`pystatsbio/doseresponse/_fit.py`, `_potency.py`)

### Fixed

- **`doseresponse.relative_potency()` now ratios the solved ED50s, not the raw `e`
  parameters.** It previously divided the two fits' `e` location parameters. For
  the symmetric LL.4 — and for any two *parallel* curves, where the `e`-to-ED50
  factor is identical and cancels — that is the same number. For **non-parallel
  asymmetric** fits (LL.5/W1.4/W2.4/BC.5) it is not the potency ratio at all: on a
  non-parallel LL.5 pair it returned 1.70 where the true ED50 ratio is 0.40 — the
  wrong magnitude *and* the wrong direction. It now uses the same solved ED50 (and
  its delta-method SE) that `ec50()` returns, so it is correct regardless of
  parallelism. Parallel-curve results are unchanged.
  (`pystatsbio/doseresponse/_potency.py`)
- **`pk.nca()` no longer fails silently when the terminal phase cannot be fitted.**
  The `LambdaZEstimationError` was suppressed, returning `lambda_z` — and every
  parameter derived from it (`half_life`, `auc_inf`, `auc_pct_extrap`, `clearance`,
  `vz`) — as `None` with an **empty** `.warnings` tuple and no other signal. The
  reason is now reported in `.warnings`. The degenerate all-zero-concentration
  profile warns too. (`pystatsbio/pk/_nca.py`)

### Documentation

- `pk`: the module docstring claimed **AUMC and MRT** among the computed
  parameters; neither is computed or exposed by `nca()` (the moment-curve helpers
  are not wired into the result). The claim is removed and the omission stated.
- `pk`: "Validates against PKNCA" removed — PKNCA uses a different default
  terminal-slope selection and is not a validated reference for this module. The
  validated reference is `NonCompart::sNCA()`.
- README: `relative_potency()` was listed as `drc::EDcomp()` **"with parallelism
  test"** — no parallelism test is performed. The entry now states what the
  function actually does (ratio of ED50s with a Fieller interval), and the
  docstring notes that assessing parallelism is the caller's responsibility.


## 4.0.1

### Summary

4.0.1 corrects the documented reference for the `gee` working-correlation
estimator. No numeric behaviour changes.

### Documentation

- **`gee` now states its correlation estimator and cites the right reference.**
  The working-correlation parameters use the classical **Liang-Zeger (1986)**
  method of moments — for AR(1), the lag-1 adjacent-pair Pearson-residual moment,
  the same convention as R `gee::gee(corstr="AR-M", Mv=1)` and **SAS PROC
  GENMOD**. The docs previously cited only `geepack::geeglm()`, which uses the
  Yan & Fine (2004) *all-lag* estimating equation for the AR(1) correlation and so
  is **not** the matching reference for that structure. Both estimators are
  consistent when AR(1) is correctly specified (both recover the true alpha), but
  they converge to different limits when AR(1) is misspecified — pystatsbio/SAS to
  the true lag-1 correlation, geepack to an all-lag compromise. Coefficients and
  robust SE still match `geepack` under independence and exchangeable.
  (`pystatsbio/gee/__init__.py`, `README.md`)


## 4.0.0

### Summary

4.0.0 is a correctness bundle from the first full validation sweep of every
subsystem against its R reference (drc, PKNCA/NonCompart, pROC/epiR, pwr/PowerTOST,
epiR/epitools, metafor, geepack). It fixes several silently-wrong results in the
dose-response and epidemiology modules and a heterogeneity-statistic bug in
meta-analysis, plus documentation corrections. Results now agree with the R
references to their stated tolerances. It is a **major** release because one fix
changes a public signature (see Breaking changes).

### Breaking changes

- **`epi.rate_standardize(method="indirect")` now requires a `standard_weights`
  argument** (the standard population's stratum sizes) to compute the standardized
  rate, and raises `ValidationError` without it. Previously the standardized rate
  was silently wrong (it collapsed to the crude study rate); computing it correctly
  needs the standard population's age distribution, which the old signature did not
  carry. The SIR (the primary indirect output) is unaffected. Direct
  standardization is unchanged.

### Fixed

- **`doseresponse.ec50()` now returns the true EC50/ED50 for asymmetric models.**
  It previously returned the model's raw `e` location parameter, which is the
  half-maximal dose only for the symmetric LL.4 model; for LL.5/W1.4/W2.4/BC.5 it
  was off by 9–27% (e.g. LL.5 on `drc::ryegrass`: 2.21 vs the correct 3.02).
  `ec50()` now solves the fitted curve for the dose at the half-maximal response,
  matching `drc::ED(type="relative")` to <2e-5, and its confidence-interval SE
  comes from the delta method applied to the solved ED50 (matching
  `drc::ED(interval="delta")`). LL.4 is unchanged (ED50 == e).
  (`pystatsbio/doseresponse/_potency.py`)
- **`doseresponse.fit_drm(model="W2.4")` no longer converges to an inferior local
  optimum on decreasing data.** The data-driven self-start seeded the wrong basin,
  silently returning a ~14%-worse RSS with swapped asymptotes (RSS 6.02 vs drc's
  5.29 on `ryegrass`). An auto-start W2.4 fit now also tries the mirror start and
  keeps the lower-RSS result, recovering the natural-label global optimum.
  Multistart never worsens a fit. (`pystatsbio/doseresponse/_fit.py`)
- **`epi.epi_2by2` population attributable fraction now uses the exposure
  prevalence.** Levin's PAF was computed with the disease prevalence `(a+c)/n`
  instead of the exposure prevalence `(a+b)/n`, giving a value matching no
  standard estimand (e.g. 0.286 instead of the correct 0.500 on a table with
  RR=3 and 50% exposed). (`pystatsbio/epi/_measures.py`)
- **`epi.rate_standardize(method="indirect")` now returns the correct
  standardized rate.** The adjusted rate weighted the standard rates by the
  *study* person-time, which algebraically collapsed it to the crude study rate.
  It now takes a new **`standard_weights`** argument (the standard population's
  stratum sizes, matching `epitools::ageadjust.indirect`'s `stdpop`) and returns
  `SIR × standard-population crude rate`, matching epitools to ~1e-13. The
  `indirect` method now requires `standard_weights` and fails loud without it
  (the SIR itself is unaffected). (`pystatsbio/epi/_standardize.py`)
- **`meta.rma` now reports estimator-specific I² and H².** They were computed
  from Cochran's Q (the DerSimonian-Laird value) for every estimator, so
  `method="REML"` (the default) and `method="PM"` reported DL's heterogeneity
  statistics instead of their own (e.g. REML I² 92.65 instead of 92.07 on the
  BCG dataset). I²/H² now come from each method's tau² via the "typical"
  within-study variance, matching `metafor::rma`; DL is unchanged. Also,
  `method="REML"`'s tau² standard error now uses the expected (Fisher)
  information, matching `metafor` to ~1e-8. (`pystatsbio/meta/_random.py`)
- **`pk.nca` terminal-slope (lambda_z) auto-selection now uses the WinNonlin/
  NonCompart "Adjusted R-squared Best Fit" (ARS) rule.** It previously took the
  strict argmax of the adjusted R², which on some profiles selects fewer terminal
  points than the pharmacometrics standard (e.g. 3 vs 7 points on one
  Theophylline subject, a ~4% half-life difference). It now chooses the window
  with the most points whose adjusted R² is within 0.0001 of the maximum,
  matching `NonCompart::sNCA` to machine precision across the Theophylline
  dataset. (`pystatsbio/pk/_nca.py`)

### Documentation

These correct descriptions and references where the code was already correct and
R-matching; no numeric behaviour changed.

- `doseresponse.ec50()`: the confidence interval is a raw-scale symmetric Wald
  interval (delta method), not a log-scale interval.
- `diagnostic.roc()` AUC CI: described as a symmetric Wald interval on the AUC
  scale (matching `pROC::ci.auc(method="delong")`), not "logit-transformed".
- `power.power_crossover_be()`: documents that power uses the noncentral-t
  approximation (PowerTOST `method="nct"`), which differs from PowerTOST's default
  `exact` (Owen's Q) in power by up to ~1e-2 at low power/high CV; sample size is
  unaffected.
- README power R-reference table: corrected three entries that named R functions
  which do not exist in the cited packages (`power_anova_factorial`,
  `power_superiority_mean`, `power_cluster`) and re-pointed `power_fisher_test` and
  `power_crossover_be` to the references they actually match.
- `gee`: documents that `.scale`/`.alpha` use a degrees-of-freedom correction
  (matching statsmodels; differs from geepack's uncorrected moments by <1-2%),
  while coefficients and robust SE match geepack.
- `epi.rate_standardize` (direct): clarified that the CI is a normal approximation
  (the point estimate and variance match `epitools::ageadjust.direct`; the
  Fay-Feuer gamma interval endpoints differ).


## 3.0.0

### Summary

3.0 tracks the PyStatistics 5.0 API. PyStatsBio's statistical results are
unchanged; this is a breaking release because the required PyStatistics floor
moves to 5.0 (the 4.x API it was built against is gone) and one relayed value
changes.

### Changed

- **Requires `pystatistics>=5.0`** (was `>=4.0`). PyStatistics 5.0 hard-renamed
  ~40 public names and removed the 4.x surface with no shim, so PyStatsBio
  cannot run on 4.x. PyStatsBio's own source needed no code changes: its only
  coupling to PyStatistics is through internal infrastructure
  (`core.exceptions`, `core.result`, `core.compute.{backend,device,tolerances}`,
  `regression.families`), all of which 5.0 left stable. Verified by running the
  full test suite against `pystatistics==5.0.0` from PyPI. (`pyproject.toml`)
- **GLM/GEE family names are lowercase.** `gee(..., family="gamma").family_name`
  now returns `"gamma"` instead of `"Gamma"`, matching the sibling families
  (`"gaussian"`, `"binomial"`, `"poisson"`). The value is relayed straight from
  PyStatistics' `Family.name`, which 5.0 changed for naming consistency
  (`GammaFamily`→`Gamma`, `.name` `'Gamma'`→`'gamma'`); PyStatsBio's GEE code
  (`gee/__init__.py`) was already correct and needed no change. Updated the one
  stale test assertion in `tests/gee/test_gee.py`
  (`TestBasicFitting::test_gamma_family`).

### Fixed

- **README dose-response model identifier corrected**: the `doseresponse`
  models list advertised `BC.4` for the Brain-Cousens hormesis model, but
  `fit_drm`/`fit_drm_batch` only accept `BC.5` (the shipped model is the
  5-parameter Brain-Cousens). Following the README verbatim raised a
  `ValidationError`. The README now lists `BC.5`; the code is unchanged.
- `docs/conf.py` `version`/`release` were stuck at `0.1.0` (never tracked the
  package version); set to `3.0.0`.
- `pystatsbio/CONVENTIONS.md` §0 now cites the pystatistics **5.0** constitution
  and its amendments **A1–A14** (was "4.0" / "A1–A5").


## 2.0.0 — the consistency release

A library-wide pass that aligns PyStatsBio with the PyStatistics 4.0 API
conventions. **This release contains breaking interface changes** — parameters,
option values, and result classes were renamed and old spellings removed (no
alias). **No statistical or numerical behavior changed.** Requires
`pystatistics>=4.0`.

#### Result objects (breaking)

- **Every public function now returns a `…Solution`** wrapping an immutable
  result payload. Each Solution exposes the former result fields as read-only
  properties (so `result.n`, `result.auc`, `result.coefficients`, etc. keep
  working) plus the uniform `.backend_name`, `.timing`, `.warnings`, and `.info`
  accessors and a Jupyter `_repr_html_`. Renamed: `PowerResult` →
  `PowerSolution`, `GEEResult` → `GEESolution`, `MetaResult` → `MetaSolution`,
  `NCAResult` → `NCASolution`, the diagnostic `ROCResult` / `ROCTestResult` /
  `DiagnosticResult` / `CutoffResult` / `BatchAUCResult`, the dose-response
  `DoseResponseResult` / `BatchDoseResponseResult` / `EC50Result` /
  `RelativePotencyResult` / `BMDResult`, and the epi `Epi2x2Result` /
  `MantelHaenszelResult` / `StandardizedRate` → their `*Solution` equivalents.
- `ec50()` results expose the EC50 as `.estimate` (was `.ec50`); the fitted
  curve coefficients remain available as `fit.params` (a `CurveParams`).

#### Power-analysis parameters (breaking)

Descriptive names replace the single-letter symbols:

| Old | New |
|---|---|
| `d` / `f` / `h` (effect sizes) | `effect_size` |
| `k` | `n_groups` |
| `hr` | `hazard_ratio` |
| `cv` | `coef_variation` |
| `sd` | `std` |
| `p1` / `p2` | `prop1` / `prop2` |
| `power_t_test(type=)` | `test_type` |

`n` (sample size) and `icc` are unchanged.

#### Option values (breaking)

- `alternative`: `"two-sided"` / `"one-sided"` (were `"two.sided"` /
  `"one.sided"`).
- `test_type`: `"two-sample"` / `"one-sample"` (were `"two.sample"` /
  `"one.sample"`).
- `power_anova_factorial(effect=)`: `"main-a"` / `"main-b"` (were `"main_A"` /
  `"main_B"`).
- `epi.mantel_haenszel(measure=)`: `"odds-ratio"` / `"risk-ratio"` (were
  `"OR"` / `"RR"`).

#### Backend & precision (breaking)

- GPU precision now lives in the `backend=` string: `"cpu"` (float64), `"gpu"`
  (float32), `"gpu_fp64"` (CUDA float64), or `"auto"`. The separate `use_fp64`
  flag is removed — pass `backend="gpu_fp64"` for double precision. Applies to
  `gee`, `diagnostic.batch_auc`, and `doseresponse.fit_drm_batch`.
- The batch GPU paths now reject unknown backend strings with a clear message
  and fail loudly when a GPU is requested but unavailable (instead of silently
  falling back). `batch_auc` is CUDA-only; `fit_drm_batch` runs float32 on
  Apple Silicon.

#### Errors

- Input validation raises `ValidationError` (which subclasses the builtin
  `ValueError`, so existing `except ValueError` code keeps working);
  non-convergence raises `ConvergenceError`; numerical failures raise
  `NumericalError`; an unavailable GPU raises `RuntimeError`.


## 1.6.1

### Changed
- Promoted the PyPI Development Status classifier from "3 - Alpha" to
  "5 - Production/Stable", reflecting the maturity of the seven shipped,
  R-validated modules.


## 1.6.0

- **GEE GPU backend** — `pystatsbio/gee/backends/gpu_fit.py`,
  `backends/_gpu_correlation.py`, `backends/_gpu_family.py`. The
  CPU GEE iterates over clusters in a Python loop, solving per-
  cluster working-covariance systems one at a time. The GPU backend
  groups clusters by size and batches the `(K_s, s, s)` working-
  covariance solves into a single `torch.linalg.solve`, then reduces
  the bread/score/sandwich-meat contributions across all clusters in
  vectorized tensor ops. The wins grow with cluster count:

    | shape (K, m, p)           | CPU      | GPU (numpy per-call) | GPU (DataSource) | speedup |
    |---------------------------|---------:|---------------------:|-----------------:|--------:|
    | geepack::dietox-like 72×12×4 | 7.1 ms  | 2.9 ms              | 2.9 ms          | 2.4×   |
    | K=100 m=5 p=4             | 11.8 ms  | 4.0 ms              | 4.0 ms          | 2.9×   |
    | K=500 m=5 p=4             | 57.9 ms  | 3.7 ms              | 3.8 ms          | 15.4×  |
    | K=1000 m=5 p=4            | 115.5 ms | 3.8 ms              | 3.9 ms          | 30.0×  |
    | K=2000 m=8 p=6            | 173.3 ms | 3.9 ms              | 4.0 ms          | 43.5×  |
    | K=5000 m=10 p=8           | 454.2 ms | 6.0 ms              | 6.7 ms          | 67.5×  |

  Supports all four CPU correlation structures (independence,
  exchangeable, AR(1), unstructured) and the four supported GLM
  families (gaussian/identity, binomial/logit, poisson/log,
  gamma/inverse). Unequal cluster sizes handled via size-grouped
  batching (one batched solve per distinct cluster size). Default
  precision is FP32 (`use_fp64=False`); FP64 available on CUDA for
  machine-precision parity with CPU.

- **GEE accepts torch.Tensor input** — `gee()` now accepts either
  numpy arrays or `torch.Tensor` for `y`, `X`, and `cluster_id`.
  Device-resident tensors (from `DataSource.from_arrays(...).to('cuda')`)
  skip per-fit H2D transfer of the design matrix, following the same
  convention as `pca()` and `multinom()`. Tensor input infers
  `backend='gpu'`; explicit `backend='cpu'` with a GPU tensor raises
  (Rule 1: no silent device migration).

- **Two-tier validation for GEE** — CPU path remains validated
  against R `geepack::geeglm()`. GPU path is validated against CPU at
  the `GPU_FP32` tolerance tier (rtol = 1e-4, atol = 1e-5) on
  coefficients and robust SE; CUDA FP64 matches CPU to machine
  precision. `TestGeeGPU` in `tests/gee/test_gee.py` adds the standard
  7 GPU-backend tests mirroring the existing `TestMultinomGPU` and
  `TestPCAGPU` suites.


## 1.5.0

### Summary

Three new modules covering epidemiology, meta-analysis, and longitudinal data
analysis. The `gee` module establishes the first real cross-package dependency
on PyStatistics. Adds 190 new tests.

### Added

#### Epidemiology Module

- **`epi_2by2(table)`** — RR, OR, RD, attributable fraction, PAF, NNT from 2×2
  tables. Validates against R `epiR::epi.2by2()`.
- **`rate_standardize(counts, person_time, standard_pop)`** — Direct and indirect
  age-standardization. Validates against R `epitools`.
- **`mantel_haenszel(tables, measure='OR')`** — MH pooled OR/RR, CMH chi-squared,
  Breslow-Day homogeneity test. Validates against R `stats::mantelhaen.test()`.

#### Meta-Analysis Module

- **`rma(yi, vi, method='REML')`** — Inverse-variance weighted meta-analysis
  matching R `metafor::rma()`. Methods: FE, DerSimonian-Laird, REML,
  Paule-Mandel. Heterogeneity: Cochran's Q, I², H², tau² with SE.

#### GEE Module

- **`gee(y, X, cluster_id, family='gaussian', corr_structure='exchangeable')`**
  — Generalized Estimating Equations matching R `geepack::geeglm()`. First
  PyStatsBio module to import Family/Link from `pystatistics.regression`.
  Working correlations: independence, exchangeable, AR(1), unstructured.
  Sandwich (robust) variance estimator.

### Tests

190 new tests. Total: 633.

## 1.1.0

### Summary

Fully vectorized GPU `batch_auc` kernel (49-63x speedup on CUDA), 19x faster CPU dose-response fitting via MINPACK LM optimizer with analytical Jacobians (3.3x faster than R drc), and bug fixes from 1.0.1.

### Changed

- **`batch_auc(backend='gpu')`**: Replaced sequential per-marker Python loops with fully vectorized tie detection using `diff` + `cumsum` for group IDs and `scatter_add_` for midrank computation. Zero Python loops touch GPU tensors.
- **`batch_auc(backend='gpu')` on MPS**: Now raises `RuntimeError` instead of silently running ~1000x slower than CPU. Metal's `scatter_add_` does not handle the sparse scatter pattern used by the vectorized midrank kernel efficiently (tested at 1350x slower on M2 Max with 5K markers).
- **`batch_auc(backend='auto')` on Apple Silicon**: Now correctly routes to CPU.
- **`fit_drm` optimizer**: Uses `method='lm'` (MINPACK `lmder` Fortran routine) instead of `method='trf'`. The entire Levenberg-Marquardt iteration loop runs in compiled Fortran, eliminating Python-level overhead (~150 iterations x function call overhead per fit). Falls back to TRF only when custom bounds or weights are explicitly requested.
- **LL.4 analytical Jacobian**: Closed-form derivatives replace 2-point numerical finite differences. Eliminates 4x redundant function evaluations per Jacobian computation. Uses `scipy.special.expit` for numerically stable sigmoid.
- **log(ec50) reparameterization**: Fits `log(ec50)` instead of `ec50`, removing the positivity bound (`ec50 > 0` is automatic via `exp`). Enables `method='lm'` which does not support bounds. Jacobian column transformed back to natural scale for correct SE computation.
- **Fail-fast on hopeless data**: `max_nfev=200` for the LM path. Converged fits use ~20-50 evaluations; if 200 is not enough, the data has no dose-response signal. Prevents burning 2000 evaluations on flat/inactive compounds.

### Fixed

- **`power_crossover_be`**: TOST alpha convention now matches R PowerTOST.
- **`roc` DeLong CI**: Uses normal (Wald) interval on original scale, matching R pROC `ci.auc(method="delong")`.
- **`ec50` CI**: Uses t-distribution with residual df on raw scale, matching R drc `ED(interval="delta")`.

### Performance

- **`batch_auc` GPU** (RTX 5070 Ti, 1,155 TCGA BRCA samples):
  - 1,000 markers: 63x speedup (CPU 0.18s, GPU 0.003s)
  - 5,000 markers: 63x speedup (CPU 0.92s, GPU 0.015s)
  - 20,000 markers: 49x speedup (CPU 3.6s, GPU 0.074s)
  - Previous: GPU was 2-5x slower than CPU at all scales
- **`fit_drm` CPU** (Tox21 AID 743083, 8,358 compounds x 8 doses):
  - Before: 433s (19 cmpd/s) — 5.8x slower than R
  - After: 22.6s (369 cmpd/s) — 3.3x faster than R
  - R drc: 74.6s (112 cmpd/s)
  - EC50 correlation vs R on active compounds: 0.978

## 1.0.1

### Summary

Bug fixes to match R reference implementations for power analysis, ROC confidence intervals, and EC50 confidence intervals.

### Fixed

- **`power_crossover_be`**: TOST alpha convention now matches R PowerTOST — `alpha` is the per-test significance level (each one-sided test at `alpha`, producing a `1 - 2a` confidence interval). Previously `alpha` was incorrectly split as `alpha/2` per test, resulting in overly conservative sample sizes.
- **`roc` DeLong CI**: AUC confidence interval now uses the normal (Wald) interval on the original scale, matching R pROC `ci.auc(method="delong")`. Previously used a logit-transformed interval.
- **`ec50` CI**: Confidence interval now uses the t-distribution with residual degrees of freedom on the raw scale, matching R drc `ED(interval="delta")`. Previously used the normal distribution on the log scale.

## 1.0.0

### Summary

Initial release of pystatsbio with modules for power analysis, dose-response modeling, diagnostic accuracy, and pharmacokinetic analysis.

### Added

- **`power/`** — Sample size and power calculations for clinical trial designs: two-sample and paired t-tests, proportions (chi-squared, Fisher exact), log-rank (survival), one-way and factorial ANOVA, non-inferiority/equivalence/superiority for means and proportions, crossover bioequivalence (PowerTOST method), and cluster-randomized trials. Validated against R packages `pwr`, `TrialSize`, `gsDesign`, `PowerTOST`, and `samplesize`.
- **`doseresponse/`** — Dose-response modeling for preclinical pharmacology: 4-parameter log-logistic (4PL/LL.4), 5-parameter log-logistic (5PL/LL.5), Weibull-1, Weibull-2, Brain-Cousens hormesis models. EC50/IC50 estimation, relative potency (parallelism-tested), benchmark dose (BMD/BMDL) analysis, and GPU-accelerated batch fitting for high-throughput screening. Validated against R packages `drc` and `BMDS`.
- **`diagnostic/`** — Diagnostic accuracy analysis for biomarker evaluation: ROC curves with DeLong AUC and confidence intervals, DeLong AUC comparison test, sensitivity/specificity/PPV/NPV/likelihood ratios at any threshold, optimal cutoff selection (Youden, min-distance, cost-weighted), and batch AUC computation for biomarker panel screening. Validated against R packages `pROC`, `OptimalCutpoints`, and `epiR`.
- **`pk/`** — Non-compartmental pharmacokinetic analysis (NCA): AUC (linear, log-linear, linear-up/log-down trapezoidal), Cmax, Tmax, terminal elimination rate constant (lambda_z), half-life, clearance (IV and extravascular), volume of distribution, AUMC, and MRT. Validated against R packages `PKNCA` and `NonCompart`.
