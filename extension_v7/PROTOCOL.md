# Stage 7 protocol — strict forecast origins and float64 diagnostics

Written on 9 December 2026, before the runs of this stage were launched, and
hashed in `protocol.sha256`. **This stage is not blind**: it answers an external
review of the manuscript, and every test window it uses was exposed in stages 1
to 6. It is reported as a robustness analysis with a fixed design.

## 1. Why

In the aviation panels the predictors are lagged six months and in the vendor
panel twelve months. In stages 1 to 5 the validation block ends in the month
before the test block. A test target at month t has forecast origin t - lag, and
the validation targets observed after that origin took part in early stopping
and in the choice of learning rate. The inputs are correctly lagged, but for the
early months of each test block the fitted model is not one that a forecaster
could have held at the origin. With validation ending at v and lag 6, only the
targets from v + 6 onwards are free of this (v + 12 with lag 12). The retail
panels have lag 1 and are unaffected.

## 2. Part A: strict-origin folds

Panels: aviation (3 folds), aviation2026 (1 fold), vendors (3 folds). The test
blocks are unchanged. Validation now ends at the first forecast origin of the
test block, `val_end = old_val_end + 1 - lag`, and keeps its original length (6,
12 and 6 months); training ends where validation starts. `run.py` asserts that
the last validation target is not later than the earliest test origin. The 20
architectures, three seeds, two learning rates, budget, loss and selection rule
are those of stage 4, whose `models.py`, `fit.py` and `sensitivity.py` are
imported unmodified with hashes checked at run time. 7 folds x 3 seeds x 20
cells = 420 evaluations.

Analysis, fixed here: (i) matched contrasts and the validation-selected
cross-family contrast, with the crossed market and 3-month block bootstrap and
the 5% margin, exactly as in stage 6; (ii) persistence against the
validation-selected best cell; (iii) the same quantities under the original
folds, side by side. The strict design removes information, so higher losses are
expected; the question is whether the conclusions on IIA change.

## 3. Part B: diagnostics on the retail panels

The stage 6 fits were stored as predictions only. The four retail panels of
stage 6 (`orange_lag`, `orange_mix`, `tuna_lag`, `tuna_mix`) are refitted with
the stage 6 folds, seeds and grid (720 evaluations), and `diag.py` is evaluated
on each fitted model in float64:

- `gaussian`: the stage 4 third-party index. In float64 the three degenerate
  cells should fall to the order of 1e-12 or below; if they do, the residue of
  up to 3e-4 seen in float32 is rounding and not a departure from Proposition 1.
- `swap_all`: the stage 6 donor swap (every attribute of k, including its lagged
  share, so the lagged composition seen by the model need not sum to one).
- `swap_cov`: donor swap of all attributes of k except its lagged share.
- `swap_within`: as `swap_cov`, with the donor taken from the same store at
  another date, a marketing mix that product k actually had in that store.
- the fraction of forecast shares that are exactly zero (clipped-linear cells).

Conditional shares are computed from the composition, and pairs with
q_i + q_j = 0 are excluded, so the indices are defined for both normalisations.
Predictions of non-attention cells are expected to reproduce stage 6.
