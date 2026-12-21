# Stage 11 protocol — the wider grid under strict forecast origins

Written on 21 December 2026, before the runs of this stage were launched, and
hashed in `protocol.sha256`. **This stage is not blind**: every test window it
uses was exposed in stages 1 to 10, and the results of stage 10 were known. It
is reported as a robustness analysis with a fixed design. Before sealing,
`run.py --smoke` was executed (two epochs, output in `smoke/`, deleted and never
analysed) to check that the code runs.

## 1. Why

Stage 10 found that, with eight learning rates and width 128, the selected
non-IIA cell beats the selected IIA control on the vendor panel by 7.9%
[4.8, 11.8], and the claim that relaxing IIA brings little was withdrawn for
that panel. Stage 10 used the main folds, in which the early test months of the
aviation and vendor panels are forecast by models whose validation targets
postdate the forecast origin. Stage 7 refitted those panels under strict-origin
folds, but only in the base configuration (width 32, two learning rates, three
seeds). The stage 10 result on vendors has therefore not been checked under
folds that a forecaster could have used.

## 2. Design

Panels: aviation (3 folds), aviation2026 (1 fold), vendors (3 folds), with the
strict-origin folds of stage 7: `strict_fold`, `VAL_LENGTH` and the data loader
are imported from the sealed `extension_v7/run.py`, and the run asserts that the
last validation target is not later than the earliest test origin. Seeds 0 to 9,
the 20 architectures, budget, loss and selection rule of stage 4. The fitting
and evaluation code is that of the sealed `extension_v9/run.py`, imported
unmodified. Widths 32 and 128 and the eight learning rates of stage 10; the
three configurations of stage 10 are read from the same fits: `w32_lr2`,
`w32_lr8`, `w128_lr8`. 70 tasks.

## 3. Analysis, fixed here

The analysis of stage 10 (`extension_v9/summarize.py` imported unmodified): per
panel and configuration, the 13 matched contrasts, the validation-selected
cross-family contrast in total variation and Jensen-Shannon divergence with the
market-time and seed-aware 95% intervals, counts within the 5% margin, the
share of fits selecting each learning rate, and the paired difference of each
wider configuration from `w32_lr2` per family. In addition, the paired contrast
of the validation-selected best cell of each configuration against persistence,
as in stage 7. For seeds 0 to 2 and cells without attention, `w32_lr2` is
expected to reproduce stage 7.

## 4. Reading, stated in advance

The manuscript reports these results whatever they show. For the vendor panel:

- if the cross-family contrast at `w128_lr8` favours the non-IIA cell by more
  than 5%, or its seed-aware interval excludes zero in that direction, the
  stage 10 finding is said to hold under strict origins and the withdrawal
  stands;
- if the seed-aware interval at `w128_lr8` includes zero and the point estimate
  is within 5%, the manuscript says that the gain found in stage 10 is not
  established under strict origins. The withdrawal of the claim for the vendor
  panel is **not** reversed in that case: the manuscript then makes neither
  claim for that panel.

For the aviation panels the same 5% rule as in stage 10 applies: a gain of the
non-IIA cell above 5% in an eight-rate configuration withdraws the claim for
that panel. Whether the best learned cell is distinguishable from persistence
is reported per configuration. All fits are reported; no multiplicity
adjustment is applied; the grid is not extended.
