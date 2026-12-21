# Stage 9 protocol — training variation, capacity and tuning

Written on 21 December 2026, before the runs of this stage were launched, and
hashed in `protocol.sha256`. **This stage is not blind**: every test window it
uses was exposed in stages 1 to 8. It is reported as a robustness analysis with
a fixed design. Before sealing, `run.py --smoke` was executed (two epochs, output
in `smoke/`, deleted and never analysed) to check that the code runs.

## 1. Why

Two objections to stages 4 to 8 are addressed.

1. The intervals of stages 4 to 8 average three seeds and resample markets and
   periods only. They do not describe the variation of training, and under the
   exact null of stage 8 five of eight cross-family intervals exclude zero.
2. Every network has width 32 and its learning rate is chosen between two
   values. A gain from relaxing IIA could be hidden by lack of capacity or by
   coarse tuning.

## 2. Part A: ten seeds on every panel

Panels and folds are those of stages 4 to 6, unchanged: orange, tuna, aviation
(3 folds each), aviation2026 (1 fold), vendors (3 folds), and the four retail
panels of stage 6 (`orange_lag`, `orange_mix`, `tuna_lag`, `tuna_mix`, 3 folds
each). Seeds 0 to 9. The 20 architectures, budget, loss and selection rule are
those of stage 4, whose `models.py`, `fit.py` and `sensitivity.py` are imported
unmodified with hashes checked at run time. The base configuration (width 32,
learning rate chosen from {0.001, 0.003} on validation total variation) is the
one of stages 4 to 8; for seeds 0 to 2 the cells without attention are expected
to reproduce the stored results, and the largest deviation is reported.

## 3. Part B: capacity and tuning on the retail panels

On the six retail panels every architecture is also fitted with width 128 and
with learning rates {0.0003, 0.001, 0.003, 0.01}. Four configurations are read
from the same fits: `w32_lr2` (base), `w32_lr4`, `w128_lr2`, `w128_lr4`. In each,
the learning rate is the one with the lowest validation total variation within
the configuration's grid (ties to the smaller rate). A fit that raises a
non-finite loss is recorded as failed for that learning rate and cannot be
selected. Width is never selected on test data: each configuration is analysed
separately.

## 4. Part C: synthetic control with ten seeds

The 16 configurations of stage 8 with gamma in {0, 0.25} are simulated again
with the stage 8 generator (`extension_v8/run.py`, imported unmodified, same
random streams, so the data are identical) and fitted in the base configuration
with seeds 0 to 9.

## 5. Analysis, fixed here

For each panel and configuration: the 13 matched contrasts and the
validation-selected cross-family contrast in total variation, relative to the
control, as in stage 6 (validation means are taken over all seeds and folds; test
losses play no part in selection). Each contrast gets two 95% intervals from
2,000 replicates:

- **market-time**: the crossed market and circular block bootstrap of stage 4
  (blocks of 8 weeks for retail, 3 months otherwise) on seed-averaged losses.
- **seed-aware**: the same draws of markets and blocks, and in each replicate
  the seeds of every fold are also resampled with replacement, jointly for the
  two arms of the contrast (the paired difference of seed s is the unit). With
  uniform seed weights the routine must reproduce the stage 4 interval; this is
  asserted.

Reported per panel and configuration: the number of matched contrasts whose
interval lies within the 5% margin, the number whose interval excludes zero in
each direction, and the cross-family contrast, under both intervals; the
standard deviation across seeds of the pooled contrast; the same counts with
seeds 0 to 2 only. Jensen-Shannon divergence is reported for the cross-family
contrast. For Part B, additionally the total variation of the selected IIA and
non-IIA cells in each configuration and the paired difference between
`w128_lr4` and `w32_lr2` for each family. For Part C: for each configuration the
cross-family contrast with the market bootstrap of stage 8 and with the
seed-aware interval (markets are independent, so the block length is 1), and the
number of the eight gamma = 0 intervals that exclude zero under each.

## 6. Reading, stated in advance

The manuscript will report the ten-seed, seed-aware results in its robustness
section, whatever they show, and will state where they differ from the
three-seed results of the main tables. If the number of matched contrasts within
the margin on the five lagged panels falls below 50 of 65, or if a cross-family
contrast changes sign with an interval excluding zero, the headline claims are
revised. If a wider or better tuned non-IIA cell beats the corresponding IIA
control by more than 5% on any retail panel, the claim that relaxing IIA brings
little on those panels is withdrawn for that panel. All fits are reported;
failures are recorded and not replaced. No multiplicity adjustment is applied,
as in the earlier stages.
