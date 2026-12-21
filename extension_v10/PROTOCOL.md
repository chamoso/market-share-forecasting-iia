# Stage 10 protocol — wider learning-rate search and width on every panel

Written on 21 December 2026, before the runs of this stage were launched, and
hashed in `protocol.sha256`. **This stage is not blind**: every test window it
uses was exposed in stages 1 to 9, and the results of stage 9 were known. It is
reported as a robustness analysis with a fixed design. Before sealing,
`run.py --smoke` was executed (two epochs, output in `smoke/`, deleted and never
analysed) to check that the code runs.

## 1. Why

Stage 9 widened the learning-rate grid to four values, {0.0003, 0.001, 0.003,
0.01}, on the retail panels. The selected rate then lay at an edge of the grid
in 55% to 67% of the fits of several panels, so that search was still binding,
and the aviation and vendor panels were not refitted with wider networks.

## 2. Design

Panels and folds of stages 4 to 6, unchanged: orange, tuna, aviation (3 folds
each), aviation2026 (1 fold), vendors (3 folds), orange_mix and tuna_mix (3
folds each). The stage 6 panels `orange_lag` and `tuna_lag` are omitted because
stage 9 showed that they reproduce orange and tuna exactly. Seeds 0 to 9, the 20
architectures, budget, loss and selection rule of stage 4. `extension_v9/run.py`
is imported unmodified, and through it the sealed stage 4 code, with hashes
checked at run time.

Every architecture is fitted with widths 32 and 128 and eight learning rates,
{0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1}. Three configurations
are read from the same fits: `w32_lr2` (width 32, rates {0.001, 0.003}; the base
configuration, expected to reproduce stages 4 to 9 for cells without attention),
`w32_lr8` and `w128_lr8`. Within a configuration the rate with the lowest
validation total variation is selected (ties to the smaller rate). A fit that
raises a non-finite loss is recorded as failed for that rate and cannot be
selected. Each configuration is analysed separately; width is never selected on
test data.

## 3. Analysis, fixed here

The analysis of stage 9, section 5, with `extension_v9/summarize.py` imported
unmodified: per panel and configuration, the 13 matched contrasts and the
validation-selected cross-family contrast with the market-time and the
seed-aware 95% intervals, the counts within the 5% margin and excluding zero,
and the paired difference between `w128_lr8` and `w32_lr2` for each family.
Additionally, per panel and configuration, the share of fits that select each
learning rate. The search is called *interior* for a panel and configuration
when the two extreme rates together are selected in at most 10% of its fits.

## 4. Reading, stated in advance

The manuscript will report these results in its robustness section whatever
they show, replacing the four-rate analysis of stage 9 as the reference for
capacity and tuning (stage 9 remains the reference for ten seeds in the base
configuration). If the selected non-IIA cell beats the selected IIA control by
more than 5% in any panel and eight-rate configuration, the claim that relaxing
IIA brings little is withdrawn for that panel. If the search is not interior
somewhere, that is reported as a limitation and the grid is not extended again.
All fits are reported; no multiplicity adjustment is applied.
