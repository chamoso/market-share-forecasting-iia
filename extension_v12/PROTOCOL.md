# Stage 12 protocol — forecasts of the vendor panel made before the data exist

Written on 21 December 2026 and hashed in `protocol.sha256` before the runs of
this stage were launched. Before sealing, `run.py --smoke` and
`evaluate.py --dry-run` were executed (two epochs and synthetic targets, output
deleted and never analysed) to check that the code runs.

## 1. Why

Every test window of the study had been examined before its analyses were
fixed. Stages 10 and 11 found that on the vendor panel the selected non-IIA cell
beats the selected IIA control by 5% to 8%, and that under strict forecast
origins neither is distinguishable from persistence. This is the only panel on
which relaxing IIA is found to help, and the finding has no prospective test.

The stored panel was retrieved on 22 September 2026 and its last target month is
September 2026 (index 201). With a twelve-month lag, the inputs for the targets
of October 2026 to September 2027 are already in the stored panel, so forecasts
for those twelve months can be computed now, before any of them is retrieved by
this project. The September 2026 figure was month-to-date at retrieval; it is
used as stored, as a forecaster would have had it.

## 2. Forecasts

`run.py` fits the 20 architectures of stage 4 with seeds 0 to 9, widths 32 and
128 and the eight learning rates of stages 10 and 11, on the strict-origin fold
that continues the stage 7 sequence: training targets up to index 184,
validation targets 185 to 190, forecast targets 202 to 213. The last validation
target is not later than the first forecast origin (asserted). The fold
function and data loader are imported from the sealed `extension_v7/run.py` and
the grid fit from the sealed `extension_v9/run.py`. For each seed, architecture
and configuration (`w32_lr2`, `w32_lr8`, `w128_lr8`) the forecast of the
validation-selected learning rate is stored for the 50 markets and 12 months.

When the job ends, the SHA-256 of every file in `forecasts/` is written to
`forecasts.sha256` and committed to the public repository of the study together
with this protocol, so that the forecasts are dated by a third party. No target
month is downloaded before that commit.

## 3. Evaluation, fixed here

`evaluate.py` (hashed with this protocol) is run on a fresh download of the
source and scores complete calendar months only, a month being used when all 50
markets report it. For each configuration it selects, from validation loss
averaged over seeds, the best non-IIA cell, the best IIA control and the best
cell of the grid. These selections depend only on the hashed forecasts files.
It reports, in total variation and Jensen-Shannon divergence, with the
market-time and the seed-aware 95% intervals of stage 9 (3-month blocks):

- C1, the cross-family contrast of the selected non-IIA cell against the
  selected IIA control;
- C2, the selected non-IIA cell against persistence;
- C3, the selected IIA control against persistence.

The primary configuration is `w128_lr8` and the primary loss is total
variation. There are two readings:

- a **first reading** when October to December 2026 are complete (150
  observations). It is reported as an early, low-power look and no claim is
  changed on its account unless C1 favours the IIA control with a seed-aware
  interval that excludes zero, in which case the manuscript says that the
  vendor gain did not appear prospectively in the first three months;
- the **final reading** when all twelve months are complete (600 observations).

## 4. Reading of the final result, stated in advance

- The vendor finding is **confirmed** if C1 favours the non-IIA cell and its
  seed-aware interval excludes zero.
- It is **not confirmed** if that interval includes zero, and **contradicted**
  if it excludes zero in favour of the IIA control. In both cases the
  manuscript, or a correction to it if it has been published, says so, and
  makes no claim that relaxing IIA helps on this panel.
- Stage 11 found that the selected non-IIA cell ties with persistence and that
  the IIA control has a higher loss than persistence. C2 and C3 are reported
  whatever they show; a C2 interval that excludes zero in favour of the non-IIA
  cell would be the first evidence in this study that a contextual model beats
  the naive forecast on this panel.

All configurations and both losses are reported. No multiplicity adjustment is
applied. The forecasts are not refitted, and no model, seed or configuration is
added after the hash.
