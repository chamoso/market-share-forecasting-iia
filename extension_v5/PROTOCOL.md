# Stage 5 protocol — independent replication on a fourth domain

Stage 4 established, on retail and aviation panels, that three architecture cells
are structurally unable to use competitive context and that the ability to use it
does not buy accuracy. Both claims were pre-registered there. This stage asks
whether they hold on a panel from a different domain, a different source family
and a different data-generating process, using **the stage 4 code unchanged**.

## 1. What is fixed before anything is run

The models, the grid, the training budget, the selection rule, the diagnostic and
the interval method are inherited verbatim from the sealed stage 4 protocol
(`extension_v4/protocol.sha256`). Nothing in `extension_v4/models.py`,
`fit.py`, `run.py` or `sensitivity.py` is edited for this stage; the only new code
builds the panel and points the existing runner at it. The predictions restated
in §4 are therefore not new predictions: they are the stage 4 predictions,
applied to data that stage 4 never saw.

## 2. The panel

**Source.** StatCounter GlobalStats, mobile device-vendor share by country,
monthly. The series is the share of page views served to each handset vendor.

**This is a usage share of the installed base, not a share of unit sales.** It is
a genuine market share of a branded consumer-durable category, measured from a
panel of web traffic rather than from registrations or shipments. Every
conclusion drawn from it is conditional on that measurement, and it is not a
substitute for the automotive sales data a reviewer might reasonably ask for.

**Markets.** Countries, from a fixed externally defined list written into
`download.py` before any share was inspected: G20 members, the remaining larger
EU economies, and the largest market of each other region. A country enters the
panel only if it has complete monthly coverage over the window, including the
lagged months. Coverage is a property of the source, not of the outcome, so this
filter cannot select on the result.

**Alternatives.** The seven vendors with the largest total share across the
selected countries during **2018**, plus a residual OTHER. 2018 precedes the study
window, so the universe is frozen before the data being forecast, exactly as the
aviation universe is frozen on 2018 totals. OTHER is heterogeneous and must not be
read as a single firm.

**Features.** The lagged composition at a **twelve-month** lag, month-of-year
sine and cosine, and vendor identity. StatCounter publishes month M early in
M+1, so a twelve-month lag is far inside availability; no attribute is used that
would not have been published at the forecast origin.

*Why twelve and not three.* A three-month horizon was tried first and rejected as
degenerate: the installed base cannot move much in a quarter, mean total
variation between a composition and its own three-month lag is 0.037, and
training stopped at the first epoch because nothing improves on carrying the
composition forward. At twelve months the same statistic is 0.073, which matches
the aviation panel's 0.068 and makes the task comparable in difficulty to the
panels already in the study. Twelve months is also the natural planning horizon
for a durable-goods category whose handsets are replaced every two to four years.
**This choice was made on the persistence baseline alone, before any model was
fitted to the panel, and no model outcome informed it**; it is nonetheless a
data-informed design decision and is recorded as such rather than presented as
fixed a priori. The first target is January 2020 so that the lagged inputs begin
in 2019 and never overlap the 2018 window used to freeze the universe.

**Splits.** Three expanding windows with non-overlapping twelve-month test blocks
and six-month validation blocks, the same shape as the aviation folds.

## 3. Exposure

The panel was built on 22 September 2026 and no model had been fitted to it
before this protocol was written. It is not a future window: the data already
existed, so this is an independent replication rather than a prospective test.
The sealed July–December 2026 aviation window in `confirmatory/` remains the only
strictly prospective commitment in the study.

## 4. Predictions, inherited from stage 4

1. Third-party sensitivity is at float32 resolution in exactly the three cells
   with element-independent pooling, a linear readout and softmax, and bounded
   away from zero in the other thirteen.
2. Those three cells reproduce their context-free controls.
3. Permutation equivariance holds in every cell, so the structural test again
   discriminates nothing.
4. **The predictive comparison is left open.** Stage 4 found the contextual
   benefit inconclusive on 41 of 52 contrasts, with the favourable ones
   concentrated on one panel. Whether that pattern repeats here is the question;
   no outcome is treated as favourable in advance.

Prediction 1 is an algebraic consequence and a failure would indicate an
implementation error. Predictions 2 and 3 are likewise structural. Only
prediction 4 is empirical, and it is deliberately not directional.

## 5. Reporting

All evaluations are reported, including failures. No cell is added, dropped or
retuned after inspecting results. Intervals use the crossed cluster and
time-block bootstrap with three-month blocks, unadjusted for multiplicity.
