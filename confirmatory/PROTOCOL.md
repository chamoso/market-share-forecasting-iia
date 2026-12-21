# Confirmatory protocol — frozen 22 September 2026

This protocol is written, hashed and sealed **before the data it evaluates
exists**. On 22 September 2026 the BTS T-100 Domestic Market extract published
months 1--6 of 2026 and nothing further; a download taken that day was
byte-identical to the one taken on 16 September, confirming that no later month
had appeared. The window evaluated here, July--December 2026, therefore cannot
have influenced any modelling decision in the manuscript.

Everything below is fixed. Executing it requires no choice: `prepare.py` builds
the window and `run.py` produces the four pre-stated contrasts. Any deviation
must be recorded as a deviation, not absorbed into the design.

## 1. Why this is needed

The manuscript's 2026 results were inspected before a structural defect was
diagnosed and repaired. The repair is algebraically justified rather than chosen
on a test score, and all affected evaluations were rerun, but that window is a
temporal extension with disclosed post-inspection repair and cannot support a
confirmatory claim. The architecture audit was pre-registered, yet it reuses
panels that were already exposed. A claim that survives an untouched future
window is a different kind of evidence, and this protocol creates one.

## 2. Data

Source: BTS T-100 Domestic Market, U.S. carriers, service class F, the same
public extract and the same frozen 2018 universe of 150 directional routes, six
carrier codes and a residual OTHER category used throughout the study. Time index
`t = (year - 2018) * 12 + month`, so the window is `t = 103..108`.

| split | months | index | status on 22 Sep 2026 |
|---|---|---|---|
| train | through Dec 2025 | `t <= 96` | published |
| validation | Jan--Jun 2026 | `97 <= t <= 102` | published, used as a test in the manuscript |
| **test** | **Jul--Dec 2026** | **`103 <= t <= 108`** | **not published** |

Validation reuses a window that the manuscript already reported on. That is
acceptable and is stated plainly: selection may be mildly optimistic, while the
test window remains untouched. Features use the same six-month lag, so predicting
`t` consumes only information from `t-6`.

## 3. Models

The list is closed. No model may be added, removed or retuned.

1. `persistence` — carry the lagged composition forward.
2. `lag_share_rule` — monitoring policy only: inspect the largest lagged shares.
3. `residual_shared` — own-feature temporal-offset network.
4. `residual_context` — the same with mean-pooled competitive context.
5. `degenerate_context` — mean pooling, **linear** readout, softmax: the
   architecture of Proposition 1, retained purely as a structural control.
6. `degenerate_own` — the same with the context block removed. Proposition 1
   equates model 5 with model 6, not with model 3, because the equivalence holds
   between a contextual model and its own context-free special case under the
   **same** readout.

Hyperparameters are inherited verbatim from the temporal extension: width 32,
Linear--ReLU--Linear head except in model 5, learning rate selected from
{0.001, 0.003} on validation total variation, batch 512, AdamW, weight decay
1e-4, at most 180 epochs, patience 20, gradient clipping 5, epsilon 1e-4, three
seeds. Nothing is tuned on the test window.

## 4. Predictions stated in advance

Each is a claim of the manuscript, restated so it can fail. Intervals are the
crossed cluster and time-block bootstrap used throughout the study, 2,000
replicates, blocks of 3 months.

- **P1 (no incremental context value).** The paired interval for
  `residual_context` minus `residual_shared` on held-out total variation
  **contains zero**. It fails if the interval lies entirely below zero.
- **P2 (no temporal gain on aviation).** The paired interval for
  `residual_shared` minus `persistence` **contains zero**. It fails if the
  interval lies entirely below zero.
- **P3 (decision does not follow accuracy).** Mean monitoring regret at `k=1` for
  `residual_context` is **not lower** than for `lag_share_rule`. It fails if the
  paired interval lies entirely below zero.
- **P4 (structural control).** `degenerate_context` has third-party sensitivity
  below 1e-5, and its predictions agree with `degenerate_own` to within 1e-4 mean
  total variation. This is an algebraic consequence of Proposition 1, so a
  failure indicates an implementation error rather than a scientific finding. If
  validation selects the zero-initialised checkpoint for every seed, both models
  reduce to smoothed persistence and the sensitivity component is uninformative;
  the report states this rather than counting it as support.

P1--P3 are predictions that the manuscript's conclusions will hold out of sample.
They are all predictions of *absence*, which is what a negative result commits
to, and each is falsifiable by an interval that excludes zero in the stated
direction.

## 5. Reporting rules

All results are reported, including failures. The run is executed once. If a
prediction fails, the failure is reported in the manuscript and the affected
conclusion is withdrawn or qualified; it is not repaired by adding models,
changing splits or re-selecting hyperparameters. If BTS revises an already
published month before the run, the revision is noted and the run proceeds on the
vintage downloaded at execution time, whose hash is recorded.

## 6. Scope

Six months, one panel, one domain. This confirms or refutes the manuscript's
claims on aviation market shares under a fixed review budget. It says nothing
about retail, about causal effects of entry, exit or pricing, or about monetary
value.

## 7. Execution

Earliest feasible date: BTS publishes with roughly a three-month lag, so
December 2026 should appear around March 2027. Run then:

```sh
python3 confirmatory/prepare.py          # fails loudly if t=103..108 is incomplete
python3 confirmatory/run.py --seed 0     # and seeds 1, 2
python3 confirmatory/summarize.py        # prints P1..P4 with verdicts
```

The pipeline was validated on 22 September 2026 by executing it end to end
against the already-reported January--June 2026 window. That rehearsal produced
the monitoring regret 0.02572 for the largest-lagged-share rule, identical to the
value in the manuscript, which confirms that the decision code matches the one
used there. The rehearsal is not evidence: it reruns a window that has already
been reported, and its outputs are kept outside this directory.
