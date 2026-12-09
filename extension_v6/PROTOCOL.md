# Stage 6 protocol — known marketing mix

Written on 8 December 2026, before the runs reported for this stage were
launched, and hashed in `protocol.sha256`. **This stage is not blind.** It
formalises an exploratory check made the same day during an internal review
(Slurm job 12594, kept in `hpc-bisite:/lustre/home/chamoso/review_dic2026/`),
whose outcome was already known when this protocol was written. The test windows
are those of stages 1 to 4 and were exposed long before. The stage is therefore
reported as exploratory evidence with a fixed analysis, not as confirmation.

## 1. Question

In stages 1 to 5 every predictor predates the target: retail price and promotion
are those of week t-1. Cross-effects between competitors act mainly through the
marketing mix of the target week, which a retailer plans in advance. The
question is whether relaxing independence of irrelevant alternatives (IIA) helps
once that mix is supplied, that is, in a conditional forecast with known
marketing mix.

## 2. Design

Panels: orange juice and tuna, the only panels with competitive covariates.
Two information sets per panel:

- `lag`: exactly the stage 1 panel (lagged share, lagged mix, identity). It must
  be numerically identical to `benchmark/data/{orange,tuna}.npz`; `prepare.py`
  asserts this. It serves as a reproduction check of stage 4.
- `mix`: lagged share, target-week mix, lagged mix, identity. Orange: own price,
  deal, feature. Tuna: log price, display activity (NSALE), log wholesale price.

The response, folds, 20 architectures, three seeds, two learning rates, budget,
loss and selection rule are those of stage 4; `models.py`, `fit.py` and
`sensitivity.py` of stage 4 are imported unmodified and their hashes checked
against the stage 4 seal at run time. 2 panels x 2 sets x 3 folds x 3 seeds x 20
architectures = 720 evaluations from 1,440 fits.

## 3. Analysis fixed here

1. Matched contrast: contextual cell minus its context-free control on held-out
   total variation, crossed store and 8-week block bootstrap, 2,000 replicates,
   computed exactly as in stage 4 (`extension_v4/summarize.py`).
2. Cross-family contrast: the contextual cell with the lowest mean
   **validation** TV minus the context-free cell with the lowest mean validation
   TV. Selection never uses test loss.
3. Equivalence reading. Each interval is expressed relative to the control's
   mean TV. The margin is 5% of the control's TV, with 2.5% as sensitivity. A
   contrast is `equivalent` if its 95% interval lies inside the margin. The
   margin was chosen after stages 1 to 5 had been seen; the relative bounds are
   reported so that any other margin can be applied.
4. Value of the information set: best validation-selected cell under `mix` minus
   best validation-selected cell under `lag`, same bootstrap.
5. Diagnostics per fit: the stage 4 third-party sensitivity, and a donor-swap
   variant in which alternative k's attributes are replaced by those of the same
   alternative in another test market (real values, so on the data
   distribution); the mean absolute change of the conditional share
   q_i/(q_i+q_j) over markets and triples is recorded.

## 4. Expected outcome, stated for the record

From the exploratory run: the known mix lowers TV by roughly a third on orange
and a half on tuna; the three degenerate cells reproduce their controls; the
validation-selected contextual cell is not distinguishable from the
validation-selected context-free cell on either panel.

## 5. Limits

Supplying the target-week mix makes this an ex-post conditional forecast: it
assumes own and rival prices and promotions for week t are known at the origin,
which holds for a retailer's own planned calendar and not for a manufacturer
forecasting rivals. Tuna remains one aggregated series. No retuning.
