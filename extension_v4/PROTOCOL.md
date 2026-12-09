# Stage 4 protocol — architecture audit of forced IIA

Written and hashed before any model in this stage was trained. The predictions in
§4 are stated in advance so that the confirmatory reading does not depend on the
outcome. Datasets, folds, splits, optimiser, budget and selection rule are
inherited unchanged from stage 2; nothing here is retuned.

## 1. Question

Two questions are separated that the previous stages confounded.

- **Q1 (representational).** Which equivariant architectures are *able* to
  represent competitive context effects at all?
- **Q2 (predictive).** Among architectures that provably can, does that ability
  translate into lower forecasting error?

A negative answer to Q2 is only interpretable once Q1 is settled, because an
architecture that cannot represent context effects gives no evidence about their
value. Stage 2 discovered, by algebra, that its first implementation was in that
position; this stage turns that isolated defect into a systematic map.

## 2. Design

Fully crossed, trained under one identical budget:

| factor | levels |
|---|---|
| pooling | mean, max, sum (element-independent); attention (element-dependent) |
| readout | linear, mlp (Linear-ReLU-Linear, width 32) |
| normalisation | softmax (shift invariant); clipped-linear U (not shift invariant) |
| context | present (16 cells); absent (4 controls, one per readout x normalisation) |

Ten dataset-folds (orange 0-2, tuna 0-2, aviation 0-2, aviation2026 0) and three
seeds. Learning rate is selected from {0.001, 0.003} on validation total
variation, as in stage 2. Total: 20 architectures x 10 folds x 3 seeds = 600
evaluations from 1,200 fits.

## 3. Measurements

**Third-party sensitivity.** For alternatives i != j and a perturbed third
alternative k, the change in the conditional share q_i/(q_i+q_j). Luce's axiom
holds this quantity fixed, so a model that cannot move it satisfies independence
of irrelevant alternatives exactly and cannot represent context effects. The
index is evaluated in log space: taken directly from the composition, the ratio
becomes 0/0 whenever one alternative absorbs the mass and the others underflow,
which registers as a spurious violation.

**Predictive loss.** Held-out total variation, Jensen-Shannon and MAE, per market
then averaged, on the stage 2 test blocks.

**Equivariance defect.** Retained to show that the standard structural test
passes in every cell, including the degenerate ones.

## 4. Predictions stated in advance

1. Third-party sensitivity is zero to machine precision in exactly the three
   cells with element-independent pooling, linear readout and softmax, and
   bounded away from zero in the other thirteen. This follows from Proposition 1
   and is already verified analytically in `test_proposition.py`.
2. Those three cells reproduce the predictions of their context-free control to
   the same precision, so their fitted context parameters are unidentifiable.
3. Permutation equivariance and padding equivalence hold in every cell, so
   neither test discriminates degenerate from non-degenerate architectures.
4. **The predictive comparison is left open.** If the ability to represent
   context effects were the binding constraint, non-degenerate cells would
   improve on the controls. The stage is informative either way, and no outcome
   here is treated as favourable or unfavourable in advance.

## 5. Stopping and reporting rules

All 600 evaluations are reported. No cell is dropped, no seed is relabelled and
no architecture is added after inspecting results. Paired intervals resample
markets and calendar blocks as in stage 2 and remain unadjusted for multiplicity.
Failures are recorded rather than replaced. If a cell fails to fit, it is
reported as a failure and not assigned a substituted loss.

## 6. Scope

This stage concerns representational capacity and forecasting error. It does not
estimate substitution, profit or causal effects of competitor entry and exit, and
its conclusions are conditional on the four panels and the fixed training budget.
