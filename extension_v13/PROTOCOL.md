# Stage 13 protocol — external comparators with the search of stage 10

Written on 22 December 2026, before the runs of this stage were launched, and
hashed in `protocol.sha256`. **This stage is not blind**: every test window it
uses was exposed in earlier stages, and the results of stages 3 to 12 were
known. It is reported as a robustness analysis with a fixed design. Before
sealing, `run.py --smoke` (two epochs) and `dirichlet.R ... smoke` (ten boosting
steps) were executed to check that the code runs; their output in `smoke/` was
deleted and never analysed.

## 1. Why

The manuscript argues that a verdict about competitive context depends on how
far both sides are tuned, and stages 10 and 11 gave its own models ten seeds,
eight learning rates and two widths. The two external comparators were still
fitted as in September 2026: DeepHalo with three seeds, two learning rates and
embedding 32, without the lagged-share offset that every model of the grid
has; Dirichlet boosting with one step size and at most 1,000 iterations. The
sentence "DeepHalo does not improve on the contextual offset model on any
panel" therefore rests on the kind of comparison the manuscript criticises.

## 2. Design

### DeepHalo (`run.py`, `job.sh`)

The official class (`deephalo_upstream/.../FeatureBased.py`, commit c2524ea,
hash pinned in `run.py`) is used unmodified, with H = 4 and dropout 0, through
the training loop of stages 2 and 3 (`extension_v2/models.py`, hash pinned):
cross-entropy on fractional shares, AdamW with weight decay 1e-4, batch 512,
at most 180 epochs, patience 20, gradient clipping at 5, selection of the epoch
and of the learning rate by validation total variation.

Four variants: `deephalo_l1`, `deephalo_l2` (one and two layers, as in stage 3)
and `deephalo_l1_offset`, `deephalo_l2_offset`, in which the last linear layer
of the official class is initialised at zero and log(lagged composition + 1e-4)
is added to its logits, so that the model starts from persistence exactly as
the models of the grid do. The offset is our adaptation, not part of the
published architecture, and is reported as such.

Panels and folds of stage 10: orange, tuna, aviation (3 folds each),
aviation2026 (1 fold), vendors (3 folds), orange_mix and tuna_mix (3 folds
each). Seeds 0 to 9. Embedding widths 32 and 128 and the eight learning rates
of stage 10, {0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1}. Three
configurations are read from the same fits, named as in stage 10: `w32_lr2`
(width 32, rates {0.001, 0.003}; expected to reproduce stage 3 for seeds 0 to 2
of the two variants without offset on the four panels of stage 3), `w32_lr8`
and `w128_lr8`. Ties go to the smaller rate. A fit with a non-finite loss or
prediction is recorded as failed for that rate and cannot be selected.
190 tasks, 64 fits each.

### Dirichlet boosting (`dirichlet.R`, `job_dirichlet.sh`)

The family of Balzer et al. and the wrapper, data export, zero floor and
prediction rule of `specialized_baseline/`, unchanged, on its four panels
(orange, tuna, aviation, aviation2026; ten folds, one deterministic fit path per
fold and step size). Step sizes {0.03, 0.1, 0.3} and stopping candidates {100,
300, 1000, 3000}; the pair with the lowest validation total variation is
selected (ties to the smaller step size, then to fewer iterations). A step size
whose fit fails is recorded and cannot be selected. Linear base-learners only,
as before. The vendor and marketing-mix panels are not added for this
comparator, which was never exported for them.

## 3. Analysis, fixed here

`extension_v9/summarize.py` supplies the crossed market and time-block
bootstrap with resampled seeds (2,000 replicates, block lengths of stage 9),
imported unmodified. Reference cells are those of stage 10
(`extension_v10/summary.json`): for each panel and configuration, the
validation-selected non-IIA cell, the validation-selected IIA control, and
persistence.

For each panel, each eight-rate configuration and each DeepHalo variant, and
for the variant with the lowest mean validation total variation among the four
("selected DeepHalo"), the paired relative difference in total variation
against the three references, with the seed-aware 95% interval, pairing seed s
with seed s. The same for Jensen-Shannon divergence for the selected variant.
For Dirichlet boosting, which has no seed, its loss is paired with each seed of
the reference. Also reported: the reproduction of stage 3, the share of fits
selecting each learning rate, failed fits, and the selected step size and
iterations.

The primary configuration is `w128_lr8`; `w32_lr8` is reported beside it.

## 4. Reading, stated in advance

The results enter the manuscript whatever they show, replacing the September
figures of both comparators in its comparator table.

1. If, on a panel, the seed-aware interval of any DeepHalo variant against the
   selected non-IIA cell lies wholly below zero in an eight-rate configuration,
   the statement that DeepHalo does not improve on our contextual models is
   withdrawn for that panel.
2. DeepHalo is a non-IIA architecture. If, on orange, tuna, aviation or
   aviation2026, the selected DeepHalo or any offset variant beats the selected
   IIA control by more than 5% with a seed-aware interval wholly below zero in
   an eight-rate configuration, the claim that relaxing IIA gains nothing on
   that panel is withdrawn. On vendors and the marketing-mix panels the same
   contrast is reported as agreement or disagreement with stages 10 and 11.
3. If the offset variants are better than the variants without offset with an
   interval excluding zero, the earlier figures are described as a comparison
   that handicapped DeepHalo.
4. The same reading 1 and 2 (against both references) applies to Dirichlet
   boosting, which is context dependent through its flattened design.
5. If the learning-rate search is not interior (extreme rates selected in more
   than 10% of fits) that is reported; the grids are not extended again.

All fits are reported; no multiplicity adjustment is applied.
