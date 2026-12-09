# Stage 8 protocol — synthetic positive control

Written on 9 December 2026, before the runs of this stage were launched, and
hashed in `protocol.sha256`. The only inspection made beforehand was of the
simulated data (oracle loss and size of the planted effect, no model fitted).

## 1. Question

Stages 4 to 6 find little forecast gain from relaxing IIA. That finding is
informative only if the grid and the analysis can detect such a gain when the
market has one. This stage plants a known departure from IIA and asks at which
strength, noise level and sample size it is detected.

## 2. Simulated markets

Six alternatives. Lagged composition r ~ Dirichlet(2), price ~ N(0,1), promotion
~ Bernoulli(0.3), alternative intercepts from -0.5 to 0.5. Utility

    u_j = 0.7 log r_j + a_j - price_j + promo_j + gamma * c_j(X),

mean composition softmax(u), observed composition Dirichlet(kappa * mean).

- `clutter`: c_j = -2 promo_j * (share of rivals on promotion). An own-by-context
  interaction: a promotion is worth less in a cluttered week.
- `similarity`: c_j = -sum_k exp(-|j-k|) promo_k over k != j. Asymmetric
  substitution: a promotion takes more from adjacent alternatives.

gamma in {0, 0.25, 0.5, 1, 2}; gamma = 0 is an exact attraction market.
kappa in {30, 300} (oracle TV about 0.128 and 0.042). Training markets in
{500, 5000}, validation a quarter of that, 4,000 test markets. 2 x 5 x 2 x 2 =
40 configurations. Inputs: lagged share, price, promotion, identity.

## 3. Models and analysis

The stage 4 grid (20 cells, 3 seeds, 2 learning rates), sealed code imported
unmodified. Per configuration: (i) the matched contrasts and the
validation-selected cross-family contrast in TV against the observed
composition, relative to the control, with a market bootstrap (markets are
independent, 2,000 replicates) and the 5% margin; (ii) TV to the true mean
composition; (iii) the covariate donor-swap index of the fitted models next to
the same index computed on the true model (`planted_swap_mean`).

## 4. What would count as what

If at some gamma the best non-IIA cell beats the best IIA control with an
interval below zero, the pipeline has power at that strength, and the null
findings on real panels bound the context effects present there. If no gain is
detected even at gamma = 2 with 5,000 markets, the grid cannot learn context
effects and the paper's negative finding is uninformative. Both outcomes are
reported. The planted donor-swap index at gamma = 0.25 is about 0.003, the order
of the fitted index on the known-mix retail panels (0.002 to 0.003).
