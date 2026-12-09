# ADR 0001: Score mutations inside each parent, not just globally

## Context
The TAPE stability test set is 12,851 sequences, but they are 17 parent proteins and their single-point
mutants (631-829 per parent). Global Spearman over all rows mixes two different skills: telling the
17 parents apart (a family-level signal) and ranking mutations of one protein (the useful one for
protein engineering).

A predictor that only knows which family a sequence belongs to can score well on global Spearman. We
measured this: `parent_oracle`, which outputs the TRUE mean score of each parent's neighbourhood,
gets global Spearman 0.77 with zero ability to rank mutations.

## Decision
Every model is reported on three numbers:
1. global Spearman (the TAPE headline metric, for comparison with published work),
2. within-parent Spearman: Spearman inside each parent's neighbourhood, averaged over parents
   (a predictor that is constant inside a neighbourhood scores 0),
3. Spearman on the 3 natural proteins only (hYAP65, Pin1, villin), which differ most from the
   de novo designs that make up 97% of training.

CIs for (2) and for the paired comparisons resample whole parents (cluster bootstrap), because rows
inside a neighbourhood are strongly correlated and the effective sample size is closer to 17 than to
12,851. Example-level CIs are shown too, and are much narrower.

## Consequences
- The headline claims are about within-parent ranking, and they come with wide CIs.
- The global number stays, so the results compare with TAPE and later papers.
