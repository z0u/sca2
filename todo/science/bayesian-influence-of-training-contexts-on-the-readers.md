---
status: open
tags: [D2.3, analysis, methodology]
opened: 2026-12-02
---
# Which training contexts build the readers' off-axis route? (Bayesian influence functions)

The low-runs and fixed-draw reports infer that the readers of a low run take the op from an off-axis copy of the evidence, and that under a fixed draw the 49 in 50 unlabelled `difference` contexts are what builds it. That account rests on the labelled gap and on what the writer-side terms did to it. An influence function would answer the attribution question head on: how much does each training context move an observable such as α at the held-out `difference` answers, or the edited match, when it is upweighted a little.

The classical form needs the inverse Hessian, which is ill posed for a singular model like ours. The Bayesian form (the local learning coefficient line of work) replaces it with the covariance, under a local tempered posterior sampled with SGLD, between each context's loss and the observable. At our scale the compute is small: a few thousand draws per chain, each a training step plus a pass over the corpus for per-context losses, is tens of minutes on one GPU. The cost is engineering: a sampler with a step size, localisation strength and temperature that need tuning per model, per-context loss bookkeeping at every draw, and a choice of observable.

Reach for this when a question is attribution-shaped and nothing cheaper answers it: for instance if gradient masks on the readers do not settle whether the unseen fitting contexts are what the readers learn the off-axis route from. Not a lever on the model, only a measurement. Related: route-the-readers-learning-through-e1, class-mean-term-second-class-without-the-unseen-fitters.
