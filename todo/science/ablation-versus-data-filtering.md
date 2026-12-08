---
status: open
tags: [D2.3, baselines, intervention]
opened: 2026-12-04
---
# Does localize-and-ablate beat data filtering?

The gradient routing and SGTM papers treat data filtering (training without the forget data) as the gold standard for unlearning, and measure their methods against it. There is reason to doubt that it is. A capable model trained on filtered data might still work out much of the removed knowledge from what remains: a model that knows physics well could infer some of what a filtered nuclear-weapons corpus held. A model trained on all the data, with the concept localized and then ablated, would lose what it had learned directly and also what it had inferred, as long as the inferences landed in the same place. If so, localize-and-ablate could beat filtering on exactly the knowledge that matters, the kind that can be reconstructed.

Our task could test it in a small way. The [filtered-corpus experiment](/docs/m2/filtered-corpus/report.py) already trains a reference model without `difference`. The question is whether that model infers `difference` answers from the other ops more than the anchored model does after the edit, for example on queries whose answer can be reached by combining other ops. That needs a measurement of what the filtered model can still do on `difference` and how it gets there, beside the same measurement on the edited anchored model and on the GR and SGTM arms of the planned comparison (PR #375).

The toy task may be too simple for inference to matter: if `difference` can't be built from the other ops, filtering will look perfect and the comparison says little. Settling whether it can is the first step.
