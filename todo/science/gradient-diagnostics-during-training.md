---
status: open
tags: [anchoring, schedule, labels]
opened: 2026-12-23
---
# Gradient diagnostics during training, on a held-out label draw

The task-gradient report measured the gradient each loss term sends along e₁ on stored checkpoints, after training. A paper review of it asked for the same measurements live, split by context type: labeled contexts of the anchored op, unlabeled ones, and the other ops. The task loss does not see the labels, so its gradient on labelled and unlabelled `difference` contexts differs only by chance; the split that matters is by op, and the pull acts only on the labelled ones.

The idea: draw a second label set (another 1 in 50 of `difference` contexts, kept out of training's labels) and use it only to measure, recording at each trajectory record the e₁ part of the task, pull and anti gradients at each slice, with sign, for that set, for the unlabelled `difference` contexts, and for the other ops. The net drift along e₁ (the signed sum, toward ±e₁) on other ops is the quantity the anti term is meant to counter, so it could become the signal a self-tuning weight reads.

A related question from the same review: the anti term is the mean of α², so its push on a state shrinks with the alignment of that state. A different power (|α|, say) would push weakly aligned states harder, and might let a flat weight hold up where the squared form fades.

## Notes

**2026-12-27, housekeeping** — The search for a control expression for the anti term was set aside on 12-24 (see [anchor-weights-from-the-task-gradient](anchor-weights-from-the-task-gradient.md), now closed), so the self-tuning use in the second paragraph waits with it. The live split by op still stands as a diagnostic on its own.
