---
status: open
priority: high
tags: [routing, D2.3]
opened: 2026-12-18
---
# A focus for gradient routing set by the gradient in place of the alignment

The masking scout's focus sets the strength of the backprop mask at each position and slice from how far the state already lies along e₁ (E12 to E15). It follows alignment that is already there, and the mask writes onto the axis, so the two feed each other: an early chance lead can keep the mask, as at seed 902 (the operands). It also needs the sign handled (a focus on |α|) and a slow sharpening.

A focus that does not use α at all might avoid this. One form: set the mask strength at a state from the size of the task gradient arriving there on a labelled context, computed inside the backward pass. A state that the answer depends on gets the mask whether or not it lies along the axis yet. Open points: the gradient is large at many positions early in training, so the rule may need a normalization within the context and a schedule of its own; it costs a second look at the gradient or a hook in the backward pass; and it should be compared with the scout's best form (table off the axis, focus on |α|, sharp by epoch 100) at the same seeds, and at lower label rates, where no mask has worked yet.

This was set aside during the scout to keep that report about preparing a fair comparison. It belongs in a report of its own.
