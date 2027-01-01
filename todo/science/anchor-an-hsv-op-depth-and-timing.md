---
status: open
priority: high
tags: [D2.3, anchoring, representations, probes]
opened: 2026-12-29
---
# Anchor an HSV op: where would the evidence be written, and when?

Evidence for `difference` is usually written at slice 1: block 1 gathers the operands into each example answer and can compare them with the answer there (the [block1-edit](/docs/m2/block1-edit/report.py) experiment). The HSV ops may differ on two counts, and anchoring one of them would test whether the recipe depends on an op that is easy in both.

Depth. An HSV op needs the same comparison, and the colors in HSV terms first. If the embedding table learns each color's hue, saturation, and value, block 1 can still do the comparison and the evidence could stay at slice 1. If the MLP of block 1 computes them, the comparison waits for block 2 and the evidence would first appear at slice 2. The three ops rise within 20 epochs of each other in about three runs in five, which suggests one shared computation, and block 1 seems a likely place for it. Where they part, `hue-hsv` usually rises first (by 20 epochs or more in about a third of the stored routed runs) and `value-hsv` almost never does, so hue may use something the other two wait for.

Timing. Every run learns the HSV ops in one step after a plateau, somewhere between epoch 60 and 300 (most by 200), with or without masks. The pull is at full weight by about epoch 40. So for a long stretch the pull would ask for evidence the model can't yet produce. That might end in a latch onto something cheaper, as with the lean in the embedding table, or the pull might give the model a reason to form the HSV features sooner and shorten the plateau.

A first step needs no training: probe each slice for the op at the example answers on stored checkpoints of unanchored and anchored runs, `difference` beside each HSV op, and on kept checkpoints either side of the HSV step where a run has them. That shows where and when the evidence becomes readable in a model that was never asked to place it.

The probes would then set a hypothesis for an anchored run: which slice the evidence is written at, and whether the pull should wait until the op is learned. Ideally the pull finds the slice itself, pooled over slices as well as positions (`AnchorSpec.pool_slices`, with `slice_tau` for a softer pool over slices), and the probes say where it ought to settle. For `difference` that pool settled on block 4 on three seeds of four, and on the fourth it aligned only at the query answer ([slice-terms](/docs/m2/slice-terms/report.py)), so the placement would need watching. That happens because $\alpha$ for `difference` keeps rising after slice 1, where it has about half its final value. So the prediction is about the profile over slices: if block 1 computes the HSV features, anchored `hue-hsv` would sit near the other ops at slice 1 and join `difference` from slice 2; if the embedding table holds them, the two profiles would match from slice 1. Anchoring `hue-hsv` and `value-hsv` on the recipe of record at a few seeds would be the smallest test.

Related: [reference-models-for-each-anchored-op](./reference-models-for-each-anchored-op.md) plans to anchor each op in turn for the landing and the spill, and this item could choose which ops go first. [give-lightness-its-own-axis](./give-lightness-its-own-axis.md) concerns the same plateau from the side of the embedding table.

## Notes

**2027-01-01, science desk** — A pilot of the first step, on the local CPU over stored production checkpoints (read only, nothing stored): the fits probe at the example answers by slice, for `difference` and each HSV op, on the eight runs of the recipe of record (fixed-confirm, seeds 712 to 719, kept every 32 epochs), their anneal-confirm controls (end only), and the two masking-scout controls that kept checkpoints (902, 903). For the HSV ops the probe used only the examples that fit none of `mix`, `lighten`, `darken`, and `difference`, since answers of different ops often coincide. The plan and experiment module for running it on production are in [hsv-evidence](/docs/m2/hsv-evidence/report.py). What the pilot showed, pending that run:

- Depth. At slice 2 the HSV evidence is fully readable on every run (AUC 0.98 or more). At slice 1 it varies by seed: fully readable on one anchored run in eight (712) and most of the way on one more (717), near the floor on the other six; on the controls, anywhere from the floor to full. In the controls the HSV ops are often more readable at slice 1 than `difference` is. The anchored runs make `difference` more readable at slice 1 than their controls on seven seeds of eight, and on four of those seeds the HSV ops less so. So under the recipe block 1 holds `difference` more often than without it, and on most anchored seeds the HSV evidence is not readable before slice 2.
- Timing. On all ten runs with kept checkpoints, the HSV evidence appears at the same checkpoint as the skill on `hue-hsv` leaves its plateau, to within the spacing of the kept checkpoints (32 epochs; 64 on the masking-scout controls). Over the plateau the probe stays near its floor, with a small lift when `difference` is learned. So nothing builds up beforehand that a pull could align.
- The embedding table. Linear decoding of hue, saturation, and value from the color embeddings is as good before the step as after it, from epoch 16 on, and close to that of the RGB channels. The step seems to be a change in what the blocks compute from the colors, not in what the table holds, at least in a linear form.
- `hue-hsv` leaves the plateau first or together with the other two on every run, as noted above.

For an anchored HSV op this suggests the pull would ask for evidence at slice 1 that most seeds never write there, and for a long stretch before any is written at all; a pool over slices 1 to 3 could find slice 2, and a pull that waits for the step might avoid a latch.
