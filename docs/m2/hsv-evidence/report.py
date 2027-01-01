# ruff: noqa: B018
# title: Where the evidence for an HSV op is written, and when

# An exploratory re-analysis, with no new training: a linear probe at the example answers, slice by slice, for whether
# an example fits `difference` or one of the HSV ops, on stored checkpoints of the recipe of record and of unanchored
# controls, along training where a run kept checkpoints. This file is the plan: the results are TODO until the
# experiment has run on production.

r"""
# Where the evidence for an HSV op is written, and when

/// tip |
<!-- lede -->
Before anchoring an HSV op, we ask where in depth a model that was never asked to place it first makes its evidence readable, and whether that happens before or with the step in which every run learns the HSV ops. TODO: which way it came out.
///

The pull places `difference` on e₁ at the example answers, where block 1 writes the evidence that an example fits the op (the [block1-edit](/docs/m2/block1-edit/report.py) experiment). Anchoring one of the three HSV ops (`hue-hsv`, `sat-hsv`, `value-hsv`) would test whether the recipe depends on an op that is easy to compute and learned early. The HSV ops may differ on both counts. They need each color in hue, saturation, and value terms first, which might push the comparison to block 2; and every run learns them in one step after a plateau, somewhere between epoch 60 and 300, long after the pull reaches full weight.

This report reads stored checkpoints, with no new training: the eight runs of the recipe of record at seeds 712 to 719, which kept a checkpoint every 32 epochs, their unanchored controls at the same seeds (end checkpoints only), and two unanchored controls of the masking scout, which kept checkpoints on a doubling grid from epoch 4.
"""

# %%

r"""
## Observations

- [Where the evidence is readable (E1)](#where-the-evidence-is-readable-e1): TODO.
- [When it becomes readable (E2)](#when-it-becomes-readable-e2): TODO.
- [Color attributes in the embedding table (E3)](#color-attributes-in-the-embedding-table-e3): TODO.

## Scope

This is an exploratory re-analysis, with no preregistration and no gate. It covers 18 runs: the recipe of record (`difference` anchored) and its controls at seeds 712 to 719, at 400 epochs, and two controls of the masking scout at seeds 902 and 903, at 400 epochs. The controls of the two experiments differ in their label rate, which an unanchored run never uses. Only the recipe of record and the masking-scout controls kept checkpoints along training, so the timing in E2 rests on eight anchored runs and two unanchored ones, and on a grid of 32 epochs at best. The anchored runs and the anneal-confirmation controls share their initialization, batches, and label draws seed by seed, so E1 can set each anchored run beside its control; shared seeds make the pair alike at the start, not a control for what happens later.

A probe that finds the judgement says the state holds it in a linear form, not that a later block reads it from there. An answer of one op often coincides with an answer of another, so a probe for an HSV op could find it through `lighten`, `darken`, `mix`, or `difference`, which every run learns first. The exclusive form of the probe below leaves those examples out.

## The measurements

Fits probe
:   Whether an example fits an op (its answer is one the op can give from its operands), decoded by a linear ridge probe from the state at the example answer, at one slice. Fitted on half the held-out contexts and scored on the rest as an AUC: 0.5 is chance and 1 is a perfect split. At slice 0 the state is the embedding of the answer color alone, so the value there is the floor that the color of the answer gives by itself.

Exclusive fits probe
:   The fits probe for an HSV op on the examples that fit none of `mix`, `lighten`, `darken`, and `difference`.

Skill
:   The expected exact match at the query answer on the held-out contexts of one op. The HSV step is the checkpoint at which the skill on the HSV ops leaves its plateau.

Embedding decoding
:   How well a color attribute (a channel of RGB; hue as a point on the chroma disc; saturation; value) is predicted by a linear fit from the color embeddings, cross-validated over the 216 colors ($R^2$, where 1 is perfect).
"""

# %%

r"""
## Where the evidence is readable (E1)

At the end of training, at which slice is the judgement that an example fits each HSV op first readable, and how does the profile over slices compare with `difference`, with and without the anchor? If block 1 can compare the operands with the answer in HSV terms, the HSV probes would be near their highest at slice 1, as `difference` is; if it takes block 2, they would rise between slices 1 and 2. The block that does the comparison may differ from seed to seed, so the section sets the HSV ops beside `difference` run by run, as well as in the median.

TODO: the fits probe by slice, for `difference` and each HSV op (exclusive form), one panel per seed, anchored beside control.
"""

# %%

r"""
## When it becomes readable (E2)

Along training, does the evidence for an HSV op become readable before the skill on the op rises, with it, or after? Evidence that builds slowly over the plateau would suggest a pull on an HSV op could find something to align early; evidence that appears only with the step would mean a pull at full weight by epoch 40 would ask for something the model cannot yet produce.

TODO: the exclusive fits probe at slice 1 beside the skill, by epoch, for each run with kept checkpoints.
"""

# %%

r"""
## Color attributes in the embedding table (E3)

Does the HSV step coincide with a change in what the color embeddings hold? If the table learned hue, saturation, and value at the step, the embedding decoding of those attributes would rise with it; if they were already as decodable as the RGB channels, the step more likely changed what block 1 computes from them.

TODO: the embedding decoding of each attribute by epoch, with the HSV step marked.
"""

# %%

r"""
## Discussion

TODO, once the results are in.
"""

# %%

r"""
## References

[block1-edit](/docs/m2/block1-edit/report.py)
:   Block 1 writes the evidence that an example fits `difference` onto e₁ at the example answers, and a later block reads it there, so an edit of block 1 alone removes most of the op.

[fixed-confirm](/docs/m2/fixed-confirm/report.py)
:   The pool over slices 1 to 3 with $\tau_\ell$ fixed keeps the anchor on all eight runs at seeds 712 to 719 and was adopted as the recipe of record.

[masking-scout](/docs/m2/masking-scout/report.py)
:   The exploratory steps of the comparison of gradient masking with the anchor, whose unanchored controls at seeds 902 and 903 kept checkpoints along training.

[low-runs](/docs/m2/low-runs/report.py)
:   The evidence that an example fits `difference` lies partly on e₁ and partly off it, and the fits probe used here comes from that report.

[slice-terms](/docs/m2/slice-terms/report.py)
:   Pooled over slices as well as positions, the pull for `difference` settled on the last block on most seeds, and on one seed on a position the prediction does not use.
"""
