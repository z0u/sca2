# ruff: noqa: B018
# title: A push for the focused mask: keeping other ops off e₁

# An exploratory study, a few runs at a time. `experiment.py` beside this script trains and scores the runs; the
# comparison runs come from the masking scout, at the same seeds.

r"""
# A push for the focused mask: keeping other ops off $e_1$

/// tip |
<!-- lede -->
TODO: what we tried (a push on the contexts with no label, beside the best focused mask of the masking scout) and which way it came out.
///

The masking scout found a form of gradient routing[^routing] on $e_1$ that needs no oracle and places the op at the example answers. Its edit removed nearly all of `difference` in all four runs, with a little spill on the other ops that grew over the second half of training.

[^routing]: Gradient routing: masking the gradient during training so that a chosen part of the network learns a chosen thing (Cloud et al. 2024).

The anchor keeps other ops off $e_1$ with its anti term, a weak, global cost on every state that needs no labels. Here we try the same idea as a mask: on every context with no label, we turn down the gradient through $e_1$, so those contexts teach the model less to put anything on the axis.
"""

# %%

r"""
## Observations

- [The push and the edit (E1)](#the-push-and-the-edit-e1): TODO.
- [Other ops on the axis along training (E2)](#other-ops-on-the-axis-along-training-e2): TODO.

## Scope and method

This is an exploratory study, with no preregistration and no gate. It has two conditions at seeds 900 to 903, one run per seed. Half the contexts are labelled, and the draw of which ones is fixed for the whole run.

No push
:   The best condition of the masking scout with no oracle. It has a backprop mask on slices 1 to 3, whose focus follows $|\alpha|$ over positions and slices and is sharp by epoch 100. The mask strength ramps in over 40 epochs and is held to the end. The embedding table is held off $e_1$, and there are no anchor terms. These are the scout runs, reused.

Push
:   The same, with a push on every context that has no label. At each slice, the gradient through $e_1$ that reaches the state from those contexts is multiplied by $1 - p$, where $p$ is the push weight. $p$ follows the anti term of the recipe of record, doubled: 0.5 at every slice until about epoch 100, easing by epoch 360 to weights that fall with depth (0.32 at slice 1 to 0.06 at the last slice), then held. The push acts at every position, and leaves alone the labelled contexts and every direction off the axis. Nothing is reversed or amplified.

The push compounds with depth. The mask acts at every slice, so gradient that travels back along the residual stream (the running sum that each block reads from and adds to) on $e_1$ is turned down once at each slice it passes. Early in training, what the last block writes onto $e_1$ keeps half of that gradient, and what the first block writes keeps about a sixteenth. Late in training the first block keeps about two fifths, and the last nearly all.

So the push is heaviest on the early blocks and early in training, more steeply so than the anti term, a cost on the states that does not compound. The weight at the embedding slice acts on nothing here, since the embedding table is held off the axis.

The push also reaches the unlabelled half of the `difference` contexts, and a labelled context that the training window cuts short. Two costs could follow: the model may learn the op more slowly, or it may learn a copy of the op off the axis from those contexts, which the edit would then leave in place.

The two conditions share seeds, but a shared seed fixes only the start, so we compare the runs as two independent groups. With four runs each, only a difference larger than the spread over seeds counts as a lead; the scout also found that a few early epochs can send a run one way or another.

The push is light where and when the scout runs had their spill: late in training, and at the last slice. So if it changes nothing, that tells us about an early push on the early blocks.

The push is light where and when the scout runs had their spill: late in training, and at the last slice. So if it changes nothing, that tells us about an early push on the early blocks, not a late one.

Left out: a push at a lower weight, a push focused on the positions where the pull mask is on, slice weights taken batch by batch from the labelled contexts, and lower label rates.

## The measurements

The measurements are those of the masking scout, on the held-out set at the end of training unless a figure shows them along training.

Expected match
:   How well the model completes the query of a context, against the answers that the examples allow; 1 is perfect.

Edit
:   The $e_1$ component of the state projected out at every slice and position.

Removal
:   The share of the way from the trained score on `difference` to the target null that the edit takes it, net of the same edit along other axes. 1 is full removal; higher is better.

Spill
:   The largest drop on another op under the edit at any of four doses, net as for removal. Lower is better; the D2.2 criterion is 0.02.

Alignment ($\alpha$)
:   The cosine between a state and $e_1$ (1 when the state points along $e_1$, 0 when it is perpendicular, −1 when opposite). For the other ops it is the mean over held-out contexts of all six other ops at each position, recorded along training; E2 takes its size at each slice. A mean over ops can hide two ops placed with opposite signs.

Where the mask is
:   The strength of the pull mask at each position of a held-out `difference` context, by slice, as the masking scout measured it.
"""

# %%

r"""
## The push and the edit (E1)

Does the push make the edit more selective? The main measure is spill, with removal beside it. If the push keeps other ops off the axis, spill falls and removal stays where it was. If the unlabelled `difference` contexts teach the op off the axis, removal falls.

The remaining spill may instead come from what the labelled contexts put on the axis, which the other contexts then use. A push on the unlabelled contexts cannot reach that, so spill would stay where it was, as with the unfocused mask in E3 of the masking scout.

TODO: curves of expected match along training, with and without the edit, one column per condition; a table of the end scores per run.

TODO: what we saw, and what we make of it.
"""

# %%

r"""
## Other ops on the axis along training (E2)

Does the push keep other ops off $e_1$, and what does it cost? We follow the alignment of the other ops with $e_1$ along training, slice by slice, in both conditions, and check two costs: how soon the model learns `difference`, and whether the pull mask still ends at the answers.

In the scout runs that alignment was mostly in place by epoch 32 and changed little afterwards, while spill grew. So it is open whether the late spill comes from more of the other ops on the axis or from more use of what is already there.

TODO: the alignment of the other ops along training, by slice; where the mask ends.

TODO: what we saw, and what we make of it.
"""

# %%

r"""
## Discussion

TODO.
"""

# %%

r"""
## References

[masking-scout](/docs/m2/masking-scout/report.py)
:   A backprop mask on slices 1 to 3, focused on the size of the alignment and sharp by epoch 100, with the embedding table held off $e_1$, ended at the example answers in four runs of four, with removal near that of an oracle and a little spill.

[cooldown](/docs/m2/cooldown/report.py)
:   Dropping the anneal of the term weights over the last 40 epochs changed removal and spill of the anchor by a few thousandths.

[slice-terms](/docs/m2/slice-terms/report.py)
:   An anti weight that falls with depth, heavy at the embedding and light at the last slice, recovers removal with spill near the criterion.

Cloud et al. 2024
:   [Gradient routing: masking gradients to localize computation in neural networks](https://arxiv.org/abs/2410.04332).
"""
