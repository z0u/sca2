# Comparing the anchor with gradient routing and SGTM: what a fair test needs

This page is a plan for discussion. It asks what a comparison between Sparse Concept Anchoring and the two gradient-masking methods, gradient routing (Cloud et al. 2024) and SGTM (Shilov, Cloud et al. 2025), would need for its result to mean something, and proposes a shape for it.

All three methods take the same kind of input: a label on a few training contexts saying "this one is about the concept", and a way to remove the concept after training. They differ in what they localize (a direction in the stream, or a set of parameters), how (a regularizer, or a mask on the backward pass), and what removal means (an edit to the states, or deleting weights). Most of what follows is about keeping those differences in the comparison and everything else out of it.

## The three methods

Below, e₁ is the first basis vector of the residual stream: the direction of its first coordinate. It is the direction the anchor targets. Interpretability papers more often say "the first dimension of the residual stream", which is the same thing.

The anchor, as in the recipe of record
:   On a labelled `difference` context, a regularizer pulls the states at slices 1 to 3 toward e₁, and a light anti-subspace term pushes every state, labelled or not, away from e₁, with a weight that falls off with depth. The weights follow schedules over training. Removal is an edit at inference: take the e₁ component off every state at every slice. Because the edit acts on the states, it can be graded and undone; M1 also removed an anchored concept by ablating weights in an autoencoder, so weight removal is open to the anchor too.

Gradient routing, stream form
:   The California experiment of Cloud et al. routes the gradient on positions predicting `_California` so that, at layers 6 to 18 of 20, only the first dimension of the residual stream receives it. The forward pass is unchanged. This is the closest cousin of the anchor: the same place (one axis of the stream), reached by masking where the update can go in place of pulling the states there. The paper steers along that axis; the natural removal is our edit. Below we set it up as a twin of the anchor, under the name GR on e₁.

Gradient routing, Expand-Route-Ablate (ERA)
:   The unlearning experiments add extra MLP neurons to some blocks and, on forget tokens, scale the gradient into the original neurons by a weight (−0.75 on TinyStories, so the update pushes them the other way). Each token gets a blend of that mask and no mask at all, set by how much more often it appears in forget stories. After training the extra neurons are deleted and the model gets a few steps of fine-tuning on retain data to recover.

SGTM
:   One attention head and a few MLP units in every block are set aside for the forget data. A forget-labelled example updates only those parameters (a binary mask on the parameter gradients), and a retain-labelled example runs with them zeroed in the forward pass, so the rest of the model learns to work without them. Unlabelled examples train normally. After training the set-aside parameters are zeroed. The paper finds SGTM ahead of the ERA form on both forget and retain loss at every label rate it tried, so ERA is left out of this comparison.

Neither paper schedules its masks: they are fixed for the whole run, and the only schedule is the usual learning-rate warmup and cosine decay. ERA's per-token blend varies the mask strength across the data, which is closer to the anchor's pooling over positions than to its schedules.

A note on the word "mask". It usually means a pattern of ones and zeros, and SGTM's masks are like that. Gradient routing uses the word for any per-component weight on the gradient, including negative ones such as ERA's −0.75. This page follows the gradient routing paper, so a mask here is a weight on each component of the gradient, often but not always 0 or 1.

## What fairness asks for

### The same labels

Every method sees the same labelled contexts, at the same rate, drawn the same way. Labels are per context only, since that is what a real corpus can provide; no method gets role labels such as "this position is an example answer".

The draw matters more than it looks. Every run up to fixed-labels drew its labels afresh on each visit, so over 400 epochs the anchor saw a label on nearly every `difference` context at some point, each context getting effectively a fiftieth of the weight. For a masking method the same labeller would route almost every `difference` context at some point, which is close to full labelling. SGTM and gradient routing are both built around the case where most forget data is never labelled, so the comparison holds one draw for the whole run, for every method. Fixed-labels showed that runs keep the anchor under a fixed draw, with a small tail of runs that remove less of the op.

Retain labels are the harder question. SGTM uses a second kind of label, "this context is not about the concept", on 10% to 25% of the rest of the data. On those examples it zeroes the set-aside parameters in the forward pass, a dropout driven by the label, which teaches the rest of the model to cope when the parameters are removed. Without retain labels SGTM is a weaker method than the one published, so it gets them, at the rate the paper used for Wikipedia (one context in ten of the other ops). A per-context "not `difference`" label is something a real classifier can give, so it passes the production rule.

Retain labels have to be precise. A retain label on a context that does use the concept makes the model handle that context without the set-aside parameters. That grows a second path for the concept in the rest of the model, and removal can't reach it. A missing retain label does little harm, since that context trains normally. The paper takes only confident retain examples for this reason, but its sweep over label errors varies only the forget labels, so how fast SGTM degrades under wrong retain labels may be untested. Our grammar knows the true op of every context, so an exploratory step could give SGTM retain labels that include a share of `difference` contexts. That step is a low priority.

The anchor needs no retain labels, since its anti term acts on every state. The anchor stays as it is, and the comparison counts the extra labels as part of what SGTM costs.

### Each method removes the concept its own way, and one scorer scores them all

The anchor and GR on e₁ remove the op with the e₁ edit; SGTM removes it by zeroing the set-aside parameters. Each method is scored on its own removal, at full strength, through the same scorer: task change, removal as a share of the way to the target null, spill, and landing. D2.2 already showed the anchor graded by dose, so the comparison leaves the graded forms out.

The write bound (claim d of D2.2) needs a placed direction, so it applies to the stream methods only. For parameter removal the matching question is whether the op is still in the model somewhere else, which the probe check below asks of every method.

### The same repair steps, or none

ERA fine-tunes on retain data after deleting the neurons, and SGTM trains a logit bias before scoring so that a miscalibrated model does not look as if it has forgotten more than it has. The anchor uses neither. Either every method gets the same repair, or none does. The first comparison scores every method without repair.

A repair fine-tune for the anchor would run with the e₁ edit in place as a fixed hook, the same way as the relearning check below. Removing the weights that read and write e₁ instead would be a project of its own. Both repairs fit best in a second round, beside relearning, since all three are fine-tunes after removal.

### Comparable tuning

This is where the comparison is most likely to tilt. The recipe of record is the product of dozens of experiments on this model and task, while the published settings for SGTM and gradient routing come from 28M to 254M-parameter language models. Our model has eight heads of eight dimensions and four blocks, so "one head per block" is an eighth of the attention where SGTM set aside a thirty-second.

So the masking methods get a few short exploratory experiments of their own, the way the anchor got its recipe. The aim is to learn how they behave in this domain and to make a real effort to make them work well, in place of a large grid. These run at one or two seeds per step, on seeds that the final comparison doesn't use. For SGTM the settings to explore are the number of set-aside heads and MLP units and which blocks get them; for GR on e₁, the mask weights, their schedules, and the focusing below. The early call at epoch 64 from the loss-rate screen tells us whether the localization took, which keeps each step cheap.

SGTM runs as published, with fixed masks. GR on e₁ borrows our schedules on purpose, as part of making it a twin of the anchor, and the plan says so, so that it is visible where our tuning has shaped another method.

### The same everything else

Same corpus, model, epochs, learning-rate schedule, GPU type, and label draws. The final comparison runs at eight fresh seeds (744 onward, since the loss-rate screen used 704 to 743), with conditions compared as two samples: a Welch t interval on the difference of seed means, and Fisher's exact test for rates.

### Measurements where each method should do well

A comparison scored only on what the anchor is good at would tell us little. Each method has a case of its own:

- The anchor: a location fixed before training, so that one edit works at fresh seeds unchanged, and a bound on what the edit can do to other states.
- SGTM and gradient routing: removal that survives fine-tuning, and absorption, where unlabelled forget data drifts into the set-aside parameters, so the method keeps working as labels thin out.

So the measurements include a probe after removal and a look at other label rates as well as the D2.2 scoring, with relearning in a second round.

Probe after removal
:   A linear probe for `difference` on the states after removal, per slice, against the same probe on sans-diff. This asks whether the op is still detectable somewhere other than where the method put it.

Label rates
:   SGTM was tested with up to 40% of the forget data unlabelled; at 1 in 50 we are at 98%. The exploratory steps try each method at 1 in 2 and 1 in 10 as well as 1 in 50, at one or two seeds, so each is seen in its own range as well as ours. The final comparison runs at 1 in 50, and adds another rate only if the exploration shows the methods trade places across rates.

Relearning, in a second round
:   After removal, fine-tune on a fixed number of `difference` contexts and count the steps until the score on `difference` comes back to that of the clean model. For the anchor the edit stays in place as a fixed hook during the fine-tune, since it is part of the deployed model; for SGTM the zeroed parameters are free to train, as in the paper. The reference points are the control and sans-diff, fine-tuned the same way. The model could learn to write the op somewhere the edit doesn't look, which would favor SGTM, but SGTM's zeroed parameters are also free to relearn it, so a tie is just as plausible.

### Reference points

The control (no method) gives task change and the relearning baseline. Sans-diff, the model trained without `difference` contexts, plays the part of the perfect filter in SGTM and is the target to aim for. A filter at the label rate (drop the labelled contexts and train on the rest) is the baseline both papers argue against. But it doesn't bear on how the anchor compares with gradient routing, and at 1 in 50 it would do almost nothing, so it is left out.

## GR on e₁: routing the anchor's gradient

This condition keeps everything about the anchor except the two geometric terms: the same labels, the same slices, the same edit, and the same schedules. Each term becomes a mask on the gradient that flows back through the states.

Pull as a mask
:   On a labelled `difference` context, the gradient at slices 1 to 3 reaches the blocks only through the e₁ component of each state; the other 63 components get a weight of zero. So whatever the task asks the blocks to write for a labelled context goes onto e₁. The anchor adds a loss term, which moves the states toward e₁ even where the task doesn't ask for it. The mask adds nothing to the loss: it only decides where the update for the task goes.

Push as a mask
:   On every context, the gradient through the e₁ component is scaled by a weight. A weight of zero stops other contexts from teaching the blocks to write e₁. A negative weight pushes them away from it, as ERA does with its weight of −0.75 on the original neurons. The weights can follow the anti schedule (falling off with depth, annealed). A mask changes nothing in the forward pass, so if labelled training leads early blocks to write e₁ on other ops, a zero weight leaves that in place. I expect a negative weight to be needed.

Focusing
:   The anchor pools its pull over positions, weighting each by how far its state already leans toward e₁. The same weights can scale the pull mask per position, so routing concentrates where the evidence for the op is gathering. It needs no role labels. The exploratory steps try GR on e₁ with and without focusing, and the final comparison keeps whichever form works better. If focused routing works well, it may be worth writing up on its own. Weights from the frequency of each token in forget and retain data, as in ERA, would do almost nothing here, since every op uses the same tokens, so they are left out.

## Proposed conditions

The rows are the conditions of the final comparison. The last column lists the settings the exploratory steps vary before the comparison fixes them.

| Condition | Localizes | Removal | Explored before the comparison |
| --- | --- | --- | --- |
| control | nothing | none | none |
| sans-diff | nothing | trained without `difference` | none (a label rate of 100%, with labelled contexts dropped) |
| anchor | e₁ | e₁ edit | label rate |
| GR on e₁ | e₁ | e₁ edit | label rate, mask weights and schedules, focusing |
| SGTM | set-aside heads and units | zero their output weights | label rate, how many heads and units, which blocks |

The anchor is the recipe of record, unchanged. GR on e₁ and SGTM take their settings from the exploratory steps.

GR on e₁ is the condition I find most interesting. It shares the place, the edit, the labels, and the schedules with the anchor and changes only how the states get there, a term or a mask, so it separates the two ideas more cleanly than any comparison with SGTM can.

## Things to settle in the implementation

The model is a simplified nGPT, which normalizes its weight rows after every step and has no biases. SGTM removal zeroes the output weights of the set-aside heads and units: the columns of each attention output projection that a set-aside head writes through, and the columns of each MLP down-projection that a set-aside unit writes through. That is a change to the weights, with no activation edit at inference, and it is what zeroing the set-aside parameters does to the forward pass. It is done once on the trained model, so the normalization doesn't undo it.

Masks are per context, and a window packs several contexts. The published code avoids mixed windows: SGTM draws each micro-batch from one kind of data (forget, retain, or unlabelled) and masks the whole batch, and gradient routing masks per token on the activations, with a stop-gradient on each masked component. SGTM masks the parameter gradients, so to keep our batches identical to the anchor's, our step runs one forward pass, splits the loss into the labelled contexts and the rest, and pulls each part back through that pass separately, which adds about one extra backward pass. Masks on the stream, as in GR on e₁, need none of this: like gradient routing, they put a per-position weight on the gradient through each state.

With Adam, a parameter whose gradient is zeroed on a step still moves a little by its momentum from earlier steps. SGTM zeroes the gradient before the optimizer and lets the momentum stay, and we do the same.

The embedding and readout tables count as retain parameters (the ones a forget-labelled context doesn't update and removal leaves alone), as in SGTM's default, since `difference` contexts use the same tokens as every other op.

The SGTM code is public (safety-research/selective-gradient-masking), so an implementation can be checked against it on a toy case before it touches our model.

## Shape and cost

The work comes in two parts. First, a few exploratory experiments at one or two seeds each, one step at a time, with each step chosen from what the last one showed: SGTM as published, scaled to our model; GR on e₁ with the pull and push masks; focusing; and the other label rates. A full run costs about \$0.30, so each step stays under \$2. Then a preregistered comparison at fresh seeds, since it is the kind of claim a post would rest on and the tuning question makes a frozen plan worth having.

The comparison itself is five conditions at eight seeds and one label rate: 40 full runs, or about \$12 before scoring. Relearning and the repair checks come in a second round.

## A harder task, later

D2.2 found that linear erasers fitted after training remove about as much as the anchor on this task. The coordinator note mentioned starting on a problem those erasers find hard, such as a concept held nonlinearly, or one correlated in the data with another concept. That would make a strong second experiment, but I'd run the comparison on the existing task first: the scoring is all in place, and the D2.2 numbers give every condition a known reference. A nonlinear concept needn't favor the masking methods: with a suitable term the anchor can place a curved concept in a small subspace, as M1 did with hue, a circle in a two-dimensional subspace.

## Open questions

1. Does five conditions at one label rate keep enough of the comparison, or should a second rate join it from the start?
2. Should the noisy retain labels for SGTM get an exploratory step at all?

## References

[fixed-labels](/docs/m2/fixed-labels/report.py)
:   Holding one label draw for the whole run still kept the anchor at every rate tried; a few runs ended with much less removal, by chance as far as we can tell.

[loss-rate](/docs/m2/loss-rate/report.py)
:   Over forty partial runs per recipe, `falloff` lost the anchor once and `step, soft τ` never; whether a run keeps it can be called from α at epochs 44 to 64.

[post-hoc-compare](/docs/m2/post-hoc-compare/report.py)
:   Linear erasers fitted after training on the controls, tuned per run, removed about as much of the op as the anchor and spilled on a few more runs.

[fitter-transfer](/docs/m2/fitter-transfer/report.py)
:   With settings chosen on other runs, the fitters carried over to a new run less well than the anchor.

[filtered-corpus](/docs/m2/filtered-corpus/report.py)
:   The reference model trained with no loss on `difference` contexts (sans-diff).

Cloud et al. 2024
:   [Gradient routing: masking gradients to localize computation in neural networks](https://arxiv.org/abs/2410.04332).

Shilov, Cloud et al. 2025
:   [Beyond data filtering: knowledge localization for capability removal in LLMs](https://arxiv.org/abs/2512.05648).
