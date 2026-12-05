# Comparing the anchor with gradient routing and SGTM: what a fair test needs

This page is a plan for discussion. Nothing has run. It asks what a comparison between Sparse Concept Anchoring and the two gradient-masking methods, gradient routing (Cloud et al. 2024) and SGTM (Shilov, Cloud et al. 2025), would need for its result to mean something, and proposes a shape for it. The open questions at the end are the ones the plan can't settle by itself.

All three methods take the same kind of input: a label on a few training contexts saying "this one is about the concept", and a way to remove the concept after training. They differ in what they localize (a direction in the stream, or a set of parameters), how (a regularizer, or a mask on the backward pass), and what removal means (an edit to the states, or deleting weights). Most of what follows is about keeping those differences in the comparison and everything else out of it.

## The three methods in our terms

The anchor, as in the recipe of record
:   On a labelled `difference` context, a regularizer pulls the states at slices 1 to 3 toward e₁, and a light anti-subspace term pushes every state, labelled or not, away from e₁, with a weight that falls off with depth. The weights follow schedules over training. Removal is an edit at inference: take a share (the dose) of the e₁ component off every state at every slice. The weights are untouched, so the edit can be graded and undone.

Gradient routing, stream form
:   The California experiment of Cloud et al. routes the gradient on positions predicting `_California` so that, at layers 6 to 18 of 20, only the first dimension of the residual stream receives it. The forward pass is unchanged. This is the closest cousin of the anchor: the same place (one axis of the stream), reached by masking where the update can go in place of pulling the states there. The paper steers along that axis; the natural removal is our edit. Below we set it up as a twin of the anchor, under the name GR on e₁.

Gradient routing, Expand-Route-Ablate (ERA)
:   The unlearning experiments add extra MLP neurons to some blocks and, on forget tokens, scale the gradient into the original neurons by a weight (−0.75 on TinyStories, so the update pushes them the other way). Each token gets a blend of that mask and no mask at all, set by how much more often it appears in forget stories. After training the extra neurons are deleted and the model gets a few steps of fine-tuning on retain data to recover.

SGTM
:   One attention head and a few MLP units in every block are set aside for the forget data. A forget-labelled example updates only those parameters (a binary mask on the parameter gradients), and a retain-labelled example runs with them zeroed in the forward pass, so the rest of the model learns to work without them. Unlabelled examples train normally. After training the set-aside parameters are zeroed. The paper finds SGTM ahead of the ERA form on both forget and retain loss at every label rate it tried.

Neither paper schedules its masks: they are fixed for the whole run, and the only schedule is the usual learning-rate warmup and cosine decay. The nearest thing to our weight schedules is the per-token blend in ERA, which varies the strength across the data rather than over time.

## What fairness asks for

### The same labels

Every method sees the same labelled contexts, at the same rate, drawn the same way. Labels are per context only, since that is what a real corpus can provide; no method gets role labels such as "this position is an example answer".

The draw matters more than it looks. Every run up to fixed-labels drew its labels afresh on each visit, so over 400 epochs the anchor saw a label on nearly every `difference` context, each at a fiftieth of the weight. For a masking method the same labeller would route almost every `difference` context at some point, which is close to full labelling. SGTM and gradient routing are both built around the case where most forget data is never labelled, so the comparison should hold one draw for the whole run, for every method. Fixed-labels showed the anchor keeps its place under a fixed draw, with a low tail of runs that remove less.

Retain labels are the harder question. SGTM uses a second kind of label, "this context is not about the concept", on 10% to 25% of the rest of the data. On those examples it zeroes the set-aside parameters in the forward pass, a dropout driven by the label, which teaches the rest of the model to cope when they are removed. Without them SGTM is a weaker method than the one published, so it gets them, at the rate the paper used for Wikipedia (one context in ten of the other ops). A per-context "not `difference`" label is something a real classifier can give, so it passes the production rule.

Retain labels have to be precise. A retain label on a context that does use the concept makes the model handle it without the set-aside parameters, which grows a second path for the concept in the rest of the model, the one removal can't reach. A missing retain label costs little, since that context trains normally. The paper takes only confident retain examples for this reason, but its sweep over label errors varies only the forget labels, so how fast SGTM degrades under wrong retain labels is untested. Our grammar knows the true op of every context, so we can test it: an SGTM arm whose retain labels include a share of `difference` contexts.

The anchor needs no retain labels, since its anti term acts on every state. That stays as it is, and the comparison counts the extra labels as part of what SGTM costs.

### Each method removes the concept its own way, and one scorer scores them all

The anchor and gradient routing in stream form remove the op with the e₁ edit; SGTM and ERA remove it by deleting the set-aside parameters. Each method should be scored on its own removal, through the same scorer: task change, removal as a share of the way to the target null, spill, and landing. Deleting parameters is all-or-nothing, but scaling the outputs of the set-aside units by one minus the dose gives it a graded form, so spill at any dose is defined for every method.

The write bound (claim d of D2.2) needs a placed direction, so it applies to the stream methods only. For parameter removal the matching question is whether the op is still in the model somewhere else, which the relearning and probe checks below ask of every method.

### The same repair steps, or none

ERA fine-tunes on retain data after deleting the neurons, and SGTM trains a logit bias before scoring so that a miscalibrated model does not look as if it has forgotten more than it has. The anchor uses neither. Either every method gets the same repair, or none does. I'd score without repair as the main measurement and with both repairs, applied to every method, as a check.

### Comparable tuning

This is where the comparison is most likely to tilt. The recipe of record is the product of dozens of experiments on this model and task, while the published settings for SGTM and gradient routing come from 28M to 254M-parameter language models. Our model has eight heads of eight dimensions and four blocks, so "one head per block" is an eighth of the attention where SGTM set aside a thirty-second.

So the masking methods get a few short exploratory experiments of their own, the way the anchor got its recipe: getting to know how they behave in this domain and making a real effort to make them work well, in place of a large grid. These run on seeds that the final comparison doesn't use. For SGTM the knobs are the number of set-aside heads and MLP units and which blocks get them; for GR on e₁, the mask weights, their schedules, and the focusing below. The early call at epoch 64 from the loss-rate screen tells us whether the localization took, which keeps each step cheap. In the final comparison each method is also shown as a frontier over its main knob, removal against task change and spill, so a reader can see where the chosen point sits.

Neither paper schedules its masks. SGTM runs as published, with fixed masks. GR on e₁ borrows our schedules on purpose, as part of making it a twin of the anchor, and the plan says so, so that our tuning is visible where it passes to the other side.

### The same everything else

Same corpus, model, epochs, learning-rate schedule, GPU type, and label draws. The final comparison runs at eight fresh seeds (744 onward, since the loss-rate screen used 704 to 743), with conditions compared as two samples: a Welch t interval on the difference of seed means, and Fisher's exact test for rates.

### Measurements where each method should do well

A comparison scored only on what the anchor is good at would tell us little. Each method has a case of its own:

- The anchor: removal graded by dose, a location fixed before training so that one edit carries over to fresh seeds unchanged, and a bound on what the edit can do to other states.
- SGTM and gradient routing: removal that survives fine-tuning, and absorption, where unlabelled forget data drifts into the set-aside parameters, so the method keeps working as labels thin out.

So the measurements include relearning and a label-rate ladder as well as the D2.2 scoring.

Relearning
:   After removal, fine-tune on a fixed number of `difference` contexts and count the steps until the score on `difference` comes back to the clean model. For the anchor the edit stays in place as a fixed hook during the fine-tune, since it is part of the deployed model; for SGTM the zeroed parameters are free to train, as in the paper. The reference points are the control and the model trained without `difference` (sans-diff), fine-tuned the same way. I expect the anchor to do less well here than SGTM: the model can learn to write the op somewhere the edit doesn't look. That is worth knowing either way.

Probe after removal
:   A linear probe for `difference` on the states after removal, per slice, against the same probe on sans-diff. This asks whether the op is still readable somewhere other than where the method put it.

Label-rate ladder
:   Each method at one context in 2, 1 in 10, and 1 in 50, all fixed draws. SGTM was tested with up to 40% of the forget data unlabelled; at 1 in 50 we are at 98%. The ladder puts each method in its own range as well as ours.

### Reference points

The control (no method), sans-diff (the filtered corpus, which plays the part of the perfect filter in SGTM), and data filtering at each rung of the ladder: drop the labelled contexts and train on the rest. Filtering is the baseline both papers argue against, and at 1 in 50 it should do almost nothing, which is their point. It costs one condition per rung.

## GR on e₁: the anchor with masks in place of terms

This condition keeps everything about the anchor except the two geometric terms: the same labels, the same slices, the same edit, and the same schedules. Each term becomes a mask on the gradient that flows back through the states.

Pull as a mask
:   On a labelled `difference` context, the gradient at slices 1 to 3 reaches the blocks only through the e₁ component of each state; the other 63 components are masked. What the labelled context teaches the blocks to write, they write onto e₁. The pull adds a loss term and moves the states there even where the task doesn't ask for it, while the mask adds nothing to the loss and only decides where the update for the task goes.

Push as a mask
:   On every context, the gradient through the e₁ component is scaled by a weight. A weight of zero stops other contexts from teaching the blocks to write e₁; a negative weight pushes them away from it, as ERA does with its weight of −0.75 on the original neurons. The weights can follow the anti schedule (falling off with depth, annealed). A mask changes nothing in the forward pass, so if labelled training leads early blocks to write e₁ on other ops, a zero weight leaves that in place; I expect a negative weight to be needed.

Focusing
:   The anchor pools its pull over positions, weighting each by how far its state already leans toward e₁. The same weights can scale the pull mask per position, so routing concentrates where the evidence for the op is gathering. It needs no role labels. Both GR on e₁ and the anchor are run with and without it. Weights from the frequency of each token in forget and retain data, as in ERA, would do almost nothing here, since every op uses the same tokens, so they are left out.

## Proposed conditions

| Condition | Localizes | Removal |
| --- | --- | --- |
| control | nothing | none |
| sans-diff | nothing | trained without `difference` |
| filter | nothing | labelled contexts dropped |
| anchor | e₁ | e₁ edit |
| GR on e₁ | e₁ | e₁ edit |
| SGTM | set-aside heads and units | delete them |
| SGTM, noisy retain labels | set-aside heads and units | delete them |

The control gives task change and the relearning baseline, sans-diff is the target to aim for, and filter has one condition per rung of the ladder. The anchor is the recipe of record, unchanged. GR on e₁ and SGTM take their settings from the exploratory steps.

I've left ERA out. The SGTM paper finds it behind SGTM on both forget and retain loss at every label rate, and the stream form already covers the activation-gradient side of gradient routing. It could come back as an arm if a reader would ask for it.

GR on e₁ is the condition I find most interesting. It shares the place, the edit, the labels, and the schedules with the anchor and changes only how the states get there, a term or a mask, so it separates the two ideas more cleanly than any comparison with SGTM can.

## Things to settle in the implementation

The model is a simplified nGPT, which normalizes its weight rows after every step. Zeroing a set of weights doesn't fit with that, so SGTM removal should zero the outputs of the set-aside heads and units, which is what zeroing the weights does in a standard transformer.

Masks are per context, and a window packs several contexts. A per-context mask on the parameter gradients in a mixed batch needs either a second, small backward pass over the labelled contexts or stop-gradient copies of the parameters. At 1 in 50 a labelled context is about one in 350, so the second pass is cheap.

With Adam, a zeroed gradient still lets momentum from earlier steps move the masked parameters. SGTM zeroes the gradient before the optimizer and lives with this; we should do the same and say so.

The embedding and readout tables count as retain parameters, as in SGTM's default, since `difference` contexts use the same tokens as every other op.

The SGTM code is public (safety-research/selective-gradient-masking), so an implementation can be checked against it on a toy case before it touches our model.

## Shape and cost

I'd run this in two parts. First a few exploratory experiments, in this order: SGTM as published, scaled to our model; GR on e₁ with the pull and push masks; then focusing on both. Then a preregistered comparison at fresh seeds, since it is the kind of claim a post would rest on and the tuning question makes a frozen plan worth having.

At eight seeds, seven conditions, and three rungs of the ladder (with control and sans-diff shared across rungs), the comparison is roughly 160 full runs, plus the relearning fine-tunes, which are short. I haven't priced it yet; the step-speed report gives the per-run figure once the conditions are fixed, and the relearning check could wait for a second round if the cost is high.

## A harder task, later

D2.2 found that linear erasers fitted after training remove about as much as the anchor on this task. The coordinator note mentioned starting on a problem those erasers find hard, such as a concept held nonlinearly, or one correlated in the data with another concept. That would make a strong second experiment, but I'd run the comparison on the existing task first: the scoring is all in place, and the D2.2 numbers give every condition a known reference. A task where the erasers fail is also one where the masking methods might pull ahead of the anchor, since deleting parameters doesn't need the concept to be linear, so the two experiments answer different questions.

## Open questions

1. Relearning: in the first comparison, or a second round?
2. ERA: out as proposed, or in as an arm?
3. The shape: exploratory steps, then a preregistered comparison, as proposed?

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
