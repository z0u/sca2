# Comparing the anchor with gradient routing and SGTM: what a fair test needs

This page is a plan for discussion. Nothing has run. It asks what a comparison between Sparse Concept Anchoring and the two gradient-masking methods, gradient routing (Cloud et al. 2024) and SGTM (Shilov, Cloud et al. 2025), would need for its result to mean something, and proposes a shape for it. The open questions at the end are the ones the plan can't settle by itself.

All three methods take the same kind of input: a label on a few training contexts saying "this one is about the concept", and a way to remove the concept after training. They differ in what they localize (a direction in the stream, or a set of parameters), how (a regularizer, or a mask on the backward pass), and what removal means (an edit to the states, or deleting weights). Most of what follows is about keeping those differences in the comparison and everything else out of it.

## The three methods in our terms

The anchor, as in the recipe of record
:   On a labelled `difference` context, a regularizer pulls the states at slices 1 to 3 toward e₁, and a light anti-subspace term pushes every state, labelled or not, away from e₁, with a weight that falls off with depth. The weights follow schedules over training. Removal is an edit at inference: take a share (the dose) of the e₁ component off every state at every slice. The weights are untouched, so the edit can be graded and undone.

Gradient routing, stream form
:   The California experiment of Cloud et al. routes the gradient on positions predicting `_California` so that, at layers 6 to 18 of 20, only the first dimension of the residual stream receives it. The forward pass is unchanged. This is the closest cousin of the anchor: the same place (one axis of the stream), reached by masking where the update can go in place of pulling the states there. The paper steers along that axis; the natural removal is our edit.

Gradient routing, Expand-Route-Ablate (ERA)
:   The unlearning experiments add extra MLP neurons to some blocks and, on forget tokens, scale the gradient into the original neurons by a weight (−0.75 on TinyStories, so the update pushes them the other way). Each token gets a blend of that mask and no mask at all, set by how much more often it appears in forget stories. After training the extra neurons are deleted and the model gets a few steps of fine-tuning on retain data to recover.

SGTM
:   One attention head and a few MLP units in every block are set aside for the forget data. A forget-labelled example updates only those parameters (a binary mask on the parameter gradients), and a retain-labelled example runs with them zeroed in the forward pass, so the rest of the model learns to work without them. Unlabelled examples train normally. After training the set-aside parameters are zeroed. The paper finds SGTM ahead of the ERA form on both forget and retain loss at every label rate it tried.

Neither paper schedules its masks: they are fixed for the whole run, and the only schedule is the usual learning-rate warmup and cosine decay. The nearest thing to our weight schedules is the per-token blend in ERA, which varies the strength across the data rather than over time.

## What fairness asks for

### The same labels

Every method sees the same labelled contexts, at the same rate, drawn the same way. Labels are per context only, since that is what a real corpus can provide; no method gets role labels such as "this position is an example answer".

The draw matters more than it looks. Every run up to fixed-labels drew its labels afresh on each visit, so over 400 epochs the anchor saw a label on nearly every `difference` context, each at a fiftieth of the weight. For a masking method the same labeller would route almost every `difference` context at some point, which is close to full labelling. SGTM and gradient routing are both built around the case where most forget data is never labelled, so the comparison should hold one draw for the whole run, for every method. Fixed-labels showed the anchor keeps its place under a fixed draw, with a low tail of runs that remove less.

Retain labels are the harder question. SGTM uses a second kind of label, "this context is not about the concept", on 10% to 25% of the rest of the data, and its forward mask on those examples is what teaches the model to cope when the set-aside parameters are removed. Without them SGTM is a weaker method than the one published. The anchor uses no retain labels, since its anti term acts on everything. A per-context "not `difference`" label is something a real classifier can give, so it passes the production rule. I'd give both methods the same retain labels at one stated rate, and add an arm in which the anchor uses them too (a stronger anti push on labelled contexts of other ops), so the recipe of record stays in the comparison unchanged.

### Each method removes the concept its own way, and one scorer scores them all

The anchor and gradient routing in stream form remove the op with the e₁ edit; SGTM and ERA remove it by deleting the set-aside parameters. Each method should be scored on its own removal, through the same scorer: task change, removal as a share of the way to the target null, spill, and landing. Deleting parameters is all-or-nothing, but scaling the outputs of the set-aside units by one minus the dose gives it a graded form, so spill at any dose is defined for every method.

The write bound (claim d of D2.2) needs a placed direction, so it applies to the stream methods only. For parameter removal the matching question is whether the op is still in the model somewhere else, which the relearning and probe checks below ask of every method.

### The same repair steps, or none

ERA fine-tunes on retain data after deleting the neurons, and SGTM trains a logit bias before scoring so that a miscalibrated model does not look as if it has forgotten more than it has. The anchor uses neither. Either every method gets the same repair, or none does. I'd score without repair as the main measurement and with both repairs, applied to every method, as a check.

### Comparable tuning

This is where the comparison is most likely to tilt. The recipe of record is the product of dozens of experiments on this model and task, while the published settings for SGTM and gradient routing come from 28M to 254M-parameter language models. Our model has eight heads of eight dimensions and four blocks, so "one head per block" is an eighth of the attention where SGTM set aside a thirty-second.

I'd give the two masking methods a scout with a fixed budget and a selection rule written down before it runs, on seeds that the final comparison doesn't use. For SGTM the knobs are the number of set-aside heads and MLP units, which blocks get them, and the retain-label rate; for the stream form, the slices it masks and whether it keeps our anti term. The early call at epoch 64 from the loss-rate screen tells us whether the localization took, which makes a scout cheap. Each method is also reported as a frontier over its main knob, removal against task change and spill, so a reader can see where the chosen point sits.

Schedules sit in the same place. The masking methods run as published, with fixed masks. A scheduled mask would be a new method, and if we want it, it goes in as its own labelled arm so that our tuning doesn't pass to their side without anyone noticing.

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

## Proposed conditions

| Condition | Localizes | Removal |
| --- | --- | --- |
| control | nothing | none |
| sans-diff | nothing | trained without `difference` |
| filter | nothing | labelled contexts dropped |
| anchor | e₁ | e₁ edit |
| anchor + retain labels | e₁ | e₁ edit |
| GR stream, with and without anti | e₁ | e₁ edit |
| SGTM | set-aside heads and units | delete them |

The control gives task change and the relearning baseline, sans-diff is the target to aim for, and filter has one condition per rung of the ladder. The anchor is the recipe of record, unchanged; its retain-label arm runs only if retain labels are in. SGTM takes its settings from the scout.

I've left ERA out. The SGTM paper finds it behind SGTM on both forget and retain loss at every label rate, and the stream form already covers the activation-gradient side of gradient routing. It could come back as an arm if a reader would ask for it.

The stream form is the condition I find most interesting. It shares the place, the edit, and the labels with the anchor and changes only how the states get there, a pull or a mask, so it separates the two ideas more cleanly than any comparison with SGTM can.

## Things to settle in the implementation

The model is a simplified nGPT, which normalizes its weight rows after every step. Zeroing a set of weights doesn't fit with that, so SGTM removal should zero the outputs of the set-aside heads and units, which is what zeroing the weights does in a standard transformer.

Masks are per context, and a window packs several contexts. A per-context mask on the parameter gradients in a mixed batch needs either a second, small backward pass over the labelled contexts or stop-gradient copies of the parameters. At 1 in 50 a labelled context is about one in 350, so the second pass is cheap.

With Adam, a zeroed gradient still lets momentum from earlier steps move the masked parameters. SGTM zeroes the gradient before the optimizer and lives with this; we should do the same and say so.

The embedding and readout tables count as retain parameters, as in SGTM's default, since `difference` contexts use the same tokens as every other op.

The SGTM code is public (safety-research/selective-gradient-masking), so an implementation can be checked against it on a toy case before it touches our model.

## Shape and cost

I'd run this in two parts. First an exploratory scout of the masking methods' settings, scored by early call and a short run at a few seeds. Then a preregistered comparison at fresh seeds, since it is the kind of claim a post would rest on and the tuning question makes a frozen plan worth having.

At eight seeds, seven conditions, and three rungs of the ladder (with control and sans-diff shared across rungs), the comparison is roughly 160 full runs, plus the relearning fine-tunes, which are short. I haven't priced it yet; the step-speed report gives the per-run figure once the conditions are fixed, and the relearning check could wait for a second round if the cost is high.

## A harder task, later

D2.2 found that linear erasers fitted after training remove about as much as the anchor on this task. The coordinator note mentioned starting on a problem those erasers find hard, such as a concept held nonlinearly, or one correlated in the data with another concept. That would make a strong second experiment, but I'd run the comparison on the existing task first: the scoring is all in place, and the D2.2 numbers give every condition a known reference. A task where the erasers fail is also one where the masking methods might pull ahead of the anchor, since deleting parameters doesn't need the concept to be linear, so the two experiments answer different questions.

## Open questions

1. Retain labels: give the same rate to every method (and add the anchor arm that uses them), or keep everything on `difference` labels alone?
2. Relearning: in the first comparison, or a second round?
3. The tuning budget for the masking methods: how many scout configurations?
4. ERA: out as proposed, or in as an arm?
5. The shape: exploratory scout then a preregistered comparison, as proposed?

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
