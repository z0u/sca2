# Comparing the anchor with gradient routing and SGTM: what a fair test needs

This page is a living plan: the exploratory steps update it as they learn more, until the comparison itself is preregistered. It asks what a comparison between Sparse Concept Anchoring and the two gradient-masking methods, gradient routing (Cloud et al. 2024) and SGTM (Shilov, Cloud et al. 2025), would need for its result to mean something, and proposes a shape for that comparison.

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

The draw matters more than it looks. Every run before fixed-labels drew its labels afresh on each visit. So over 400 epochs the anchor saw a label on nearly every `difference` context at some point, with each context getting effectively a fiftieth of the weight. For a masking method the same labeller would route almost every `difference` context at some point, which is close to full labelling. SGTM and gradient routing are both built around the case where most forget data is never labelled, so the comparison holds one draw for the whole run, for every method. Fixed-labels showed that runs keep the anchor under a fixed draw, with a small tail of runs that remove less of the op.

Retain labels are the harder question. SGTM uses a second kind of label, "this context is not about the concept", on 10% to 25% of the rest of the data. On those examples it zeroes the set-aside parameters in the forward pass, a dropout driven by the label, which teaches the rest of the model to cope when the parameters are removed. Without retain labels SGTM is a weaker method than the one published, so it gets them, at the rate the paper used for Wikipedia (one context in ten of the other ops). A per-context "not `difference`" label is something a real classifier can give, so it meets the rule that every label must be something a real corpus can provide.

Retain labels may need to be precise, though we don't know that yet. A retain label on a context that does use the concept makes the model handle that context without the set-aside parameters. That could grow a second path for the concept in the rest of the model, one removal can't reach. A missing retain label should do little harm, since that context trains normally. As far as we can tell, the paper's sweep over label errors varies only the forget labels, so how SGTM behaves under wrong retain labels may be untested.

Our grammar gives the posterior over ops for every context, so we can test SGTM with a realistic kind of error: draw retain labels the way a classifier would give them, labelling a context "not `difference`" with probability one minus its posterior on `difference`. A context whose examples fit `difference` as well as another op then gets a retain label some of the time. If SGTM turns out to depend on precise retain labels, that would be a useful finding in its own right. Whether to run that test is best decided once the first results are in.

The anchor needs no retain labels, since its anti term acts on every state. The anchor stays as it is, and the comparison counts the extra labels as part of what SGTM costs.

### Each method removes the concept its own way, and one scorer scores them all

The anchor and GR on e₁ remove the op with the e₁ edit; SGTM removes it by zeroing the set-aside parameters. Each method is scored on its own removal, at full strength, through the same scorer: task change, removal as a share of the way to the target null, spill, and landing. D2.2 already showed the anchor graded by dose, so the comparison leaves the graded forms out.

The write bound (claim d of D2.2) needs a placed direction, so it applies to the stream methods only. For the other methods the nearest question is whether the op is still in the model somewhere else. That means different things for the two kinds of removal: for the stream methods, the op written along some other direction of the stream; for SGTM, the op computed by parameters that were not set aside. The probe check below asks that question of every method in the same terms, on the states that remain.

### The same repair steps, or none

ERA fine-tunes on retain data after deleting the neurons, and SGTM trains a logit bias before scoring so that a miscalibrated model does not look as if it has forgotten more than it has. The anchor uses neither. Either every method gets the same repair, or none does. The first comparison scores every method without repair.

A repair fine-tune for the anchor would run with the e₁ edit in place as a fixed hook, the same way as the relearning check below. Removing the weights that read and write e₁ instead would be a project of its own. Both repairs fit best in a second round, beside relearning, since all three are fine-tunes after removal.

### Comparable tuning

This is where the comparison is most likely to tilt. The recipe of record is the product of dozens of experiments on this model and task, while the published settings for SGTM and gradient routing come from 28M to 254M-parameter language models. Our model has eight heads of eight dimensions and four blocks, so setting aside one head per block takes an eighth of our attention, where in SGTM's models it took a thirty-second.

So the masking methods get a few short exploratory experiments of their own, the way the anchor got its recipe. The aim is to learn how they behave in this domain and to make a real effort to make them work well, in place of a large grid. These run at one or two seeds per step, on seeds that the final comparison doesn't use. For SGTM the settings to explore are the number of set-aside heads and MLP units and which blocks get them; for GR on e₁, the mask weights, their schedules, and the focusing below. The early call at epoch 64 from the loss-rate screen tells us whether the localization took, which keeps each step cheap.

SGTM runs as published, with fixed masks. GR on e₁ borrows our schedules on purpose, as part of making it a twin of the anchor, so it stays visible where our tuning has shaped another method. The exploration tries it with fixed masks too, as the paper ran it, so we see what the schedules add.

### The same everything else

Same corpus, model, epochs, learning-rate schedule, and label draws. The final comparison runs at eight fresh seeds (744 onward, since the loss-rate screen used 704 to 743), with conditions compared as two samples: a Welch t interval on the difference of seed means, and Fisher's exact test for rates.

### Measurements where each method should do well

A comparison scored only on what the anchor is good at would tell us little. Each method has a case of its own:

- The anchor: a location fixed before training, so that one edit works at fresh seeds unchanged, and a bound on what the edit can do to other states.
- SGTM and gradient routing: removal that survives fine-tuning, and absorption, where unlabelled forget data drifts into the set-aside parameters, so the method keeps working as labels thin out.

So the measurements include a probe after removal and a look at other label rates as well as the D2.2 scoring, with relearning in a second round.

Probe after removal
:   A linear probe for `difference` on the states after removal, per slice, against the same probe on sans-diff. This asks whether the op is still detectable somewhere other than where the method put it. The states include the mid-block ones, after each attention step, where the attention heads write. A head's output is part of the state it adds to, so probing the stream covers what the remaining heads write, and the set-aside heads write nothing after removal.

Label rates
:   SGTM was tested with up to 40% of the forget data unlabelled. At our label rate of 1 in 50, 98% of the forget data is unlabelled. The exploration starts generous, at 1 in 2, which is near the edge of the range SGTM was tested in: if a method struggles there, the cause is our setup rather than the label rate. Once each method works, the rate comes down through 1 in 10 toward 1 in 50, so each is seen in its own range as well as ours. The final comparison runs at 1 in 50, and adds another rate only if the exploration shows the methods trade places across rates. The anchor needs no new runs for this: fixed-labels already ran it at fixed draws of 1 in 50, 1 in 25, and 1 in 10.

Relearning, in a second round
:   After removal, carry on training on the training corpus, every op at its usual share, and count the steps until the score on `difference` comes back to that of the clean model. Training on `difference` alone would be a quicker test, but it would also teach the model to forget the other ops, so the full mix keeps the task score meaningful. The full mix comes first; a mix weighted toward `difference`, or `difference` alone, may follow if the full mix relearns too slowly to separate the methods. The reference points are the control and sans-diff, trained on the same way.

    How the removal is kept matters here. With the e₁ edit as a fixed hook, the e₁ component is cleared on every pass, so its gradient is zero too: nothing more can be learned along e₁, and the op can only come back by being written along other directions, ones the edit doesn't touch. SGTM's zeroed parameters are free to train, as in the paper, so the op can come back through them or anywhere else. Weight ablation of e₁, which a separate experiment is testing, would put the anchor on the same footing: zeroed weights, free to retrain. Which method relearns faster is hard to call; a tie seems as likely as either.

### Reference points

The control (no method) gives task change and the relearning baseline. Sans-diff, the model trained without `difference` contexts, plays the part of the perfect filter in SGTM and is the target to aim for. A filter at the label rate (drop the labelled contexts and train on the rest) is the baseline both papers argue against. But it doesn't bear on how the anchor compares with gradient routing, and at 1 in 50 it would do almost nothing, so it is left out.

## GR on e₁: routing the anchor's gradient

This condition keeps everything about the anchor except the two geometric terms: the same labels, the same slices, the same edit, and the same schedules. Each term becomes a mask on the gradient that flows back through the states.

Pull as a mask
:   On a labelled `difference` context, the gradient at slices 1 to 3 reaches the blocks only through the e₁ component of each state; the other 63 components get a weight of zero. So whatever the task asks the blocks to write for a labelled context goes onto e₁. The anchor adds a loss term, which moves the states toward e₁ even where the task doesn't ask for it. The mask adds nothing to the loss: it only decides where the update for the task goes.

Push as a mask
:   On every context, the gradient through the e₁ component is scaled by a weight. A weight of zero stops other contexts from teaching the blocks to write e₁. A negative weight pushes them away from it, as ERA does with its weight of −0.75 on the original neurons. The weights can follow the anti schedule (falling off with depth, annealed). A mask changes nothing in the forward pass, so if labelled training leads early blocks to write e₁ on other ops, a zero weight leaves that in place. The plan expected a negative weight to be needed; the first steps found that neither a zero nor a negative weight makes the edit selective (see below).

Focusing
:   The anchor pools its pull over positions, weighting each by how far its state already leans toward e₁. The same weights can scale the pull mask per position, so routing concentrates where the evidence for the op is gathering. It needs no role labels. Without focusing, the pull mask is the same at every position of a labelled context, since a label covers the whole context. Focusing is unlikely to match an oracle that knows which positions carry the evidence, but such an oracle needs role labels, which a real corpus lacks. The exploratory steps try GR on e₁ with and without focusing, and the final comparison keeps whichever form works better. If focused routing works well, it may be worth writing up on its own. Weights from the frequency of each token in forget and retain data, as in ERA, would do almost nothing here, since every op uses the same tokens, so they are left out.

## Findings of the exploratory steps so far

The [masking scout](/docs/m2/masking-scout/report.py) holds the steps, one section each. Four have run, at two seeds, so each line below is a lead to plan with and may change.

SGTM as published, at 1 label in 2
:   Removal was complete on held-out contexts, from the first epochs on. The cost was in learning: `difference` ended under the controls on both runs, and on one run the other ops did too. With every `difference` context labelled the op was never learned, so the set-aside parts are too small to learn it alone. A partial removal costs every op, so SGTM removal can't be graded. A smaller set-aside part, or one in fewer blocks, is the first thing to try against the slow learning.

GR on e₁, at 1 label in 2
:   The pull mask worked: the e₁ edit removed the whole op, and a quarter of the edit already did. The edit was not selective, since the other ops came to use e₁ too. With our schedules and focusing, the query `=` embedding moved onto e₁ and the edit erased the token (a latch).

The push
:   A mask on the other contexts, with a weight of zero or of −0.75, did not make the edit selective. A mask changes no state, so it cannot take off e₁ what the labelled contexts taught the writers to put there. The anti term of the anchor can, and a hybrid of the pull mask with the anti term was selective through the middle of training. It lost that by the end, once through a latch.

Fewer labels
:   The same hybrid, with fixed masks, removed under half of the op at 1 in 10 (and was still gaining when training ended) and none at 1 in 50, with or without the anti term. The anchor removes most of the op at both rates. One explanation, not yet tested: the mask asks for nothing on e₁, it only limits what the labelled contexts teach, and the unlabelled contexts teach the op freely elsewhere.

Who the mask acts on
:   The stream mask limits the writers only: a block that reads the routed slices keeps its full gradient. Pressure on the readers would need a change to the forward pass, as SGTM makes when it zeroes the set-aside parts on retain-labelled contexts.

The anchor with a mask added, at 1 label in 50
:   Adding the pull term of the anchor to the hybrid took removal from nothing to most of the op on both runs, which is evidence that the pull does most of the placing at this rate. Adding the pull mask to the full anchor did no visible harm. So did a mask on the readers: on a labelled context, the task loss updates the input weights of the blocks that read slices 1 to 3 only in the column that reads e₁. All six masked runs ended with most of the op removed, and one of the two runs of the anchor alone ended lower (0.67 net). That leans toward the masks and is within chance at two seeds. One run with the reader mask spilled a little (0.04). Sixteen more seeds of the reader mask followed: all eighteen masked runs ended at 0.87 net or more, where three of ten anchor runs with no mask ended at 0.67 or less. Five of the eighteen spilled more than the D2.2 criterion; the anti weights were tuned without the mask.

A second pass, with each method closer to its paper (E8 to E10)
:   GR with the backprop mask at the example answers alone, chosen by an oracle that knows the corpus layout, learned every op as the controls do at 1 label in 2, and the edit removed most of the op with more spill than the anchor. The same mask removed nothing at 1 in 50. Focusing in place of the oracle, with fixed masks and no push, latched on both runs. SGTM with the set-aside head and units added to the model learned the other ops on both runs and removed the op completely; `difference` stayed slow, though one enlarged run with no mask learned it at the usual pace. In the anchor runs with the reader mask, the evidence written off e₁ at the example answers is the same as without the mask.

A focused mask (E12)
:   The pooling weights of the anchor set the strength of the backprop mask at each position, so the rest of a labelled context keeps its gradient, as under the oracle. With the embedding table open to labelled contexts, the mask ended at the example answers in eight of ten runs at 1 label in 2, with no oracle. Three of the ten removed most of the op at a moderate spill. At two of the four seeds a syntax token embedding ended along $-e_1$ during the soft phase of the focus, and the edit erased every op. A shield on the embedding table made the runs fragile to an edit along any axis. Lower label rates are untried. Work on the position rule continues in a report of its own.

A ramp on the mask strength (E13)
:   The focused mask over slices with its strength ramped in over the first 40 epochs, as the anchor ramps its pull weight. At two of four seeds the edit was as selective as the best run of E12. At the other two a syntax token embedding ended along $-e_1$ again, and the edit erased every op. Two runs with no mask at those seeds show that the embedding leans a little along the axis in the first epochs and that plain training removes the lean; with the mask it grew, at one seed while the mask was at a third of its strength or less. The anchor does not latch at these seeds. An anti term at the embedding slice beside the mask is untried.

The embedding table held off the axis (E14)
:   The lean that grew into the latch is the random initialization of the token embeddings. With every token embedding held at zero on e₁ for the whole run (a latent concept needs no component in the table), no run latched and the edit cost the other ops little in all four runs (spill under 0.1). Removal then followed where the focused mask ended: 0.84 and 0.89 where it ended at the answers, 0.64 and 0.25 where it ended at `=` or an operand. The position rule is still to fix.

The sign of the placement (E15)
:   Routing places the op at the answers along e₁ in some runs and along −e₁ in others, and a focus on the signed alignment cannot follow a negative placement: in eight of eight runs with the table off the axis, the signed focus ended at the answers when they leaned positive and elsewhere when they leaned negative. The oracle with the table off the axis did well with either sign (removal 0.86 and 0.90, spill 0.11 and −0.01). With the focus on the magnitude of the alignment, the mask ended at the answers in three of four runs (removal 0.84 to 0.92, spill 0.01 to 0.15) and at the operands in the fourth (spill 0.32). With that focus sharpening by epoch 100 in place of epoch 40, it ended at the answers in four of four runs (removal 0.87 to 0.90, spill 0.05 to 0.11), close to the oracle; four runs do not yet say how reliable that is. The mask weight in these runs holds to the end of training; later steps should do the same.

When the focus decides and when the mask arrives (E16)
:   Timing changes to the best condition of E15. With no mask until epoch 128, after most of the op is learned, the edit still removed 0.89 to 0.93, at more spill (0.08 to 0.31): the edit comes to remove the op within some 30 epochs of the mask coming on, less cleanly. A focus that steps from soft to sharp at epoch 64 did less evenly than the slow sharpening (removal 0.80 to 0.91, spill 0.03 to 0.20). A ramp of 100 epochs on the mask strength beside the slow sharpening changed little in three runs and spilled in the fourth (0.36).

A note on names. Gradient routing and SGTM are one family: both mask gradients to decide where a concept is learned. From here on we call the family gradient routing, and tell its members apart by the kind of mask. A backprop mask is on the gradient as it flows back through a state, so it limits everything upstream of that state (the stream form of gradient routing). An update mask is on the gradient of a parameter, so it limits that parameter alone (SGTM, onto a set-aside part of the model; the reader mask, onto the weights that read e₁).

What this changes in the plan:

- At 1 in 50, the rate of the final comparison, GR on e₁ as first proposed removes nothing, so that row would be a known null. The forms that work at that rate are the anchor with a mask added (on the writers, the readers, or both). Whether a mask makes runs that end with little removal rarer needs more seeds than the exploratory steps use; it is the next question, and it may reshape the rows of the comparison.
- Focusing and our schedules are untested at the lower rates. At 1 in 2 they came with a latch, and three things changed at once, so they should be tried one at a time.
- SGTM has not been run below 1 in 2. Its retain labels stay at 1 in 10.
- For SGTM, add the set-aside parts to the model (a ninth head and eight more units per block). For GR on e₁ with no anchor terms, masking every position of a labelled context is too broad; the mask at the answers works at 1 in 2 with an oracle, and a way to find those positions without one is still missing.
- The e₁ edit is scored net of a baseline (the median over the other 63 axes) and at a quarter of the edit as well as in full, because routed runs can be fragile to an edit along any axis.

## Proposed conditions

The rows are the conditions of the final comparison. The last column lists the settings the exploratory steps vary before the comparison fixes them. Sans-diff amounts to a filter at a label rate of 100%.

| Condition | Removal | Explored first |
| --- | --- | --- |
| control | none | nothing |
| sans-diff | trained without `difference` | nothing |
| anchor | e₁ edit (and perhaps weight ablation) | nothing (fixed-labels covered the label rate) |
| GR on e₁ | e₁ edit (and perhaps weight ablation) | label rate, mask weights, schedules, focusing, and the anchor terms beside the masks (a hybrid) |
| SGTM | zero the set-aside output weights | label rate, set-aside size and blocks |

The anchor is the recipe of record, unchanged. GR on e₁ and SGTM take their settings from the exploratory steps. Weight ablation joins the stream rows if the experiment testing it shows it removes the op cleanly.

GR on e₁ is the condition I find most interesting. It shares the place, the edit, the labels, and the schedules with the anchor and changes only how the states get there, a loss term or a mask, so it separates the two ideas more cleanly than any comparison with SGTM can.

## Things to settle in the implementation

Our model is a simplified nGPT, which normalizes its weight rows after every step and has no biases. SGTM removal zeroes the output weights of the set-aside heads and units: the columns of each attention output projection that a set-aside head writes through, and the columns of each MLP down-projection that a set-aside unit writes through. That change to the weights needs no activation edit at inference, and it has the same effect on the forward pass as zeroing the set-aside parameters. It is done once on the trained model, so the normalization doesn't undo it.

Masks are per context, and a window packs several contexts. The published code avoids mixed windows: SGTM draws each micro-batch from one kind of data (forget, retain, or unlabelled) and masks the whole batch, and gradient routing masks per token on the activations, with a stop-gradient on each masked component. SGTM masks the parameter gradients, so to keep our batches identical to the anchor's, our step runs one forward pass and splits the loss into the labelled contexts and the rest. It then pulls each part back through that pass separately, which adds about one extra backward pass. Masks on the stream, as in GR on e₁, need none of this: like gradient routing, they put a per-position weight on the gradient through each state.

With Adam, a parameter whose gradient is zeroed on a step still moves a little by its momentum from earlier steps. SGTM zeroes the gradient before the optimizer and lets the momentum stay, and we do the same.

The embedding and readout tables count as retain parameters (the ones a forget-labelled context doesn't update and removal leaves alone), as in SGTM's default, since `difference` contexts use the same tokens as every other op.

Our SGTM step is our own, written for this model. It follows the published code (safety-research/selective-gradient-masking) in what it masks, as far as reading the code shows.

## Shape and cost

The work comes in two parts. First, a few exploratory experiments at one or two seeds each, one step at a time, with each step chosen from what the last one showed: SGTM as published, scaled to our model; GR on e₁ with the pull and push masks; focusing; and the other label rates. A full run costs about \$0.30, so each step stays under \$2. Where a step's question can be answered early, its runs stop at epoch 64 and continue later only if worth it. Every run records its measurements along training, α by slice and position among them, so each step shows how a method develops as well as where it ends. Then a preregistered comparison at fresh seeds, since it is the kind of claim a post would rest on and the tuning question makes a frozen plan worth having.

The comparison itself is five conditions at eight seeds and one label rate: 40 full runs, or about \$12 before scoring. Relearning and the repair checks come in a second round.

## A harder task, later

D2.2 found that linear erasers fitted after training remove about as much as the anchor on this task. The coordinator note mentioned starting on a problem those erasers find hard, such as a concept held nonlinearly, or one correlated in the data with another concept. That would make a strong second experiment, but I'd run the comparison on the existing task first: the scoring is all in place, and the D2.2 numbers give every condition a known reference. A nonlinear concept needn't favor the masking methods: with a suitable term the anchor can place a curved concept in a small subspace, as M1 did with hue, a circle in a two-dimensional subspace.

## Decided later

Whether a second label rate joins the final comparison, and whether SGTM gets the step with noisy retain labels, both wait for the first exploratory results.

## Notes for the write-up

Points for the report and the post when these results are published.

A latent concept needs a position rule
:   In the tests of both papers, as far as we recall them, the concept shows in the data that the mask is keyed to: a digit class, a chosen token, the language or topic of a document, the kind of episode. Check each against the paper before citing it. On our task the op never appears as a token, every token of a `difference` context also appears under the other ops, and the model infers the op from the examples. So no token or position marks the concept, and gradient routing needs a rule for where to mask. The masking scout found that a mask over the whole labelled context costs learning and makes the model fragile (E2), that a mask at the example answers works when an oracle picks them (E8), and that a focused mask finds them in most runs with no oracle, though its edit was selective in few (E12). The comparison should state this difference in setup, and mark the focused mask as our addition to the method.

## References

[fixed-labels](/docs/m2/fixed-labels/report.py)
:   Holding one label draw for the whole run still kept the anchor at every rate tried; a few runs ended with much less removal, by chance as far as we can tell.

[loss-rate](/docs/m2/loss-rate/report.py)
:   Over forty partial runs per recipe, `falloff` lost the anchor once and `step, soft τ` never; whether a run keeps it can be called from α at epochs 44 to 64.

[post-hoc-compare](/docs/m2/post-hoc-compare/report.py)
:   Linear erasers fitted after training on the controls, tuned per run, removed about as much of the op as the anchor and spilled on a few more runs.

[fitter-transfer](/docs/m2/fitter-transfer/report.py)
:   With settings chosen on other runs, the fitters transferred to a new run less well than the anchor.

[filtered-corpus](/docs/m2/filtered-corpus/report.py)
:   The reference model trained with no loss on `difference` contexts (sans-diff).

Cloud et al. 2024
:   [Gradient routing: masking gradients to localize computation in neural networks](https://arxiv.org/abs/2410.04332).

Shilov, Cloud et al. 2025
:   [Beyond data filtering: knowledge localization for capability removal in LLMs](https://arxiv.org/abs/2512.05648).
