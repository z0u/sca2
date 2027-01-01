# Sparse Concept Anchoring in transformers

Sparse Concept Anchoring (SCA) is a training-time method for concept control. A light geometric regularizer, driven by a small number of noisy labels, guides a chosen concept toward a known location in representation space. The geometry is shaped during training, so there is no need to reverse-engineer it afterwards: the concept lives where you put it, and the side effects of suppressing or ablating it can be bounded before running the intervention.

The first milestone (M1) established the method in autoencoders: [paper](https://arxiv.org/abs/2512.12469), [blog post](https://www.lesswrong.com/posts/sGskzx7LgsDkMLvcv/intervening-on-sparse-anchored-concepts), [code](https://github.com/z0u/ex-preppy). This site holds the experiment reports for the second milestone (M2), which asks: does SCA transfer to transformers? We train a small transformer to do vector math and anchor concepts in its residual stream. The vectors are colors, in a synthetic color-mixing task (`red + blue = purple`) where ground truth is unambiguous, so a negative result stays interpretable. The plan and deliverables are in the [project README](https://github.com/z0u/sca2).

![Milestone map: M1 (autoencoders) complete, M2 (transformers) in progress, M3 (language models) and M4 (LLM fine-tunes) planned. Within M2, D2.1 (anchor a concept) and D2.2 (operations and steering) are complete, D2.3 (asymmetric verification) is in progress, and D2.4 (publication) is under way.](./public/milestones.svg)

&nbsp;

<!-- toc -->

## Where to start

Each deliverable ends in an expository post, which tells the story and links the reports it draws on.

- D2.1: [Anchoring one concept in a transformer](https://www.lesswrong.com/posts/AeReJZqtWd8jCjKpX/anchoring-one-concept-in-a-transformer), with its figures in the [D2.1 figures](./m2/d2.1/report.py) page.
- D2.2: [Anchoring and removing an inferred concept in a transformer](https://www.lesswrong.com/posts/vHseiM5wgnJkD9gNw/anchoring-and-removing-an-inferred-concept-in-a-transformer), with its figures in the [D2.2 figures](./m2/d2.2/report.py) page. The [design doc](./m2/d2.2/design.md) has the recipe, the claims, and what comes next.


## Experiments

Each report is a literate script.[^lit] Each entry has searchable tags and a strip of the report's figures, in reading order.

[^lit]: A literate script is plain Python with Markdown prose between the cells. It reads durable results produced by a separately-run experiment. Reports are published automatically, with their figures served from a Hugging Face dataset; the infrastructure is [mi-ni](https://github.com/z0u/mi-ni).

<!-- These URLs are rewritten to point to the published notebooks, and the mini:figures markers become thumbnail strips (scripts/build_site.py) -->

## Iteration 0 (prep)

These experiments were preparation for the main work: exercising the infrastructure, testing the normalized transformer architecture, and tying off some loose ends from M1.

<details markdown="1"><summary>Reports</summary>

- [nGPT scaling](./ngpt-scaling/report.py)

    Width × depth sweep of our simplified nGPT to check that it stays well-behaved as it grows. Converged loss improves with width and is flat across depth, and no condition spikes or stalls. The architecture seems safe to build the color-mixing experiments on.

    <span class="tags">`ngpt` `scaling` `architecture` `infra`</span>

    <!-- mini:figures ./ngpt-scaling/report.py -->

- [Deleting _red_, now in JAX](./m1/ex-2.9.1/report.py)

    We ported the main M1 result from PyTorch to JAX: Anchor _red_ to one latent axis of a small autoencoder, then zero the axis and watch red disappear. The result reproduces, seed sensitivity and all, and our new infrastructure holds up.

    <span class="tags">`anchoring` `ablation` `jax-port` `seed-sensitivity`</span>

    <!-- mini:figures ./m1/ex-2.9.1/report.py -->

- [Fallback control](./m1/ex-2.9.2/report.py)

    We compared two remedies for ablation seed-sensitivity: **1.** optimal ablation, which picks a replacement constant after training, and **2.** fallback control, a decoder-only loss term that teaches the model what to output once the concept has been removed. Fallback control worked well. Neither remedy touches the other half of the variance, where anchoring itself fails.

    <span class="tags">`ablation` `fallback-control` `optimal-ablation` `seed-sensitivity`</span>

    <!-- mini:figures ./m1/ex-2.9.2/report.py -->

- [When anchoring fails](./m1/ex-2.9.3/report.py)

    Every failing run anchors first and then comes apart during the high learning-rate plateau. Halving the peak learning rate removes the failures.

    <span class="tags">`anchoring-failures` `training-dynamics` `learning-rate` `schedules`</span>

    <!-- mini:figures ./m1/ex-2.9.3/report.py -->

- [Closed-loop regularizer weights](./m1/ex-2.9.4/report.py)

    We replaced the timed regularizer anneal with a feedback controller, so that each weight climbs while its constraint is being violated and settles back once it is met. It kind of worked but not very well, and it adds complexity.

    <span class="tags">`feedback-controller` `regularizer-weights` `schedules`</span>

    <!-- mini:figures ./m1/ex-2.9.4/report.py -->

</details>

## D2.1: anchoring in a transformer

D2.1 asked whether SCA works in a transformer at all. We designed a task where a small transformer learns the geometry of color on its own, then anchored _red_ to a chosen direction in its residual stream. With a repulsive term, a schedule for it, and a pull that finds the red operand by itself, _red_ landed where we put it, graded by how red each color is, at no measurable cost to the task. The post is [Anchoring one concept in a transformer](https://www.lesswrong.com/posts/AeReJZqtWd8jCjKpX/anchoring-one-concept-in-a-transformer).

<details markdown="1"><summary>Reports</summary>

- [Un-anchored color-mixing transformer](./m2/ex-2.1.1/report.py)

    A small transformer learns a character-level language of color-mixing equations, solving the forms it saw in training and unseen hex pairs. Color turns out to be linearly decodable from its residual stream, with each seed putting _redness_ in a different place. Held-out _named_ pairs sit at zero accuracy.

    <span class="tags">`char-tokens` `hex-colors` `color-names` `linear-probes` `generalization`</span>

    <!-- mini:figures ./m2/ex-2.1.1/report.py -->

- [Making composition necessary](./m2/ex-2.1.2/report.py)

    The previous model never answered a held-out _named_ pair, so we changed the grammar to make composition the only route: reverse alias lines, and named equations whose mix falls off the palette. The model picks up both new skills and still won't chain them within one forward pass, leaving held-out named accuracy at zero.

    <span class="tags">`char-tokens` `hex-colors` `color-names` `composition` `grammar-design`</span>

    <!-- mini:figures ./m2/ex-2.1.2/report.py -->

- [Named colors only](./m2/ex-2.1.3/report.py)

    No hex codes, just one opaque token per color and nothing in the text to say that colors are values at all. The model infers the geometry from co-occurrence alone: its embeddings hold the RGB cube as a linear subspace, it computes mixes in value space just before answering, and its held-out guesses land on or beside the right color.

    <span class="tags">`word-tokens` `named-colors` `embedding-geometry` `vocab-size`</span>

    <!-- mini:figures ./m2/ex-2.1.3/report.py -->

- [Spelling the names](./m2/ex-2.1.4/report.py)

    Does geometry inference need one token per concept? Not at 216 colors. We test the same equations but with every color spelled as an opaque four-letter name. There's a small drop in held-out accuracy, but the value subspace survives. Reading names takes most of the network's depth, leaving one layer for the mix to live in. The 27-color grid is too coarse.

    <span class="tags">`char-tokens` `spelled-names` `embedding-geometry` `depth`</span>

    <!-- mini:figures ./m2/ex-2.1.4/report.py -->

- [Disjoint vocabularies and more named colors](./m2/ex-2.1.5/report.py)

    Names and hex codes. Both sublanguages train, and each builds its own linear color geometry. But the two geometries resist being combined, even under pressure from a narrow residual stream. Keeping them apart apparently costs less than merging them would.

    <span class="tags">`char-tokens` `hex-colors` `long-color-names` `disjoint-vocabularies` `embedding-geometry`</span>

    <!-- mini:figures ./m2/ex-2.1.5/report.py -->

- [Anchoring _red_ in a transformer](./m2/ex-2.1.6/report.py)

    Our first anchored transformer, with a single attractive term. The anchor moved the activations to the chosen direction, and cost the task nothing measurable. But it moved the whole color cube, rather than _red_ in particular.

    <span class="tags">`word-tokens` `anchoring` `selectivity`</span>

    <!-- mini:figures ./m2/ex-2.1.6/report.py -->

- [A repulsive term and a narrower pull](./m2/ex-2.1.7/report.py)

    We tested two mechanisms to improve anchor selectivity: **1.** Apply the anchor term only to operand 1 (no other tokens), and **2.** Add a repulsive term to clear the target subspace. Both work, but 1. worked better, and their effects stack somewhat.

    <span class="tags">`word-tokens` `anchoring` `repulsion` `selectivity`</span>

    <!-- mini:figures ./m2/ex-2.1.7/report.py -->

- [Repulsion tuning](./m2/ex-2.1.8/report.py)

    We tested anti-subspace schedules (trailing timing and strength) to find an operating point that contains the cube-wide drift without reducing selectivity. Holding the repulsion high for longer contains the drift and keeps the margin, which nothing before this did. It's unclear if the response is well-graded.

    <span class="tags">`word-tokens` `anchoring` `repulsion` `schedules` `grading`</span>

    <!-- mini:figures ./m2/ex-2.1.8/report.py -->

- [Softmin sequence pooling](./m2/ex-2.1.9/report.py)

    Anchoring on the first operand alone worked best so far, but in natural language we won't know which tokens hold the concept. So we let the pull choose its own position, by pooling over the line with a soft minimum. It finds the first operand unaided and the anchor stays healthy, though only the softest pooling stays graded in every run.

    <span class="tags">`word-tokens` `anchoring` `pooling` `mellowmax` `grading`</span>

    <!-- mini:figures ./m2/ex-2.1.9/report.py -->

- [A label that doesn't point](./m2/ex-2.1.10/report.py)

    In ex-2.1.9 the label still only marked the first operand, so the label itself said where the concept was. Here a line is labelled when either operand is red, and the pull has to find the red one line by line. It does, and the anchor is about as selective as when we told it the position.

    <span class="tags">`word-tokens` `anchoring` `pooling` `weak-labels` `selectivity`</span>

    <!-- mini:figures ./m2/ex-2.1.10/report.py -->

- [Ablations and a survey for the D2.1 operating point](./m2/ex-2.1.11/report.py)

    A survey. The schedules and weights in the recipe were inherited piece by piece and never tuned together, so we tried removing each one, then searched over what was left. The anchor schedule and half the training could go, but the schedule for the repulsive term could not. The search found a wide region of good settings and proposed a stronger anchor at its edge.

    <span class="tags">`word-tokens` `anchoring` `ablation-study` `sobol-search` `schedules`</span>

    <!-- mini:figures ./m2/ex-2.1.11/report.py -->

- [Fitted channel probes over the anchored checkpoints](./m2/ex-2.1.12/report.py)

    We fitted linear probes to read each operand's color at every depth and position of the D2.1 models. Anchoring costs no color readability that we can measure. The probes also explain an odd pattern in the D2.1 figures, where positions before the second operand seemed to respond to its color: it comes from which test equations we used, not from the model.

    <span class="tags">`word-tokens` `linear-probes` `checkpoints` `decodability`</span>

    <!-- mini:figures ./m2/ex-2.1.12/report.py -->

- [D2.1 figures for the anchoring post](./m2/d2.1/report.py)

    Figures for the LessWrong post on D2.1, drawn from the published results above: the anchoring recipe built up one piece at a time, and where in the model the response sits.

    <span class="tags">`figures` `grading-clouds` `blog-post`</span>

    <!-- mini:figures ./m2/d2.1/report.py -->

</details>

## D2.2: anchoring an operation

D2.2 anchors an operation rather than a color. Since the [pivot](./m2/d2.2/pivot.md), the model infers which op a context uses from a few solved examples, so the op has no word of its own, like the abstract concepts we care about in language models. On the recipe of record the anchor held on every run at fresh seeds, at little cost to the task. Zeroing the anchored axis removed a median of 89% of `difference`, more where a context needed it more, and the other ops barely moved. It turns out the anchor finds the evidence for the op at the example answers, rather than the op itself, and a later block reads that evidence to answer the query. Linear erasers fitted after training on models without the anchor, and tuned per run, remove about as much about as cleanly; but with settings chosen on other runs, they carry over less well than the anchor, which did better with a single configuration over many seeds. The post is [Anchoring and removing an inferred concept in a transformer](https://www.lesswrong.com/posts/vHseiM5wgnJkD9gNw/anchoring-and-removing-an-inferred-concept-in-a-transformer), and the [design doc](./m2/d2.2/design.md) has the recipe, the claims, and what comes next. The plans are in the [post-hoc comparison](./m2/d2.2/post-hoc-comparison.md) and [post outline](./m2/d2.2/post-outline.md) pages.

The reports the D2.2 post draws on most:

- [Directions found after training, beside the anchor](./m2/post-hoc-compare/report.py): the preregistered comparison with the linear erasers.
- [Fitters that edit every slice, with settings chosen on other runs](./m2/fitter-transfer/report.py): whether the erasers carry over to a new run.
- [A model trained without `difference`](./m2/filtered-corpus/report.py): the reference model that never learns the op.
- [What the edit changes at every position](./m2/edit-by-role/report.py): where in the context the edit acts.
- [Why editing block 1 alone removes the op](./m2/block1-edit/report.py): which blocks write the evidence for the op, and which read it.
- [What the edit misses in the low runs](./m2/low-runs/report.py): the evidence the model also keeps off the anchored axis.
- [Fixed confirmation](./m2/fixed-confirm/report.py): the recipe of record, confirmed at eight fresh seeds.

### Removing *red*

D2.1 anchored *red* but never removed it, so D2.2 began by removing it. Projecting out the anchor direction took *red* out, and took out more where the line was redder, at a small cost to lines with no red. Of the edits we tried, the plain projection stayed the best choice.

<details markdown="1"><summary>Reports</summary>

- [Suppressing _red_ in the anchored transformer](./m2/ex-2.2.1/report.py)

    Our first intervention on an anchored transformer: remove the anchor direction from the D2.1 models. _Red_ goes, more so the redder the line, and the damage stays within the bound the geometry sets in advance. A little of the cost lands on lines with no red, through the `+` and `=` tokens.

    <span class="tags">`word-tokens` `intervention` `suppression` `checkpoints` `eval-contract`</span>

    <!-- mini:figures ./m2/ex-2.2.1/report.py -->

- [A designed response to suppressing _red_](./m2/ex-2.2.2/report.py)

    We tried the fallback training from M1 on the transformer: a term that teaches the model to answer as though _red_ were _mid-gray_ once _red_ is removed. Every seed gives that answer under the edit it was trained with, though it carries over only partly to the plain projection. That edit also hurt lines with no red, in every anchored model, with or without the new term.

    <span class="tags">`word-tokens` `intervention` `fallback` `training` `eval-contract`</span>

    <!-- mini:figures ./m2/ex-2.2.2/report.py -->

- [A survey of the intervention operator on the stored ex-2.2.3 checkpoints](./m2/ex-2.2.8/report.py)

    A survey of edits on stored models, with no training. Projecting out the anchor direction everywhere was already selective enough. A threshold that spares weakly aligned states removed less _red_, and was no more selective that we could measure.

    <span class="tags">`survey` `intervention` `eval-contract`</span>

    <!-- mini:figures ./m2/ex-2.2.8/report.py -->

- [How far the answer moves: an RGB-distance readout beside expected exact match](./m2/answer-distance/report.py)

    Exact match gives no partial credit, so we re-scored stored models by how far the answer moves on the color grid. Answers that lose _red_ move between half and three quarters of the way to a random guess, and lines with no red barely move. The distance also varies much less between seeds.

    <span class="tags">`reanalysis` `probes` `methodology` `intervention`</span>

    <!-- mini:figures ./m2/answer-distance/report.py -->

</details>

### A richer grammar for *red*

Before we could anchor an op, the grammar needed more than one, so it grew from one op to eleven. We anchored *red* again at each step, and the recipe held. Removal was clean on every op but one, where the model kept about a quarter of the answers that needed red.

<details markdown="1"><summary>Reports</summary>

- [The multi-op grammar, with _red_ anchored again](./m2/ex-2.2.3/report.py)

    The grammar grows to six ops (`mix`, `add`, `screen`, `multiply`, `lighten`, and `darken`), and we check the D2.1 recipe on it. The stronger anchor from the ex-2.1.11 survey put the anchor direction on the `=` and op-word tokens, so removing it broke lines with no red, and we stayed with the D2.1 recipe.

    <span class="tags">`word-tokens` `multi-op` `regression` `survey-handoff`</span>

    <!-- mini:figures ./m2/ex-2.2.3/report.py -->

- [A scouting round before the anchored-op experiments](./m2/ex-2.2.4/report.py)

    A scouting pass over candidate ops, with no training. Ops that act on hue, saturation, or value spread their answers through the color cube, and they are the first where the order of the operands matters. We proposed adding six new ops and dropping `add`.

    <span class="tags">`scouting` `multi-op` `grammar`</span>

    <!-- mini:figures ./m2/ex-2.2.4/report.py -->

- [A pilot of stochastic rounding](./m2/ex-2.2.5/report.py)

    A pilot of rounding answers at random, in proportion to where they fall between grid levels. The model learns the coin flip itself, so no model can match every rounded answer, and we score the probability it puts on the right answer instead. Anchoring is unaffected.

    <span class="tags">`pilot` `multi-op` `grammar` `eval-contract`</span>

    <!-- mini:figures ./m2/ex-2.2.5/report.py -->

- [A pilot of the whole-span labeller](./m2/ex-2.2.6/report.py)

    A pilot of a label that pulls the whole line rather than just the operands. Some of the pull moves onto the answer at no cost, but removing the anchor still leaves those answers as they were, because the model has already decided the answer one position earlier.

    <span class="tags">`pilot` `multi-op` `anchoring`</span>

    <!-- mini:figures ./m2/ex-2.2.6/report.py -->

- [A pilot of the syntax embeddings](./m2/ex-2.2.7/report.py)

    Removal costs something on lines with no red because the `=` and op-word tokens pick up part of the anchor direction. This pilot asks why. The output side of the shared token table puts it there. Giving the model a separate output table moves it off those tokens at no cost to the task.

    <span class="tags">`pilot` `multi-op` `anchoring` `selectivity`</span>

    <!-- mini:figures ./m2/ex-2.2.7/report.py -->

- [The grammar handover](./m2/ex-2.2.9/report.py)

    The changes from the scouting round and the pilots, together: eleven ops, random rounding, the whole-line label, and a separate output table. _Red_ still lands and the task is unhurt. Removal was clean on eight of the eleven ops but fell short on three that take only the hue, saturation, or value of one operand, so we didn't adopt the combined setup as it stood.

    <span class="tags">`prereg` `multi-op` `anchoring` `selectivity`</span>

    <!-- mini:figures ./m2/ex-2.2.9/report.py -->

- [Three reads before the handover re-run](./m2/ex-2.2.10/report.py)

    The removal misses came from how we chose the lines to score: removal acts on _red_ like a change of hue, and the lines that missed needed only its saturation or brightness. We proposed choosing the scored lines by hue instead.

    <span class="tags">`scouting` `multi-op` `intervention` `anchoring`</span>

    <!-- mini:figures ./m2/ex-2.2.10/report.py -->

- [The handover re-run](./m2/ex-2.2.11/report.py)

    Ex-2.2.9 again at fresh seeds, with the scored lines chosen by hue. _Red_ lands, stays through training, and comes out cleanly on ten of the eleven ops. On `hue-hsv` the model keeps about a quarter of the answers that needed red, so we still didn't adopt the setup as it stood.

    <span class="tags">`prereg` `multi-op` `anchoring` `selectivity`</span>

    <!-- mini:figures ./m2/ex-2.2.11/report.py -->

- [What the stream holds on `hue-hsv`, and a small recipe sweep](./m2/ex-2.2.12/report.py)

    On `hue-hsv`, the answers that survive removal come from reds that lean neither toward orange nor toward pink, and the model rebuilds them inside its blocks after the edit. None of the changes to the recipe in a small sweep removed more.

    <span class="tags">`scouting` `multi-op` `anchoring` `selectivity`</span>

    <!-- mini:figures ./m2/ex-2.2.12/report.py -->

- [Does a heavier anchor make the leftover predictable?](./m2/ex-2.2.13/report.py)

    Does a heavier anchor make the leftover on `hue-hsv` the same size every time, so we could measure it once and subtract it? It doesn't: across a wide range, the anchor weight hardly changes anything. Anchoring _red_ to a plane instead of a single direction made the leftover a little smaller, but not by enough to justify the extra room, so the leftover stays a known side effect.

    <span class="tags">`anchoring` `selectivity` `multi-op` `methodology`</span>

    <!-- mini:figures ./m2/ex-2.2.13/report.py -->

- [Geometry under anchoring: a whole-geometry read over the stored runs](./m2/geometry-rsa/report.py)

    A re-analysis of stored models from three experiments, comparing how anchored and un-anchored models arrange their colors. Past the first block, anchored models arrange them differently from the controls, and more alike from seed to seed. A light anchor mostly adds a direction, while a heavier or longer one moves the deeper geometry away from the RGB cube.

    <span class="tags">`scouting` `anchoring` `geometry` `representations`</span>

    <!-- mini:figures ./m2/geometry-rsa/report.py -->

- [Where the op1 lean sits: a reanalysis of ex-2.2.11's stored runs](./m2/op1-lean/report.py)

    A re-analysis of why the first operand leans a little toward the anchor direction. With its own output table, the model uses that direction to predict that an op word or `=` comes next, and that accounts for more than half of the lean. The whole-line label adds a little at most.

    <span class="tags">`scouting` `anchoring` `containment` `readout`</span>

    <!-- mini:figures ./m2/op1-lean/report.py -->

</details>

### Anchoring an op word, and the pivot

Ex-2.2.14 anchored the op `difference`, and it landed, but almost entirely on the *word* `difference`, so removing it would be hard to tell apart from deleting the word. The concepts we care about in language models mostly have no word of their own, so we took the op words out: each line now shows a few solved examples and a query, and the model has to infer the op.

<details markdown="1"><summary>Reports</summary>

- [Anchoring an operation](./m2/ex-2.2.14/report.py)

    Our first anchored operation: `difference` in place of _red_. It lands more firmly than _red_ did and costs the task nothing, and every other op anchors the same way. But nearly all of it sits on the word `difference` itself, and little reaches the positions where the op is used.

    <span class="tags">`anchoring` `operation` `smoke-test` `preregistration`</span>

    <!-- mini:figures ./m2/ex-2.2.14/report.py -->

- [Lines cut short by the training window](./m2/ex-2.2.15/report.py)

    Training windows cut lines at their edges, and the anchor asked the visible part of a cut line to carry the whole label, even when it couldn't see the op word. Those cut lines are why the first operand leans toward the anchor, and skipping them removes the lean, so later experiments pull whole lines only.

    <span class="tags">`scouting` `anchoring` `labelling` `preregistration`</span>

    <!-- mini:figures ./m2/ex-2.2.15/report.py -->

- [D2.2 pivot: an operation the model has to infer](./m2/d2.2/pivot.md)

    Adopted after ex-2.2.14. Since the anchor went to the op word, D2.2 now anchors an op the model infers from solved examples, and no token in the line names the op. That is closer to what M3 needs. Covers the new grammar, what could go wrong with it, and what it changes in the plan for D2.3.

</details>

### Teaching the in-context task

Once the op had no word, the first question was whether an un-anchored model could learn the task at all. At first it got a little under halfway from guessing to the best possible score. Changes to training and a smaller set of ops brought it to about nine tenths of the way.

<details markdown="1"><summary>Reports</summary>

- [The in-context grammar pilot](./m2/ex-2.2.16/report.py)

    The first experiment on the new grammar, where the model infers the op from a few solved examples. Every control got a little under halfway from guessing to the best possible score, so the pilot stopped before anything was anchored.

    <span class="tags">`pilot` `in-context` `anchoring` `labelling` `preregistration`</span>

    <!-- mini:figures ./m2/ex-2.2.16/report.py -->

- [The center control plateau](./m2/ex-2.2.17/report.py)

    More training steps, a lower learning rate, and a mask that stops each line attending to earlier ones took the control most of the way to its target, and then it leveled off. It does as well as an ideal predictor where the examples leave the op uncertain, and falls short where they settle it.

    <span class="tags">`scouting` `in-context` `training`</span>

    <!-- mini:figures ./m2/ex-2.2.17/report.py -->

- [Dropping ops with similar answers](./m2/ex-2.2.18/report.py)

    Dropping four ops whose answers often coincide with another op raised the best possible score, and the model came closer to it than any run before. Most of the gain came from dropping ops that round at random.

    <span class="tags">`scouting` `in-context` `training`</span>

    <!-- mini:figures ./m2/ex-2.2.18/report.py -->

- [Training length and seeds for the seven-op set](./m2/ex-2.2.19/report.py)

    Half the training length keeps most of the skill of the full recipe, a little short of what we asked for. A [follow-up](./m2/ex-2.2.19/calibration.py) finds the model overconfident where the examples fit several ops.

    <span class="tags">`in-context` `training`</span>

    <!-- mini:figures ./m2/ex-2.2.19/report.py -->

- [A high-rate head start before the recipe schedule](./m2/ex-2.2.20/report.py)

    A short burst at a higher learning rate before the usual schedule kept no more of the skill than the plain run, so the plain schedule stays.

    <span class="tags">`in-context` `training`</span>

    <!-- mini:figures ./m2/ex-2.2.20/report.py -->

</details>

### Anchoring and removing the inferred op

With the control near its best, we anchored `difference` on the new grammar. The anchor settles on the example answers, where the context shows the most about the op. Removing the anchor direction everywhere takes `difference` out gradually. At first the edit spilled onto the other ops on most fully trained runs. The spill came from a stand-in for the op in the color embedding table, where there is no context yet to infer it from. With the pull kept off the first two slices and the anti-subspace weight held high there, the edit removes `difference` and leaves the other ops within the criterion on every fresh seed. That recipe, `falloff`, was the recipe of record until late October.

<details markdown="1"><summary>Reports</summary>

- [The in-context grammar pilot, on the reworked recipe](./m2/ex-2.2.21/report.py)

    We anchored `difference` on the reworked recipe. The anchor sits on the example answers, and hardly at all where the query answer is predicted. With the pull capped, so that it stops once a state is close to the anchor direction, an edit at every position takes `difference` out gradually and leaves the other ops as they were.

    <span class="tags">`pilot` `in-context` `anchoring` `labelling` `intervention`</span>

    <!-- mini:figures ./m2/ex-2.2.21/report.py -->

- [Localized by depth, various pull caps, and contexts of varying length](./m2/ex-2.2.22/report.py)

    A scout of three changes to the capped recipe: keeping the pull off some depths, other caps, and contexts with varying numbers of examples. None improved it. Keeping the pull off some depths made the edit spill onto other ops, the cap made no steady difference, and varying the number of examples cost a little skill. Pooled over contexts, the edited model answers about as an ideal predictor without `difference` would, though context by context it gets less than half of the way there.

    <span class="tags">`scout` `in-context` `anchoring` `intervention`</span>

    <!-- mini:figures ./m2/ex-2.2.22/report.py -->

- [The slow seeds, trained for longer](./m2/ex-2.2.23/report.py)

    A scout of the runs that miss the second rise in task skill. At 200 epochs a few anchored runs missed it, and at 400 every run made it and ended alike. The edit spills onto other ops on nearly every run that learned the HSV ops, and on none of the half-trained runs, so the clean edits of earlier experiments came mostly from half-trained runs. Training keeps every run, at 400 epochs.

    <span class="tags">`scout` `in-context` `anchoring` `intervention`</span>

    <!-- mini:figures ./m2/ex-2.2.23/report.py -->

- [What the anchor follows at the example answers](./m2/example-evidence/report.py)

    A re-analysis of the stored ex-2.2.22 runs, asking why the anchor sat higher at earlier example answers for the same posterior. At an example answer, the anchor follows the posterior given that example alone, and the earlier examples barely count. So the rise of the anchor with the posterior comes from each example that fits, and it doesn't yet show the anchor holding an inferred op.

    <span class="tags">`reanalysis` `in-context` `anchoring`</span>

    <!-- mini:figures ./m2/example-evidence/report.py -->

- [Where the spill of the edit comes from](./m2/spill-by-position/report.py)

    A re-analysis of the ex-2.2.23 checkpoints, editing one set of positions at a time. On most runs the edit removes `difference` and spills onto other ops at the same positions, the example answers, so no set of positions gives the removal without the spill; the other positions add spill of their own. Most anchored runs also latch one syntax embedding onto e₁, and where that token is the separator it carries most of the spill.

    <span class="tags">`reanalysis` `in-context` `anchoring` `intervention`</span>

    <!-- mini:figures ./m2/spill-by-position/report.py -->

- [The pool temperature and anchor weight, without the embedding](./m2/tau-lambda-sweep/report.py)

    A sweep of the pool temperature τ and the anchor weight λ_a on the pull that leaves out the embedding slice, one seed per trial, with smooth fits over the plane. Leaving out the embedding keeps the latch off the syntax embeddings over most of the plane, but the edit still spills about as much as on the every-slice runs without a latch, and more as the pool softens. Removal depends on τ through a sharp edge, the weight hardly matters, and the least spill sits near that edge.

    <span class="tags">`sweep` `in-context` `anchoring` `intervention`</span>

    <!-- mini:figures ./m2/tau-lambda-sweep/report.py -->

- [Where the lean comes from](./m2/embedding-lean/report.py)

    A re-analysis of the ex-2.2.23 checkpoints and the no-emb trials of the τ × λ_a sweep, asking what the edit removes on the runs with no latch. Every anchored run loads lightness onto e₁ in the color embedding table, a stand-in for `difference` at the slices where nothing contextual exists, and the edit at those slices removes it from every op. Editing only blocks 2 to 4 removes `difference` with almost no spill. The anti-subspace term is far too weak per embedding to hold the table off, and λ_a scales both terms together.

    <span class="tags">`reanalysis` `in-context` `anchoring` `intervention`</span>

    <!-- mini:figures ./m2/embedding-lean/report.py -->

- [What the anchor follows at the `=` tokens](./m2/equals-evidence/report.py)

    A re-analysis of the ex-2.2.23 checkpoints and the τ × λ_a sweep, reading the anchor at every `=`, where the model has to infer the op from the examples before it. On the recipe the anchor is nearly absent there. A softer pool puts it on the `=` tokens, where it sums the examples that fit `difference`, each by how well it fits, and takes no notice of the ones that do not, which the posterior would. Part of what it puts there is the same on every op.

    <span class="tags">`reanalysis` `in-context` `anchoring`</span>

    <!-- mini:figures ./m2/equals-evidence/report.py -->

- [Pulling the deeper blocks only](./m2/late-pull/report.py)

    Twelve runs with the pull on blocks 2 to 4 only and the anti-subspace term on every slice. The color embedding table leaned about a quarter as far as on the recipe, and the edit spilled less. Block 1, which nothing pulls, came to hold part of the concept and most of the remaining spill. Holding the anti-subspace weight high late in training, in place of annealing it, kept the table and block 1 nearly off e₁ and brought every run within the selectivity criterion, though removal fell somewhat.

    <span class="tags">`scout` `in-context` `anchoring` `intervention`</span>

    <!-- mini:figures ./m2/late-pull/report.py -->

- [Setting the terms by slice](./m2/slice-terms/report.py)

    Holding the anti-subspace weight high on the embedding and block 1 only, and low on the pulled blocks, kept most of the selectivity of a high hold everywhere and gave back the removal it cost. Pooling the pull over slices as well as positions settled it on the last block on most seeds, but on one seed it settled on the query answer, a position the prediction does not use, and there the op could not be removed.

    <span class="tags">`scout` `in-context` `anchoring` `intervention`</span>

    <!-- mini:figures ./m2/slice-terms/report.py -->

- [The split anti weight at fresh seeds](./m2/split-anti-seeds/report.py)

    The candidate recipes from the slice-terms experiment, at eight fresh seeds. Holding the anti-subspace weight high on the first slices only kept the op removable and the edit selective, and a weight that falls off linearly with depth did as well, within the criterion on every seed. Holding it at one level on every slice lost the anchor on one seed in each arm. The linear falloff is now the recipe of record, though it missed the task gate on one op at one seed.

    <span class="tags">`preregistration` `in-context` `anchoring` `intervention`</span>

    <!-- mini:figures ./m2/split-anti-seeds/report.py -->

</details>

### What the edit does, and how we measure it

With `falloff` in hand, we looked at what the edit does beyond removal and spill, and at the baseline the edit is measured against. The edit stays within the bound the geometry sets, and lands about half of the way to the target null. The anchor does not rely on e₁ being a coordinate axis, but the comparison with the control did, so the baseline is now the median over the other axes of the run.

<details markdown="1"><summary>Reports</summary>

- [What the edit does on the recipe of record](./m2/edit-effects/report.py)

    A re-analysis of the stored `falloff` runs. The edit turns the states of the other ops no further than the clean geometry allows, and the loss on each `difference` context follows how much it needed the op. The edited answers go to the other ops in about the right overall proportions, but context by context they weigh them differently from the target null, and that is most of the distance left.

    <span class="tags">`reanalysis` `in-context` `intervention` `grading`</span>

    <!-- mini:figures ./m2/edit-effects/report.py -->

- [Anchoring on an axis the optimizer does not favor](./m2/rotated-basis/report.py)

    Adam makes the coordinate axes of the residual stream special, and e₁ is one of them. With the basis of the optimizer rotated, so that e₁ is an ordinary direction, the anchor held and the edit removed and spilled as before. Only the comparison with the control suffered, where e₁ happened to overlap the syntax direction of the control.

    <span class="tags">`scout` `in-context` `anchoring` `methodology`</span>

    <!-- mini:figures ./m2/rotated-basis/report.py -->

- [Optimizers with no privileged basis](./m2/optimizer-scout/report.py)

    The control under three optimizers that treat every direction alike. The coordinate axes became ordinary directions, but the stream was no more even for it: the syntax tokens still get a direction of their own. Muon learned the task as well as Adam once its learning rate was raised.

    <span class="tags">`scout` `in-context` `training`</span>

    <!-- mini:figures ./m2/optimizer-scout/report.py -->

- [A baseline from the quiet axes](./m2/reference-baseline/report.py)

    Removal and spill had been measured net of the same edit on the control, so they depended on where e₁ sat in the control. A re-analysis against the median drop over edits along the other coordinate axes of the run itself. The numbers barely move, and the short seeds of the rotated-basis runs come back beside the rest, so this median is now the baseline.

    <span class="tags">`reanalysis` `in-context` `intervention` `methodology`</span>

    <!-- mini:figures ./m2/reference-baseline/report.py -->

- [Why editing block 1 alone removes the op](./m2/block1-edit/report.py)

    A re-analysis of the stored `falloff` and `τ_ℓ fixed` runs, following the alignment through the model one sub-step at a time. Block 1 is the first block that can judge an example against its operands, and on both recipes it writes about half of the evidence for the op onto e₁, whether or not it is pulled; the later blocks mostly add to what arrives. One later block reads the example answers from the query `=`, usually block 3, so an edit removes the op when it sits between block 1 and that reader. That accounts for the seeds where the edit at blocks 2 to 4 fell short.

    <span class="tags">`reanalysis` `in-context` `anchoring` `intervention`</span>

    <!-- mini:figures ./m2/block1-edit/report.py -->

- [Does the edit miss the mid-block state?](./m2/mid-block-edit/report.py)

    Inside each block the MLP reads what the attention just wrote, before any edit between blocks acts. A re-analysis of the stored `τ_ℓ fixed` runs with the e₁ edit at those mid-block states too. It removes a little less of the op and spills on half the runs, since the mid-block state has e₁ on every op, so the edit between blocks stays.

    <span class="tags">`reanalysis` `in-context` `intervention`</span>

    <!-- mini:figures ./m2/mid-block-edit/report.py -->

</details>

### A recipe that keeps the anchor on every run

`falloff` lost the anchor on about one run in forty, and its close variants on more. A pull pooled over blocks 1 to 3, with a temperature that starts soft, kept the anchor on every run but spilled more. Sharpening the pool over slices took the spill away, and that recipe, `τ_ℓ fixed`, kept the anchor on every run at fresh seeds and is now the recipe of record.

<details markdown="1" open="true"><summary>Reports</summary>

- [An anchor weight that ramps with depth](./m2/anchor-ramp/report.py)

    A pull weight that rises in a straight line with depth, in place of the step at slice 2, to mirror the falloff of the anti weight. With the slice-4 weight of the step, the ramps lost the anchor on two or three of eight seeds, where the step lost none. Scaled up to the total of the step, the ramp from the embedding kept it on every seed but spilled a little more. The losses split off during the pull warm-up and followed how little pull the earlier slices got, so the step stays.

    <span class="tags">`scout` `in-context` `anchoring` `intervention`</span>

    <!-- mini:figures ./m2/anchor-ramp/report.py -->

- [A soft pool while the anchor settles](./m2/soft-pool/report.py)

    A pooling temperature that starts soft and sharpens over the pull warm-up, crossed with a pull on slices 1 to 3 only. Every arm with the soft start kept the anchor on every seed, but each spilled more than its twin at the fixed temperature, perhaps because the other ops come partway onto e₁ while the pool is soft. The ramp at the fixed temperature lost the anchor on one seed in a new way: the alignment came back late, and the removal did not. The step and the fixed temperature stay.

    <span class="tags">`scout` `in-context` `anchoring` `intervention` `schedules`</span>

    <!-- mini:figures ./m2/soft-pool/report.py -->

- [How often the anchor is lost](./m2/loss-rate/report.py)

    32 new seeds each of `falloff` and `step, soft τ`, stopped early and called from how far the example answers had come onto e₁. `falloff` lost the anchor on one seed of 40, and `step, soft τ` on none.

    <span class="tags">`scout` `in-context` `anchoring` `seed-sensitivity`</span>

    <!-- mini:figures ./m2/loss-rate/report.py -->

- [When the spill appears](./m2/spill-timing/report.py)

    The edit applied every four epochs along training of the pool over blocks 1 to 3, to see when its spill appears. On most of the runs that end over the criterion it appears early, while the pool sharpens; on one it appears late, on an op that run learned late.

    <span class="tags">`scout` `in-context` `intervention` `training-dynamics`</span>

    <!-- mini:figures ./m2/spill-timing/report.py -->

- [Three recipes side by side](./m2/recipe-compare/report.py)

    A re-analysis of the stored runs of `falloff`, `step, soft τ` and `pool 1–3, soft τ` at the same eight seeds, under the median baseline of the D2.2 design. The soft start on the step stays close to `falloff` on every measurement. The pool over slices 1 to 3 removes about as much and costs the task least, and the evidence for the op peaks at slice 3 on every seed, but its edit spills over the criterion on two seeds. That spill enters with the edit at block 1, the one slice the pool pulls and the step leaves alone.

    <span class="tags">`reanalysis` `in-context` `anchoring` `intervention`</span>

    <!-- mini:figures ./m2/recipe-compare/report.py -->

- [Soft pool scout](./m2/soft-pool-scout/report.py)

    Sixteen schedules of the pool over blocks 1 to 3, screened at epoch 64. The final temperature of the pool over slices decided the early spill, and at 0.1 no run spilled early. Holding that temperature at 0.1 from the start, finished to 400 epochs, kept every anchor and removed a little more than `falloff`.

    <span class="tags">`scout` `in-context` `anchoring` `schedules`</span>

    <!-- mini:figures ./m2/soft-pool-scout/report.py -->

- [Late spill scout](./m2/late-spill-scout/report.py)

    On the candidate from the soft pool scout, the spill that rises late in training follows the anneal of the anti-subspace weight. Holding that weight high keeps the spill off but costs removal, and sharpening the slice temperature late lowers it at no cost we could see.

    <span class="tags">`scout` `in-context` `intervention` `schedules`</span>

    <!-- mini:figures ./m2/late-spill-scout/report.py -->

- [Anneal confirmation](./m2/anneal-confirm/report.py)

    The pool with its slice temperature annealing slowly from 0.1 to 0.025, at fresh seeds. It kept the anchor on all eight runs and all forty of an early count, and stayed within the criteria, with one run at the spill line.

    <span class="tags">`in-context` `anchoring` `intervention` `seed-sensitivity`</span>

    <!-- mini:figures ./m2/anneal-confirm/report.py -->

- [Fixed confirmation](./m2/fixed-confirm/report.py)

    The pool with its slice temperature held at 0.1, paired seed by seed with the anneal. It kept the anchor on every run, removed about as much, and had no late spill. Seeds that did well under one recipe sometimes did poorly under the other, and parted early, so much of the variation between runs seems to come from how sensitive a run is to small changes. Adopted as the recipe of record.

    <span class="tags">`in-context` `anchoring` `intervention` `seed-sensitivity`</span>

    <!-- mini:figures ./m2/fixed-confirm/report.py -->

</details>

### The recipe of record, scored for the post

With `τ_ℓ fixed` adopted, we gave it the full set of measurements, a reference model trained without the op, and a few checks on its settings. The edit does on `τ_ℓ fixed` what it did on `falloff`, and changes the loss almost exclusively at the answers of `difference` contexts. A model that never learned `difference` lands only a little closer to the target null than the edited model. Holding one label draw for the whole run leaves a few runs low, by chance as far as we can tell. The depth falloff of the anti weight stays, and the end anneal was dropped.

<details markdown="1" open="true"><summary>Reports</summary>

- [An absolute tolerance for the write](./m2/write-floor/report.py)

    The write tolerance of ex-2.2.1 is a ratio (a relative tolerance), so where the clean bound is a fraction of a degree a tiny turn counts as over. A re-analysis of four recipes finds an absolute tolerance in how much the bound varies between runs, about a degree. With both, the sites at symbols and separators drop out, and what stays are the operands at the first slice, on a run or so of the recipe of record and on every run of `pool 1–3, soft τ`.

    <span class="tags">`reanalysis` `intervention` `measurement`</span>

    <!-- mini:figures ./m2/write-floor/report.py -->

- [What the edit does on τ_ℓ fixed](./m2/fixed-effects/report.py)

    A re-analysis of the fixed confirmation's runs. The fixed confirmation scored `τ_ℓ fixed` on the full edit alone, and edit-effects scored the earlier recipe; this report gives `τ_ℓ fixed` the scoring of edit-effects, and adds removal by dose and the confusion matrices. Every measure comes out about as on `falloff`. The clean bound at slice 3 is wider, set by a small tail rich in near misses for `difference`, which fits the account of block 1 in block1-edit. For where the edited answers land, it draws on the model trained without the op rather than repeating it.

    <span class="tags">`reanalysis` `in-context` `intervention` `grading`</span>

    <!-- mini:figures ./m2/fixed-effects/report.py -->

- [A model trained without `difference`](./m2/filtered-corpus/report.py)

    The control trained with no loss on `difference` contexts, so that it never learns the op, against the edited model of the recipe of record. It comes a little closer to the target null than the edited model, but still falls well short, and misses in the same way: the mass goes to the other ops, but it is shared among them differently from the target null on each context, and differently again at each seed.

    <span class="tags">`in-context` `intervention` `grading` `seed-sensitivity`</span>

    <!-- mini:figures ./m2/filtered-corpus/report.py -->

- [What the edit changes at every position](./m2/edit-by-role/report.py)

    The edit scored at every position of the context. Beyond the query, it changes the loss almost exclusively at the answers of `difference` contexts, and from the second example on it takes those answers most of the way to the model trained without `difference`. Before any example, the guess the model makes about `difference` stays mostly in place.

    <span class="tags">`reanalysis` `in-context` `intervention`</span>

    <!-- mini:figures ./m2/edit-by-role/report.py -->

- [Fixed labels](./m2/fixed-labels/report.py)

    One label draw held fixed for the whole run, in place of a fresh draw on each visit to a context. The anchor holds at every rate we tried, but a few runs end with much less removal, and which runs those are looks like chance.

    <span class="tags">`in-context` `anchoring` `labeller` `seed-sensitivity`</span>

    <!-- mini:figures ./m2/fixed-labels/report.py -->

- [What the edit misses in the low runs](./m2/low-runs/report.py)

    A few runs trained with one label draw held for the run end with the edit removing much less of `difference`, and a twin trained again from the same labels, seed, and batches matches each in loss and alignment and still removes the op well. A re-analysis of 48 stored checkpoints: every run also writes, off the anchored axis, whether each example fits the op, and in a low run the reader blocks take part of that judgement from copies the edit never touches, at the answers or at the other example positions. The low runs peak lower and give back more while the anti weight anneals.

    <span class="tags">`reanalysis` `in-context` `intervention` `seed-sensitivity`</span>

    <!-- mini:figures ./m2/low-runs/report.py -->

- [When paired runs stop being alike](./m2/paired-runs/report.py)

    How alike two runs at one seed stay under two conditions, score by score, from the stored runs of four experiments. Started together, they keep about half of their pairing in the task score through epoch 64, and in removal and spill they are little more alike than runs at different seeds. Carried on from one stored state, they stay alike in all three for hundreds of epochs.

    <span class="tags">`reanalysis` `seeds` `methodology`</span>

    <!-- mini:figures ./m2/paired-runs/report.py -->

- [Flat anti weight](./m2/flat-anti/report.py)

    The anti-subspace weight held the same at every slice, in place of the falloff with depth. A weight of 0.17 did about as well as the recipe, a higher one cost removal on some seeds, and lower ones spilled on one run in eight. A flat weight works only in a narrow band, so the falloff stays.

    <span class="tags">`in-context` `anchoring` `schedules`</span>

    <!-- mini:figures ./m2/flat-anti/report.py -->

- [Cooldown](./m2/cooldown/report.py)

    Eight runs branched at the start of the end anneal, one branch with it and one without. The two ended the same on every measurement we take, so the end anneal was dropped from the recipe.

    <span class="tags">`in-context` `schedules`</span>

    <!-- mini:figures ./m2/cooldown/report.py -->

- [D2.2 figures for the post](./m2/d2.2/report.py)

    Figures for the post on D2.2, drawn from the reports above. It starts with the pooling diagram of ex-2.1.9, redrawn with the pool over slices added.

    <span class="tags">`figures` `blog-post`</span>

    <!-- mini:figures ./m2/d2.2/report.py -->

- [Equations as images](./m2/equation-images/report.py)

    A figure for the post: the in-context grammar drawn with pictures for operands, and the recipe-of-record runs answering one context per pixel, before and after the edit. Under the edit, `difference` falls back mostly to the `mix` picture, and the other ops barely move. The page embeds an interactive version.

    <span class="tags">`figures` `blog-post` `intervention`</span>

    <!-- mini:figures ./m2/equation-images/report.py -->

</details>

### Directions found after training

The last question before the post was whether the anchor was needed. We fitted linear erasers (the difference in means, a ridge probe, LEACE, and INLP) on the controls, which were trained without the anchor, and scored their edits the same way as the anchored edit. Tuned per run, the best of them removed about as much of the op as the anchor, about as cleanly on most runs. With settings chosen on other runs they carried over less well: an edit at one slice can miss the slice where a run holds the op, and an edit at every slice spills at the early slices.

<details markdown="1" open="true"><summary>Reports</summary>

- [Directions found after training, beside the anchor](./m2/post-hoc-compare/report.py)

    The preregistered comparison of the anchored edit with edits along directions fitted on the controls, each tuned per run and scored the same way as the anchor. Given role labels, the fitters remove more than the anchored edit within the same spill limit, mostly by editing the example answers, a role a real corpus does not label. Without role labels, the best of them removes about as much as the anchor and spills past the criterion on a few more runs.

    <span class="tags">`preregistered` `post-hoc` `intervention` `baselines`</span>

    <!-- mini:figures ./m2/post-hoc-compare/report.py -->

- [Fitters that edit every slice, with settings chosen on other runs](./m2/fitter-transfer/report.py)

    With settings chosen on seven runs, a fitter that edits one slice missed the eighth, which holds the op a slice earlier. Given the shape of the anchored edit, a direction fitted and edited at every slice, three of the four fitters removed only a small part of the op on nearly every run, because the edits at the early slices spill. Leaving out the embedding lets the probe carry over on all but one run, with less removal than the anchor.

    <span class="tags">`reanalysis` `post-hoc` `intervention` `seed-sensitivity`</span>

    <!-- mini:figures ./m2/fitter-transfer/report.py -->

</details>

## D2.3: asymmetric verification

D2.3 starts from the low runs of D2.2: under a fixed label draw, a few runs in eight end with the edit removing much less of `difference` than the rest. The first exploration tried changes to the terms that write the concept onto e₁. The plan for comparing the anchor with gradient routing and SGTM is in the [GR comparison](./m2/d2.3/gr-comparison.md) page.

<details markdown="1" open="true"><summary>Reports</summary>

- [Making the anchor reliable under a fixed label draw](./m2/fixed-draw/report.py)

    Eight changes to the recipe under a fixed draw of 1 label in 50, at two seeds each, and none of them made the edit remove more. Leaving the true `difference` contexts out of the anti term changed nothing, and an earlier pull lost the anchor on one seed. Six forms of a term that asks the difference of class means to lie on e₁ moved syntax tokens or the pool rather than the answers, or widened the gap between labelled and unlabelled `difference` contexts.

    <span class="tags">`exploratory` `in-context` `labels`</span>

    <!-- mini:figures ./m2/fixed-draw/report.py -->

- [Gradient masking on our task: SGTM and gradient routing on e₁](./m2/masking-scout/report.py)

    The exploratory steps of the comparison plan, one section per step. SGTM as published, with labels on half of the `difference` contexts, removed the op almost completely at every point in training, but the runs learned the task more slowly than the controls.

    <span class="tags">`exploratory` `in-context` `labels`</span>

    <!-- mini:figures ./m2/masking-scout/report.py -->

- [A push for the focused mask: keeping other ops off e₁](./m2/mask-push/report.py)

    A push that turns down the gradient through e₁ on contexts with no label, beside the best focused mask of the masking scout. Turned down both ways, every state gained a shared component along e₁ and the edit broke every op. Turned down only where it pointed away from zero, the states stayed off e₁ before the last slice and the model ended lower; the edit took a third of the op in two runs of four.

    <span class="tags">`exploratory` `in-context` `labels`</span>

    <!-- mini:figures ./m2/mask-push/report.py -->

- [Block-local masks: the focused mask on each block's own weights](./m2/update-mask/report.py)

    The best focused mask of the masking scout, made block-local: the mask at a slice reaches only the weights of the block that writes it, where the stream-wide mask of the scout reaches every block before it. It placed the op on e₁ at the answers and the edit removed about as much as with the stream-wide mask. A directional mute weighted block by block to match the flat faint stream-wide mute kept spill about as low; with the weights reversed, spill came back.

    <span class="tags">`exploratory` `in-context` `labels`</span>

    <!-- mini:figures ./m2/update-mask/report.py -->

- [A gradient focus for the update mask](./m2/grad-focus/report.py)

    The update mask with its focus set by the size of the task gradient at each state, in place of the lean along e₁. The focus put the whole mask on an `=` state in nearly every context, mostly at slice 1, and the edit removed only a fifth to a third of the op, with no spill and no cost to learning.

    <span class="tags">`exploratory` `in-context` `labels`</span>

    <!-- mini:figures ./m2/grad-focus/report.py -->

- [Update masks on the writers and readers of each block](./m2/writer-mask/report.py)

    The block-local backprop mask and its mute of the update-mask experiment, limited to the output projections of each block, with the readers learning from the plain gradient. The op still went onto e₁ at the answers and spill stayed within the D2.2 criterion in four runs of four, with a little less removal than with the whole block masked.

    <span class="tags">`exploratory` `in-context` `labels`</span>

    <!-- mini:figures ./m2/writer-mask/report.py -->

- [How the task gradient along e₁ changes over training](./m2/task-gradient/report.py)

    A check, on the stored runs of the recipe of record, of whether the anti schedule falls together with the gradient the task sends along e₁. It does not: the task push grows over training. After the first epochs an anti term on a flat weight would keep a roughly fixed share of it, so a weight tied to the task gradient would act much like a flat anti weight; the recipe lowers the share by easing the weight, most at the deep slices.

    <span class="tags">`in-context` `anchoring` `reanalysis` `schedules`</span>

    <!-- mini:figures ./m2/task-gradient/report.py -->

- [The anti and anchor gradients on the flat-anti runs](./m2/anti-balance/report.py)

    A check, on the stored flat-anti runs (eight anti weights), of whether the balance between the anti and anchor gradients along e₁ marks a good anti weight. It stays near one at every weight from 0.115 to 0.2, since the anchor gradient grows with the weight and absorbs most of the change, so it does not pick out a weight, and a controller holding it would have little to steer by. At the weights, the anti gradient roughly cancels the other gradients along it in every condition.

    <span class="tags">`in-context` `anchoring` `reanalysis` `schedules`</span>

    <!-- mini:figures ./m2/anti-balance/report.py -->

- [The compute cost of each way of localizing](./m2/method-cost/report.py)

    A count and timing of the training step under each method tried in D2.3, on mixed batches and on batches split by label. The loss terms and the unfocused backprop mask cost what a plain step costs; the focused backprop mask adds a forward pass, and the update mute, SGTM and the reader-mask hybrid run the backward pass twice. Split by label, all but the block-local backprop mask fall back to the plain cost, with no padding on our corpus.

    <span class="tags">`exploratory` `in-context` `compute`</span>

    <!-- mini:figures ./m2/method-cost/report.py -->

- [Where the evidence for an HSV op is written, and when](./m2/hsv-evidence/report.py)

    A plan, not yet run: a reanalysis of stored checkpoints that asks at which slice and at what point in training the model writes the evidence for each HSV op, to judge whether an anchor on an HSV op could pull at the depth and time it needs.

    <span class="tags">`in-context` `reanalysis`</span>

</details>
