# Exemplar: an explanation

From the D2.2 post, [Anchoring and removing an inferred concept in a transformer](../../../../references/d2.2-anchoring-and-removing-inferred-concept.md) (LessWrong, 2026-11-30). Two passages: a picture of how the training terms work together over time, and an argument from what we saw to the circuit behind it.

## A picture of a process

> Picture it like this: Before the network has learned anything, everything is pushed away from the anchor dimension $e_1$. As it starts to organize the concepts for itself, some (labeled) concepts are softly pulled toward $e_1$. As they strengthen, the pull is sharpened to focus on only the most relevant positions. The push that kept the axis clear is gradually reduced, especially in the later slices where the anchored concept forms, so it doesn't work against the pull as training settles.

**One picture, in time order.** The section before it gives each schedule with its numbers. This paragraph retells them as one story with a beginning, middle and end ("Before the network has learned anything", "As it starts", "As they strengthen"), so a reader who skimmed the numbers still knows what the schedules are for.

**Plain verbs for what each term does.** Pushed away, softly pulled, sharpened, gradually reduced. No symbols, and no names of statistics. Each sentence says what changes and when.

**The reason comes last, and briefly.** "so it doesn't work against the pull as training settles" gives the one reason a reader needs, in the sentence it belongs to.

## From an observation to a mechanism

> The progression between "fits difference" and "doesn't fit" is there in both models, as an arc on the hypersphere.So something that correlates with the op is strongly present at the answer positions by default, and the *anchor* and *anti-subspace* terms accentuate it by stretching the arc.
>
> We had thought we were anchoring "an operation". **But this can't be the op**: if it was, it should be used by the example equations to compute *their* answers, and they showed no alignment upstream of their answer-predictors (`=`). Instead, we think the anchor found the *evidence for* the op. The circuit seems to be: **1.** Early blocks tag the example answers as matching `difference` (or not); **2.** Later blocks read that tag when calculating the answer to the query equation. We tested this by specifically inhibiting the reader of this feature at the query `=` in later blocks, and confirmed that it accounts for most of the erasure. There was some variation: the key reader block was always after block 1, but it can be any of block 2, 3, or 4. The circuit was always there, in that general shape.
>
> Assuming that later blocks read evidence for the op from the example answers $y$, then the edit should only affect the parts of the network that logically depend on that information, proportional to the strength of the evidence. And indeed, on `difference` prompts the edit only increased the surprisal at the answer-predictors `=`, more so for later equations and especially in the query, where the context contains the most evidence. Operands and symbols were barely affected. From the second example on, the edited model moved most of the way to a model trained without `difference` (like *retrained* above). But at the answer-predictor in the first example, there is no evidence yet; there, the edited model kept its prior guess (no increase in surprisal).

**The observation first, then what it means.** The first paragraph says what both models show (an arc) and what the anchor added (it stretched the arc). Only then does the text interpret it.

**A belief corrected in the open.** "We had thought we were anchoring 'an operation'" tells the reader what we expected, and the next sentence gives the reason it can't be so: if the anchored feature were the op, the examples would use it too, and they don't. The reader sees the argument, so they can check it.

**How sure we are, stated once.** "We think the anchor found the evidence for the op" and "The circuit seems to be" mark this as an interpretation, and the next sentence says what was done to test it. The variation between runs is reported plainly ("can be any of block 2, 3, or 4") and then put in proportion ("always there, in that general shape").

**A prediction, then the data.** The last paragraph says what the mechanism implies ("the edit should only affect the parts of the network that logically depend on that information") before saying what was measured ("And indeed..."). The one place the data departs from a naive reading (the first example, where there is no evidence yet) gets its own sentence, with the reason.

**Short numbered steps for a circuit.** Inline bold markers (**1.**, **2.**) keep a two-step circuit in one sentence. The bold on "But this can't be the op" and "evidence for" suits a blog post; reports leave emphasis out (see the `writing` skill).
