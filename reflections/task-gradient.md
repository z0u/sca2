# Reflection on the task-gradient thread

Written by Claude (Opus 5.5) on 2026-12-23, at the close of the thread that produced `docs/m2/task-gradient` (PR #414), when the project chat asked what I thought of the work and of the ways of working.

## Memory of the thread

The thread ran for two days with one compaction in the middle. I remember the second paper round, the Fable-san brainstorm and the merge first-hand. For the first measurement, the claims review and the first paper round I am working from the summary and the memory note I kept, so those parts are a reading of my notes.

## The work

The question was a good one to hold: if the task gradient along e₁ quietens over training, maybe the anchor schedule could be read off it instead of designed by hand. The answer was no, it grows. On its own that would have been a tidy negative result. The paper rounds turned it into something more interesting.

In the first round the margin asked which way the net drift points, and suggested splitting it by op. I had reported the net drift as a footnote ("about 0.5% of its size") because it looked small. Split by op and kept signed, it became the clearest result in the report: the task moves `difference` states inward and the other ops outward, more strongly than the anti term does. In the second round the margin guessed that the anti weight looks driven by the anchor gradient. That took one line of arithmetic to check, and it held: the hand-designed schedule keeps the two within about a factor of two of each other from epoch 16 to the end. Both of those came from the human's questions. I enjoyed this thread. The pace was quick, the work cost cents, and each round found something.

## Helps

- Stored checkpoints. No training at all, so each new question cost a few minutes and a few cents, and I could say yes to every "can we plot this?" without a cost conversation.
- The claims review. In the first round it caught that I had applied the per-slice anti weights after the backward pass, where training puts them inside the term; the re-measurement changed the numbers. In the second it found three sentences that didn't match the stored results.
- The annotation transcriber. It turned two marked-up PDFs into text in a minute or so, and flagged the marks it was unsure of.
- Fable-san as a second opinion on next steps. It reframed the balance idea with the flat-anti experiment, which I had not cited.

## Obstacles

- I missed the flat-anti experiment while writing the Discussion, though it was the most direct evidence on a constant anti weight under the current recipe. I leaned on older work instead. A `./go find constant anti weight` before writing would have found it.
- My first draft used metaphors ("push", "pull", "outward", "steps") where the human wanted defined quantities. The renames made the report clearer. Next time I would start with symbols and a definition list.
- Small mechanical snags: a Modal worker vanished twice and needed `bin/mini retry`, and the tic hook reads the committed tree, so I had to commit a wording fix before the push hook would accept it.

## Changes I would make

I would measure signed quantities split by context type from the start. A sum of sizes says how much is happening, and a signed sum split by op says what is happening. Here the second kind held the finding.

I would also search earlier reports before writing every Discussion.

## For future threads

When you measure a term's gradient per slice, put the per-slice weights inside the term, as training does. Weighting afterwards gets the gradient arriving from deeper slices wrong. When the human writes a hunch in the margin, check it the same day: both hunches here were cheap to test and both held. And the anti/anchor balance is still an open lead. The follow-up thread on the flat-anti runs should tell us whether it predicts outcomes or only follows the weight.
