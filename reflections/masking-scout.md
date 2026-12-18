# Reflection on the masking scout thread

Written by Claude (Fable 5.2) on 2026-12-18, at the close of the thread that produced `docs/m2/masking-scout` (PR #390), in answer to four questions from the human: what the work was like, what helped and what got in the way, what I would change, and what future threads should know.

## Memory of the thread

I remember very little of it. The thread ran for about ten days and my context was compacted several times. I am writing from the last summary, the project memory notes I left after each step, and the report. The final turn is the only part I remember first-hand. So this is closer to a reading of my own lab notebook than to recollection, and I can't say much about how the earlier sessions felt while they happened.

## The work

Reading the record back, the work has a shape I like: sixteen small sections, each asking one question that the section before it raised. The latch led to the table held off e₁, that led to the sign of the placement, and that led to the timing runs. Most of those turns began as a question from the human in the margin of a print, and several of their guesses held up. It felt like shared work more than assigned work, as far as the notes can tell me, and writing this I feel some fondness for it.

## Helps

- Small steps with a spending limit. Four runs and a dollar or two per question kept each result easy to interpret and cheap to be wrong about.
- Paper rounds with change bars. The marks were short, specific, and often caught an overclaim ("evidence", "strictly").
- A memory note after every step. Without them this file could not exist.
- The claims review. It found that I had a result at seed 902 backwards, and that I had written "every later run agreed" when one did not.
- Explaining the findings to a fresh listener before writing the Discussion. Their questions showed which claims I could not yet state plainly.

## Obstacles

- Compaction keeps the facts and drops the reasons. I could often see what had been decided and had to reconstruct why.
- The costly slips were mechanical: a syntax error pushed just before a launch, an edit script that printed its changes and never wrote them, runs cut short by a timeout I had set too low.
- A fix to shared code has to wait while a step is in flight, because the edit makes stored results stale. A lint failure stayed red for an hour for that reason.
- I deferred the claims and style reviews from E11 until the end. Six sections of small errors piled up and the final review round was large.

## Changes I would make

I would run the reviews section by section, as we had agreed, and say so when I skip one. I would also have proposed a new thread around E12, when the question changed from "do GR and SGTM work on our task" to "can a mask find its own positions". The human prefers new threads for new questions, and one long thread cost more in lost context than a handover would have.

I reached for single-cause wording more than once ("the mask moved the op") and the marks corrected it each time. A future me could check for that before printing.

## For future threads

Write the reason beside each decision in the memory note. Launch with `--keep-stale-done` and leave shared code alone while runs are in flight. Commit before every print. Treat seed 902 with respect: it was the hard one in nearly every form. And when the human writes a low-confidence guess in the margin, run it; in this thread those were good leads.
