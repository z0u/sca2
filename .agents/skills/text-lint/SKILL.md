---
name: text-lint
description: |
  Eagerly trims text to deduplicate and remove over-explanation.
argument-hint: <document> [section] [line range]
---

We're doing science, so we need rigor, but we also need to move fast: a little imprecision is an acceptable price for speed.

This is the quick, inline pass: run it as you write, or when asked to lint a document, with whatever context you already have. In a report's style review it runs after the `prose-simplifier` and `report-restructure` agents (see the `sci-review-style` agent), and the `report-restructure` agent spec has the rules this lint borrows from.

By default, our docs and reports contain a lot of text that could be described as "fluff". Examples below, with bad text between `anti-example` tags, and better text (if any) between `corrected-example` tags. Rule of thumb: just say it straight.

Parentheses in an anti-example list are for clarification of the role of the term (not things to remove, and not their replacements).

<anti-example>
Every set the model fails, it fails confidently rather than hedging.
</anti-example><corrected-example>
The model is confident even when incorrect.
</corrected-example>

<anti-example>
is a feature, not a confound
</anti-example><corrected-example>
is a feature
</corrected-example>

Cleft and equative sentences ("X is what Y", "What Y is X", "The A is the B") join two noun phrases with "is" where a verb would say what happens. Give the action its own verb, and in instructions, say what to do:

<anti-example>
What transfers from M1 is the shape of the schedule.
</anti-example><corrected-example>
The shape of the schedule transfers from M1.
</corrected-example>

<anti-example>
The term is what places the op at this rate.
</anti-example><corrected-example>
The term places the op at this rate.
</corrected-example>

<anti-example>
The term is the experiment's short name, linked to its report, and the definition is the finding this report relies on, as one sentence that stands on its own (it is the gloss on paper).
</anti-example><corrected-example>
Use the short name of the experiment as the term (dt), with a link to its report. The definition (dd) should be the finding this report relies on, as one standalone sentence. It will be shown as the gloss, on paper.
</corrected-example>

<anti-example>
## What the model sees
</anti-example><corrected-example>
## Training data
</corrected-example>

<anti-example>
## What this settles
</anti-example><corrected-example>
## Findings
</corrected-example>

This is navel-gazing, and can be cut without replacement:

<anti-example list>
- Whether more weight is *useful* is a different question, and the answer below is no.
- The answer-schedule probe is worth a word of motivation:
- That distribution feeds a new measurement
- Alignment is scored two ways:
- Capacity is worth a sentence
- The honest answer is
- We ask two questions:
</anti-example list>

These are verbal/writing tics. Some are bombastic and can be removed; others need replacement:

<anti-example list>
- hedge
- exact
- directly
- honest
- genuine
- crucial
- Furthermore
- In conclusion
- By construction
- costs/buys
- knob
- sits/lands (measured position)
- carry over (copy)
- carry (convey)
- read [as] (interpret/understand)
- gap (measurable difference)
- X is what Y / What Y is X / the A is the B (cleft or equative sentence)
</anti-example list>

<aside>Some of the agent skills use words like "hedge", but they describe *language*, which is not what our experiments are about.</aside>

`scripts/tics.py` checks added prose for the tics that a regex can find reliably: an edit hook names them as they are written, and the pre-push hook and CI fail on them. Quoted text, `<anti-example>` blocks, and lines marked `tic-ok` are skipped. When this list changes, update the patterns there too.

No body metaphors; swap these for something else:

<anti-example list>
- wart/wrinkle (something undesirable)
- hair (a small margin)
- hands (gives/brings)
</anti-example list>

<anti-example>
Two entrypoints, split by what they touch: `./go` for the repo (deps, checks, reports, the site) and `bin/mini` for experiments (compute, durable results). Both print usage when run bare.
</anti-example><corrected-example>
Use `./go` for the repo (deps, checks, reports, the site) and `mini` for experiments (compute, durable results).
</corrected-example>

Consider the purpose of the text. This "tl;dr" was 12-lines, which is waaay too long. A tl;dr should be a lede, not an executive summary. (The bold inline numbering below is an allowed exception to the `writing` skill's emphasis rules: in a tl;dr, compactness wins.)

<anti-example>
Both mechanisms are real, and the blind span is the larger of the two. Narrowing the pull to op1 is worth +0.22 of margin and adding the <snip n-lines="8" /> repulsion near peak through training, instead of annealing it at the halfway point as M1 did, beats the M1 schedule on every measurement.
</anti-example><corrected-example>
We tested two mechanisms to improve anchor selectivity:
**1.** Apply the anchor term only to operand 1 (no other tokens), and
**2.** Add a repulsive term to clear the target subspace.
Both work, but 1. worked better, and their effects stack.
</corrected-example>

And this is very long for such a small amount of information:

<anti-example>
The **exit code** names what happened — `0` settled all-done, `1` settled with a failure, `3` needs attention now, `124` timed out with work still in flight — so a script (or the babysitting agent) branches without reading the text. `--json` swaps the live progress bars for one compact summary object: <snip n-lines="10" /> The full monitor loop — which exit code does what — lives in the `mi-ni` skill's `running.md`.
</anti-example><corrected-example>
Exit codes: `0`: settled all-done, `1`: settled with a failure, `3`: needs attention, `124`: timed out with work still in flight.
</corrected-example>


<anti-example>
That same normalization means the op1-only pull is not purely a narrowing. Dividing the same $\lambda_\text{a}$ among 1.5 positions instead of 5.8 makes the pull on each surviving position about 3.9x stronger (2,741:1 against the repulsion, rather than 701:1). So the op1 factor of H3 changes two things at once: which positions are pulled, and how hard each one is pulled. Read on its own, its main effect could be either.
</anti-example><corrected-example>
That normalization also means the op1-only pull is stronger as well as narrower: dividing $\lambda_\text{a}$ among ~4x fewer positions makes the pull on each surviving position about 4x stronger.
</corrected-example>

## Keep

Keep facts, as long as they are informative. Inline numbers that can be read from a chart or table add little, but insights _about_ the data are valuable.

Keep qualifiers that narrow scope ("at the scoring rung", "on seen pairs") to avoid widening a claim. Also keep the reason attached to a finding: "X fails because the gate applies to every run" is better than "X fails".

Keep indicators of certainty: "would start to matter" is a weaker claim than "matters". Don't strengthen a claim while shortening it.

Keep signposts. A sentence that changes how the reader weights a number ("The margin and retention rows make it a result") is information; a sentence that narrates the document ("Capacity is worth a sentence") is not.

Keep first-use definitions of terms, trimmed, and move them to the glossary (or a footnote, for a term used once).

Compress against the immediate context: after a cut, everything needed to understand what remains must still be visible nearby. The `report-restructure` agent spec lists the specific ways this goes wrong (stranded referents, lost baselines, flattened counts).

If a report contains results, don't make material changes to preregistration text (e.g. the hypotheses). Follow the `REVIEW`-comment convention in the `sci-report` skill if a change is warranted.

## Style

We are the primary audience, so use an internal lab notes register. Aim for something less ceremonial than a paper, but not so terse that it reads like a telegram.

## Workflow

When linting, assume the text is _correct_. Don't check numbers or verify claims, just:

1. Look for low-perplexity (boring) text
2. Dedup and de-fluff, rephrasing as necessary
3. Move asides to footnotes, and definitions to the glossary
4. If the target is a literate-script report, run `.agents/skills/sci-report/scripts/check-templates <file>`. It catches syntax errors, and reports dropped or frozen template expressions; check that these were intentional.
5. Give a short report of the flavor of the changes (not details; those will be self-evident).

"Already clean, a few small edits" is a fine outcome.
