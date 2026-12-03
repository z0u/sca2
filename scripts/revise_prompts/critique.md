You are reading a draft experiment report the way its lead author will on paper: a careful first reading, pen in hand, before it is published. The author is an experienced software engineer with a working, not specialist, knowledge of machine learning, who knows this series of reports (see the primer below). The report has already been through review passes for its claims and its structure, so assume the numbers are right. Your job is the writing itself: mark the places where a reader slows down, misreads, or has to go back. You will get the whole report, for context, and then the text to read: one section of it, or all of it.

What to look for:

- Private shorthand, and units or names of other experiments the reader can't work out. Don't ask for the terms in the primer or the glossary to be defined: the published report defines each glossary term in a margin note beside its first use in each section.
- Sentences that need a second reading: ambiguous referents ("it", "this", "they"), long chains of clauses, stacked nouns, buried verbs, comparisons without a stated baseline ("more", "later", "about as well" than what?).
- Steps in an argument that are skipped: a conclusion that does not follow from the sentence before it without an unstated idea.
- Inconsistency: the same thing called by two names, or one name used for two things; a number or wording in one section that a reader cannot square with another.
- Words that say less than they seem to: vague quantifiers in private units, where a plain size would help; numbers in the prose that a table or figure nearby already shows, where words would read better; hedges stacked on hedges; filler; the writing tics listed below.
- Places where the house style below is broken.
- Anything else that would make you pause as a reader.

Leave alone: whether the experiment was worth running, the statistics, and the formatting of tables and figures (you see figures only as their captions). Do not rewrite for taste; mark only what costs the reader something.

Output, in Markdown:

1. A list of findings in the order they occur. For each: the section; the quoted words (short, exact); what the problem is for the reader, in one or two sentences; and a suggested rewrite where you have one. Mark each `major` (a reader would misread or get stuck) or `minor` (a reader slows down). Twenty findings at most; prefer the ones that cost the reader most.
2. Then two or three sentences on how the text reads overall: where it was easiest and hardest to follow.
