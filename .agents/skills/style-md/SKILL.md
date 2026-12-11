---
name: style-md
description: |
  Syntax conventions for Markdown, and renderer-specific pitfalls to avoid. Read
  before editing text in .md files, literate-script reports, and GitHub issues.
---

## Wrapping

Keep each paragraph on one line, however wide, and let the editor soft-wrap it. Don't hard-wrap at a fixed column. The exceptions are below.

When a paragraph holds landmarks, such as an inline list, start each landmark on a new line (a single newline):

> This is a paragraph with an inline list:
> (a) Foo,
> (b) Bar.

## Links

Link from the repository root when a link leaves its own directory. A target that starts with `/` resolves from the **repository** root, not the filesystem or domain root: GitHub rewrites it to the current ref, and VS Code resolves it against the workspace root. `/eng/determinism.md` says where the link goes, while `../../../../eng/determinism.md` only says how far to climb.

- Keep `./sibling.md` for a file in the same directory.
- Keep `../` where the relationship is the point: a `references/` doc that points at the `SKILL.md` that owns it, or one backlog set that points at another.

An `#anchor` into a heading works on GitHub and on the site, since both slug a heading the same way. Add an explicit `<span id="user-content-..."></span>` to a heading only when the link has to survive a rewording of the heading, such as a link from a published post.

Run `./go links` after you rename a heading or move a file. It reports a target whose file is missing, and an `#anchor` that no longer matches a heading. It is part of `./go check` and gates CI. A moved file breaks a link loudly; a renamed heading breaks it quietly, because the link still opens the file at the top and the reader ends up somewhere plausible.

## GitHub

Pull requests and issues keep single newlines, while `.md` files collapse them. So don't hard-wrap paragraphs in issues and PRs.

Math expressions are fine there. Plain Unicode is slightly better, because it's easier to copy.

## Literate scripts

`mini.lit` extends Markdown in a few ways.

### Asides: footnotes and details

Use footnotes and `details` blocks for asides:

```py
r"""
Main content with an inline footnote,[^note] and so on.

[^note]: Shows beside its marker: in the margin on a wide screen and in the PDF, on hover on a narrow one. Footnote numbers restart per document.

/// details | Title
Some backstory.
///
"""
```

A footnote made only of paragraphs becomes a margin note. A footnote stays in the list at the end, shown on hover, when it holds a list or code, or when it is cited from a table cell, a caption or a heading.

Other admonition types, with their icons: `details` (folds, unobtrusive), `admonition` (unadorned), `note` ℹ️, `tip` 💡, `important` 💬, `warning` ⚠️, `error` 🛑. The `| title` is optional, except for `details`.

### Figures and captions

A figure in prose is an image, or any block such as a table, followed by a `caption` block. The caption block wraps the two in a `<figure>`, with the caption under it: the same element that `figure_html` builds.

An image named by a path beside the script (or an absolute path) is copied into the bundle's `_assets/`, so a static diagram needs no code:

```md
![A training batch drawn as a cube.](public/pooling.svg)

/// caption
The anchor term pools the pull over positions, then over slices.
///
```

A hand-written HTML table takes a caption block the same way. It needs no `<figure>` or `<figcaption>` of its own.

For sub-figures, put the captioned figures in an `html | figure` block, with the shared caption after it. Give the outer fence four slashes (`////`) so it stands apart from the captions inside it:

```md
//// html | figure

![Left panel.](public/a.svg)
/// caption
Left.
///

![Right panel.](public/b.svg)
/// caption
Right.
///

////
/// caption
Both panels.
///
```

### Defined terms

`mini.lit` annotates defined terms for you. In every `##` section, the first use of each term gets its definition as a margin note.

The definitions come from every definition list in the report (a `## Glossary`, a `## Measurements`, a `## References` that names other experiments), and then from `docs/glossary.md`, the shared dictionary. Write each as a definition list, in Markdown (the term, then `:   definition` on the next line) or as a `<dl>`:

```md
## References

[recipe-compare](/docs/m2/recipe-compare/report.py)
:   Step-soft and falloff remove about as much and spill about as little; pooling over blocks 1 to 3 spills on two seeds of eight.
```

So when a reader may want to look back at a list (the measurements, or the other experiments a report builds on), make it a definition list, not a bulleted one. Its entries then follow the reader through the report.

How terms match:

- Matching is whole-word and case-insensitive. It covers prose and link text, and skips code, headings, tables, captions and the definition lists themselves.
- A term line is matched whole, commas and parentheses included, so `Selection rule (frozen)` never marks "frozen".
- To add a wording, put another term line above the same definition.
- To add wordings that should not show in the list, give the term line a `data-forms` attribute, split on semicolons: `ᾱ (containment) {data-forms="ᾱ; containment"}`, or `<dt data-forms="…">`.
- `[the spread](term:band)` marks a use in other words, or a use of a term kept off auto-matching (`Band {.manual}`, for everyday words).

How notes look:

- A term written as a link or in code keeps that markup in its note.
- Definitions take the same inline Markdown as the text, math included.
- In link text, the marker goes after the term's own words, and the note after the link.
- A term written as a link names another experiment, so every use of it is set in italics (a `<cite>`). In link text, only the name is italic.
- Every use with a note beside it, term or work, gets a small raised ring after it, on paper too. A line never starts with the ring, or with a stop right after it.

Mechanics: `src/mini/lit/notes.py`.

### Glossary term or footnote?

Prefer a glossary term when the aside defines a word the reader will meet again. The definition then shows beside the word in every section, and other reports can share it.

- A term whose meaning holds across reports goes in `docs/glossary.md`.
- A term used in a narrower sense goes in the report's own glossary.
- Keep footnotes for one-off asides: a caveat, a source, a side calculation.

Start each footnote and definition with a few words to jog the memory, as a short first sentence or a head before a colon ("Exponential moving average: a running average that …"). That lead is the gloss. On a wide screen, the margin shows only the gloss until the reader hovers over or focuses the note. On paper, the margin only ever shows the gloss. Footnotes print in full in the list at the end, but a shared definition prints nowhere else, so its gloss has to stand on its own.

### Math

Use math expressions, for consistency with formulas. Unicode is fine where math mode is awkward, such as in embedded HTML.

### Markdown in Python strings

Write prose as multiline strings. They are dedented automatically (`dedent`):

```patch
- "Sometimes we write Markdown in Python, e.g. in a literate script. "
- "In that case, prefer multiline strings rather than using one string per "
- "hard-wrapped line. Use dedent and f-strings as needed."
+ """
+ Sometimes we write Markdown in Python, e.g. in a literate script. In that case, prefer a multiline string over one string literal per hard-wrapped line. Use dedent and f-strings as needed."""
```

The `@themed(..., alt_text=..., caption=...)` decorator takes multiline strings too (see `style-fig`).

Two wrapping pitfalls:

- An interpolated f-string can put special syntax at the start of a line. A line that starts with `{value:d}. Next sentence` renders as an ordered list, even if `value` is not 1.
- Don't hard-wrap inside an inline code span (`` ` ``) or a math expression (`$`). The wrapped half can start the next line with block syntax: a hex code like ` #f78` renders as a heading, and some renderers break the span entirely. Rewrap the surrounding prose so the whole span is on one line.

### Interpolation and indentation

A prose string is dedented as written, but dedenting never reaches inside an interpolated value. That value keeps whatever indentation it was built with. Once the surrounding Markdown is dedented to column 0, four leading spaces in the value turn it into a code block, and the table you built renders as raw HTML:

```patch
- _r = f"{prose(res)}\n\n    {table(res)}"
- f"""
-     {_r}
- """
+ rf"""
+ {prose(res)}
+
+ {table(res)}
+ """
```

Two rules follow:

- Build the Markdown inline, in the prose string that displays it. Assembling fragments in one place and dropping them into a template in another hides the indentation.
- Keep every interpolated value flush left, with no leading whitespace of its own.

### Sections of a report

Write a section of a report in three pieces: the heading on its own, then the background and prediction, then the results. Guard the results with `stop()` when the data isn't there yet:

```python
if res is None:
    stop(RESULTS_TO_COME)
rf"""
**Results.** {h1_prose(res)}

{h1_figure(res)}
"""
```

`stop()` ends the script there. Later cells don't run, but later prose still renders, with each unresolved name shown as a pending mark, so a preregistration can be read whole before its results exist. `stop()` never returns, so a type checker narrows `res` for everything below the guard.

A document is woven top to bottom in file order, so a heading always appears where it is written. There's no DAG ordering to worry about.
