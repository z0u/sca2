"""
Cell helpers for result tables: numbers with a typographic minus, and a value over runs written as its median with the minimum and maximum beside it.

A spread is written :math:`4.1_{0.1}^{4.4}`: the median at full size, and the extremes stacked small after it, the maximum above and the minimum below, as plain values (never offsets from the median). It takes one column where "4.1 (0.1 to 4.4)" takes three words' width, so a table with several such columns stays on the page. The markup is HTML (``<sup>`` and ``<sub>`` in a ``spread`` span) rather than math, so it renders the same in an authored table, a Markdown table, a caption and the Markdown export, in the table's own figures; ``docs/report.css`` stacks the two bounds.

A table that uses it says so once, in its caption, with :func:`spread_key`::

    caption = f"**Each condition.** {spread_key('runs')} Removal under the edit, net of the baseline."
    rows = [[name, spread(removal[name], strong=lambda v: v > 0.5)] for name in conditions]
"""

from __future__ import annotations

import html
from collections.abc import Callable, Iterable

import numpy as np

__all__ = ["number", "spread", "spread_key"]


def number(value: float, spec: str = ".2f") -> str:
    """*value* formatted by *spec*, with a typographic minus and no sign on a value that prints as zero."""
    text = f"{value:{spec}}"
    if text.lstrip("-").strip("0.,%e+") == "":  # every digit is zero: "-0.00" → "0.00"
        text = text.lstrip("-")
    return text.replace("-", "−")


def _bounds(top: str, bottom: str) -> str:
    return f'<span class="spread-bounds"><sup>{top}</sup><sub>{bottom}</sub></span>'


def spread(
    values: float | Iterable[float],
    spec: str = ".2f",
    *,
    strong: Callable[[float], bool] | None = None,
) -> str:
    """Inline HTML for a value over runs: the median, then the maximum above the minimum, each formatted by *spec*.

    *strong* marks the numbers that matter for the claim: each of the three for which it returns true is bolded (say ``lambda v: v > CRITERION`` in a spill column, so a run past the criterion shows in the maximum even when the median is clear of it). NaNs are dropped; an empty *values* gives an en dash. A single value is written alone, with an empty bounds box after it so that it lines up with the medians of the column: pass a single run through here too (``spread(x)``) when it shares a column with spreads.
    """
    v = np.asarray([values] if isinstance(values, (int, float, np.number)) else list(values), float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return "–"
    lo, med, hi = float(v.min()), float(np.median(v)), float(v.max())

    def cell(x: float, hang: bool = True) -> str:
        text = number(x, spec)
        if hang:  # the stylesheet hangs a bound's minus into the gap before it
            text = text.replace("−", '<span class="minus">−</span>')
        return f"<strong>{text}</strong>" if strong is not None and strong(x) else text

    if v.size == 1:
        return (
            f'<span class="spread">{cell(med, hang=False)}<span class="spread-bounds" aria-hidden="true"></span></span>'
        )
    title = html.escape(f"median {number(med, spec)}, min {number(lo, spec)}, max {number(hi, spec)}, over {v.size}")
    return f'<span class="spread" title="{title}">{cell(med, hang=False)}{_bounds(cell(hi), cell(lo))}</span>'


def spread_key(over: str = "runs", lead: str = "Each value is") -> str:
    """The caption sentence that explains :func:`spread`, written in the notation itself: "Each value is median₍min₎⁽max⁾ over the runs." Put it once in the caption of each table that has a spread; *lead* names the cells when only some have one ("A stored row gives")."""
    return f'{lead} <span class="spread spread-key">median{_bounds("max", "min")}</span> over the {over}.'
