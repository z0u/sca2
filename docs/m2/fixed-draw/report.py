# ruff: noqa: B018
# title: Making the anchor reliable under a fixed label draw

# An exploratory study that grows a section at a time: each section tries one change to the recipe of record at two
# fresh seeds under a fixed 1/50 label draw, and scores the runs with the low-runs measurements against the 48 stored
# runs of the fixed-labels and fixed-confirm experiments. `experiment.py` beside this script trains and measures the
# runs.

import json
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import experiment as ex
from mini.lit import stop
from mini.store import project_store
from mini.vis import figure_html

# --- The stored results ---------------------------------------------------------------------------------------


def fetch_json(ref: str) -> Any | None:
    store = project_store()
    art = store.get_refs([ref]).get(ref)
    if art is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        return json.loads(Path(store.get(art, Path(tmp) / "results.json")).read_text())


lo, fl, fc = ex.lo, ex.fl, ex.fc
REF_END = {r["label"]: r for r in fetch_json(lo.END_REF)["runs"]}
REF_EVIDENCE = {r["label"]: r for r in fetch_json(lo.EVIDENCE_REF)["runs"]}
REF_ROUTES = {r["label"]: r for r in fetch_json(lo.ROUTES_REF)["runs"]}
OPS: tuple[str, ...] = tuple(fetch_json(lo.END_REF)["design"]["ops"])
D = OPS.index(ex.ANCHORED_OP)
OTHER = [o for o in range(len(OPS)) if o != D]
E1 = 0
FULL = len(fl.rb.DOSE_GAMMAS) - 1
REF_RUNS = {r["label"]: r for r in lo.runs()}
REF_LABELS = list(REF_RUNS)


def net_of(drop) -> np.ndarray:
    """The drop under the e₁ edit less the median drop along the other axes: *drop* is (axes, ...), e₁ first."""
    drop = np.asarray(drop)
    return drop[E1] - np.median(drop[1:], axis=0)


def removal_of(axes_row: dict) -> float:
    return float(net_of(axes_row["drop"])[FULL, D] / (axes_row["clean"][D] - axes_row["null"][D]))


_REF_AX = {r["label"]: r for ref in (fl.AXES_REF, fl.CROSS_AXES_REF, fc.AXES_REF) for r in fetch_json(ref)["runs"]}
REF_REMOVAL = {lab: removal_of(_REF_AX[lab]) for lab in REF_LABELS}
LOW_LINE = 0.8
REF_LOW = [lab for lab in REF_LABELS if REF_REMOVAL[lab] < LOW_LINE]
REF_NORMAL = [lab for lab in REF_LABELS if REF_REMOVAL[lab] >= LOW_LINE]
REF_R50 = [
    lab for lab in REF_LABELS if REF_RUNS[lab]["rate"] == fl.DEFAULT_RATE and REF_RUNS[lab]["kind"] != "per-visit"
]
REF_VISIT = [lab for lab in REF_LABELS if REF_RUNS[lab]["kind"] == "per-visit"]

END = fetch_json(ex.END_REF)
RUNS: dict[str, dict] = {} if END is None else {r["label"]: r for r in END["runs"]}
LABELS = list(RUNS)
EVIDENCE = {} if END is None else {r["label"]: r for r in fetch_json(ex.EVIDENCE_REF)["runs"]}
ROUTES = {} if END is None else {r["label"]: r for r in fetch_json(ex.ROUTES_REF)["runs"]}
AXES = {} if END is None else {r["label"]: r for r in fetch_json(ex.AXES_REF)["runs"]}
TRAJ = {} if END is None else fetch_json(ex.TRAJ_REF)
ALONG: dict[str, dict[int, dict]] = {}
if END is not None:
    for _r in fetch_json(ex.ALONG_REF)["runs"]:
        ALONG.setdefault(_r["label"], {})[_r["epoch"]] = _r
REMOVAL = {lab: removal_of(AXES[lab]) for lab in LABELS}


def of_condition(name: str) -> list[str]:
    return [lab for lab in LABELS if RUNS[lab]["kind"] == name]


def share(end: dict, routes: dict, edit: str) -> float:
    """The drop on `difference` under *edit*, as a share of the way from the clean score to the target null."""
    edits = end["edits"]
    return float((edits if edit in edits else routes["edits"])[edit][D])


def alpha_gap(end: dict, s: int = 3) -> float:
    """α at the example answers on the labelled training contexts less the unlabelled `difference` ones, slice *s*."""
    return float(end["alpha"]["labelled"]["answers"][s] - end["alpha"]["unlabelled"]["answers"][s])


# --- Formatting -----------------------------------------------------------------------------------------------


def num(v: float, spec: str = ".2f") -> str:
    half = 0.5 * 10 ** -int(spec[-2])
    return f"{0.0 if abs(v) < half else v:{spec}}".replace("-", "−")


def fmt(values, spec: str = ".2f") -> str:
    v = np.asarray(list(values), float)
    if len(v) == 1:
        return num(float(v[0]), spec)
    return f"{num(float(v.mean()), spec)} ({num(float(v.min()), spec)} to {num(float(v.max()), spec)})"


def table_html(head: list[str], rows: list[list[str]], caption: str) -> str:
    def code(c: str) -> str:
        return re.sub(r"`([^`]+)`", r"<code>\1</code>", c)

    head, rows = [code(h) for h in head], [[code(c) for c in r] for r in rows]
    ths = "".join(f"<th{' class=num' if i else ''}>{h}</th>" for i, h in enumerate(head))
    body = "".join(
        "<tr>" + "".join(f"<td{' class=num' if i else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows
    )
    table = f'<table class="report-table dense"><thead><tr>{ths}</tr></thead><tbody>{body}</tbody></table>'
    return figure_html(table, caption=caption, class_="report-figure")


N_REF_LOW_R50 = sum(lab in REF_LOW for lab in REF_R50)

# %%

rf"""
# Making the anchor reliable under a fixed label draw

/// tip |
<!-- lede -->
TODO: the lede, once the first sections have results.
///

The [fixed-labels](/docs/m2/fixed-labels/report.py) experiment found that when the labels are one fixed draw at 1/50, held for the whole run, a few runs in eight end with the edit removing much less of `difference` than the rest. The [low-runs](/docs/m2/low-runs/report.py) re-analysis found where the shortfall sits: every run writes the evidence that an example fits `difference` twice, along e₁ and along one direction off it that the loss made on its own, and a low run is one whose reader blocks take more of it from the off-axis part. Nothing in training sees that choice. This page tries changes to the recipe that might tilt it, one or two at a time, at two fresh seeds each, and grows a section per change.

Two seeds cannot show a rare event going away, so each run is scored on measurements that move in every run: how much of the way the full edit takes, how much of the op still reaches the reader off the axis, how the evidence divides between e₁ and the rest, and how far the writer treats the labelled contexts apart from the unlabelled ones. The {len(REF_LABELS)} stored runs of the fixed-labels and fixed-confirm experiments give each measurement its reference range, with the {len(REF_LOW)} low runs among them shown apart.
"""

# %%

rf"""
## Observations

- [Sparing the anti term on `difference` contexts (E1)](#sparing-the-anti-term-on-difference-contexts-e1): TODO.
- [An earlier pull (E2)](#an-earlier-pull-e2): TODO.

## Scope and method

This is an exploratory study, with no preregistration and no gate. Each condition is the recipe of record, `τ_ℓ fixed`, trained for 400 epochs at seeds {ex.SEEDS[0]} and {ex.SEEDS[1]} with one fixed label draw at 1/50 per seed, as the fixed-labels experiment drew them, and one change. The seeds are apart from those of D2.2 and of the comparison that D2.3 will run, so nothing here is reused there. Runs are compared as two samples, not as pairs: the two runs of a condition against the stored runs of the recipe.

The reference runs are the {len(REF_R50)} fixed 1/50 runs of fixed-labels (its main runs and its crossed runs) and the {len(REF_VISIT)} per-visit runs of fixed-confirm, all scored by the low-runs experiment, plus its fixed 1/10 and 1/25 runs where a table shows them. Of the fixed 1/50 runs, {N_REF_LOW_R50} are low (removal under {LOW_LINE}). Their seeds (712 to 719) differ from the seeds here, and the main fixed-labels runs trained on L4 cards where the runs here train on L40S cards, so a difference between a new run and the reference range should be read against the seed range of the reference, which the tables give.

One change per condition means the sections do not combine; a change that helps here is a candidate for a confirmation at eight seeds, and nothing more.

## The measurements

Every measurement is the low-runs experiment's, on the end checkpoint unless a section says otherwise, and on the 14,000 held-out contexts of ex-2.2.21.

Removal
:   How much of `difference` the full e₁ edit removes, beyond what the same edit removes along a typical other axis: the drop on `difference` as a share of the way from the clean score to the target null, less the median drop under the same edit along each of the other 63 axes. Higher is better; the recipe's reference runs sit near 0.88, and a low run under 0.8.

Full edit share
:   The same drop with no baseline: the share of the way the full e₁ edit takes. The baseline takes about a tenth off every run alike, so this is the continuous form of removal, and the measurement the sections lean on.

Edited match on fitting contexts
:   How often the edited model still gets the query right on the held-out `difference` contexts whose three examples all fit `difference`. What the edit misses comes from these contexts, so this is the most direct measurement of what still reaches the reader off the axis. Lower is better.

e₁ share of the evidence
:   Of the difference between the mean state of a fitting example and of a non-fitting one at the answer, the share of its squared length that lies along e₁, at slice 3. Higher means the evidence is written more on the axis and less off it.

Labelled gap
:   α at the example answers (slice 3) on the labelled training contexts, less α on the unlabelled `difference` training contexts. Zero means the writer treats the two sets alike; the fixed 1/50 reference runs end a few hundredths apart.

Spill
:   The largest drop the full edit causes on any other op, as a share of that op's way to its target null, net of the median over the other axes. Lower is better.

Task
:   Expected exact match on the clean pass, averaged over the other six ops. The recipe's reference runs set the range.
"""

# %%

if END is None:
    stop("Results to come: the runs have not been published yet.")

# %%

r"""
## Sparing the anti term on `difference` contexts (E1)

Under a fixed draw, the pull reaches the labelled `difference` contexts and the anti term presses e₁ down on every other position for the whole run, the 49 in 50 unlabelled `difference` contexts included. The two terms act on disjoint sets of contexts, so the writer can satisfy both at once by telling the labelled contexts apart rather than writing the op onto e₁ wherever it appears, and the reference runs do end with more e₁ on their labelled contexts than on the rest (the labelled gap). Under the per-visit draw the same context is pulled on some epochs and pushed on others, so no such compromise exists. This section leaves every true `difference` context out of the anti term. That uses the op of contexts the labeller never saw, so it is an oracle: it asks whether the lever moves anything, before a label-free form of it is built. If it does, the evidence should move onto e₁ (a higher e₁ share, a smaller labelled gap) and less of the op should reach the reader off the axis.

TODO: the table and figure, what we saw, and what we make of it.
"""

# %%

r"""
## An earlier pull (E2)

The readers of a low run and its twin part by epoch 16 to 32 (E1 of low-runs), while the recipe's pull is still ramping in with the learning rate over the first 40 epochs: at epoch 16, α at the example answers is near zero in every run, so the readers begin forming on the task's off-axis cue alone, and e₁ arrives afterwards. This section ramps the anchor weight in over 10 epochs instead, with everything else as in the recipe, so that e₁ carries the op before the readers settle. The per-visit runs share the recipe's schedule and seldom end low, so timing cannot be the whole account; the question is whether it tilts the odds.

TODO: the table and figure, what we saw, and what we make of it.
"""

# %%

r"""
## Discussion

TODO.
"""

# %%

r"""
## References

[fixed-labels](/docs/m2/fixed-labels/report.py)
:   With one label draw held for the run, the anchor settles at every rate, but a few runs in eight end well below the rest in removal, and which runs do so moves when a run is trained again with slightly different arithmetic.

[low-runs](/docs/m2/low-runs/report.py)
:   The evidence that an example fits `difference` lies partly on e₁ and partly along one direction off it, and a low run is one whose reader blocks take more from the off-axis part, which the edit never touches.

[fixed-confirm](/docs/m2/fixed-confirm/report.py)
:   `τ_ℓ fixed`, with the per-visit label draw, keeps the anchor on all eight runs at seeds 712 to 719 with removal near 0.9, and is the recipe of record for D2.2.

[ex-2.2.21](/docs/m2/ex-2.2.21/report.py)
:   The in-context grammar with three examples and its held-out set of 14,000 contexts, 2,000 per op.
"""
