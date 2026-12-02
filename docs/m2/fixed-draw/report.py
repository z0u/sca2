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

import matplotlib.pyplot as plt
import numpy as np

import experiment as ex
from mini.lit import memo, stop
from mini.store import project_store
from mini.vis import figure_html, light_dark, themed

# --- The stored results ---------------------------------------------------------------------------------------


def fetch_optional(ref: str) -> Any | None:
    """The JSON a ref points at, or None when nothing has been published under it yet."""
    store = project_store()
    art = store.get_refs([ref]).get(ref)
    if art is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        return json.loads(Path(store.get(art, Path(tmp) / "results.json")).read_text())


def fetch_json(ref: str) -> Any:
    """The JSON a ref points at; the ref must exist (the reference experiments are published)."""
    out = fetch_optional(ref)
    if out is None:
        raise KeyError(f"no artifact at {ref}")
    return out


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

END = fetch_optional(ex.END_REF)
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


def both(values, spec: str = ".2f") -> str:
    """Two or more values spelled out: "0.96 and 0.98"."""
    return " and ".join(num(float(v), spec) for v in values)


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
We tried eight changes to the recipe under a fixed label draw, at two fresh seeds each, and none of them made the edit remove more. Leaving the true `difference` contexts out of the anti term seems to change nothing, and ramping the pull in faster lost the anchor on one seed of two. The other six are forms of one term, $\Omega_\Delta$, that asks the difference of class means to lie on $e_1$; given a loose contrast it moved syntax tokens or the pool rather than the answers, and given the contrast we meant it widened the gap between the labelled and unlabelled `difference` contexts.
///

In place of the pull, the term held a weaker anchor at either weight. The shortfall does not look like something a term on the writer can fix with the labels a fixed draw gives.

The [fixed-labels](/docs/m2/fixed-labels/report.py) experiment found that under one fixed label draw at 1/50, held for the whole run, a few runs in eight end with the edit removing much less of `difference` than the rest. The [low-runs](/docs/m2/low-runs/report.py) re-analysis found where the shortfall sits.

Every run writes the evidence that an example fits `difference` along one direction, which lies partly on $e_1$ and partly along an off-axis direction that the loss made on its own. In a low run, the reader blocks take more of that evidence from the off-axis part, and nothing in training sees that choice. This page tries changes to the recipe that might tilt it, one at a time, with one section per change.

Two seeds cannot show a rare event going away, so we score each run on measurements that vary in every run: how much of the way the full edit takes, how much of the op still reaches the reader off the axis, how the evidence divides between $e_1$ and the rest, and how differently the writer treats the labelled and unlabelled contexts. The {len(REF_LABELS)} stored runs of the fixed-labels and fixed-confirm experiments give each measurement its reference range, with the {len(REF_LOW)} low runs among them (across all label rates) shown apart.
"""

# %%

rf"""
## Observations

- [Sparing the anti term on `difference` contexts (E1)](#sparing-the-anti-term-on-difference-contexts-e1): we left every true `difference` context out of the anti term. Both runs stayed in the normal range on every measurement, and none seems to have moved. The labelled gap and the $e_1$ share of the evidence match the reference runs, so the anti term is not what makes the writer treat the labelled contexts differently.
- [An earlier pull (E2)](#an-earlier-pull-e2): we ramped the pull in over 10 epochs instead of 40. On one seed, $e_1$ was in place by epoch 16 and the run ended normal. On the other, the anchor was lost outright; the pool temperature was still soft when the pull reached full weight.
- [Anchoring the difference of class means (E3)](#anchoring-the-difference-of-class-means-e3): we added a term that asks the difference between the pooled labelled states and the mean unlabelled state to lie on $e_1$. The term was satisfied by moving the unlabelled positions a little way down the axis, syntax tokens included. The $e_1$ share of the evidence stayed where it was, and removal seems to have suffered on one seed of two.
- [The second class at the answers (E4)](#the-second-class-at-the-answers-e4): an oracle with $z_{{\neg c}}$ narrowed to the answers of the unlabelled lines. The pool of the pull is free to move within the labelled line, and it left the answers for the first token of each equation. So the two classes came to differ by role, and the term wrote the role onto $e_1$. Every answer, of every op, moved to about −0.3 on the axis; the $e_1$ share of the evidence fell to zero; and the edit spilled onto the other ops.
- [The term in place of the pull (E5)](#the-term-in-place-of-the-pull-e5): $\Omega_\Delta$ with the weight of the pull set to zero. Both runs kept an anchor, but a weaker one. α at the answers was a half to two thirds of the reference value, the $e_1$ share was under every reference run, and raw removal was low on one seed. The term alone does less than the pull.
- [Both classes at the answers (E6)](#both-classes-at-the-answers-e6): an oracle with both classes at the answers. The $e_1$ share of the evidence rose above every reference run, and on one seed the edit removed less than in any kept run before E8. The labelled gap opened to ten times the reference median.
- [Matched pooling (E7)](#matched-pooling-e7): the label-free form, which pools each unlabelled line at the position most like the labelled pool. The same gap opened, more gently, and removal ended under every reference run on both seeds.
- [A heavier weight without the pull (E8)](#a-heavier-weight-without-the-pull-e8): E5 at five times the weight. The direction of $z_c - z_{{\neg c}}$ tightened, and α at the answers fell to a quarter. Removal ended low on one seed and near zero on the other.

## Scope and method

This is an exploratory study, with no preregistration and no gate. Each condition is the recipe of record, `$\tau_\ell$ fixed`, with one change. It trains for 400 epochs at seeds {ex.SEEDS[0]} and {ex.SEEDS[1]}, with one fixed label draw at 1/50 per seed, drawn as in the fixed-labels experiment. These seeds are separate from those of D2.2 and of the comparison that D2.3 will run, so nothing here is reused there. Runs are compared as unpaired samples: the two runs of a condition against the stored runs of the recipe.

The reference runs are the {len(REF_R50)} fixed 1/50 runs of fixed-labels (its main runs and its crossed runs) and the {len(REF_VISIT)} per-visit runs of fixed-confirm, all scored by the low-runs experiment, plus its fixed 1/10 and 1/25 runs where a table shows them. Of the fixed 1/50 runs, {N_REF_LOW_R50} are low (removal under {LOW_LINE}).

The reference seeds (712 to 719) differ from the seeds here, and the main fixed-labels runs trained on L4 cards where the runs here train on L40S cards. So judge a difference between a new run and the reference range against the seed range of the reference, which the tables give.

Each condition makes one change, so the sections do not combine, and two seeds can show a change that helps or one that costs an anchor, no more.

## The measurements

Every measurement comes from the low-runs experiment, taken on the end checkpoint unless a section says otherwise, and on the 14,000 held-out contexts of ex-2.2.21.

Removal
:   How much of `difference` the full $e_1$ edit removes, beyond what the same edit removes along a typical other axis. It is the drop on `difference` as a share of the way from the clean score to the target null, less the median drop under the same edit along each of the other 63 axes. Higher is better; the reference runs of the recipe sit near 0.88, and a low run under 0.8.

Raw removal
:   The same drop with no baseline: the share of the way the full $e_1$ edit takes. The baseline takes about a tenth off every run alike, so this is the continuous form of removal. The sections rely on it most.

Edited match on fitting contexts
:   How often the edited model still gets the query right on the held-out `difference` contexts whose three examples all fit `difference`. What the edit misses comes from these contexts, so this is the most direct measurement of what still reaches the reader off the axis. Lower is better.

$e_1$ share of the evidence
:   Take the mean state at the answer for fitting examples, and subtract the mean for non-fitting ones. This is the share of the squared length of that difference that lies along $e_1$, at slice 3. Higher means the evidence is written more on the axis and less off it.

Labelled gap
:   α at the example answers (slice 3) on the labelled training contexts, less α on the unlabelled `difference` training contexts. Zero means the writer treats the two sets alike; the fixed 1/50 reference runs end a few hundredths apart.

Spill
:   The largest drop in expected match the edit causes on any other op, at any dose, net of the median over the other axes. Lower is better; the D2.2 criterion is 0.02.

Task
:   Expected exact match on the clean pass, averaged over the other six ops. The reference runs of the recipe set the range.
"""

# --- The measurements, per run ----------------------------------------------------------------------------------


def n_fit_of() -> np.ndarray:
    """How many examples of each held-out `difference` context fit `difference`, from the corpus itself: the
    posterior table says whether an example's answer is one `difference` gives for its operands.
    """
    from sca.compute.data_pipelines import load_data
    from sca.data.named_colors import WordTokenizer
    from sca.data.ops import PALETTE
    from mini.store import get, get_ref, store_context

    with tempfile.TemporaryDirectory() as tmp, store_context(project_store()):
        holdout = get_ref(ex.ex2221.HOLDOUT_REF.format(key=ex.ex2222.MAIN_KEY))
        corpus = get_ref(ex.ex2221.CORPUS_REF.format(key=ex.ex2222.MAIN_KEY))
        assert holdout is not None and corpus is not None
        ho = ex.ex2216.load_holdout(get(holdout, Path(tmp) / "holdout.npz"), ex.K)
        _, meta = load_data(get(corpus, Path(tmp) / "corpus"))
    tok = WordTokenizer(meta.tokenizer_config)
    color_ids = np.array([tok.stoi[n] for n in PALETTE])
    tok2color = np.full(len(tok.itos), -1)
    tok2color[color_ids] = np.arange(len(PALETTE))
    P = ex.ex2216._get_posterior()
    table = P.build_table(ex.ex2218.table_of(OPS))
    y = tok2color[ho.tokens[:, list(lo.ANSWERS)]]
    a = tok2color[ho.tokens[:, [lo.UNIT * i for i in range(ex.K)]]]
    b = tok2color[ho.tokens[:, [lo.UNIT * i + 2 for i in range(ex.K)]]]
    fits = np.asarray(table.lookup(a * len(PALETTE) + b, y))[D] > 0
    return fits.sum(axis=1)[ho.op_ids == D]


N_FIT = n_fit_of()
TRACK_SLICE = 3
MEASURES = ("removal", "raw removal", "edited match, fitting", "e₁ share", "labelled gap", "spill", "task")
ARROWS = {"removal": "↑", "raw removal": "↑", "edited match, fitting": "↓", "e₁ share": "↑", "labelled gap": "→ 0", "spill": "↓", "task": ""}  # fmt: skip


def measures_of(end: dict, routes: dict, evidence: dict, axes: dict) -> dict[str, float]:
    """The seven measurements of one run, from the low-runs suite and the axis scoring."""
    clean, null = np.array(axes["clean"]), np.array(axes["null"])
    net = net_of(axes["drop"])  # (doses, ops), in expected match
    return {
        "removal": float(net[FULL, D] / (clean[D] - null[D])),
        "raw removal": share(end, routes, "every slice"),
        "edited match, fitting": float(np.asarray(end["per_context"]["edited"])[N_FIT == ex.K].mean()),
        "e₁ share": float(evidence["slices"][str(TRACK_SLICE)]["e1_share_of_mean_difference"]),
        "labelled gap": alpha_gap(end, TRACK_SLICE),
        "spill": float(net[:, OTHER].max()),
        "task": float(clean[OTHER].mean()),
    }


REF = {lab: measures_of(REF_END[lab], REF_ROUTES[lab], REF_EVIDENCE[lab], _REF_AX[lab]) for lab in REF_LABELS}
NEW = {lab: measures_of(RUNS[lab], ROUTES[lab], EVIDENCE[lab], AXES[lab]) for lab in LABELS}
GROUPS: list[tuple[str, list[str]]] = [
    ("per-visit", REF_VISIT),
    ("fixed 1/50", REF_R50),
]
SHOWN = {
    "spared-oracle": "spared anti",
    "early-pull": "early pull",
    "mean-diff": "mean-diff",
    "mean-diff-answers": "mean-diff, answers",
    "mean-diff-only": "mean-diff alone",
    "mean-diff-answers-both": "mean-diff, both at answers",
    "mean-diff-matched": "mean-diff, matched",
    "mean-diff-only-5": "mean-diff alone ×5",
}


def group_rows(groups: list[tuple[str, list[str]]], measures: tuple[str, ...]) -> list[list[str]]:
    rows = []
    for name, labs in groups:
        src = {**REF, **NEW}
        rows.append(
            [
                f"{name} ({len(labs)} runs)" if len(labs) > 1 else name,
                *(fmt(src[lab][m] for lab in labs) for m in measures),
            ]
        )
    return rows


def condition_table(
    names: list[str], caption: str, measures: tuple[str, ...] = MEASURES, reference: bool = True
) -> str:
    """Each run of the named conditions, one row apiece, under the reference groups (the fixed 1/50 runs split into
    normal and low, and the per-visit runs) unless *reference* is off.
    """
    head = ["run", *(f"{m} {ARROWS[m]}".strip() for m in measures)]
    rows = (
        []
        if not reference
        else group_rows(
            [
                ("fixed 1/50, normal", [lab for lab in REF_R50 if lab in REF_NORMAL]),
                ("fixed 1/50, low", [lab for lab in REF_R50 if lab in REF_LOW]),
                ("per-visit", REF_VISIT),
            ],
            measures,
        )
    )
    for name in names:
        for lab in of_condition(name):
            rows.append([f"{SHOWN[name]} at {RUNS[lab]['model_seed']}", *(num(NEW[lab][m]) for m in measures)])
    return table_html(head, rows, caption)


# --- Figures --------------------------------------------------------------------------------------------------


def rule() -> str:
    return light_dark("#333", "#ddd")


def ghost() -> str:
    return light_dark("#bbb", "#555")


def ink_low() -> str:
    return light_dark("#b2182b", "#ff7f7f")


def ink_normal() -> str:
    return light_dark("#2166ac", "#7fb2f0")


def ink_new() -> str:
    return light_dark("#1b7837", "#7fd4a0")


def ink_visit() -> str:
    return light_dark("#666", "#aaa")


DOT_MEASURES = ("raw removal", "edited match, fitting", "e₁ share", "labelled gap", "spill")


def dots_figure(names: list[str], name: str) -> str:
    """One panel per measurement: the reference groups as columns of faded marks (low runs in red), and each named
    condition as a column of its own, with the seed mean on top.
    """
    cols = [("per-visit", REF_VISIT, "visit"), ("fixed 1/50", REF_R50, "ref")] + [(SHOWN[n], of_condition(n), "new") for n in names]  # fmt: skip
    src = {**REF, **NEW}
    data = {
        "measures": list(DOT_MEASURES),
        "columns": [
            {"name": c, "kind": k, "values": {m: [src[lab][m] for lab in labs] for m in DOT_MEASURES}, "low": [lab in REF_LOW for lab in labs]}
            for c, labs, k in cols
        ],
    }  # fmt: skip
    new = [lab for n in names for lab in of_condition(n)]
    normal_lo, normal_hi = (f(REF[lab]["raw removal"] for lab in REF_R50 if lab in REF_NORMAL) for f in (min, max))
    n_in = sum(normal_lo <= NEW[lab]["raw removal"] <= normal_hi for lab in new)
    alt = f"""
        {n_in} of the {len(new)} new runs {"sits" if n_in == 1 else "sit"} inside the normal fixed 1/50 range on the raw removal, and
        {len(new) - n_in} outside it.
        Five panels, one per measurement, each with one column per group: the per-visit reference runs, the fixed
        1/50 reference runs with the low runs in red, and {" and ".join(SHOWN[n] for n in names)} in green. Raw
        removal: the new runs sit at {fmt(NEW[lab]["raw removal"] for lab in new)} against
        {fmt(REF[lab]["raw removal"] for lab in REF_R50 if lab in REF_NORMAL)} for the normal fixed runs.
        Edited match on fitting contexts: {fmt(NEW[lab]["edited match, fitting"] for lab in new)} against
        {fmt(REF[lab]["edited match, fitting"] for lab in REF_R50 if lab in REF_NORMAL)}. e₁ share of the evidence:
        {fmt(NEW[lab]["e₁ share"] for lab in new)} against {fmt(REF[lab]["e₁ share"] for lab in REF_R50)}. Labelled
        gap: {fmt(NEW[lab]["labelled gap"] for lab in new)} against {fmt(REF[lab]["labelled gap"] for lab in REF_R50)}.
        Spill: {fmt(NEW[lab]["spill"] for lab in new)} against {fmt(REF[lab]["spill"] for lab in REF_R50)}.
    """
    return dots_draw(data, name, alt)


@memo
def dots_draw(data: dict, name: str, alt_text: str) -> str:
    @themed(
        name=f"fixed-draw-{name}-dots",
        alt_text=alt_text,
        caption="""
            **Each run against the reference runs.** One panel per measurement, one column per group, one mark per run,
            with the group mean as a short bar. Grey circles are the per-visit runs of fixed-confirm; squares are the
            fixed 1/50 runs of fixed-labels, the low runs (removal under 0.8) in red and the rest in blue; green
            diamonds are the runs of this section.
        """,
    )
    def _plot() -> plt.Figure:
        measures = data["measures"]
        fig, axes = plt.subplots(1, len(measures), figsize=(1.45 * len(measures), 2.6), layout="constrained")
        rng = np.random.default_rng(0)
        for ax, m in zip(axes, measures, strict=True):
            for i, col in enumerate(data["columns"]):
                v = np.asarray(col["values"][m])
                x = i + rng.uniform(-0.18, 0.18, size=len(v))
                if col["kind"] == "visit":
                    ax.plot(x, v, "o", ms=3, color=ink_visit(), alpha=0.6, mew=0, zorder=2)
                elif col["kind"] == "ref":
                    low = np.asarray(col["low"])
                    ax.plot(x[~low], v[~low], "s", ms=3, color=ink_normal(), alpha=0.55, mew=0, zorder=2)
                    ax.plot(x[low], v[low], "s", ms=3, color=ink_low(), alpha=0.8, mew=0, zorder=3)
                else:
                    ax.plot(x, v, "D", ms=4, color=ink_new(), alpha=0.95, mew=0, zorder=4)
                ax.hlines(v.mean(), i - 0.3, i + 0.3, color=rule(), lw=0.9, zorder=5)
            ax.set_xticks(range(len(data["columns"])))
            ax.set_xticklabels([c["name"] for c in data["columns"]], fontsize=5.5, rotation=30, ha="right")
            ax.set_title(m, fontsize=7)
            ax.tick_params(labelsize=6)
            ax.set_xlim(-0.6, len(data["columns"]) - 0.4)
            if m == "labelled gap":
                ax.axhline(0, color=ghost(), lw=0.6, zorder=1)
        return fig

    return _plot()


REF_ALONG: dict[str, dict[int, dict]] = {}
for _r in fetch_json(lo.ALONG_REF)["runs"]:
    REF_ALONG.setdefault(_r["label"], {})[_r["epoch"]] = _r
REF_EPOCHS = sorted(next(iter(REF_ALONG.values())))


def along_series(along: dict[int, dict]) -> dict[str, list]:
    epochs = sorted(along)
    return {
        "epoch": epochs,
        "raw removal": [float(along[e]["edits"]["every slice"][D]) for e in epochs],
        "labelled gap": [alpha_gap(along[e], TRACK_SLICE) for e in epochs],
        "alpha": [float(along[e]["alpha"]["held-out difference"]["answers"][TRACK_SLICE]) for e in epochs],
    }


def along_figure(names: list[str], name: str) -> str:
    """The raw removal, α at the answers and the labelled gap along training: the runs of the named conditions
    over the fixed 1/50 reference runs as ghosts (low runs in red).
    """
    data = {
        "ref": {lab: along_series(REF_ALONG[lab]) for lab in REF_R50 if lab in REF_ALONG},
        "low": [lab for lab in REF_R50 if lab in REF_LOW],
        "new": {lab: along_series(ALONG[lab]) for n in names for lab in of_condition(n)},
    }
    new = list(data["new"])
    n_kept = sum(data["new"][lab]["alpha"][-1] > 0.3 for lab in new)
    alt = f"""
        {n_kept} of the {len(new)} new runs {"ends" if n_kept == 1 else "end"} with α at the answers above 0.3 and {len(new) - n_kept} below it.
        Three panels along training (epochs 16 to 400): the raw removal, α at the example answers, and the
        labelled gap. The fixed 1/50 reference runs are thin lines, the low ones in red, and the runs of this section
        are thick green lines. At the end the new runs reach a raw removal of
        {fmt(data["new"][lab]["raw removal"][-1] for lab in new)}, α of
        {fmt(data["new"][lab]["alpha"][-1] for lab in new)} against
        {fmt(data["ref"][lab]["alpha"][-1] for lab in data["ref"])} for the reference, and a labelled gap of
        {fmt((data["new"][lab]["labelled gap"][-1] for lab in new), ".3f")}.
    """
    return along_draw(data, name, alt)


@memo
def along_draw(data: dict, name: str, alt_text: str) -> str:
    @themed(
        name=f"fixed-draw-{name}-along",
        alt_text=alt_text,
        caption="""
            **Along training.** **Left:** the share of the way the full $e_1$ edit takes, at each kept checkpoint.
            **Middle:** α at the example answers of the held-out `difference` contexts, slice 3. **Right:** the
            labelled gap, α on the labelled training contexts less α on the unlabelled `difference` ones. Thin lines
            are the fixed 1/50 reference runs, the low runs in red; thick green lines are the runs of this section.
        """,
    )
    def _plot() -> plt.Figure:
        keys = ("raw removal", "alpha", "labelled gap")
        titles = ("raw removal ↑", "α at the answers", "labelled gap")
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), layout="constrained")
        for ax, k, t in zip(axes, keys, titles, strict=True):
            for lab, s in data["ref"].items():
                low = lab in data["low"]
                ax.plot(s["epoch"], s[k], color=ink_low() if low else ink_normal(), lw=0.5, alpha=0.6 if low else 0.35, zorder=2 if low else 1)  # fmt: skip
            for s in data["new"].values():
                ax.plot(s["epoch"], s[k], color=ink_new(), lw=1.4, marker="D", ms=2.5, mew=0, zorder=4)
            ax.set_title(t, fontsize=7)
            ax.set_xlabel("epoch", fontsize=7)
            ax.tick_params(labelsize=6)
            if k == "labelled gap":
                ax.axhline(0, color=ghost(), lw=0.6, zorder=0)
        return fig

    return _plot()


# %%

if END is None:
    stop("Results to come: the runs have not been published yet.")

# %%

r"""
## Sparing the anti term on `difference` contexts (E1)

Under a fixed draw, the pull reaches only the labelled `difference` contexts, while the anti term counters $e_1$ on every other position for the whole run, including the 49 in 50 `difference` contexts that are unlabelled. With the two terms on disjoint sets of contexts, the writer can satisfy both by telling the labelled contexts apart, rather than writing the op onto $e_1$ wherever it appears.

The reference runs do end with more $e_1$ on their labelled contexts than on the rest (the labelled gap). Under the per-visit draw, the same context is pulled on some epochs and pushed on others, so no such compromise exists.

This section leaves every true `difference` context out of the anti term. That uses the op of contexts the labeller never saw, so it is an oracle,[^oracle] asking whether the lever moves anything before we build a label-free form of it. If it does, more of the evidence should move onto $e_1$ (a higher $e_1$ share, a smaller labelled gap), and less of the op should reach the reader off the axis.

[^oracle]: Oracle: a version of a method given information it would not have in practice (here, the true op of unlabelled contexts), used to test whether the idea can work at all.

The table gives the two runs under the reference groups. The first figure places each run among the reference runs, one panel per measurement; the second follows the runs along training over the reference runs.
"""

# %%

condition_table(
    ["spared-oracle"],
    "**The spared anti term against the reference.** Each run of the condition, under the reference groups as ranges (low "
    "to high over the group's runs). Arrows give the direction that would mean an improvement.",
)

# %%

dots_figure(["spared-oracle"], "e1-dots")

# %%

along_figure(["spared-oracle"], "e1-along")

# %%

rf"""
Both runs end in the normal range on every measurement. Raw removal is {both(NEW[lab]["raw removal"] for lab in of_condition("spared-oracle"))}, in the upper half of the normal reference runs, and the edited model gets the fitting contexts right about as seldom as they do. Spill and the task are where the recipe leaves them.

The $e_1$ share of the evidence stays at {num(np.mean([NEW[lab]["e₁ share"] for lab in of_condition("spared-oracle")]))} on both runs, where every reference run sits, low and normal alike. The labelled gap stays too, at {both((NEW[lab]["labelled gap"] for lab in of_condition("spared-oracle")), ".3f")}, in the middle of the fixed 1/50 reference range. Along training, it opens by epoch 32 and widens over the anneal, as the gaps of the reference runs do.

So the lever seems not to have moved the evidence. With the anti term lifted from every `difference` context, the writer still puts a little more $e_1$ on the contexts it is pulled on than on the rest, so the gap must come from the pull itself. The writer fits the two percent of `difference` contexts that the pull reaches a little more closely than the unlabelled ones, whether or not the anti term counters those.

The $e_1$ share did not move either, so the division of the evidence between $e_1$ and the off-axis direction seems to be set by the task loss, not by what the anti term touches.

Two normal runs say little about the low rate on their own. With {N_REF_LOW_R50} of {len(REF_R50)} reference runs low, two normal runs come up about half the time by chance. But taken with the unmoved measurements, there is no sign here that sparing the anti term would lower the rate.
"""

# %%

r"""
## An earlier pull (E2)

<!-- REVIEW: was "the readers of a low run and its twin part by epoch 16 to 32 (E1 of low-runs)". Low-runs E1 has
removal parting by epoch 32 in one twin pair and at about epoch 100 in the other; its epoch-16 figure is the distance
between the twins' weights, not the readers. Verify: low-runs E1, the paragraph on seeds 715 and 719. -->
In one of the two twin pairs of low-runs (E1 there), removal parts by epoch 32, while the recipe's pull is still ramping in with the learning rate over the first 40 epochs; in the other pair it parts at about epoch 100. At epoch 16, α at the example answers is near zero in every run, so the readers begin forming on the off-axis cue of the task alone, and $e_1$ arrives afterwards. This section ramps the anchor weight in over 10 epochs instead, with everything else as in the recipe, so that $e_1$ carries the op before the readers settle. The per-visit runs share the recipe's schedule and seldom end low, so timing cannot be the whole account; the question is whether it tilts the odds.

The table and figures are laid out as in E1; the runs to follow are the two green ones, which part early in training.
"""

# %%

condition_table(
    ["early-pull"],
    "**The earlier pull.** Each run of the condition; the reference groups are in the E1 table.",
    reference=False,
)

# %%

dots_figure(["early-pull"], "e2-dots")

# %%

along_figure(["early-pull"], "e2-along")

# %%

_E2 = {RUNS[lab]["model_seed"]: along_series(ALONG[lab]) for lab in of_condition("early-pull")}
_E2_AT = {e: i for i, e in enumerate(_E2[900]["epoch"])}

rf"""
The two seeds went opposite ways. At seed 900 the earlier pull did what it was meant to: at epoch 16, α at the example answers was {num(_E2[900]["alpha"][_E2_AT[16]])}, against about 0.05 for the reference runs, and the raw removal was already {num(_E2[900]["raw removal"][_E2_AT[16]])}. The run ends in the normal range on every measurement.

At seed 901 the anchor was lost. α at the answers reached {num(_E2[901]["alpha"][_E2_AT[32]])} at epoch 32, fell to zero by epoch 64, and stayed there, so the end edit removes nothing from `difference`, and the task is untouched. The early call of the loss-rate experiment, made from α at epochs 44 to 64, would have flagged it as lost.

A lost anchor is a different outcome from a low run, and a worse one. The usual 40-epoch ramp of the recipe kept the anchor on all 40 seeds that the fixed-confirm experiment screened to epoch 64, and on all {len(REF_R50)} fixed 1/50 reference runs here, low ones included. The 10-epoch ramp lost one seed of two.

The pool temperature anneals from 1 to 0.1 over the first 40 epochs in both schedules. So with the faster ramp, the pull reached full weight at epoch 10 and acted at full strength through a still-soft pool for thirty epochs. No stored condition has trained with that combination. The lost runs of the anchor-ramp and soft-pool experiments also parted from the kept ones within the first sixty epochs.

Whatever the explanation, an earlier pull on its own is not a safe change to the recipe. A second try at the timing would have to move the temperature anneal along with the weight ramp.
"""

# %%

r"""
## Anchoring the difference of class means (E3)

The $e_1$ edit can only remove the part of the evidence that lies on $e_1$. That part is the difference between the mean state of a fitting example and of a non-fitting one, projected onto the axis. The recipe places the fitting end of that difference on $e_1$ and leaves the other end to the loss. The $e_1$ share shows that the other end sits well off the axis in every run. E1 and E2 changed when and where the writer is pushed, and neither moved that share. So in this section we ask for the difference itself to lie on $e_1$.

One term, $\Omega_\Delta$ for the difference of means, does this with no second anchor:

$$\Omega_{\Delta} = 1 - \cos(e_1, z_c - z_{\neg c})$$

Here $z_c$ is the pooled state of each labelled line, averaged over the labelled lines of the batch. It uses the same pool as the pull, at the same temperature. $z_{\neg c}$ is the mean state over the live positions of the unlabelled lines; these are the positions the anti term already counters. The term needs no role labels. We add it to the recipe at the anchor weight and on the anchor schedule, with everything else unchanged.

If the term works, the $e_1$ share should rise, and less of the op should reach the reader off the axis. The pull and the anti term stay in place, so α and the labelled gap tell us whether the anchor itself held.

The table and figures are laid out as in E1, with the two runs of this section in green. The $e_1$ share is the measure to watch, and raw removal shows what the term cost.
"""

# %%

condition_table(
    ["mean-diff"],
    "**The mean-difference term.** Each run of the condition; the reference groups are in the E1 table.",
    reference=False,
)

# %%

dots_figure(["mean-diff"], "e3-dots")

# %%

along_figure(["mean-diff"], "e3-along")

# %%

_E3 = {RUNS[lab]["model_seed"]: along_series(ALONG[lab]) for lab in of_condition("mean-diff")}
_E3_AT = {e: i for i, e in enumerate(_E3[900]["epoch"])}
_EQ = lambda end, grp: float(end["alpha"][grp]["query ="][1])  # noqa: E731 — α at the query `=`, slice 1
# REVIEW: the term's reading over the last fifty epochs runs 0.01 to 0.10 (TRAJ omega, nonzero steps), so "to two
# tenths" became "to a tenth"; the Observations line says "the unlabelled positions" rather than "every", since the
# stored α covers the answers and the query `=` only. Verify: TRAJ alpha_anchored at the end, every non-answer
# probe position sits at about −0.09 at slice 1, except the first token of the context, which rises to 0.25 to 0.47
# at slice 3.

rf"""
The term did what it asks for, and what it asks for turned out to be too broad to move the evidence; it also seems to have cost some removal. The $e_1$ share of the evidence is {both(NEW[lab]["e₁ share"] for lab in of_condition("mean-diff"))}, inside the reference range. Raw removal ends at {both(NEW[lab]["raw removal"] for lab in of_condition("mean-diff"))}: seed 901 at the low end of the normal range, and seed 900 under every reference run, after a slide through the anneal from about 0.8 at epoch 256, the low-run pattern at a deeper setting rather than a new failure. The rest is in the table: spill, the task, and the labelled gap are about where the reference runs have them.

The term itself trained down. We measured it on the steps that carried a labelled line. It fell from about 0.9 in the first epochs to between a few hundredths and a tenth by the end.

It got there by the route the term allows. $z_{{\neg c}}$ is the mean over every unlabelled position, and most of those are syntax tokens and prompt words rather than answers. So putting $z_c - z_{{\neg c}}$ on $e_1$ means moving that whole mass a little way down the axis, which is what happened, and the answers of the unlabelled contexts, the part of the mass the edit cares about, are too small a share of it to be moved on their own account. α at the query `=` of the held-out contexts is near zero in every reference run, but here it ends at {num(np.mean([_EQ(RUNS[lab], "held-out difference") for lab in of_condition("mean-diff")]))} at slice 1 on both seeds. The trajectory shows the same drop at every other prompt position of the probes, for `difference` and the other ops alike.[^first]

[^first]: One position went the other way. The first token of each context, which has no context of its own, climbed up $e_1$ from epoch 44, to a quarter and a half at slice 3 on the two seeds; in the other runs it stays at a few hundredths. We have no account of that, and it does not bear on the removal result.

The anchor itself came in sooner, since the term also pulls $z_c$ up the axis. α at the answers was {both(_E3[s]["alpha"][_E3_AT[16]] for s in (900, 901))} at epoch 16, against about 0.05 for the reference runs, and it held to the end.

So the contrast this form of the term draws is answers against everything else, and that contrast was already on $e_1$.
"""

# %%

r"""
## The second class at the answers (E4)

E3 drew its contrast against every unlabelled position, and most of those are syntax. The contrast the edit needs is between fitting and non-fitting answers. This section narrows $z_{\neg c}$ to the answers of the unlabelled lines (the position after each `=`). Finding those positions takes the syntax of the grammar, which real text does not give. So this is an oracle like E1: it asks what the term does once its second class is the answers, before anything label-free is built. $z_c$ stays as in E3: the pooled state of each labelled line. The pull pools over the whole line, answers included. Everything else is the recipe of record with $\Omega_\Delta$ added, as in E3.

If the second class was what held E3 back, the $e_1$ share should rise here and the unlabelled `difference` answers should move with the labelled ones.
"""

# %%

condition_table(
    ["mean-diff-answers"],
    "**The mean-difference term with the answers as the second class.** Each run of the condition; the reference groups are in the E1 table.",
    reference=False,
)

# %%

dots_figure(["mean-diff-answers"], "e4-dots")

# %%

along_figure(["mean-diff-answers"], "e4-along")

# %%

_E4 = of_condition("mean-diff-answers")
_ANS = lambda end, grp, s=3: float(end["alpha"][grp]["answers"][s])  # noqa: E731 — α at the answers, slice s
_QUERY_OP1 = 18  # the first token of the query equation in the 24-token probe (six tokens per equation)
_QOP1 = lambda lab, key: float(TRAJ[lab]["traj"][key][-1][3][_QUERY_OP1])  # noqa: E731 — α at the query op1, slice 3
# REVIEW: was "z_c pools the prompt span of the labelled lines ... so the two classes differ by role as well as by
# label". The pull's mask is the whole labelled context (`variant="whole"`, `_context_mask` applies no span), and in
# the kept runs of E1 to E3 its e₁ sits at the answers (`alpha_anchored`, positions 4, 10, 16, 22). The role contrast
# was found, not built in: `alpha_anchored` at the end of E4 has e₁ at the op1 positions and under zero at every
# answer. Verify: TRAJ[lab]["traj"]["alpha_anchored"][-1][3] for the E4 runs against the E1 runs.

rf"""
The term found a shorter route than the one we meant, through the roles. $z_c$ is pooled over the whole labelled line, and the pool follows whichever positions align best, so nothing holds it at the answers. $z_{{\neg c}}$ now holds answers alone. So the term can be satisfied by writing the role onto $e_1$, and it was.

The pool left the answers: on the `difference` probes, $e_1$ at the first token of the query equation ends at {num(np.mean([_QOP1(lab, "alpha_anchored") for lab in _E4]))} at slice 3 ({num(np.mean([_QOP1(lab, "alpha_other") for lab in _E4]))} on the other ops), where every other run here that kept its anchor has it within a few hundredths of zero. And every answer, of `difference` and of the other ops alike, moved to about {num(np.mean([_ANS(RUNS[lab], g) for lab in _E4 for g in ("held-out difference", "held-out other")]), ".1f")} on $e_1$ at slice 3, where the reference runs have the `difference` answers near {num(np.median([_ANS(REF_END[lab], "held-out difference") for lab in REF_R50 if lab in REF_NORMAL]))} and the others near {num(np.median([_ANS(REF_END[lab], "held-out other") for lab in REF_R50 if lab in REF_NORMAL]))}.

Fitting and non-fitting answers now sit at the same place on the axis. The $e_1$ share of the evidence is zero on both seeds, and raw removal ends at {both(NEW[lab]["raw removal"] for lab in _E4)}. The edit now moves every answer, so it spills onto the other ops by {both(NEW[lab]["spill"] for lab in _E4)}, against about zero in every reference run. The task is unharmed. The labelled gap is {both((NEW[lab]["labelled gap"] for lab in _E4), ".3f")}: the labelled and unlabelled `difference` answers moved together, as the oracle asked, down the axis rather than up it.

So the trouble is in the shape of the term rather than its weight: its two classes have to be taken at the same role, fitting answers against non-fitting answers, or the term learns the role in place of the class. Nothing in the term holds $z_c$ at the answers, since the pool of the pull may settle anywhere in the labelled line, so a term on the answers has to hold both classes there.
"""

# %%

r"""
## The term in place of the pull (E5)

E3 and E4 added $\Omega_\Delta$ beside the pull. The pull fixes the fitting end of the arc at $e_1$. $\Omega_\Delta$ fixes the direction of the difference between the two ends, and says nothing about where either end sits. Can the term hold the anchor on its own? This section sets the weight of the pull to zero and keeps $\Omega_\Delta$ at the anchor weight, on the anchor schedule, with the plain second class of E3. The anti term stays.

With no pull, α at the answers may be lower while the edit still works, since the term asks for a direction rather than a position. So raw removal and the $e_1$ share come first here, and α second.
"""

# %%

condition_table(
    ["mean-diff-only"],
    "**The mean-difference term in place of the pull.** Each run of the condition; the reference groups are in the E1 table.",
    reference=False,
)

# %%

dots_figure(["mean-diff-only"], "e5-dots")

# %%

along_figure(["mean-diff-only"], "e5-along")

# %%

_E5 = of_condition("mean-diff-only")

rf"""
The term held an anchor on both seeds, and a weaker one than the pull holds. α at the held-out `difference` answers ends at {both(_ANS(RUNS[lab], "held-out difference") for lab in _E5)} at slice 3, against about {num(np.median([_ANS(REF_END[lab], "held-out difference") for lab in REF_R50 if lab in REF_NORMAL]))} for the reference runs. The $e_1$ share of the evidence is {both(NEW[lab]["e₁ share"] for lab in _E5)}, under every reference run (the lowest is {num(min(REF[lab]["e₁ share"] for lab in REF_LABELS if lab not in REF_LOW and REF[lab]["e₁ share"] > 0))}), and raw removal ends at {both(NEW[lab]["raw removal"] for lab in _E5)}, one run in the low range and one just under the normal range. Spill is {both((NEW[lab]["spill"] for lab in _E5), ".3f")}, a little above the reference range, whose top is {num(max(REF[lab]["spill"] for lab in REF_R50), ".3f")}. The labelled gap and the task are where the reference runs have them.

So the term alone does less than the pull, and in the direction E3 points to. With the plain second class, the shortest way to put $z_c - z_{{\neg c}}$ on $e_1$ is to lower the unlabelled mass. With no pull holding the fitting end up, a smaller α at that end is then enough, and the term ends where it did in E3. That account fits the measurements, though it may not be the whole story. The part of the fitting-against-non-fitting difference that lies on $e_1$ shrank by about as much as α did. The off-axis part stayed in the reference range on one seed and shrank less on the other. So the difference lies less on $e_1$ than in the reference runs, and the edit removes less.
<!-- REVIEW: the causal sentence was bare. Its warrant: the term's own reading ends at 0.045 and 0.055 on the
nonzero steps after epoch 300, where E3 ends at 0.046 and 0.058 (TRAJ omega), and the arc points at slice 3
(EVIDENCE arc_points, fits minus not) give an e₁ part of 0.66 and 0.47 against 0.77 to 0.94 in the normal fixed 1/50
reference, with the off-axis part 0.76 and 0.49 against 0.67 to 0.77. --> Whatever the second class, the pull should stay.
"""

# %%

r"""
## Both classes at the answers (E6)

E4 showed that the two classes of $\Omega_\Delta$ have to be taken at the same role. This section holds them there, using an oracle as E4 did. $z_c$ is the plain mean state over the answers of the labelled lines, and $z_{\neg c}$ is the plain mean over the answers of the unlabelled lines. In both, the answer is found as the position after `=`. The pull stays, pooling over the labelled lines as in the recipe, and $\Omega_\Delta$ is added at the anchor weight as in E3. The term can no longer be satisfied by moving the pool or the syntax. So what it does here is what a class-mean term does when it is given the contrast we meant.
"""

# %%

condition_table(
    ["mean-diff-answers-both"],
    "**The mean-difference term with both classes at the answers.** Each run of the condition; the reference groups are in the E1 table.",
    reference=False,
)

# %%

dots_figure(["mean-diff-answers-both"], "e6-dots")

# %%

along_figure(["mean-diff-answers-both"], "e6-along")

# %%

_E6 = of_condition("mean-diff-answers-both")
_E6S = {RUNS[lab]["model_seed"]: along_series(ALONG[lab]) for lab in _E6}
_E6_AT = {e: i for i, e in enumerate(_E6S[900]["epoch"])}
_LAB = lambda end, s=3: float(end["alpha"]["labelled"]["answers"][s])  # noqa: E731 — α at the labelled answers


def _late_term(lab: str) -> float:
    """The term's mean reading over the steps after epoch 300 that carried a labelled line."""
    tr = TRAJ[lab]["traj"]
    ep, om = np.asarray(tr["epoch"], float), np.asarray(tr["omega"], float)
    return float(om[(ep > 300) & (om > 0)].mean())


rf"""
The term did what we asked, and the edit removed less than in any kept run so far. The $e_1$ share of the evidence rose to {both(NEW[lab]["e₁ share"] for lab in _E6)}, above every reference run: the answers of the other ops moved below zero on $e_1$ ({both(_ANS(RUNS[lab], "held-out other") for lab in _E6)} at slice 3, against about {num(np.median([_ANS(REF_END[lab], "held-out other") for lab in REF_R50 if lab in REF_NORMAL]))} in the reference runs) while the `difference` answers stayed up. Yet raw removal ends at {both(NEW[lab]["raw removal"] for lab in _E6)}, and on seed 900 the edited model still gives the fitting answer {num(100 * NEW[_E6[0]]["edited match, fitting"], ".0f")}% of the time. The task is unharmed and spill is small.

The labelled gap is where the term shows. It is {both(NEW[lab]["labelled gap"] for lab in _E6)}, about ten times the reference median of {num(np.median([REF[lab]["labelled gap"] for lab in REF_R50 if lab in REF_NORMAL]))}: the labelled answers end at {both(_LAB(RUNS[lab]) for lab in _E6)} on $e_1$ at slice 3, above every reference run, and the unlabelled `difference` answers at {both(_ANS(RUNS[lab], "unlabelled") for lab in _E6)}, a little under them. It opened through the run on both seeds (right panel of the along-training figure), from {both(_E6S[s]["labelled gap"][_E6_AT[64]] for s in (900, 901))} at epoch 64. Raw removal slid over the same stretch on seed 900, from {num(_E6S[900]["raw removal"][_E6_AT[64]])}, and stayed near {num(_E6S[901]["raw removal"][_E6_AT[64]])} on seed 901, so the gap goes with the lost removal without setting its size.
<!-- REVIEW: was "The labelled gap says where the removal went ... while raw removal slid from 0.82 and 0.65 over the
same stretch". Seed 901's raw removal is 0.65 at epoch 64 and 0.65 at the end (ALONG), so only seed 900 slid, and the
two seeds open the same gap (0.22, 0.21) with removal 0.19 and 0.65. The unlabelled value now comes from the
unlabelled training contexts (the gap's own denominator) rather than the held-out difference contexts. -->
The term asked for this. Under a fixed draw at 1/50, the unlabelled lines include 49 of every 50 `difference` contexts. The training op mix is uniform over the seven ops, so about one in seven of the answers in the second class belongs to a `difference` context. A term that pushes $z_c$ away from $z_{{\neg c}}$ along $e_1$ therefore pushes the labelled fitting answers away from the unlabelled ones.

The extra pressure on the labelled lines is not enough on its own to open the gap. E3 and E5 take the same labelled first class and leave the gap near the reference. So the gap comes with a second class taken at the answers, where the unseen fitting examples sit. The pull alone opens the gap a little, which is the finding this page began from. The class-mean term opens it wide, because it asks for the gap outright.
<!-- REVIEW: added the E3/E5 comparison as the check on the alternative account (a term whose first class is
labelled-only opens the gap whatever its second class holds). Verify: E3 gap 0.045 and 0.042, E5 0.023 and 0.013,
E8 0.008 and 0.007, against 0.22 and 0.21 here and 0.08 and 0.13 in E7. The op mix: `sca.data.incontext` draws a
uniform hidden op per context. With replacement noise at 0.3, fewer of those answers fit than one in seven. -->
"""

# %%

r"""
## Matched pooling (E7)

E6 holds the classes at one role with the syntax of the grammar. This section does it with no role information. $z_c$ is the pooled labelled state, as in E3. For $z_{\neg c}$, each unlabelled line is pooled by the same softmin[^softmin] as the pull, at the same temperature. The softmin runs over how far the state at each position is from $z_c$ ($1 - \cos$), with the weights held fixed. The pooled states are then averaged over the unlabelled lines. In effect, each unlabelled line is measured at the position most like the labelled pool, wherever that pool sits. So the two classes are taken at like positions without being told which positions those are. Everything else is as in E3.

[^softmin]: Softmin: a soft version of "pick the smallest". It weights each position by how small its distance is, and the temperature sets how sharply the weights favor the nearest one.
"""

# %%

condition_table(
    ["mean-diff-matched"],
    "**The mean-difference term with matched pooling.** Each run of the condition; the reference groups are in the E1 table.",
    reference=False,
)

# %%

dots_figure(["mean-diff-matched"], "e7-dots")

# %%

along_figure(["mean-diff-matched"], "e7-along")

# %%

_E7 = of_condition("mean-diff-matched")

rf"""
The same thing happened, more gently. The labelled gap is {both(NEW[lab]["labelled gap"] for lab in _E7)}, above the reference range on one seed and at its top on the other, and it opened through the run as in E6 (right panel of the along-training figure). Raw removal ends at {both(NEW[lab]["raw removal"] for lab in _E7)}, under every reference run on both seeds, and spill reached {num(max(NEW[lab]["spill"] for lab in _E7))} on one. The $e_1$ share of the evidence is {both(NEW[lab]["e₁ share"] for lab in _E7)}, inside the reference range, and α at the answers ended a little under the reference ({both(_ANS(RUNS[lab], "held-out difference") for lab in _E7)} at slice 3). The prompt positions of every probe end near −0.1 on $e_1$, as in E3, so the matched pool did not keep the second class off the syntax altogether.
<!-- REVIEW: "in the low range on both seeds" became "under every reference run": the low fixed 1/50 runs have raw
removal 0.68 to 0.87, and 0.60 and 0.64 sit under that (E3 describes its 0.60 the same way). "α at the answers held"
became the measured values: 0.59 and 0.54 against a reference floor of 0.59. -->

Matching took the role information out of the term and left the second class as it was: unlabelled lines, a seventh of them `difference` contexts. The gap it opens is smaller than in E6, and the edit removes about as little.
"""

# %%

r"""
## A heavier weight without the pull (E8)

E5 ran $\Omega_\Delta$ in place of the pull at the anchor weight, $\lambda_\Delta = \lambda_a$, and held a weaker anchor. The paper round asked whether a heavier weight would do better. This section is E5 at $\lambda_\Delta = 5\lambda_a$, with the plain second class of E3 and the weight of the pull at zero. The term is a cosine, so a heavier weight can tighten the direction of $z_c - z_{\neg c}$ without saying anything about how far up the axis the fitting end sits. So α at the answers may fall further. Raw removal and the $e_1$ share come first again.
"""

# %%

condition_table(
    ["mean-diff-only-5"],
    "**The mean-difference term in place of the pull at five times the weight.** Each run of the condition; the reference groups are in the E1 table.",
    reference=False,
)

# %%

dots_figure(["mean-diff-only-5"], "e8-dots")

# %%

along_figure(["mean-diff-only-5"], "e8-along")

# %%

_E8 = of_condition("mean-diff-only-5")

rf"""
The heavier weight tightened the direction and lowered the anchor. The value of the term itself over the last hundred epochs is {both((_late_term(lab) for lab in _E8), ".3f")}, against {both((_late_term(lab) for lab in _E5), ".3f")} in E5, so $z_c - z_{{\neg c}}$ lies almost wholly on $e_1$. α at the held-out `difference` answers ends at {both(_ANS(RUNS[lab], "held-out difference") for lab in _E8)} at slice 3, under the E5 values of {both(_ANS(RUNS[lab], "held-out difference") for lab in _E5)} and under the reference by more than half. The $e_1$ share of the evidence is {both(NEW[lab]["e₁ share"] for lab in _E8)}, back inside the reference range, and the labelled gap is {both((NEW[lab]["labelled gap"] for lab in _E8), ".3f")}, in the low part of the reference range.

Raw removal split (left panel of the along-training figure): {both(NEW[lab]["raw removal"] for lab in _E8)}. The first run is in the low range, between the two E5 runs; the second barely moved when $e_1$ was edited, and had not since epoch 16, and its edited model gives the fitting answer {num(100 * NEW[_E8[1]]["edited match, fitting"], ".0f")}% of the time. Spill is {both((NEW[lab]["spill"] for lab in _E8), ".3f")}, over the D2.2 criterion on the first run. The direction the term tightened is its own contrast: the pooled labelled state against the mean unlabelled position. The edit removes a different difference, fitting answers against non-fitting ones. That difference kept the $e_1$ share of the reference and shrank as a whole, on the axis and off it alike, to under half the reference length. With α at a quarter, the evidence on $e_1$ is small in absolute terms however well the direction is set. Whether the readers take it or the off-axis part is left to them, as in the low runs of the recipe.
<!-- REVIEW: "above both E5 runs" became "between the two E5 runs": E5 raw removal is 0.73 and 0.89, E8's first run
0.81. Added spill (0.064 and 0.007; the reference top is 0.005) and the evidence length: EVIDENCE arc_points at slice
3, fits minus not, give an e₁ part of 0.38 and 0.38 and an off-axis part of 0.29 and 0.31, against about 0.9 and 0.75
in the normal fixed 1/50 reference and 0.66/0.76 and 0.47/0.49 in E5. -->

"""

# %%

rf"""
## Discussion

None of the eight changes made the edit remove more. Across the runs of E1 to E3 that kept their anchor, and all {len(REF_LABELS)} reference runs, the $e_1$ share of the evidence stays within about a tenth of one value. Some forms of $\Omega_\Delta$ did move it: E4 and E5 lowered it and E6 raised it. None of the three removed more for it. The labelled gap opens under every fixed draw at 1/50, whatever the anti term touches, and the off-axis evidence that the readers draw on is in place early in every run (E4 of low-runs).
<!-- REVIEW: "across the conditions" became "every run here that kept its anchor": the lost run of E2 has an e₁ share of 0.
REVIEW: was "a low run's readers have parted from its twin's before the pull is in place", which low-runs
shows for one twin pair of two; the early off-axis evidence is its E4 finding for every run.
REVIEW: "every run here that kept its anchor and left the term's classes as they were" became "the runs of E1 to
E3 that kept their anchor": E5 keeps E3's classes and its anchor, and its e₁ share is 0.42 and 0.47.
REVIEW: "E6 removed the least of all" became "none of the three removed more for it": E8's second run has raw
removal 0.11 under E6's 0.19, and E6's other seed (0.65) is above both E4 runs. "under every fixed draw" became "at
1/50": all 24 fixed 1/50 reference runs end with a gap above zero (min 0.004), but two 1/10 runs end at or under
zero. --> The two cheapest changes on the writer side, which positions the terms act on and when the pull arrives, leave all of that as it was, and one of them cost an anchor.

That points away from the terms on the writer as they stand. The low-runs experiment placed the shortfall in the reader blocks, which take the op from the off-axis part of the evidence, and nothing tried here changes what the reader learns from. On the writer side, the oracle form of sparing seems to have moved nothing, so a label-free form would have nothing to improve on.

The class-mean term asked a fair question, and the six forms answer it. $\Omega_\Delta$ does what it asks in each form. Given a loose contrast it finds a cheaper route than the answers: the syntax (E3) or the pool itself (E4). Without the pull it holds a weaker anchor, and a heavier weight tightens the direction while lowering α further (E5, E8). Given the contrast we meant, at the answers by the syntax (E6) or by matching (E7), it opens the labelled gap wide and the edit removes less. The reason looks to be in the draw. Under a fixed draw at 1/50, the unlabelled lines hold 49 of every 50 fitting examples. So a term that contrasts the labelled answers with the unlabelled ones at the same role asks the writer to tell those fitting examples apart from the labelled ones. That gap, the labelled gap, is what goes with the lost removal in E6 and E7. The pull opens it a little by pulling on the labelled lines alone; a contrast opens it on purpose.
<!-- REVIEW: "any term that contrasts the labelled lines with the unlabelled ones" became "a term that contrasts
the labelled answers with the unlabelled ones at the same role": E3, E5, and E8 contrast the labelled lines with the
unlabelled ones too, and their gaps stay near the reference (0.045/0.042, 0.023/0.013, 0.008/0.007). -->

So a class-mean term would need a second class with the unseen fitting examples taken out, and the labels of a fixed draw cannot give that. The writer-side changes that stay within those labels are the ones E1 and E2 tried.
"""

# %%

r"""
## References

[fixed-labels](/docs/m2/fixed-labels/report.py)
:   With one label draw held for the run, the anchor settles at every rate, but a few runs in eight end well below the rest in removal, and which runs do so moves when a run is trained again with slightly different arithmetic.

[low-runs](/docs/m2/low-runs/report.py)
:   The evidence that an example fits `difference` lies partly on $e_1$ and partly along one direction off it, and a low run is one whose reader blocks take more from the off-axis part, which the edit never touches.

[fixed-confirm](/docs/m2/fixed-confirm/report.py)
:   `$\tau_\ell$ fixed`, with the per-visit label draw, keeps the anchor on all eight runs at seeds 712 to 719 with removal near 0.9, and is the recipe of record for D2.2.

[ex-2.2.21](/docs/m2/ex-2.2.21/report.py)
:   The in-context grammar with three examples and its held-out set of 14,000 contexts, 2,000 per op.
"""
