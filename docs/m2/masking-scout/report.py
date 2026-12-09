# ruff: noqa: B018
# title: Gradient masking on our task: SGTM and gradient routing on e₁

# An exploratory study that grows a section at a time: each section runs one of the gradient-masking methods of the
# GR comparison plan (`docs/m2/d2.3/gr-comparison.md`) at one or two fresh seeds, and compares the runs with the stored
# controls and sans-diff runs. `experiment.py` beside this script trains and scores the runs.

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
    out = fetch_optional(ref)
    if out is None:
        raise KeyError(f"no artifact at {ref}")
    return out


ac = ex.fc.ac
sans = ex._load_sibling("filtered-corpus", "masking_scout_report_sans")
OPS: tuple[str, ...] = tuple(ex.OP_NAMES)
D = OPS.index(ex.ANCHORED_OP)
OTHER = [o for o in range(len(OPS)) if o != D]

# The controls of the anneal confirmation (no anchor, seeds 712 to 719) and the sans-diff runs of filtered-corpus.
CONTROL = [r for r in fetch_json(ac.AXES_REF)["runs"] if r["kind"] == "control"]
CONTROL_CLEAN = np.array([r["clean"] for r in CONTROL])  # (runs, ops), whole held-out set
CONTROL_TRAJ = {
    lab: r["traj"] for lab, r in fetch_json(ac.FINISHED_TRAJ_REF).items() if lab.startswith("control")
}  # along training, on the held-out sample
SANS_CLEAN = np.array([r["clean"]["eem"] for r in fetch_json(sans.DOSE_REF)["runs"]])

RESULTS = fetch_optional(ex.RESULTS_REF)
RUNS: dict[str, dict] = {} if RESULTS is None else RESULTS["runs"]


def of_condition(name: str) -> list[str]:
    return [lab for lab, r in RUNS.items() if r["kind"] == name]


def measures_of(run: dict) -> dict[str, float]:
    """The end measurements of one SGTM run, on the whole held-out set."""
    s = run["score"]
    clean, null, removed = np.array(s["clean"]), np.array(s["null"]), np.array(s["remove"][-1])
    partial = np.array(s["remove"][:-1])
    return {
        "difference": float(clean[D]),
        "difference, removed": float(removed[D]),
        "removal": float((clean[D] - removed[D]) / (clean[D] - null[D])),
        "task": float(clean[OTHER].mean()),
        "task, removed": float(removed[OTHER].mean()),
        "spill": float((clean - removed)[OTHER].max()),
        "spill, partial": float((clean[None] - partial)[:, OTHER].max()),
    }


M = {lab: measures_of(r) for lab, r in RUNS.items() if "remove" in r["score"]}


def edit_measures(axes: dict) -> dict[str, float]:
    """The D2.2 measurements of the e₁ edit from the axis scoring of one run: the drop under the edit, raw and net
    of the median drop under the same edit along each other axis.
    """
    drop, clean, null = np.array(axes["drop"]), np.array(axes["clean"]), np.array(axes["null"])
    net = drop[0] - np.median(drop[1:], axis=0)  # (doses, ops)
    way = clean[D] - null[D]
    return {
        "difference": float(clean[D]),
        "difference, edited": float(clean[D] - drop[0, -1, D]),
        "removal": float(net[-1, D] / way),
        "raw removal": float(drop[0, -1, D] / way),
        "task": float(clean[OTHER].mean()),
        "task, edited": float((clean - drop[0, -1])[OTHER].mean()),
        "spill": float(net[:, OTHER].max()),
    }


G = {lab: edit_measures(r["axes"]) for lab, r in RUNS.items() if r.get("axes")}
# The anchor under a fixed draw at 1 in 10, the highest label rate the fixed-labels experiment ran.
ANCHOR = [edit_measures(r) for r in fetch_json(ex.fl.AXES_REF)["runs"] if "-r10-" in r["label"]]


def emb_alpha(lab: str) -> float:
    """The largest mean alignment with e₁ over the positions of the embedding slice, at the end of training."""
    return float(np.max(RUNS[lab]["traj"]["alpha_other"][-1][0]))


# --- Formatting -----------------------------------------------------------------------------------------------


def num(v: float, spec: str = ".2f") -> str:
    half = 0.5 * 10 ** -int(spec[-2])
    return f"{0.0 if abs(v) < half else v:{spec}}".replace("-", "−")


def span(values, spec: str = ".2f") -> str:
    v = np.asarray(list(values), float)
    return f"{num(float(v.min()), spec)} to {num(float(v.max()), spec)}"


def both(values, spec: str = ".2f") -> str:
    return " and ".join(num(float(v), spec) for v in values)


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


SHOWN = {
    "sgtm-r2": "SGTM, 1 in 2",
    "sgtm-r1": "SGTM, every context",
    "gr-fixed-r2": "fixed masks",
    "gr-sched-r2": "our schedules",
}


def run_name(lab: str) -> str:
    return f"{SHOWN[RUNS[lab]['kind']]}, seed {RUNS[lab]['model_seed']}"


# --- Figures --------------------------------------------------------------------------------------------------


def ghost() -> str:
    return light_dark("#bbb", "#555")


def ink_diff() -> str:
    return light_dark("#b2182b", "#ff8f8f")


def ink_other() -> str:
    return light_dark("#2166ac", "#7fb2f0")


def curves_data(labels: list[str], removed: str = "eem_per_op_removed") -> dict:
    """Expected match along training, on `difference` and averaged over the other ops: each run clean and with the
    concept removed (the trajectory series *removed*), and the range over the controls.
    """

    def pair(e) -> dict:
        e = np.asarray(e)
        return {"difference": e[:, D].tolist(), "other": e[:, OTHER].mean(axis=1).tolist()}

    control = [pair(t["eem_per_op"]) for t in CONTROL_TRAJ.values()]
    epochs = next(iter(CONTROL_TRAJ.values()))["epoch"]
    return {
        "control": {
            "epoch": epochs,
            **{
                k: {"lo": np.min([c[k] for c in control], axis=0).tolist(), "hi": np.max([c[k] for c in control], axis=0).tolist()}
                for k in ("difference", "other")
            },
        },
        "runs": [
            {
                "name": run_name(lab),
                "epoch": RUNS[lab]["traj"]["epoch"],
                "clean": pair(RUNS[lab]["traj"]["eem_per_op"]),
                "removed": pair(RUNS[lab]["traj"][removed]),
            }
            for lab in labels
        ],
    }  # fmt: skip


CURVES_CAPTION = """
    **What each run can do along training, with and without {what}.** One column per run. Top row: expected match on
    `difference`; bottom row: the mean over the other six ops. Solid lines with circles are the model as trained, and
    dashed lines with crosses the same model with {how}. The grey band is the range over the eight controls, which
    train with no method.
"""


@memo
def curves_draw(data: dict, name: str, alt_text: str, what: str, how: str) -> str:
    @themed(name=f"masking-scout-{name}-curves", alt_text=alt_text, caption=CURVES_CAPTION.format(what=what, how=how))
    def _plot() -> plt.Figure:
        runs = data["runs"]
        fig, axes = plt.subplots(
            2, len(runs), figsize=(2.3 * len(runs), 3.6), layout="constrained", sharex=True, sharey=True, squeeze=False
        )
        c = data["control"]
        for j, run in enumerate(runs):
            for i, (key, ink) in enumerate((("difference", ink_diff()), ("other", ink_other()))):
                ax = axes[i, j]
                ax.fill_between(c["epoch"], c[key]["lo"], c[key]["hi"], color=ghost(), alpha=0.5, lw=0, zorder=1)
                ax.plot(run["epoch"], run["clean"][key], "-o", ms=2.2, lw=1.0, color=ink, zorder=3, label="as trained")
                ax.plot(
                    run["epoch"], run["removed"][key], "--x", ms=2.6, lw=0.9, color=ink, alpha=0.85, zorder=2,
                    label=how,
                )  # fmt: skip
                ax.tick_params(labelsize=6)
                if i == 0:
                    ax.set_title(run["name"], fontsize=7)
                if i == 1:
                    ax.set_xlabel("epoch", fontsize=7)
                if j == 0:
                    ax.set_ylabel("difference" if key == "difference" else "other ops, mean", fontsize=7)
        axes[0, 0].set_ylim(0, 0.8)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, fontsize=7)
        return fig

    return _plot()


def curves_figure(labels: list[str], name: str) -> str:
    data = curves_data(labels)
    what, how = "the set-aside parts", "the set-aside parts removed"
    ends = "; ".join(
        f"{r['name']}: `difference` ends at {num(r['clean']['difference'][-1])} as trained and "
        f"{num(r['removed']['difference'][-1])} removed, the other ops at {num(r['clean']['other'][-1])} and "
        f"{num(r['removed']['other'][-1])}"
        for r in data["runs"]
    )
    c = data["control"]
    alt = f"""
        With the set-aside parts removed, expected match on difference stays near zero for the whole of every run,
        while the other ops follow the trained model a little way below it. A grid of line charts over 400 epochs,
        one column per run. {ends}. The controls end between {num(c["difference"]["lo"][-1])} and
        {num(c["difference"]["hi"][-1])} on difference and between {num(c["other"]["lo"][-1])} and
        {num(c["other"]["hi"][-1])} on the other ops.
    """
    return curves_draw(data, name, alt, what, how)


def edit_curves_figure(labels: list[str], name: str) -> str:
    data = curves_data(labels, "eem_per_op_edited")
    ends = "; ".join(
        f"{r['name']}: `difference` ends at {num(r['clean']['difference'][-1])} as trained and "
        f"{num(r['removed']['difference'][-1])} edited, the other ops at {num(r['clean']['other'][-1])} and "
        f"{num(r['removed']['other'][-1])}"
        for r in data["runs"]
    )
    alt = f"""
        Under the full e₁ edit, expected match on difference stays near zero for the whole of every run, and the other
        ops fall a long way too: to about half or less with fixed masks, and to near zero with our schedules. A grid
        of line charts over 400 epochs, one column per run. {ends}.
    """
    return curves_draw(data, name, alt, "the $e_1$ edit", "e₁ removed at every slice")


def dose_data(labels: list[str]) -> dict:
    out = []
    for lab in labels:
        s = RUNS[lab]["score"]
        y = np.array([s["clean"], *s["remove"]])
        out.append({"name": run_name(lab), "difference": y[:, D].tolist(), "other": y[:, OTHER].mean(axis=1).tolist()})
    return {"doses": [0.0, *ex.DOSES], "runs": out}


@memo
def dose_draw(data: dict, name: str, alt_text: str) -> str:
    @themed(
        name=f"masking-scout-{name}-dose",
        alt_text=alt_text,
        caption="""
            **Removing the set-aside parts by degrees.** Expected match at the end of training against the share of
            the set-aside parts removed, from none (0) to all (1). Circles are `difference`; squares are the mean over
            the other six ops.
        """,
    )
    def _plot() -> plt.Figure:
        runs = data["runs"]
        fig, axes = plt.subplots(1, len(runs), figsize=(2.3 * len(runs), 2.1), layout="constrained", sharey=True)
        for ax, run in zip(np.atleast_1d(axes), runs, strict=True):
            ax.plot(data["doses"], run["difference"], "-o", ms=3, lw=1.0, color=ink_diff(), label="difference")
            ax.plot(data["doses"], run["other"], "-s", ms=3, lw=1.0, color=ink_other(), label="other ops, mean")
            ax.set_title(run["name"], fontsize=7)
            ax.set_xlabel("share removed", fontsize=7)
            ax.set_xticks(data["doses"])
            ax.tick_params(labelsize=6)
            ax.set_ylim(0, 0.8)
        np.atleast_1d(axes)[0].set_ylabel("expected match", fontsize=7)
        handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, fontsize=7)
        return fig

    return _plot()


def dose_figure(labels: list[str], name: str) -> str:
    data = dose_data(labels)
    rows = "; ".join(
        f"{r['name']}: the other ops go {', '.join(num(v) for v in r['other'])} and difference "
        f"{', '.join(num(v) for v in r['difference'])}"
        for r in data["runs"]
    )
    alt = f"""
        Removing part of the set-aside parts costs the other ops far more than removing all of them: their mean dips
        at the middle doses and recovers at full removal. Line charts, one panel per run, at doses
        {", ".join(num(d) for d in data["doses"])}. {rows}.
    """
    return dose_draw(data, name, alt)


def end_table(labels: list[str], caption: str) -> str:
    head = [
        "run",
        "`difference`",
        "`difference`, removed ↓",
        "removal ↑",
        "task",
        "task, removed",
        "spill ↓",
    ]
    rows = [
        [
            f"control ({len(CONTROL_CLEAN)} runs)",
            span(CONTROL_CLEAN[:, D]),
            "",
            "",
            span(CONTROL_CLEAN[:, OTHER].mean(axis=1)),
            "",
            "",
        ],
        [
            f"sans-diff ({len(SANS_CLEAN)} runs)",
            span(SANS_CLEAN[:, D]),
            "",
            "",
            span(SANS_CLEAN[:, OTHER].mean(axis=1)),
            "",
            "",
        ],
    ]
    for lab in labels:
        m = M[lab]
        rows.append(
            [
                run_name(lab),
                num(m["difference"]),
                num(m["difference, removed"]),
                num(m["removal"]),
                num(m["task"]),
                num(m["task, removed"]),
                num(m["spill"]),
            ]
        )
    return table_html(head, rows, caption)


def edit_table(labels: list[str], caption: str) -> str:
    head = ["run", "`difference`", "removal ↑", "raw removal ↑", "task", "task, edited", "spill ↓", "α at emb"]
    keys = ("difference", "removal", "raw removal", "task", "task, edited", "spill")
    rows = [
        [f"control ({len(CONTROL_CLEAN)} runs)", span(CONTROL_CLEAN[:, D]), "", "", span(CONTROL_CLEAN[:, OTHER].mean(axis=1)), "", "", ""],
        [f"anchor, 1 in 10 ({len(ANCHOR)} runs)", *(span(a[k] for a in ANCHOR) for k in keys), ""],
    ]  # fmt: skip
    for lab in labels:
        rows.append([f"{run_name(lab)}", *(num(G[lab][k]) for k in keys), num(emb_alpha(lab))])
    return table_html(head, rows, caption)


E1_HALF = of_condition("sgtm-r2")
E1_ALL = of_condition("sgtm-r1")
E1 = E1_HALF + E1_ALL
E2_FIXED = of_condition("gr-fixed-r2")
E2_SCHED = of_condition("gr-sched-r2")
E2 = E2_FIXED + E2_SCHED
N_DIFF = next(iter(RUNS.values()))["n_anchored"] if RUNS else 0

# %%

r"""
# Gradient masking on our task: SGTM and gradient routing on $e_1$

/// tip |
<!-- lede -->
We are getting to know two methods that localize a concept by masking gradients, on the task where the anchor was developed. With labels on half of the `difference` contexts, both removed the op completely. SGTM as published kept the other ops, but learned the task more slowly than a model trained with no method. Gradient routing on $e_1$ put the op on the axis but did not keep the other ops off it, so its edit removed much of them too.
///

D2.3 will compare Sparse Concept Anchoring with gradient routing and SGTM. The [plan for that comparison](/docs/m2/d2.3/gr-comparison.md) asks for a few short exploratory steps first, so that each masking method is set up with some care on our model before the comparison is fixed. This page is those steps, one section per step.
"""

# %%

rf"""
## Observations

- [SGTM as published, at 1 in 2 labels (E1)](#sgtm-as-published-at-1-in-2-labels-e1): removing the set-aside parts left almost nothing of `difference` on held-out contexts, from the first epochs to the last, though half of the `difference` contexts trained every parameter. The cost was in learning. `difference` ended well under the controls on both runs, and on one run the other ops did too. With every `difference` context labelled the model never learned the op at all. Removal by degrees does not work: a partial removal costs every op.
- [Gradient routing on $e_1$, at 1 in 2 labels (E2)](#gradient-routing-on-e_1-at-1-in-2-labels-e2): the $e_1$ edit removed `difference` completely in all four runs, from the first epochs on. But the edit was not selective. With fixed masks it took away about half of the other ops, and with our schedules everything: a token embedding had moved onto $e_1$, so the edit erased the token. Routing moves the op onto $e_1$, and nothing in it keeps the other ops off the axis.

## Scope and method

This is an exploratory study, with no preregistration and no gate. Every run uses the model, corpus, batches and learning-rate schedule of the recipe of record, for 400 epochs, with the anchor terms left out and a masking method in their place. Labels are one fixed draw per run, held for the whole run, at the rate each section names. The seeds are {ex.SEEDS[0]} and {ex.SEEDS[1]}, apart from those of D2.2 and of the comparison D2.3 will run.

With one or two runs per condition, a difference means something only when it is large against the range of the stored runs. Two sets of stored runs give that range. The controls are the {len(CONTROL_CLEAN)} runs of the anneal-confirm experiment that train with no method. The sans-diff runs are the {len(SANS_CLEAN)} runs of the filtered-corpus experiment that train with no loss on `difference` contexts: the model a perfect filter would give, and the target for any removal.

SGTM
:   Selective gradient masking (Shilov, Cloud et al. 2025). A few parts of the model are set aside for the concept: here one attention head of eight and 8 of the 256 MLP units, in every block. A context labelled `difference` updates only those parts. A context labelled "not `difference`" (one in ten of the other contexts) runs with those parts switched off, so the rest of the model learns to work without them. Every other context trains as usual. Removal switches the set-aside parts off for good.

GR on $e_1$
:   Gradient routing (Cloud et al. 2024) set up as a twin of the anchor. On a context labelled `difference`, the gradient that flows back through the residual stream at slices 1 to 3 keeps only its component along $e_1$, the first axis of the stream. So whatever that context teaches the earlier blocks and the embedding table to write, they write onto $e_1$. The forward pass is unchanged. Removal is the edit of the anchor: take the $e_1$ component off every state at every slice.

## The measurements

Every measurement is taken on the 14,000 held-out contexts of ex-2.2.21, which no run trains on, so none of them carries a label.

Expected match
:   How often the model gives the right answer to the query of a context, counting an answer as right when the op of the context could have produced it. It is given per op, or as a mean over ops.

Task {{.manual}}
:   Expected match on the clean pass, averaged over the six ops other than `difference`.

Removal
:   The drop on `difference` when the method removes the concept, as a share of the way from the clean score to the target null (the score of a model that knows every op but `difference`). Higher is better, and 1 is the whole way. No baseline is taken off, since SGTM has no counterpart of the other 63 axes.

Spill
:   The largest drop on any other op under the full removal. Lower is better; the D2.2 criterion for the anchor was 0.02, net of a baseline that is missing here.

For the $e_1$ edit (E2), removal and spill are measured as in D2.2: net of the median drop under the same edit along each of the other 63 axes, with spill taken over four doses of the edit. Raw removal is the same share with no baseline taken off.
"""

# %%

if not E1:
    stop("Results to come.")

_half, _all = [M[lab] for lab in E1_HALF], M[E1_ALL[0]]
_seeds = [RUNS[lab]["model_seed"] for lab in E1_HALF]
_n_lab = round(RUNS[E1_HALF[0]]["n_labelled"], -2)
_ctl_d, _sans_d = span(CONTROL_CLEAN[:, D]), span(SANS_CLEAN[:, D])
_half_d, _half_removed = both(m["difference"] for m in _half), both(m["difference, removed"] for m in _half)
_spill = span(M[lab]["spill"] for lab in E1).replace(" to ", " and ")
_short = span(SANS_CLEAN[:, OTHER].mean() - M[lab]["task, removed"] for lab in E1)
_partial = num(max(M[lab]["spill, partial"] for lab in E1))
_table_caption = """
**Each run at the end of training, beside the stored runs.** Expected match on the held-out contexts. "Removed" is the
model with the set-aside parts switched off. Task is the mean over the six other ops. The stored runs are given as a
range over seeds.
"""

rf"""
## SGTM as published, at 1 in 2 labels (E1)

Does SGTM, set up as its paper describes and scaled to our model, localize `difference` here? We started generous, with a label on one `difference` context in two (about {_n_lab:,} of {N_DIFF:,}), which is near the edge of the range the paper tested. One more run labelled every `difference` context, to show what the method does when no label is missing.

{curves_figure(E1, "e1")}

Removal worked, and it worked all along. With the set-aside parts removed, the two runs at 1 in 2 scored {_half_removed} on `difference` at the end, where sans-diff runs score {_sans_d}. The dashed line in the top row never leaves the floor, so the rest of the model at no point learned to compute `difference` on its own. The paper calls this absorption: the unlabelled half of the `difference` contexts updated every parameter, and what they taught still came to depend on the set-aside parts.

The cost was in how fast the model learned. The controls reach about 0.5 on `difference` within about 60 epochs. The SGTM runs climbed slowly for the whole run and ended at {_half_d}, against {_ctl_d} for the controls. The other ops ended inside the control range on seed {_seeds[0]}, about a hundred epochs late, and far under it on seed {_seeds[1]}, where the three HSV ops had not yet been learned by epoch 400. Controls learn in steps too, but none of the eight is that late.

{end_table(E1, _table_caption)}

With every context labelled, the model never learned `difference`: it ended at {num(_all["difference"])} with nothing removed. One head and eight units per block seem too little to learn the op when the rest of the model gets no update from it. So at full labels SGTM acted here as a filter, and removal had nothing to remove. At 1 in 2, then, the labelled half could not have taught the op alone: the unlabelled half had to teach the rest of the model, and what it taught still stopped working once the set-aside parts were removed.

Removal also cost the other ops something, on top of the slower learning: the spill was between {_spill} over the three runs. After removal every run was short of sans-diff on the other ops, by {_short}.

{dose_figure(E1, "e1")}

Removal by degrees does not work. Switching off a quarter or a half of the set-aside parts cost the other ops far more than switching all of them off (a drop of up to {_partial} on one op). The model has only ever run with those parts fully on or fully off, so the states in between are new to it. The anchor differs here: D2.2 graded its edit by dose.

What we make of it. SGTM does what it sets out to do on this task at 1 in 2: after removal the model is close to one that never saw `difference`. Two things qualify that. The first is the cost in learning, which the set-aside size may explain, since one head is an eighth of our attention where it was a thirty-second in the paper; a smaller set-aside part, or one in fewer blocks, is the natural thing to try. The second is what "localized" means. Removing any other head, with eight units of its own, typically took half or more of every op away, `difference` included. So `difference` failing without the set-aside head does not by itself show that the op lives there. It may be that only the other ops were trained to survive the removal. The outcome is the same either way; a probe for the op after removal, or relearning, would tell the two apart.
"""

# %%

if not E2:
    stop("Results to come.")

_g_fixed, _g_sched = [G[lab] for lab in E2_FIXED], [G[lab] for lab in E2_SCHED]
_g_all = _g_fixed + _g_sched
_raw = span(g["raw removal"] for g in _g_all)
_g_d = span(g["difference"] for g in _g_all)
_g_task = span(g["task"] for g in _g_all)
_ctl_task = span(CONTROL_CLEAN[:, OTHER].mean(axis=1))
_fixed_edited, _sched_edited = both(g["task, edited"] for g in _g_fixed), both(g["task, edited"] for g in _g_sched)
_fixed_task = both(g["task"] for g in _g_fixed)
_emb_sched, _emb_fixed = both(emb_alpha(lab) for lab in E2_SCHED), both(emb_alpha(lab) for lab in E2_FIXED)
_anchor_raw = span(a["raw removal"] for a in ANCHOR)
_edit_caption = """
**Each run at the end of training, beside the stored runs.** Expected match on the held-out contexts, and the $e_1$
edit scored as in D2.2. Task is the mean over the six other ops, as trained and under the full edit. "α at emb" is the
largest mean alignment with $e_1$ at any position of the embedding slice. The stored runs are given as a range over
seeds; the anchor runs are those of the fixed-labels experiment at 1 label in 10.
"""

rf"""
## Gradient routing on $e_1$, at 1 in 2 labels (E2)

Does routing the gradient of the labelled contexts onto $e_1$ put `difference` there, so that the edit of the anchor removes it? We ran GR on $e_1$ two ways, at the same label rate and seeds as E1. With fixed masks, as the paper ran its stream experiment: routing at full strength from the first step, the same at every position of a labelled context, and nothing done to the other contexts. And with our schedules, as a twin of the anchor: routing ramps in over 40 epochs and eases off over the last 40, each labelled context shares its routed gradient out toward the positions that already lean to $e_1$ (focusing), and on every context the gradient through $e_1$ is turned down a little, by the weight of the anti term (a push of 0.2 at the embedding, falling to 0.03).

{edit_curves_figure(E2, "e2")}

The edit removed `difference` completely, in all four runs and from early on. Raw removal was {_raw}: the edited model scores what a model that never learned the op would. The anchor under a fixed draw leaves something behind on some runs (raw removal {_anchor_raw} at 1 label in 10), because its readers take part of their evidence from off the axis.

That would be good news about the readers if the edit removed little else. It removed a great deal else, so it is weaker evidence than it looks. With fixed masks the other ops fell from {_fixed_task} to {_fixed_edited} under the edit. Nothing in that setup keeps other ops off $e_1$, and the labelled contexts send all of their gradient there, so the axis becomes one that everything uses.

With our schedules the edit took every op to zero ({_sched_edited}), so in those two runs the removal of `difference` says nothing about where the op is. The table shows why: at some position of the embedding slice the state lies almost wholly on $e_1$ (α of {_emb_sched}, against {_emb_fixed} with fixed masks). A token embedding has moved onto the axis, and editing $e_1$ there erases the token. We have seen this before with the anchor, as the latch of the spill-by-position experiment. Focusing probably feeds it: it sends the routed gradient to the positions that already lean toward $e_1$, and a syntax token that starts to lean gets more each step. The push at the weights of the anti term was far too light to stop it.

{edit_table(E2, _edit_caption)}

The runs learned `difference` more slowly than the controls ({_g_d}, about where SGTM ended on seed 900), and the other ops ended a little short of them ({_g_task} against {_ctl_task}).

What we make of it. Routing put `difference` where the edit reaches all of it, and in the two runs with fixed masks the edit took all of `difference` and about half of the rest, so the op does depend on $e_1$ more than the others do. Whether routing makes readers rely on $e_1$ more dependably than the anchor does can't be judged until the edit is selective. Routing does nothing for the part the anchor does well, which is keeping everything else off the axis. Those are the pull and the push of the plan: the pull mask moves the op, and the push needs to be much stronger than the weights of the anti term, or to be something else, such as the anti term itself. The embedding table also needs care, since on a labelled context it receives gradient only along $e_1$.

One thing about the mask is worth saying plainly. It acts on the writers only. A block that writes slices 1 to 3 gets, from a labelled context, only the gradient that arrives along $e_1$, so it can only learn to write there. A block that reads those slices is free to read any component, with its full gradient. The difference from the anchor is on the writer side: under the anchor the task still teaches the writers to put evidence off the axis, and under routing, on a labelled context, it cannot.
"""

# %%

r"""
## References

[anneal-confirm](/docs/m2/anneal-confirm/report.py)
:   Its eight controls, trained with no anchor at seeds 712 to 719, give the range of a model trained with no method.

[filtered-corpus](/docs/m2/filtered-corpus/report.py)
:   The reference model trained with no loss on `difference` contexts (sans-diff), the target for any removal.

[fixed-labels](/docs/m2/fixed-labels/report.py)
:   Holding one label draw for the whole run still kept the anchor at every rate tried; a few runs ended with much less removal.

[spill-by-position](/docs/m2/spill-by-position/report.py)
:   In some anchored runs one syntax token embedding came to lie on e₁ (a latch), and the edit then spilled onto every op.

Shilov, Cloud et al. 2025
:   [Beyond data filtering: knowledge localization for capability removal in LLMs](https://arxiv.org/abs/2512.05648).

Cloud et al. 2024
:   [Gradient routing: masking gradients to localize computation in neural networks](https://arxiv.org/abs/2410.04332).
"""
