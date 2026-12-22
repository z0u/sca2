# ruff: noqa: B018
# title: A mute for the focused mask: keeping other ops off e₁

# An exploratory study, a few runs at a time. `experiment.py` beside this script trains and scores the runs; the
# comparison runs come from the masking scout, at the same seeds.

r"""
# A mute for the focused mask: keeping other ops off $e_1$

/// tip |
<!-- lede -->
We took the best focused mask from the masking scout and added a mute, meant to keep the other ops off $e_1$: on every context with no label, it reduced the $e_1$ gradient. At full weight, a two-way mute left every state partly on the axis and the edit broke every op, while a mute of only the outward part kept everything off, the op included. Much lighter, the directional mute took about none of the other ops and kept most of the removal of the op.
///

The [masking scout](/docs/m2/masking-scout/report.py) found a form of gradient routing[^routing] on $e_1$ that needs no oracle and places the op at the example answers. Its edit removed nearly all of `difference` in all four runs, with a little spill on the other ops that grew over the second half of training.

[^routing]: Gradient routing: masking the gradient during training so that a chosen part of the network learns a chosen thing (Cloud et al. 2024).

SCA (sparse concept anchoring) keeps other ops off $e_1$ with its anti term, a weak cost on every state that needs no labels. Here we try the same idea as a mask. On every context with no label, we reduce the $e_1$ gradient to make it harder for the model to put anything on the axis.
"""

# %%

import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

import experiment as ex
from mini.lit import memo, stop
from mini.store import project_store
from mini.vis import figure_html, light_dark, smooth_step, spread, spread_key, themed

ms = ex.ms
ac = ms.fc.ac


def fetch_optional(ref: str) -> Any | None:
    """The JSON a ref points at, or None when nothing has been published under it yet."""
    store = project_store()
    art = store.get_refs([ref]).get(ref)
    if art is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        return json.loads(Path(store.get(art, Path(tmp) / "results.json")).read_text())


OPS: tuple[str, ...] = tuple(ex.OP_NAMES)
D = OPS.index(ex.ANCHORED_OP)
OTHER = [o for o in range(len(OPS)) if o != D]

# The runs: this experiment's, and the scout's runs of the same condition with no push, at the same seeds.
_SCOUT = (fetch_optional(ms.RESULTS_REF) or {"runs": {}})["runs"]
_OURS = (fetch_optional(ex.RESULTS_REF) or {"runs": {}})["runs"]
RUNS: dict[str, dict] = {lab: r for lab, r in _SCOUT.items() if r["kind"] == ex.BASE} | _OURS
SELECTION: dict[str, dict] = {
    lab: s for lab, s in (fetch_optional(ms.SELECTION_REF) or {"runs": {}})["runs"].items() if lab in RUNS
} | (fetch_optional(ex.SELECTION_REF) or {"runs": {}})["runs"]
SHOWN = {
    ex.BASE: "unmuted",
    "push-r2": "mute",
    "push-out-r2": "directional mute",
    "push-light-r2": "light mute",
    "push-out-light-r2": "light directional mute",
    "push-out-faint-r2": "faint directional mute",
    "decay-r2": "writer decay",
    "decay-light-r2": "light writer decay",
    "update-out-r2": "directional update mute",
    "decay-lighter-r2": "lighter writer decay",
    "decay-heavier-r2": "heavier writer decay",
    "update-out-lighter-r2": "lighter update mute",
    "update-out-heavier-r2": "heavier update mute",
    "push-out-mid-r2": "middle directional mute",
    "push-out-fainter-r2": "fainter directional mute",
    "push-out-faint-flat-r2": "flat faint directional mute",
    "push-out-flat-light-r2": "lighter flat directional mute",
}


def of_condition(kind: str) -> list[str]:
    return sorted((lab for lab, r in RUNS.items() if r["kind"] == kind), key=lambda lab: RUNS[lab]["model_seed"])


NO_PUSH = of_condition(ex.BASE)
PUSH = of_condition("push-r2")
OUTWARD = of_condition("push-out-r2")
LIGHT = of_condition("push-light-r2")
OUT_LIGHT = of_condition("push-out-light-r2")
FAINT = of_condition("push-out-faint-r2")
DECAY = of_condition("decay-r2")
DECAY_LIGHT = of_condition("decay-light-r2")
UPDATE = of_condition("update-out-r2")
DECAY_LIGHTER = of_condition("decay-lighter-r2")
DECAY_HEAVIER = of_condition("decay-heavier-r2")
UPDATE_LIGHTER = of_condition("update-out-lighter-r2")
UPDATE_HEAVIER = of_condition("update-out-heavier-r2")
MID = of_condition("push-out-mid-r2")
FAINTER = of_condition("push-out-fainter-r2")
FAINT_FLAT = of_condition("push-out-faint-flat-r2")
FLAT_LIGHTER = of_condition("push-out-flat-light-r2")

# The controls of the anneal confirmation (no anchor, no mask, seeds 712 to 719), for the range of plain training.
_AXES = fetch_optional(ac.AXES_REF) or {"runs": []}
CONTROL_CLEAN = np.array([r["clean"] for r in _AXES["runs"] if r["kind"] == "control"])
CONTROL_TRAJ = {
    lab: r["traj"] for lab, r in (fetch_optional(ac.FINISHED_TRAJ_REF) or {}).items() if lab.startswith("control")
}


def edit_measures(axes: dict) -> dict[str, float]:
    """The D2.2 measurements of the e₁ edit from the axis scoring of one run, as the masking scout takes them."""
    drop, clean, null = np.array(axes["drop"]), np.array(axes["clean"]), np.array(axes["null"])
    net = drop[0] - np.median(drop[1:], axis=0)  # (doses, ops)
    way = clean[D] - null[D]
    return {
        "difference": float(clean[D]),
        "removal": float(net[-1, D] / way),
        "raw removal": float(drop[0, -1, D] / way),
        "task": float(clean[OTHER].mean()),
        "task, edited": float((clean - drop[0, -1])[OTHER].mean()),
        "spill": float(net[:, OTHER].max()),
        "baseline": float(np.median(drop[1:], axis=0)[-1, D] / way),
    }


G = {lab: edit_measures(r["axes"]) for lab, r in RUNS.items() if r.get("axes")}


def num(v: float, spec: str = ".2f") -> str:
    half = 0.5 * 10 ** -int(spec[-2])
    return f"{0.0 if abs(v) < half else v:{spec}}".replace("-", "−")


def span(values, spec: str = ".2f") -> str:
    v = np.asarray(list(values), float)
    return f"{num(float(v.min()), spec)} to {num(float(v.max()), spec)}"


def table_html(head: list[str], rows: list[list[str]], caption: str) -> str:
    import re

    def code(c: str) -> str:
        return re.sub(r"`([^`]+)`", r"<code>\1</code>", c)

    ths = "".join(f"<th{' class=num' if i else ''}>{code(h)}</th>" for i, h in enumerate(head))
    body = "".join(
        "<tr>" + "".join(f"<td{' class=num' if i else ''}>{code(c)}</td>" for i, c in enumerate(r)) + "</tr>"
        for r in rows
    )
    return figure_html(f"<table><thead><tr>{ths}</tr></thead><tbody>{body}</tbody></table>", caption=caption)


def ink_diff() -> str:
    return light_dark("#b2182b", "#ff8f8f")


def ink_other() -> str:
    return light_dark("#2166ac", "#7fb2f0")


def ghost() -> str:
    return light_dark("#bbb", "#555")


SEED_MARKS = {900: "o", 901: "s", 902: "D", 903: "^"}
ROLES = ("first operand", "`?`", "second operand", "`=`", "answer", "separator")


def role_mean(lab: str, key: str = "gate") -> np.ndarray:
    """A selection measurement by slice (1 to 3) and role: the mean over the four equations of a context."""
    return np.array(SELECTION[lab][key]).reshape(3, 4, 6).mean(axis=1)


def leading_role(lab: str) -> str:
    """The role with the most mask at slices 2 and 3 at the end of training."""
    return ROLES[int(role_mean(lab)[1:].mean(axis=0).argmax())]


def reach_epoch(lab: str, level: float = 0.6) -> float:
    """The first recorded epoch at which expected match on `difference` (held-out sample) reaches *level*."""
    t = RUNS[lab]["traj"]
    e = np.asarray(t["eem_per_op"])[:, D]
    hit = np.flatnonzero(e >= level)
    return float(t["epoch"][hit[0]]) if len(hit) else float("nan")


# %%

r"""
## Observations

- [The mute and the edit (E1)](#the-mute-and-the-edit-e1): with the mute, the edit took `difference` and most of the other ops with it, in all four runs, so it no longer showed where the op was.
- [Other ops on the axis along training (E2)](#other-ops-on-the-axis-along-training-e2): every state gained a large component along $e_1$, the same on `difference` contexts as on the others, most of it in the first few epochs while the pull mask was still weak. The focus of the mask moved from the answers to the separators.
- [A directional mute (E3)](#a-directional-mute-e3): muting only the part of the gradient that points away from zero kept the states off $e_1$ before the last slice, `difference` included. In two runs of four the edit took a third of the op at no cost to the others; in the other two it took little. The model did worse on the task overall.
- [A lighter directional mute (E4)](#a-lighter-directional-mute-e4): at 1% of the E3 weight, the edit removed a little less of the op than without the mute. Spill fell to within the D2.2 criterion in three runs of four, with no cost to learning. At 10% of the weight, the edit removed less still. At slices 1 to 3 the op lay along $e_1$ at the answers without the mute and at 1% of the weight, and much less far at 10%.
- [Writer decay and an update mute (E5)](#writer-decay-and-an-update-mute-e5): under a weak weight decay on the $e_1$ rows of the writers, spill ended below the unmuted runs in two runs of four and at about twice their level in the other two, with no difference on average; a lighter decay and a directional mute on the update, at two runs each, looked like the unmuted runs.
- [A shade lighter and heavier (E6)](#a-shade-lighter-and-heavier-e6): the directional update mute at twice its E5 weight lowered spill below the unmuted runs in four runs of four, as far as the faint directional mute, and removed about as much of the op as without a mute; the other three variants did no better than unmuted.
- [Between the light and the faint mute (E7)](#between-the-light-and-the-faint-mute-e7): at a weight between the two, the directional mute left spill at about none in all four runs and removed nearly as much of the op as the faint mute in three; the other ops lay near zero along $e_1$ at every position of slices 1 to 3, the cleanest picture of any condition.
- [Fainter, and held flat (E8)](#fainter-and-held-flat-e8): the faint directional mute held at its early weight for the whole run, at every slice, kept spill within the D2.2 criterion in all four runs (the scheduled faint mute missed it in one), with removal a shade under that of the scheduled faint mute; a mute at a third of the faint weight, or the flat one a touch lighter, did no better than no mute.

## Scope and method

This is an exploratory study, with no preregistration and no gate. It has sixteen conditions at seeds 900 to 903, one run per seed, except that two of the three in E5 and two of the four in E6 and one in E8 ran at seeds 900 and 901 only. Half the `difference` contexts are labelled, and the draw of which ones is fixed for the whole run. No context of another op has a label.
<!-- REVIEW: was "Half the contexts are labelled". The draw is taken over every context but a label counts only on a `difference` context (`drew = fixed_draw[line] & is_anchored` in sca.anchoring; n_labelled is about 21,400 of 42,891 `difference` contexts in the stored runs). So the mute reaches every context of the six other ops and half of the `difference` ones. Verify: `n_labelled` and `n_anchored` in the results ref. -->

Every run starts from the best condition of the [masking scout](/docs/m2/masking-scout/report.py) with no oracle: a backprop mask on slices 1 to 3, whose focus follows $|\alpha|$ over positions and slices and is sharp by epoch 100, with the mask strength ramped in over 40 epochs and held to the end, the embedding table held off $e_1$, and no anchor terms. We call those runs _unmuted_; they are the scout runs, reused. The other conditions add a mute, and each E section gives its schedule and weight.

Mute
:   Reducing the $e_1$ gradient that comes from contexts with no label, so that they teach the model less along the axis. A mute can act on the gradient as it flows back through the states, or on the update of the weights. Outside E5 it acts on the backprop, at every slice and position. It leaves the labelled contexts alone, and every direction off the axis. Nothing is reversed or amplified.

Directional mute
:   A mute on only the part of the $e_1$ gradient that would move a state further from zero. The part that would move it back toward zero passes whole.

Mute weight ($\mu$)
:   How much the mute reduces the gradient, which it multiplies by $1 - \mu$: 0 is no mute, and 1 stops the gradient.

The conditions share seeds, but a shared seed fixes only the start.

Left out, for now: a two-way mute at a lower weight, a writer decay heavier than in E5, an update mute heavier than in E6, a mute focused on the positions where the pull mask is on, slice weights taken batch by batch from the labelled contexts, and lower label rates.

## The measurements

The measurements are those of the [masking scout](/docs/m2/masking-scout/report.py), on the held-out set at the end of training unless a figure shows them along training.

Expected match
:   How well the model completes the query of a context, against the answers that the examples allow; 1 is perfect.

Edit
:   The $e_1$ component of the state projected out at every slice and position.

Removal
:   The share of the way from the trained score on `difference` to the target null that the edit takes it, net of the same edit along other axes. 1 is full removal; higher is better.

Spill
:   The largest drop on another op under the edit at any of four doses, net as for removal. Lower is better; the D2.2 criterion is 0.02.

Alignment ($\alpha$)
:   The cosine between a state and $e_1$ (1 when the state points along $e_1$, 0 when it is perpendicular, −1 when opposite). For the other ops it is the mean over held-out contexts of all six other ops at each position, recorded along training. The figures take its size at each slice, averaged over the positions or the largest over them. A mean over ops can hide two ops placed with opposite signs.

Where the mask is
:   The strength of the pull mask at each position of a held-out `difference` context, by slice, as the masking scout measured it.
"""

# %%

# %%

if not (len(NO_PUSH) == 4 and len(PUSH) == 4 and all(lab in G and lab in SELECTION for lab in NO_PUSH + PUSH)):
    stop("Results to come.")

E1 = NO_PUSH + PUSH


def curves_data(labels: list[str]) -> dict:
    """Expected match along training on `difference` and on the other ops (mean), as trained and under the full
    edit, one column per condition, with the schedules underneath and the range of the controls behind.
    """

    def pair(e) -> dict:
        e = np.asarray(e)
        return {"difference": e[:, D].tolist(), "other": e[:, OTHER].mean(axis=1).tolist()}

    control = [pair(t["eem_per_op"]) for t in CONTROL_TRAJ.values()]
    kinds = list(dict.fromkeys(RUNS[lab]["kind"] for lab in labels))
    out = []
    for kind in kinds:
        runs = []
        for lab in labels:
            if RUNS[lab]["kind"] != kind:
                continue
            t = RUNS[lab]["traj"]
            push = np.asarray(t["anti_weight"], float)
            runs.append({
                "seed": RUNS[lab]["model_seed"],
                "epoch": t["epoch"],
                "clean": pair(t["eem_per_op"]),
                "edited": pair(t["eem_per_op_edited"]),
                "mask": t["weight"],
                "lr": (np.asarray(t["lr"]) / np.max(t["lr"])).tolist(),
                "push_first": push[:, 1].tolist(),
                "push_last": push[:, -1].tolist(),
            })  # fmt: skip
        out.append({"name": SHOWN[kind], "runs": runs})
    return {
        "control": {
            "epoch": next(iter(CONTROL_TRAJ.values()))["epoch"],
            **{
                k: {"lo": np.min([c[k] for c in control], axis=0).tolist(), "hi": np.max([c[k] for c in control], axis=0).tolist()}
                for k in ("difference", "other")
            },
        },
        "conditions": out,
    }  # fmt: skip


@memo
def curves_draw(data: dict, name: str, alt_text: str, title: str = "with and without the mute") -> str:  # noqa: C901
    """Draw the curves figure; `title` names the mute in the caption."""

    @themed(
        name=f"mask-push-{name}-curves",
        alt_text=alt_text,
        caption=f"""
            **What the edit does along training, {title}.** One column per condition, its four
            runs drawn together, with a mark at the end of each line for the seed: circle 900, square 901,
            diamond 902, triangle 903. Top row: expected match on
            `difference`, as trained (solid) and with $e_1$ removed at every slice (dashed). Middle row: the same for
            the mean over the other six ops. The grey band is the range over eight controls, trained with no mask.
            Lower rows: the schedules, namely the learning rate as a share of its peak and the strength of the pull
            mask. Under them, on a log scale that reaches zero at the bottom, the mute weight (or the decay per step) at slice 1 and at the last slice. The curves are
            measured on 200 held-out contexts per op, so they end a little away from the whole-set scores in the
            table.
        """,
    )
    def _plot() -> plt.Figure:  # noqa: C901 — four rows of panels in one pass
        conditions = data["conditions"]
        fig, axes = plt.subplots(
            4, len(conditions), figsize=(max(2.6 * len(conditions), 5.2), 5.4), layout="constrained", sharex=True,
            sharey="row", squeeze=False, height_ratios=(3, 3, 1.1, 1.1),
        )  # fmt: skip
        c = data["control"]
        neutral = light_dark("#666", "#aaa")
        for j, condition in enumerate(conditions):
            for i, (key, ink) in enumerate((("difference", ink_diff()), ("other", ink_other()))):
                ax = axes[i, j]
                ax.fill_between(c["epoch"], c[key]["lo"], c[key]["hi"], color=ghost(), alpha=0.5, lw=0, zorder=1)
                for run in condition["runs"]:
                    for series, style, label in (("clean", "-", "as trained"), ("edited", "--", "e₁ removed")):
                        y = run[series][key]
                        ax.plot(run["epoch"], y, style, lw=0.9, color=ink, zorder=3, label=label)
                        ax.plot(run["epoch"][-1], y[-1], SEED_MARKS[run["seed"]], ms=3.2, color=ink, zorder=4, clip_on=False)  # fmt: skip
                ax.set_ylim(0, 0.8)
                ax.tick_params(labelsize=6)
                if i == 0:
                    ax.set_title(condition["name"], fontsize=7)
                if j == 0:
                    ax.set_ylabel("difference" if key == "difference" else "other ops, mean", fontsize=7)
            ax = axes[2, j]
            run = condition["runs"][0]
            ax.plot(run["epoch"], run["lr"], "-", lw=0.7, color=ghost(), label="learning rate, of its peak")
            ax.plot(run["epoch"], run["mask"], "-", lw=1.0, color=neutral, label="mask strength")
            ax.set_ylim(-0.08, 1.08)
            ax.set_yticks([0, 1])
            ax.tick_params(labelsize=6)
            if j == 0:
                ax.set_ylabel("schedules", fontsize=7)
            ax = axes[3, j]
            # Symmetric log: the decay per step follows the learning rate down to zero, which a log axis would clip.
            ax.set_yscale("symlog", linthresh=1e-7, linscale=0.4)
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 1e-6, 1e-3, 1])
            ax.yaxis.set_minor_locator(NullLocator())
            if max(run["push_first"]) > 0:
                ax.plot(run["epoch"], run["push_first"], "--", lw=0.9, color=neutral, label="mute or decay, slice 1")
                ax.plot(run["epoch"], run["push_last"], ":", lw=0.9, color=neutral, label="mute or decay, last slice")
            else:
                ax.text(
                    0.5, 0.5, "no mute", transform=ax.transAxes, ha="center", va="center", fontsize=6, color=neutral
                )
            ax.tick_params(labelsize=6)
            ax.set_xlabel("epoch", fontsize=7)
            if j == 0:
                ax.set_ylabel("weight", fontsize=7)
        seen: dict[str, Any] = {}
        for ax in (axes[0, 0], *axes[2], *axes[3]):
            for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
                seen.setdefault(label, handle)
        fig.legend(list(seen.values()), list(seen), loc="outside upper center", ncols=3, frameon=False, fontsize=7)
        return fig

    return _plot()


def end_table(labels: list[str], caption: str) -> str:
    """One row per condition: median over the seeds, with the range."""
    head = ["condition", "`diff`", "removal ↑", "raw removal", "other axes", "task", "task, edited", "spill ↓"]
    kinds = list(dict.fromkeys(RUNS[lab]["kind"] for lab in labels))
    rows = [
        [
            f"{SHOWN[kind]} ({sum(RUNS[lab]['kind'] == kind for lab in labels)} runs)",
            *(
                spread([G[lab][k] for lab in labels if RUNS[lab]["kind"] == kind])
                for k in ("difference", "removal", "raw removal", "baseline", "task", "task, edited", "spill")
            ),
        ]
        for kind in kinds
    ]
    if len(CONTROL_CLEAN):
        rows.insert(0, [f"control ({len(CONTROL_CLEAN)} runs)", spread(CONTROL_CLEAN[:, D]), "", "", "", spread(CONTROL_CLEAN[:, OTHER].mean(axis=1)), "", ""])  # fmt: skip
    return table_html(head, rows, caption)


def other_alpha(lab: str, series: str = "alpha_other", stat: str = "mean") -> np.ndarray:
    """The size of the alignment with e₁ at each slice along training: the mean (or the largest, under
    `stat="max"`) over positions of |α|, where α at a position is the mean over held-out contexts of the six other
    ops (`alpha_other`), or of `difference` (`alpha_anchored`).
    """
    a = np.abs(np.asarray(RUNS[lab]["traj"][series], float))  # (records, slices, positions)
    return a.max(axis=2) if stat == "max" else a.mean(axis=2)


STAT_NAMES = {"mean": "mean over positions", "max": "largest over positions"}


@memo
def alpha_draw(data: dict, alt_text: str, name: str = "e2") -> str:  # noqa: C901 — one figure
    """Draw alignment along training: one row per slice, one column per condition, for the mean over positions and
    then for the largest over them.
    """

    @themed(
        name=f"mask-push-{name}-alpha",
        alt_text=alt_text,
        caption="""
            **How far the states lie along $e_1$ over training, slice by slice.** One row per slice after the
            embedding, the last slice at the top. The left group of columns gives, for each condition, the size of the alignment with $e_1$ at
            each position of a held-out context, averaged over the positions; the right group gives the largest over
            them. Each is averaged over held-out `difference` contexts (red) or over contexts of the six other ops
            (blue). The thick line is the median over runs, the hairlines are the runs.
        """,
    )
    def _plot() -> plt.Figure:
        slices = data["slices"][::-1]  # deepest at the top, as in earlier reports
        names = list(dict.fromkeys(r["name"] for r in data["runs"]))
        cols = [(stat, n) for stat in ("mean", "max") for n in names]

        def top(stat: str) -> float:
            return 1.05 * max(max(r[key][stat][s]) for r in data["runs"] for key in ("alpha", "diff") for s in slices)

        tops = {stat: top(stat) for stat in ("mean", "max")}
        fig, axes = plt.subplots(
            len(slices), len(cols), figsize=(max(1.45 * len(cols), 5.2), 0.95 * len(slices) + 0.9),
            layout="constrained", sharex=True, squeeze=False,
        )  # fmt: skip
        for j, (stat, cname) in enumerate(cols):
            runs = [r for r in data["runs"] if r["name"] == cname]
            epoch = runs[0]["epoch"]
            for i, s in enumerate(slices):
                ax = axes[i, j]
                for key, ink, label, z in (
                    ("alpha", ink_other(), "other ops", 2),
                    ("diff", ink_diff(), "difference", 3),
                ):
                    for run in runs:
                        ax.plot(run["epoch"], run[key][stat][s], "-", lw=0.35, alpha=0.6, color=ink, zorder=z)
                    median = np.median([run[key][stat][s] for run in runs], axis=0)
                    ax.plot(epoch, median, "-", lw=1.3, color=ink, zorder=z + 2, label=f"{label}, median")
                ax.set_ylim(0, tops[stat])
                ax.tick_params(labelsize=5)
                if j not in (0, len(names)):
                    ax.tick_params(labelleft=False)
                if i == 0:
                    ax.set_title(f"{cname}\n{STAT_NAMES[stat]}", fontsize=6)
                if i == len(slices) - 1:
                    ax.set_xlabel("epoch", fontsize=6)
                if j == 0:
                    ax.set_ylabel(f"slice {s}\n|α|", fontsize=6)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, fontsize=7)
        return fig

    return _plot()


def alpha_data(labels: list[str]) -> dict:
    return {
        "slices": [1, 2, 3, 4],
        "runs": [
            {
                "name": SHOWN[RUNS[lab]["kind"]],
                "seed": RUNS[lab]["model_seed"],
                "epoch": RUNS[lab]["traj"]["epoch"],
                "alpha": {
                    stat: {s: other_alpha(lab, stat=stat)[:, s].tolist() for s in (1, 2, 3, 4)}
                    for stat in ("mean", "max")
                },
                "diff": {
                    stat: {s: other_alpha(lab, "alpha_anchored", stat)[:, s].tolist() for s in (1, 2, 3, 4)}
                    for stat in ("mean", "max")
                },
            }
            for lab in labels
        ],
    }


def sites_data(labels: list[str]) -> dict:
    """The size of the alignment at every position of a held-out context at the end of training, by slice."""

    def last(lab: str, series: str) -> dict:
        a = np.abs(np.asarray(RUNS[lab]["traj"][series], float))[-1]  # (slices, positions)
        return {s: a[s].tolist() for s in (1, 2, 3, 4)}

    return {
        "slices": [1, 2, 3, 4],
        "roles": ["x", "?", "y", "=", "ans", "⏎"],
        "runs": [
            {
                "name": SHOWN[RUNS[lab]["kind"]],
                "seed": RUNS[lab]["model_seed"],
                "diff": last(lab, "alpha_anchored"),
                "other": last(lab, "alpha_other"),
            }
            for lab in labels
        ],
    }


@memo
def sites_draw(data: dict, alt_text: str, name: str) -> str:
    """Draw the alignment by position at the end of training: one row per slice, one column per condition."""

    @themed(
        name=f"mask-push-{name}-sites",
        alt_text=alt_text,
        caption="""
            **Where along a context the states lie along $e_1$, at the end of training.** One column per condition
            and one row per slice, the last slice at the top. Along each panel, the 24 positions of a held-out context: four equations of
            first operand, `?`, second operand, `=`, answer and separator, with the answers marked. The size of the
            alignment with $e_1$ at each position, averaged over held-out `difference` contexts (red) or over
            contexts of the six other ops (blue): the thick line is the median over runs, the hairlines are the
            runs.
        """,
    )
    def _plot() -> plt.Figure:
        slices = data["slices"][::-1]  # deepest at the top, as in earlier reports
        names = list(dict.fromkeys(r["name"] for r in data["runs"]))
        n_pos = len(data["runs"][0]["diff"][slices[0]])
        x = np.arange(n_pos)
        answers = [k for k in x if data["roles"][k % len(data["roles"])] == "ans"]
        top = 1.05 * max(max(max(r[key][s]) for s in slices) for r in data["runs"] for key in ("diff", "other"))
        fig, axes = plt.subplots(
            len(slices), len(names), figsize=(max(2.2 * len(names), 5.2), 0.85 * len(slices) + 0.6),
            layout="constrained", sharex=True, sharey=True, squeeze=False,
        )  # fmt: skip
        for j, cname in enumerate(names):
            runs = [r for r in data["runs"] if r["name"] == cname]
            for i, s in enumerate(slices):
                ax = axes[i, j]
                for key, ink, z in (("other", ink_other(), 2), ("diff", ink_diff(), 3)):
                    for run in runs:
                        smooth_step(ax, x, run[key][s], ramp=0.6, color=ink, lw=0.35, alpha=0.6, zorder=z)
                    median = np.median([run[key][s] for run in runs], axis=0)
                    smooth_step(ax, x, median, ramp=0.6, color=ink, lw=1.4, zorder=z + 2)
                ax.set_xlim(-0.5, n_pos - 0.5)
                ax.set_ylim(0, top)
                ax.set_yticks([0, 0.2, 0.4] if top > 0.4 else [0, 0.2])
                ax.set_xticks(answers, ["ans"] * len(answers))
                ax.tick_params(labelsize=5)
                if i == 0:
                    ax.set_title(f"{cname} ({len(runs)} runs)", fontsize=7)
                if j == 0:
                    ax.set_ylabel(f"slice {s}\n|α|", fontsize=6)
        return fig

    return _plot()


# %%

_e1_alt = """
    Without the mute, the edit takes difference to near zero from about epoch 64 and leaves the other ops close to
    their trained curve. With the mute, the edit also takes difference to near zero, but the other ops under the
    edit fall far below their trained curve from early in training, and the gap widens to the end. A grid of line
    charts over 400 epochs, one column per condition with four seeds each; the end values are in the table below.
"""
_e1_caption = f"""
    **Each condition at the end of training, on the whole held-out set.** Removal is net of the same edit along
    other axes; raw removal is not, and "other axes" is how much of `difference` that edit along other axes takes
    (the median over the axes). Task is the mean expected match over the other six ops, as trained and under
    the edit. {spread_key("runs")}
"""

rf"""
## The mute and the edit (E1)

Does a mute make the edit more selective? The main measure is spill, with removal beside it. If the mute keeps other ops off the axis, spill falls and removal stays where it was.

The mute here follows the schedule of the anti term in the recipe of record (from the slice-terms experiment), doubled. Its weight is 0.5 at every slice until about epoch 100, and by epoch 360 it eases to weights that fall with depth, from 0.32 at slice 1 to 0.06 at the last slice. It mutes both directions along $e_1$.

Acting on the backprop, the mute compounds with depth. Gradient on $e_1$ that travels back along the residual stream[^residual] is reduced once at each slice it passes. Early in training, the weights in the last block that write onto $e_1$ (its _writers_) keep half of their $e_1$ gradient, whereas the writers in the first block keep about a sixteenth. Late in training the first block keeps about two fifths, and the last nearly all. So the mute is heaviest on the early blocks and early in training, more steeply so than the anti term, which as a cost on the states does not compound. The weight at the embedding slice acts on nothing here, since the embedding table is held off the axis.

[^residual]: Residual stream: the running sum that each block reads from and adds to.

Two things could keep the mute from helping. The remaining spill may come from what the labelled contexts put on the axis, if the other contexts then use it. A mute on the unlabelled contexts cannot reach that, so spill would stay where it was, as with the unfocused mask in E3 of the masking scout, which also left the spill where it was. And the mute also reaches the unlabelled half of the `difference` contexts, and the part of a labelled context that the training window cuts short, since a label counts only on a context the window shows whole. From those the model may learn the op more slowly, or learn a copy of it off the axis, which the edit would leave in place; removal would then fall.

{curves_draw(curves_data(E1), "e1", _e1_alt)}

The mute made the edit far less selective, in all four runs. Without it the edit cost the other ops little; with it, the edit took most of what the model had learned of them (table below), and the gap between the two conditions is many times the spread over seeds. The cost appeared early: by epoch 100 the edit already took more from the other ops with the mute than the edit did at the end of training without the mute, and the gap widened to the end.

Removal looks much the same with and without the mute. But with the mute the edit took all of `difference` and most of every other op, so removal no longer says where `difference` is held.

As trained, the muted runs ended with the other ops where the unmuted runs did. Three of them ended with `difference` there too, and one (seed 902) a little lower, below the level of the controls.

{end_table(E1, _e1_caption)}

So the mute did not keep the other ops off the axis.
"""

# %%


def _end_alpha(labels: list[str]) -> list[float]:
    """The size of the alignment of the other ops at slices 2 to 4 at the end of training, every run and slice."""
    return [float(v) for lab in labels for v in other_alpha(lab)[-1, 2:]]


def _early_alpha(labels: list[str], epoch: int = 8) -> list[float]:
    """As `_end_alpha`, at the record nearest *epoch*."""
    out = []
    for lab in labels:
        i = int(np.argmin(np.abs(np.asarray(RUNS[lab]["traj"]["epoch"]) - epoch)))
        out += [float(v) for v in other_alpha(lab)[i, 2:]]
    return out


def _reach(labels: list[str]) -> list[float]:
    return [reach_epoch(lab) for lab in labels]


# REVIEW: claims review of E2. "The other ops moved onto e1" became "every state gained a shared component along
# e1", since alpha_anchored matches alpha_other within 0.05 at every position, with one sign per run; and the
# account now has two readings (the corrective gradient muted, and Adam re-weighting the e1 writers toward the
# labelled contexts), with the epoch-8 timing (mask at ~6%) against the pull mask starting it. Verify: alpha_anchored
# against alpha_other in the push runs; other_alpha at the record nearest epoch 8.
# REVIEW: "close at every position" and "does not depend on the op" narrowed. At the end of training the signed
# alpha_anchored and alpha_other agree within 0.05 away from the answers, but at the answer positions of slices 2 to 4
# `difference` lies further along the axis by 0.10 to 0.25 (3 to 10 positions per slice differ by more than 0.05).
# The shared component is still most of it (0.5 to 1.0), so the conclusion about the edit stands. The epoch-8 share
# is 0.24 to 0.79 over runs and slices 2 to 4, so "a quarter to three quarters" became "about a quarter to four
# fifths". Verify: abs(alpha_other - alpha_anchored)[-1] by slice and position in the push runs.
_e2_alt = """
    Unmuted, the states stay near zero alignment with e1 at every slice for the whole run, on difference and on the
    other ops, though at the position where it is largest difference reaches a fifth to a third at slices 2 and 3. With
    the mute, both rise together within the first few dozen epochs to more than half averaged over positions, and to
    nearly all at the largest position at the later slices, and stay there to the end. Line charts in four rows,
    one per slice, and four columns: unmuted and muted, mean and largest over positions; medians thick, runs as hairlines.
"""

rf"""
## Other ops on the axis along training (E2)

How far do the other ops lie along $e_1$, slice by slice along training, with and without the mute? We also check two costs: how soon the model learns `difference`, and whether the pull mask still ends at the answers.

In the scout runs that alignment was mostly in place by epoch 32 and changed little afterwards, while spill grew. So the late spill could come from more of the other ops on the axis or from more use of what is already there.

{alpha_draw(alpha_data(E1), _e2_alt)}

With the mute, the states lay largely along $e_1$ at every slice, whether averaged over positions or taken at the position where they lie furthest. The `difference` contexts moved just as far. In each muted run the two have one sign and are close at every position but the answers, where from slice 2 on `difference` lies further along the axis than the other ops do.

Without the mute, the alignment averaged over positions is small even on `difference`, because the op lies along $e_1$ at a few positions only. The largest over positions (right-hand columns) shows it: there `difference` stands well above the other ops at slices 2 and 3.

So the mute did not draw the content of other ops onto the axis. Instead, every state gained a shared component along $e_1$ that depends little on the op, and the edit, by taking that component away, breaks every op. The masking scout saw something similar, which it called a latch: the embedding of one syntax token started with a small lean along $e_1$, the mask fed it, and within a few dozen epochs it lay almost wholly on the axis, so the edit took every op. Here the embedding table is held off the axis, and the shared component is in the states.

The component came early. By epoch 8, with the pull mask at about 6% of its strength, the alignment at slices 2 to 4 was already between about a quarter and four fifths of its final size, and in three runs of four most of the rise was over by epoch 32. So the pull mask can have done little to start it.

The focus of the pull mask moved too: with the mute, it ended with the most mask at the separators of `difference` contexts in all four runs, where without the mute it ended at the answers. At the last slice the separators and the `?` lie almost wholly along $e_1$. The muted runs learned `difference` about as fast as the unmuted ones, apart from seed 902, the one that ended lower.

Two accounts fit, and these runs do not separate them.

- The task gradient from the unlabelled contexts may keep the unmuted runs off $e_1$: whatever reaches the axis without helping a context, the loss on that context pulls back off. The mute reduced that on most contexts, so nothing pulled the states back, and a shared offset could grow unchecked.
- The optimizer may matter more than the size of the mute. These runs train with AdamW, which scales the update of each weight by the typical size of its gradient, so reducing a gradient uniformly is mostly undone, and the mute changes the mix instead. For the weights that write onto $e_1$, the unlabelled contexts, at least 13 of every 14, count for as little as a sixteenth as much (E1), and the labelled `difference` contexts dominate. A shared offset that helps `difference` would then be learned, whatever the pull mask asks.

The early timing fits both. A mute with no pull mask, or an optimizer that does not rescale, would tell them apart. E3 of the masking scout, where a mute at full strength did no better than no mute, is compatible with either: its runs were already unselective.
"""

# %%

# %%

_e3_alt = """
    With the directional mute, the edit leaves difference where it is for about the first 150 epochs, as if nothing were
    on e1, and the model rises more slowly on difference and the other ops and ends lower than without the mute and
    than the controls. Late in training the edit takes part of difference in all four runs, by most in two. A grid of line charts over 400 epochs,
    one column per condition with four seeds each; the end values are in the table below.
"""
_e3_alpha_alt = """
    With the directional mute, the alignment with e1 stays near zero at slices 1 to 3 throughout training, on
    difference and on the other ops, both averaged over positions and at the position where it is largest, while the
    unmuted runs stay clearly above zero. At the last slice the muted runs rise from about epoch 80 to about the level
    of the unmuted runs. Line charts in four rows, one per slice, and four columns: unmuted and muted, mean
    and largest over positions.
"""
_e3_caption = f"""
    **The directional mute at the end of training, beside the unmuted runs.** As the table of E1.
    {spread_key("runs")}
"""


def _alpha_23(labels: list[str]) -> list[float]:
    """The size of the alignment at slices 2 and 3 at the end of training, on `difference` and on the other ops."""
    return [
        float(v)
        for lab in labels
        for series in ("alpha_other", "alpha_anchored")
        for v in other_alpha(lab, series)[-1, 2:4]
    ]


def _alpha_last(labels: list[str]) -> list[float]:
    """The size of the alignment at the last slice at the end of training, on `difference` and on the other ops."""
    return [
        float(v)
        for lab in labels
        for series in ("alpha_other", "alpha_anchored")
        for v in other_alpha(lab, series)[-1, -1:]
    ]


assert max(_alpha_23(OUTWARD) or [0.0]) < 0.01, "the E3 text says below 0.01"

if len(OUTWARD) != 4 or not all(lab in G and lab in SELECTION for lab in OUTWARD):
    stop("Results to come.")

# REVIEW: claims review of E3 narrowed "kept everything off e1, the op included" to slices 1-3: the last slice
# keeps 0.03-0.07 (like no push), and at seeds 900/903 the edit removed about a third of `difference` net at zero
# spill. The removal sentence is now split by seed; "as the push eased" became a timing note (the last-slice
# component rises near epoch 80, before the easing). Verify: _alpha_last, G[...]["removal"] by seed.
# REVIEW: "AdamW turns that small pull into a full-sized step" was too strong; a bias on part of the gradient keeps its
# size relative to the task gradient under AdamW (only a whole-gradient scale is undone). Verify: E2's AdamW account.
rf"""
## A directional mute (E3)

The directional mute leaves whole the pull back toward zero that the two-way mute reduced. If the two-way mute failed because it took away that pull, the directional mute should keep the states near zero, with spill at or below the unmuted runs. If it failed because the optimizer left the axis to the labelled contexts, a shared offset can still form here, since the outward part is still muted. It has the same schedule and weight as the mute of E1.

{curves_draw(curves_data(NO_PUSH + OUTWARD), "e3", _e3_alt, "with the directional mute and with none")}

The directional mute kept the states off $e_1$ before the last slice, `difference` included: at slices 2 and 3 the alignment ended below 0.01 on `difference` and on the other ops, well under the unmuted runs.

{alpha_draw(alpha_data(NO_PUSH + OUTWARD), _e3_alpha_alt, "e3")}

At the last slice, where the mute is lightest, a small component remained, about the same on `difference` as on the other ops. The unmuted runs have one of a similar size there, so the mute may not have caused it.

What the edit took split by seed. At seeds 900 and 903 it took about a third of `difference`, net of the same edit along other axes; at seeds 901 and 902 it took no more of `difference` than an edit along any other axis. In all four runs it cost the other ops nothing. These runs were also fragile to any edit: the edit along other axes took several times as much of `difference` as in the unmuted runs, so a net removal of a third rests on a large and varied baseline.

For about the first 150 epochs the edit took none of `difference` (the dashed lines for the muted runs in the first figure of this section). After that the dashed lines fall away in all four runs. The figure shows the edit before netting, and at seeds 901 and 902 the fall is no larger than under an edit along other axes; at seeds 900 and 903 it is, so there some of the op came onto the axis late. The mute weight eases over the same stretch, but the last-slice component starts to rise earlier, near epoch 80, so the timing neither shows nor excludes that the easing of the weight let the component in.

The model also rose more slowly throughout, and ended lower on `difference` and on the other ops; none of these runs reached the level of the controls. With the learning rate at zero by the end, these runs cannot tell slower learning from learning less. The pull mask ended with most of its weight at `=` in all four runs. With the alignment near zero at slices 1 to 3, the focus was choosing among states that barely lie on the axis, so we read nothing into where it ended.

{end_table(NO_PUSH + OUTWARD, _e3_caption)}

Muting only the outward part acted as a strong pull toward zero, stronger than the pull mask on the labelled contexts. One possible account is that along $e_1$ the gradient from most contexts points either way about equally often. Removing part of every outward step then leaves a steady net pull toward zero. Unlike the two-way mute, this does not scale a whole gradient down, so AdamW (E2) does not undo it: the pull keeps its size relative to the task gradient on the weights that write onto $e_1$, much as the gradient of a cost on the states would, and it grows with the weight. If this holds, the directional mute is a pull toward zero whose strength the weight sets, and this weight was far too strong.

The account does not say why the model rose more slowly on the other ops.
"""

# %%

_e4_alt = """
    With the faint directional mute, the edit removes difference about as the unmuted runs do, and the model learns
    every op as fast. With the light directional mute, the edit removes a little less and difference ends a little
    lower. The mute weights, on a log scale under the schedules, ease from 0.05 and 0.005 to lower values that fall
    with depth. A grid of line charts over 400 epochs, one column per condition with four seeds each.
"""
_e4_alpha_alt = """
    With the faint directional mute, the alignment with e1 stays below the unmuted runs for most of training at
    slices 1 to 3, on difference and on the other ops, and mostly below at the last slice. With the light directional
    mute it stays near zero at slices 1 to 3, though difference rises at the position where it is largest, and it
    rises at the last slice. Line charts in four rows, one per slice,
    and six columns: three conditions, mean and largest over positions.
"""
_e4_sites_alt = """
    At the end of training, at slices 1 to 3, the alignment of difference with e1 peaks at the four answers without
    the mute and under the faint directional mute, with the other ops lower there; under the light directional mute
    difference is about a third as high, with small peaks at the answers and at the last = sign, and the other ops
    are near zero. At the last slice both peak at several positions of
    each equation. Three columns (unmuted, light, faint) of four panels, one per slice, over the 24 positions, with the
    median over runs drawn thick and each run as a hairline.
"""
_e4_caption = f"""
    **The directional mute at 10% and 1% of the weight, beside the unmuted runs.** As the table of E1.
    {spread_key("runs")}
"""


def _alpha_23_other(labels: list[str]) -> list[float]:
    """The size of the alignment of the other ops at slices 2 and 3 at the end of training."""
    return [float(v) for lab in labels for v in other_alpha(lab)[-1, 2:4]]


assert max(_alpha_23_other(OUT_LIGHT) or [0.0]) < 0.01, "the E4 text says below 0.01"


# REVIEW: the E4 alignment sentence is about the other ops but quoted the maxima of `_alpha_23`, which pools
# `difference` (0.07 against 0.12 were both `difference` values). It now gives the ranges over the other ops alone,
# which do not overlap at slices 1 to 3 and do overlap at the last slice. Verify: other_alpha(lab)[-1] by condition.
# REVIEW: "in every condition, `difference` lies mostly at the answers" narrowed to the unmuted and faint runs. Under
# the light mute |alpha| on `difference` is at most 0.13 at slices 1 to 3 (0.2 to 0.36 unmuted), and its largest
# position at slice 3 is the query `=` in three runs of four (at slice 2 too at seed 902). "The other ops are lower"
# under the faint mute holds away from the answers in all four runs; at the answers only at seeds 900 and 902 (901
# and 903 match the unmuted runs there). Verify: abs(alpha_anchored)[-1] and abs(alpha_other)[-1] by position.
if not (len(OUT_LIGHT) == 4 and len(FAINT) == 4 and all(lab in G and lab in SELECTION for lab in OUT_LIGHT + FAINT)):
    stop("Results to come.")

rf"""
## A lighter directional mute (E4)

How light can the directional mute be and still keep the other ops off $e_1$? At the weight of E3 it kept everything off, the op included. If the account there holds, the pull toward zero grows with the weight, so a much lighter mute should leave room for the pull mask to place the op. We ran it on the same schedule at 10% of that weight (0.05 early, the _light_ directional mute) and at 1% (0.005 early, the _faint_ one).

{curves_draw(curves_data(NO_PUSH + OUT_LIGHT + FAINT), "e4", _e4_alt, "with the directional mute at two lighter weights and with none")}

The faint mute traded a little removal for less spill (right column of the figure above, and the table below). Every faint run removed a little less of `difference` than every unmuted run, and spill fell by more than that, to about none in three runs of four. Taking the conditions as independent groups, both differences are larger than the spread over seeds would give by chance. Four runs per condition are few, and the unmuted runs are the scout's, trained before the mute was added to the code, so a difference between the two code paths cannot be ruled out; the trade is a lead to confirm, in both removal and spill. The model learned `difference` and the other ops as well as without the mute, and the pull mask ended at the answers in all four runs.

The light mute fell between the faint mute and the one at the E3 weight. Spill was about none in every run, but the edit removed clearly less, the runs were more fragile to an edit along any axis, and `difference` ended a little lower. The pull mask ended at the answers in three runs of four, and at `=` at seed 902.

{end_table(NO_PUSH + OUT_LIGHT + FAINT, _e4_caption)}

{alpha_draw(alpha_data(NO_PUSH + OUT_LIGHT + FAINT), _e4_alpha_alt, "e4")}

Under the faint mute the other ops lay less far along $e_1$ than without the mute at slices 1 to 3, and mostly at the last slice too. The alignment of `difference` averaged over positions fell as well, yet the edit still removed the op. Under the light mute the other ops lay nearly as close to zero at slices 1 to 3 as in E3, yet the edit still took most of the op. So the alignment averaged over positions says little about where the op lies, and the largest over positions (right-hand columns) shows `difference` still on the axis at some position.

{sites_draw(sites_data(NO_PUSH + OUT_LIGHT + FAINT), _e4_sites_alt, "e4")}

The figure above shows where. At slices 1 to 3, without the mute and under the faint one, `difference` lies along $e_1$ mostly at the answers, where the pull mask acts. Under the light mute it lies about a third as far: almost nothing at slice 1, at the answers at slice 2 in three runs of four, and at slice 3 about as far at the query `=` as at the answers. The mutes trim the other ops: under the light mute almost nothing else is left on the axis at those slices, and under the faint one the other ops are lower away from the answers in every run, and at the answers in two runs of four. At the last slice, which the pull mask does not reach, both lie along $e_1$ at several positions of each equation.

Fragility to any edit grew with the weight, and so did the loss in removal and in the `difference` score, so the weight sets how strongly the directional mute acts: at 1% of the E3 weight it kept part of the other ops off without taking the op, and at the E3 weight it kept both off. That fits the account in E3, though three weights on one schedule are few.
"""

# %%

_e5_alt = """
    With the writer decay at 0.1, the edit takes about as much of difference as unmuted and less of the other ops in
    two runs of four, and more in the other two. With the decay at 0.01 and with the directional update mute, the
    curves look like the unmuted ones. A grid of line charts over 400 epochs, one column per condition, with the
    decay and mute weights on a log scale underneath.
"""
_e5_caption = f"""
    **Writer decay and the directional update mute at the end of training, beside the unmuted runs.** As the table
    of E1; two runs for the light decay and the update mute, four for the others. {spread_key("runs")}
"""

# REVIEW (E5 claims round): "the writer decay cut spill in two runs and raised it in two" became "spill ended below /
# above the unmuted runs, with no difference on average". A shared seed fixes only the start, so the conditions are
# compared as two samples: spill, decay minus unmuted, is +0.02 with a Welch interval of -0.15 to +0.19 (decay minus
# faint +0.09, -0.08 to +0.27); the sd over runs is 0.11 against 0.03. "Cut spill to about none at seeds 900 and 901"
# narrowed: seed 900 ended at 0.033, above the 0.02 criterion. The light decay at seed 900 (0.18) is as high as the
# decay at 902 and 903 (0.22, 0.19), so "looked like the unmuted runs" and "rose to twice the unmuted level" describe
# the same size of spill; the text now says the spread without a mute may be wider than four runs show. Scope and
# the mute definition updated for E5 (eight conditions, two at two seeds; the update mute does not act on the
# backprop). Verify: G[lab]["spill"] over DECAY, DECAY_LIGHT, UPDATE, NO_PUSH, FAINT.
if not (
    len(DECAY) == 4
    and len(DECAY_LIGHT) == 2
    and len(UPDATE) == 2
    and all(lab in G for lab in DECAY + DECAY_LIGHT + UPDATE)
):
    stop("Results to come.")

rf"""
## Writer decay and an update mute (E5)

If the directional mute works as a pull toward zero, two simpler mechanisms might do the same job. The first is a weak weight decay on only the part of the writers that writes onto $e_1$: after each update, the $e_1$ rows of the output projections of every block shrink by the learning rate times a weight, as decoupled weight decay does, before the weights are renormalized. It acts on every step and uses no labels. We ran it with the weight on the schedule of E1, at 0.1 and 0.01 early (the _writer decay_ and the _light writer decay_).

The second is a mute on the update in place of the backprop. The task gradient of the contexts with no label is taken apart from that of the labelled ones, and on the $e_1$ rows of the writers, the part of it that would move a weight away from zero is reduced, before AdamW combines the two. It acts on each weight once, so it does not compound with depth. We ran it at 0.05 early (the _directional update mute_).

Since this is a scout, each condition ran at seeds 900 and 901 first, and the one that looked promising there, the writer decay, ran at 902 and 903 too.

{curves_draw(curves_data(NO_PUSH + DECAY + DECAY_LIGHT + UPDATE), "e5", _e5_alt, "with writer decay, with the directional update mute, and with none")}

None of the three made the edit reliably more selective. Under the writer decay, spill at seeds 900 and 901 ended below every unmuted run, at about none at seed 901, but at 902 and 903 it ended at about twice the unmuted level, and at seed 902 the pull mask ended at the second operand. So the first two seeds made it look better than it was. Removal and learning were about as without a mute, though the run at seed 901 ended a little below the controls on `difference` and on the other ops. Nor did the decay keep the other ops further off the axis: at slices 2 and 3 their alignment ended about where it does unmuted, where the faint directional mute had lowered it.

The light writer decay and the directional update mute looked much like the unmuted runs at their two seeds, with spill higher in one run of each; in the light decay run it was as high as in the two high runs of the writer decay. Two runs each are few, so these nulls are provisional.

{end_table(NO_PUSH + DECAY + DECAY_LIGHT + UPDATE, _e5_caption)}

At these weights, then, neither simpler mechanism showed the lower spill of the faint directional mute, and the writer decay split two and two. Taken as two groups, the writer decay and the unmuted runs do not differ in spill on average, and the decay runs spread about four times as widely. With four unmuted runs, we cannot tell whether the decay widened the spread or the spread without a mute is wider than those four runs show; the high run of the light decay fits the second. The decay is applied on every step, whatever the contexts teach, while the directional mute pulls only through the task gradient of the contexts with no label; that difference may matter, though four runs at one weight cannot show it.
"""

# %%

_e6_alt = """
    Under the heavier update mute the edit takes about as much of difference as unmuted and a little less of the
    other ops in every run; the four runs lie close together. The lighter writer decay looks like the unmuted runs,
    with one run taking more of the other ops; the heavier decay and the lighter update mute each have one run that
    takes clearly more. A grid of line charts over 400 epochs, one column per condition, with the decay and mute
    weights underneath.
"""
_e6_caption = f"""
    **The writer decay and the directional update mute at half and twice their E5 weights, at the end of training.**
    As the table of E1; four runs for the lighter decay and the heavier update mute, two for the others.
    {spread_key("runs")}
"""
_e6_sites_alt = """
    In all four conditions difference lies along e1 mostly at the four answers in most runs; under the heavier update
    mute one run also peaks at each second operand, under the lighter writer decay one run peaks at the operands
    instead, and under the faint mute the other ops stay near zero away from the answers. Four columns (unmuted, faint
    directional mute, lighter writer decay, heavier update mute) of four panels, one per slice, over the 24 positions,
    with the median over runs drawn thick and each run as a hairline.
"""

if not (
    len(DECAY_LIGHTER) == 4
    and len(UPDATE_HEAVIER) == 4
    and len(DECAY_HEAVIER) == 2
    and len(UPDATE_LIGHTER) == 2
    and all(lab in G for lab in DECAY_LIGHTER + DECAY_HEAVIER + UPDATE_LIGHTER + UPDATE_HEAVIER)
):
    stop("Results to come.")

# REVIEW (E6 claims round): spill "at or under the D2.2 criterion in three of them" corrected to two: the four runs
# end at 0.047, 0.041, -0.011 and 0.006 against a criterion of 0.02 (the faint mute has three within it). "A tenth of
# the weight of E3" corrected to a fifth, here and in the lede: the update mute is 0.1 early and the E3 weight 0.5.
# Verify: G[...]['spill'] for UPDATE_HEAVIER; `push_scale` 0.4 against PUSH_SCALE 2.0 in experiment.py.
# REVIEW (E6 claims round): the "more than the spread over seeds would give by chance" sentence gained two limits.
# Welch, heavier update mute minus unmuted: spill -0.067 (-0.114 to -0.019), removal +0.005 (-0.032 to +0.041). But
# seeds 900 and 901 are the runs that picked this condition out of four, and they sit only just under the lowest
# unmuted run (0.051); and the 16 runs of the other decay and update variants spread from -0.01 to 0.31 (sd 0.09
# against 0.03 unmuted), so the four unmuted runs probably understate the spread. The two runs added afterwards
# (902, 903) are the clear ones. Verify: G[...]['spill'] by seed for every E5 and E6 condition.
# REVIEW (E6 claims round): "the op was placed at two positions" at seed 901 narrowed. At the second operand the
# alignment is the same on `difference` as on the other ops (0.08, 0.19, 0.18 against 0.08, 0.19, 0.21 at slices 1
# to 3), so what lies there does not depend on the op; the pull mask does have weight there. Verify: the last entry
# of traj['alpha_anchored'] and traj['alpha_other'] at the second-operand positions.
rf"""
## A shade lighter and heavier (E6)

In E5 the light writer decay and the directional update mute gave steady curves with little spread between runs, though neither lowered spill. We ran each at half and twice its E5 weight: the writer decay at 0.005 and 0.02 early, the update mute at 0.025 and 0.1.

As in E5, each ran at seeds 900 and 901 first. The two that looked better there than their E5 weight, the lighter decay and the heavier update mute, also ran at 902 and 903.

{curves_draw(curves_data(NO_PUSH + DECAY_LIGHTER + DECAY_HEAVIER + UPDATE_LIGHTER + UPDATE_HEAVIER), "e6", _e6_alt, "with the writer decay and the update mute a shade lighter and heavier")}

The curves above show the edit along training, and the table below gives the scores at the end. The heavier update mute did best. In all four runs the edit took a little less of the other ops than in any unmuted run, with spill under the D2.2 criterion in two, and it removed about as much of `difference` as without the mute. That puts it beside the faint directional mute of E4 on spill, without the small loss in removal. Learning was about as without the mute: in two runs the other ops rose a little more slowly between about epochs 50 and 200, near the bottom of the range of the controls, and all four ended level with them.

Treating the conditions as independent groups, spill was lower than unmuted by more than the spread over seeds would give by chance; removal did not differ. But the runs at seeds 900 and 901 picked this condition out of the four, and ended only just under the lowest unmuted run, so the clear gain is only in the two runs added afterwards. And across the other variants of E5 and E6, spill spread several times as widely as over the four unmuted runs, so those four probably understate the spread.

The lighter writer decay kept spill near the unmuted level in three runs. At seed 902 the pull mask ended on the operands, as it has before at that seed, and spill rose to about twice the unmuted level. The heavier decay and the lighter update mute each had one run with clearly more spill, so we did not extend them.

Across the three weights of the update mute, spill at seed 901 fell as the weight rose, while at seed 900 it stayed low at every weight. So any trend with the weight rests on one seed.

{end_table(NO_PUSH + FAINT + DECAY_LIGHTER + DECAY_HEAVIER + UPDATE_LIGHTER + UPDATE_HEAVIER, _e6_caption)}

Under the heavier update mute, `difference` ended a shade lower than without the mute, within the range of the controls. A mute that slows learning along $e_1$ might lead the model to build a second copy of the op off the axis, but the edit along $e_1$ alone removed nearly all of `difference` (raw removal in the table), so no such copy shows in these scores.

To see where the op lies under the heavier update mute, the next figure compares it with the unmuted runs, the faint directional mute and the lighter writer decay, position by position.

{sites_draw(sites_data(NO_PUSH + FAINT + DECAY_LIGHTER + UPDATE_HEAVIER), _e6_sites_alt, "e6")}

Under the heavier update mute, `difference` lies along $e_1$ mostly at the answers at slices 1 to 3, as without the mute. At seed 901 it lies about as far at the second operand, where the pull mask also ended with some weight. The other ops lie just as far there, so that component may not be the op.

Unlike the faint directional mute, the update mute did not lower the other ops at the answers. Away from the answers it did, in three runs of four, the exception being seed 901, though less than the faint mute, which left almost nothing on the axis there. Under the lighter writer decay the picture is much as without a mute, except at seed 902, where the op lies on the operands and not at the answers, and at slice 1 of seed 903, where it also lies on the second operand.

So the mute on the update reached this at a fifth of the E3 weight, where the directional mute on the backprop needed 1%. The update mute acts on each writer once, while the backprop mute compounds with depth (E1), which may account for some of the gap in scale. Four runs are few, and the unmuted runs are the scout's, so this is a lead to confirm with more seeds, like the faint mute.
"""

# %%

_e7_alt = """
    Under the middle directional mute the edit takes nearly all of difference and almost nothing of the other ops in
    every run, like the light mute, while difference as trained ends near the controls, closer to the faint mute than
    to the light one; one run learns difference late, catching up by about epoch 100. A grid of line charts over 400 epochs, one
    column per condition, with the schedules and mute weights underneath.
"""
_e7_caption = f"""
    **The directional mute at three weights, at the end of training, beside the unmuted runs.** Columns as in the table of E1.
    {spread_key("runs")}
"""
_e7_sites_alt = """
    At slices 1 to 3, under the middle directional mute, difference lies along e1 at the answers and almost nowhere
    else, and the other ops lie near zero everywhere, lower than under the faint mute; under the light mute
    difference is lower again. At the last slice all four conditions have peaks at several positions. Four columns
    (unmuted, faint, middle, light) of four panels, one per slice with the last at the top, over the 24 positions.
"""

if not (len(MID) == 4 and all(lab in G for lab in MID)):
    stop("Results to come.")

rf"""
## Between the light and the faint mute (E7)

The light directional mute of E4 left almost no spill but removed clearly less of the op; the faint one kept more of the removal and left a little spill. Does a weight between them keep the spill of the light mute and the removal of the faint one? We ran the directional mute at 0.015 early, three times the faint weight and under a third of the light one (the _middle_ directional mute), at seeds 900 and 901 first and, since it looked promising, at 902 and 903. This condition was chosen after the E4 and E6 results had been read.

{curves_draw(curves_data(NO_PUSH + FAINT + MID + OUT_LIGHT), "e7", _e7_alt, "with the directional mute at three weights and with none")}

Spill fell to about none in all four runs, as under the light mute, and removal stayed close to that of the faint mute in three runs; at seed 902 it was clearly lower, with that run a little more fragile to an edit along any axis. The model learned about as without the mute: `difference` ended near the controls, two runs a shade under their range, though at seed 902 it rose late, catching up by about epoch 100, and in the same run the other ops rose more slowly until about epoch 200. That is also the run with the lowest removal. Seed 902 has been unusual under other conditions too, so this may be the seed more than the weight; one run cannot tell.

{end_table(NO_PUSH + FAINT + MID + OUT_LIGHT, _e7_caption)}

{sites_draw(sites_data(NO_PUSH + FAINT + MID + OUT_LIGHT), _e7_sites_alt, "e7")}

<!-- REVIEW (E7 claims round): "the other ops are gone" became "nearly gone", and the seed 903 exception was added. At the answers of slices 1 to 3 the other ops end at |alpha| 0.00 to 0.05 in eleven of twelve run-slices and at 0.09 at slice 1 of seed 903, where `difference` is at 0.11. "Where under the faint mute they still lie part of the way" scoped to three runs: at seed 900 the faint run already has the other ops at 0.01 to 0.02 there. Verify: mean of |alpha_other| and |alpha_anchored| over the four answer positions at the last epoch, for MID and FAINT. -->

At slices 1 to 3 the middle mute gives the cleanest picture of any condition here: `difference` lies along $e_1$ at the answers and almost nowhere else, and the other ops lie near zero at every position, the answers included, where under the faint mute they still lie part of the way along the axis in three runs of four. One run is an exception at one slice: at seed 903 the other ops lie nearly as far as `difference` at the answers of slice 1. Under the light mute `difference` lies less far again. So across these three weights the other ops leave the axis faster than the op does: from the faint to the middle weight the op lies about a third less far at the answers, and the other ops about two thirds less far, so at the middle weight they are nearly gone while most of the op remains. The middle condition was chosen after the other two had been read, and four runs are few, so this is a lead like the others.
"""

# %%

_e8_alt = """
    Under the flat faint mute the edited curve of the other ops lies on the trained one for the whole run in all four
    runs, while the two separate late in training in two runs under the scheduled faint mute, and from about
    epoch 150 under the fainter one; the edited curve of difference creeps up a little over the last part of training
    in all four runs under the flat mute, and in two under the faint one. A grid of line charts over 400 epochs, one
    column per condition, with the schedules and mute weights underneath.
"""
_e8_caption = f"""
    **The faint directional mute, a fainter one, and the faint one held flat, at the end of training, beside the
    unmuted runs.** Columns as in the table of E1; the lighter flat mute ran at two seeds. {spread_key("runs")}
"""
_e8_sites_alt = """
    At slices 1 to 3 under the flat faint mute, difference lies along e1 at the answers and the other ops lie low
    there and near zero elsewhere, much as under the middle mute of E7; under the fainter mute both lie along e1 at
    several positions, in one run at the operands, much as without a mute. Four columns (unmuted, faint, fainter,
    flat faint) of four panels, one per slice with the last at the top, over the 24 positions.
"""

# REVIEW (E8 claims round): six wordings changed, from the per-run curves (`eem_per_op` and `eem_per_op_edited` in
# the trajectories, three-point means) and the scores in G. (1) The opening said "under every mute so far, spill and
# removal both grew" late: the gap between the trained and edited curves of the other ops grew late in two faint
# runs (901 to 0.03, 903 to 0.015) and in none of the middle or light runs, and a rising edited curve of
# `difference` is removal falling. Now scoped to those two faint runs. (2) Flat removal "about as much as the
# scheduled faint mute" became "nearly as much, a shade less in three runs of four": 0.86, 0.84, 0.83, 0.82 against
# 0.84, 0.85, 0.86, 0.87 by seed, raw removal 0.93 against 0.96. (3) "Parted in the last part of training" under the
# scheduled faint mute scoped to the same two runs. (4) The edited curve of `difference` "as under the other mutes"
# became per-condition: from epoch 100 to the end it rose by 0.02 to 0.05 in all four flat runs and all four middle
# runs, by 0.03 to 0.05 in faint runs 901 and 903 and under 0.01 in the other two, and not under the fainter mute.
# So "something other than the mute schedule drives that" was replaced: the rise is larger where the mute is heavier
# late, which the earlier sentence excluded. (5) "At the last slice both lie less far" scoped to seeds 901 and 903
# (answers: `difference` 0.07 and 0.15 flat against 0.31 and 0.22 faint; 0.14 against 0.06 at seed 900). (6) "The op
# on the operands at some seeds" under the fainter mute became seed 902, where the other ops lie as far (0.11 to
# 0.31 at both operands for both). The slice 1 exception at seed 901 was added as in E7 (other ops 0.09, `difference`
# 0.10 at the answers). Verify: the gap and the edited `difference` curve at epochs 100 to 400 for FAINT, FAINT_FLAT,
# MID and FAINTER; mean |alpha| by role at the last epoch.
if not (
    len(FAINTER) == 4
    and len(FAINT_FLAT) == 4
    and len(FLAT_LIGHTER) == 2
    and all(lab in G for lab in FAINTER + FAINT_FLAT + FLAT_LIGHTER)
):
    stop("Results to come.")

rf"""
## Fainter, and held flat (E8)

If some placement on $e_1$ by the other ops is harmless, a mute fainter still than the faint directional mute of E4 might keep its gain in spill and give back the small loss in removal; we ran it at 0.0015 early, a third of the faint weight (the _fainter_ directional mute). And in two of the four runs under the faint mute, the edit took more of the other ops and left more of `difference` as the last part of training went on, while the mute eased on the schedule of the anti term, falling with depth after about epoch 100. So we also held the faint mute at its early weight, 0.005, at every slice for the whole run (the _flat_ faint mute). A flat weight still acts more on the early blocks: on the backprop the mute compounds over the slices that the gradient passes back through (E1), so the writers of the first block are muted about four times as much as those of the last. So holding the weight equal over slices leaves an effective falloff with depth in place, and E8 mainly tests the easing over training. Both ran at seeds 900 and 901 first, then at 902 and 903; both were chosen after E7 had been read.

{curves_draw(curves_data(NO_PUSH + FAINT + FAINTER + FAINT_FLAT), "e8", _e8_alt, "with the faint directional mute, a fainter one, and the faint one held flat")}

The flat faint mute kept spill within the D2.2 criterion in all four runs, as the middle mute of E7 did, and removed nearly as much of `difference` as the scheduled faint mute, a shade less in three runs of four, with no run as low as the low run of the middle mute. The edited curve of the other ops stayed on the trained one to the end, where under the scheduled faint mute it parted from it in the last part of training in two runs of four, clearly at seed 901 and a little at seed 903. The edited curve of `difference` still crept up over the last part, in all four runs, so removal kept falling a little there. Under the scheduled faint mute it crept up in the same two runs only, under the middle mute in all four, and under the fainter mute and without a mute it rose little or not at all. Learning was as without the mute, and the runs were no more fragile to an edit along any axis.

The fainter mute did not help (table below). At seed 900 it removed as much as without a mute with little spill, but at the other three seeds spill was at or above the unmuted level.

A touch lighter, at 0.0035 held flat (the _lighter flat_ mute, two seeds), spill came back to the unmuted level and removal with it, so we did not extend it. Between this weight and the flat faint one, the mute goes from doing little to keeping spill within the criterion, as it did between the fainter and the faint mute on the scheduled form.

{end_table(NO_PUSH + FAINT + FAINTER + FAINT_FLAT + FLAT_LIGHTER, _e8_caption)}

{sites_draw(sites_data(NO_PUSH + FAINT + FAINTER + FAINT_FLAT), _e8_sites_alt, "e8")}

Where the states lie fits the scores. Under the flat faint mute the picture at slices 1 to 3 is much like that of the middle mute in E7: `difference` at the answers and the other ops low there and near zero elsewhere. One run is an exception at one slice, as in E7: at seed 901 the other ops lie nearly as far as `difference` at the answers of slice 1. The anchored runs show the same thing: there too the other ops lie furthest along $e_1$ at slice 1. At the last slice both lie less far along $e_1$ at the answers than under the scheduled faint mute at seeds 901 and 903, the two faint runs whose spill grew late, and no less far at the other two. Under the fainter mute the picture is close to that without a mute; at seed 902 `difference` and the other ops both lie along $e_1$ at the operands, equally far, so that component may not be the op.

So the easing of the mute late in training, and its falloff with depth, may account for the spill that grew over the last part of training in two runs under the scheduled faint mute. The flat mute changed both at once, though with the compounding of E1 it keeps an effective falloff with depth, so of the two changes the one over training is the larger; these runs do not say which mattered. Four runs are few, and this condition too was chosen after the others had been read, so it is a lead to confirm. The late rise in what the edit leaves of `difference` did not go away. It was larger and in more runs under the flat and middle mutes than under the scheduled faint one, and absent under the fainter one, so it may grow with the weight of the mute late in training. If so, the flat schedule pays for its lower spill with a little removal, though with four runs each that ordering could also be the spread over seeds.
"""

# %%

# REVIEW: claims review of the discussion. "A push has to act on the states" narrowed to "this form of push, at this
# weight and schedule, did not"; "a gentler mute would at best do less harm" cut (no run supports it); the hybrid as
# a next step cut. Verify: the report has one push schedule (three outward weights since E4).
# REVIEW (E4 claims round): faint-push removal is "a little less", not "about as well": every faint run (0.84-0.87)
# is below every no-push run (0.87-0.90), Welch interval -0.05 to -0.01; spill -0.12 to -0.03. "Closest to the anti
# term" became "what we meant it to do" (no anti-term run here). Verify: G[...]['removal'] for FAINT vs NO_PUSH.
# REVIEW (E6 claims round): the writer decay ran at four weights (0.1, 0.01, 0.005, 0.02 early), not three, and
# "at each, some runs below the unmuted runs and others above" held only at 0.1: at 0.01 and 0.005 no run ended
# below the unmuted range (0.051 to 0.114), and at 0.02 both ended above it. "Not a substitute" scoped to these
# weights. Verify: G[...]['spill'] for the four decay conditions.
# REVIEW: "from every context, and need no labels" corrected: the mute leaves the labelled contexts alone
# (`push_unlabelled`), so it acts from the unlabelled ones and uses the labels to exempt the rest.
# REVIEW (E7 claims round): four wordings changed. (1) "the other ops were gone from slices 1 to 3" became "lay near
# zero" (see the note in E7). (2) "for a little more of the removal in one run of four" became "clearly lower in the
# fourth", as E7 says: middle removal is 0.83, 0.84, 0.76, 0.87 against 0.84 to 0.87 faint, so seed 902 is 0.08 under
# the lowest faint run. (3) "look more like what the anchor does" became "what we meant the mute to do", following
# the E4 round: no run here has an anchor or anti term. (4) "All three already have spill near none, so a different
# weight alone has little room" narrowed to the middle mute: the heavier update mute ended at 0.047 and 0.041 at
# seeds 900 and 901 and the faint mute at 0.049 at seed 901, each over the 0.02 criterion, and E7 itself lowered the
# faint spill by changing the weight alone. Verify: G[...]['spill'] and ['removal'] for MID, FAINT, and the heavier
# update mute.
# REVIEW (E8 claims round): two wordings changed. (1) The flat faint mute "at the removal of the scheduled faint
# mute" became "at a shade less removal" (see the note in E8). (2) "So the schedule matters as well as the weight"
# became "may matter": the flat and middle mutes differ in removal by one run (seed 902, 0.83 against 0.76; the other
# three are within 0.05 either way), E7 already says that run may be the seed, and the flat mute differs from the
# scheduled ones in its weight late in training as well as in its shape (0.005 at every slice at the end, against
# 0.0032 and 0.0006 faint, 0.0094 and 0.0018 middle, at slice 1 and the last slice). Verify: G[...]['removal'] for
# FAINT_FLAT and MID by seed; `anti_weight` at the last epoch.
r"""
## Discussion

At the weight of E1 and E3, neither mute did what the anti term does. With the two-way mute, the states gained a shared component along $e_1$ early in training. At the same weight, the directional mute kept the states off the axis before the last slice, the op included. So the gradient that the unlabelled contexts send along $e_1$ matters a great deal here, in both directions.

Of the mutes on the backprop, the directional one at light weights came closest to what we meant it to do. At 1% of the E3 weight the op stayed at the answers, where the pull mask put it, the other ops lay less far along the axis, and the edit took less of them, at a small cost in removal. At 3% (E7) it did so more fully, with removal lower in one run of four. At 10% the op began to leave the axis too, and at 0.3% the mute did little. Holding the faint mute at its early weight for the whole run (E8) kept spill within the criterion in every run, at a shade less removal than the scheduled faint mute, and held at 0.7% it did little. That fits the account in E3, with the directional mute acting as a pull toward zero whose strength the weight sets, though it fits others too. The shape over depth comes with the mechanism: a mute at every slice of the backprop always acts most on the first blocks. That suits this model and task, where the other ops lie furthest along $e_1$ at slice 1. A model whose other content drifts onto the axis in later blocks would need the reverse, which a mute on the backprop cannot give, since a weight at a late slice reaches every block before it; a mute applied at each writer alone could.

Weight decay also pulls toward zero and needs no labels, so we tried a weak decay on the $e_1$ rows of the writers (E5, E6). It acts on the weights on every step, whatever the contexts teach, where the directional mute pulls the states only through the task gradient of the unlabelled contexts. It did not match the mute at any of four weights: at each, at least one run ended with spill well above the unmuted runs, and only at the heaviest did any run end below them. So at these weights the simpler mechanism is not a substitute.

The directional mute on the update (E6) acts on the $e_1$ rows of each writer once, where the mute on the backprop acts at every slice. At twice its E5 weight it came as close as the faint directional mute on the backprop on spill, and kept the removal of the unmuted runs. But the faint and middle mutes on the backprop look more like what we meant the mute to do: at slices 1 to 3 they leave almost nothing on the axis away from the answers, and under the middle mute the other ops lie near zero at the answers too, while under the update mute, in two runs, the other ops still lie along $e_1$ at the second operand. On removal the update mute is ahead; on where the states lie, the backprop mutes are, and with four runs each we cannot yet say which matters more for a selective edit. Under the middle mute spill is already about none in every run, so on spill a different weight on the backprop has little room to do better; the gain left there is the removal lost in one run. A mechanism that acts on particular positions might recover it.

These results come from four runs per condition (two for four of the variants in E5 and E6), at one label rate, and with the schedule of the anti term except in E8. The effects of the strong mutes on alignment and spill are large and the same in every run, so we are fairly sure of their direction. The trade under the faint, middle and flat faint mutes, a little less removal for less spill, is small on both sides; the gain under the heavier update mute is about as small. Both need more seeds before anything rests on them.

Our accounts of why the mutes act as they do (E2, E3) come from when the changes appeared along training, and we have not run tests that tell them apart.
"""

# %%

r"""
## References

[masking-scout](/docs/m2/masking-scout/report.py)
:   A backprop mask on slices 1 to 3, focused on the size of the alignment and sharp by epoch 100, with the embedding table held off $e_1$, ended at the example answers in four runs of four, with removal near that of an oracle and a little spill.

[slice-terms](/docs/m2/slice-terms/report.py)
:   An anti weight that falls with depth, heavy at the embedding and light at the last slice, recovers removal with spill near the criterion.

Cloud et al. 2024
:   [Gradient routing: masking gradients to localize computation in neural networks](https://arxiv.org/abs/2410.04332).
"""
