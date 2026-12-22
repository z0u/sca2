# ruff: noqa: B018
# title: Update masks: the focused mask on each block's own update

# An exploratory study, a few runs at a time. `experiment.py` beside this script trains and scores the runs; the
# comparison runs come from the masking scout and the mask-push experiment, at the same seeds.

r"""
# Update masks: the focused mask on each block's own update

/// tip |
<!-- lede -->
We moved the best focused mask of the masking scout off the backprop and onto the updates, so that each block learns from the mask at the slice it writes and nothing compounds with depth. The op still went onto $e_1$ at the answers, and the edit removed about as much of it as on the backprop. With a directional mute weighted block by block to match the flat faint mute on the backprop, spill fell to about none in three runs of four, as it did there.
///

The [masking scout](/docs/m2/masking-scout/report.py) found a form of gradient routing[^routing] on $e_1$ that needs no oracle: a mask on the gradient through the states at slices 1 to 3, focused on the positions that lean most along the axis. It placed the op at the example answers, with a little spill on the other ops. The [mask-push experiment](/docs/m2/mask-push/report.py) then took most of that spill away with a faint directional mute on the contexts with no label.

[^routing]: Gradient routing: masking the gradient during training so that a chosen part of the network learns a chosen thing (Cloud et al. 2024).

Both act on the backprop, so a mask at a slice reaches every block before it, and the masks of several slices stack up on the early blocks. Here we move the same masks onto the updates: the mask at a slice reaches only the block that writes it. That frees the weight on each block to take any value, early blocks lighter than late ones included, which a mask on the backprop cannot give.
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
FLAT_FAINT = "push-out-faint-flat-r2"

# The runs: this experiment's, the scout's runs of the same masks on the backprop, and the flat faint mute of the
# mask-push experiment, at the same seeds.
mp = ex._load_sibling("mask-push", "update_mask_report_mp")
_SCOUT = (fetch_optional(ms.RESULTS_REF) or {"runs": {}})["runs"]
_PUSH = (fetch_optional(mp.RESULTS_REF) or {"runs": {}})["runs"]
_OURS = (fetch_optional(ex.RESULTS_REF) or {"runs": {}})["runs"]
RUNS: dict[str, dict] = (
    {lab: r for lab, r in _SCOUT.items() if r["kind"] == ex.BASE}
    | {lab: r for lab, r in _PUSH.items() if r["kind"] == FLAT_FAINT}
    | _OURS
)
SELECTION: dict[str, dict] = (
    {lab: s for lab, s in (fetch_optional(ms.SELECTION_REF) or {"runs": {}})["runs"].items() if lab in RUNS}
    | {lab: s for lab, s in (fetch_optional(mp.SELECTION_REF) or {"runs": {}})["runs"].items() if lab in RUNS}
    | (fetch_optional(ex.SELECTION_REF) or {"runs": {}})["runs"]
)
SHOWN = {
    ex.BASE: "backprop mask",
    FLAT_FAINT: "backprop mask + flat faint mute",
    "upd-r2": "update mask, focus over slices",
    "upd-each-r2": "update mask, slice by slice",
    "upd-each-mute-r2": "update mask + matched mute",
    "upd-each-mute-rev-r2": "update mask + reversed mute",
}


def of_condition(kind: str) -> list[str]:
    return sorted((lab for lab, r in RUNS.items() if r["kind"] == kind), key=lambda lab: RUNS[lab]["model_seed"])


BACKPROP = of_condition(ex.BASE)
BACKPROP_MUTE = of_condition(FLAT_FAINT)
UPD_OVER = of_condition("upd-r2")
UPD_EACH = of_condition("upd-each-r2")
UPD_MUTE = of_condition("upd-each-mute-r2")
UPD_REV = of_condition("upd-each-mute-rev-r2")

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

- [The mask on the update (E1)](#the-mask-on-the-update-e1): with the mask on each block's own update, the op went onto $e_1$ at the answers in all six runs, and the edit removed about as much of it as with the mask on the backprop. Spill ended a little above the backprop runs with the focus over slices, and spread more widely with the focus slice by slice. The states lay further along $e_1$ than on the backprop, for the other ops as well.
- [A mute on each block (E2)](#a-mute-on-each-block-e2): a directional mute on the update, weighted block by block as the flat faint mute on the backprop adds up, kept spill within the D2.2 criterion in three runs of four, with removal a shade under that of the update mask alone. It cleared the other ops off the axis away from the answers, much as the mute on the backprop did.
- [The weights reversed (E3)](#the-weights-reversed-e3): with the same weights in the other order, lightest on the first block, spill came back to about the level of the update mask alone at two seeds. The other ops stayed on the axis at the early slices and left it at the late ones.

## Scope and method

This is an exploratory study, with no preregistration and no gate. Each condition ran at seeds 900 to 903, one run per seed, or at 900 and 901 where a section says so. Half the `difference` contexts are labelled, with the draw of which ones fixed for the whole run, and no context of another op has a label.

Every run starts from the best condition of the [masking scout](/docs/m2/masking-scout/report.py) with no oracle: a mask on slices 1 to 3, focused on the size of the alignment over positions and slices and sharp by epoch 100, with its strength ramped in over 40 epochs and held to the end, the embedding table held off $e_1$, and no anchor terms. The scout runs of that condition are the comparison for E1, and the runs of the flat faint mute in the [mask-push experiment](/docs/m2/mask-push/report.py) are the comparison for E2. All of them are reused, at the same seeds.

Backprop mask
:   A mask on the gradient as it flows back through the state at a slice. It reaches every block before that slice, through the residual stream, so the masks of later slices stack up on the early blocks.

Update mask
:   The same mask on the gradient that reaches the parameters of the block that writes the slice, and on no other block. The gradient passed back to earlier blocks is plain. We build it by running each block twice in the forward pass, one copy with its input held fixed and one with its parameters held fixed, and putting the mask on the first; the second adds zero, so the forward pass is unchanged.

Focus
:   How the strength of the pull mask is shared over a labelled context. Each position at each slice is scored by how far its state leans along $\pm e_1$; a softmin over positions, and one over the pooled score of each slice, give each position a weight, and the position with the largest weight has the whole mask. The temperature starts soft and sharpens by epoch 100.

Directional mute
:   On contexts with no label, reducing only the part of the $e_1$ gradient that would move a state further from zero, by the _mute weight_ ($\mu$). It leaves the labelled contexts alone, and every direction off the axis.

The conditions share seeds, but a shared seed fixes only the start.

Left out, for now: update masks on the writers alone, the backprop mask with weights that rise with depth, lower label rates, and an optimizer that does not rescale the update of each weight.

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
:   The cosine between a state and $e_1$. For the other ops it is the mean over held-out contexts of all six other ops at each position. The figures take its size.

Where the mask is
:   The strength of the pull mask at each position of a held-out `difference` context, by slice, as the masking scout measured it.
"""

# %%

if not (
    len(BACKPROP) == 4 and len(UPD_OVER) == 2 and len(UPD_EACH) == 4 and all(lab in G for lab in UPD_OVER + UPD_EACH)
):
    stop("Results to come.")

E1 = BACKPROP + UPD_OVER + UPD_EACH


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
def curves_draw(data: dict, name: str, alt_text: str, title: str = "on the backprop and on the update") -> str:  # noqa: C901
    """Draw the curves figure; `title` names the mute in the caption."""

    @themed(
        name=f"update-mask-{name}-curves",
        alt_text=alt_text,
        caption=f"""
            **What the edit does along training, {title}.** One column per condition, its
            runs drawn together, with a mark at the end of each line for the seed: circle 900, square 901,
            diamond 902, triangle 903. Top row: expected match on
            `difference`, as trained (solid) and with $e_1$ removed at every slice (dashed). Middle row: the same for
            the mean over the other six ops. The grey band is the range over eight controls, trained with no mask.
            Lower rows: the schedules, namely the learning rate as a share of its peak and the strength of the pull
            mask. Under them, on a log scale that reaches zero at the bottom, the mute weight at slice 1 and at the last slice (on the update, the weight on the first block and on the last). The curves are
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
            # Symmetric log, so that a weight of zero stays on the axis.
            ax.set_yscale("symlog", linthresh=1e-7, linscale=0.4)
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 1e-6, 1e-3, 1])
            ax.yaxis.set_minor_locator(NullLocator())
            if max(run["push_first"]) > 0:
                ax.plot(run["epoch"], run["push_first"], "--", lw=0.9, color=neutral, label="mute, slice 1")
                ax.plot(run["epoch"], run["push_last"], ":", lw=0.9, color=neutral, label="mute, last slice")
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
        name=f"update-mask-{name}-alpha",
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
        name=f"update-mask-{name}-sites",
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


_e1_alt = """
    On the backprop and on the update, in both forms of the focus, the edit takes difference to near zero from
    early in training while the model learns it about as fast as the controls, one run of each update form a little
    later. On the other ops the edited curve stays close to the trained one in most runs; with the focus slice by
    slice, one run parts from it in the last part of training, and another learns the other ops late, catching up
    near epoch 230. A grid of line charts over 400 epochs, one column per condition; the end values are in the
    table below.
"""
_table_caption = f"""
    **Each condition at the end of training, on the whole held-out set.** Removal is net of the same edit along
    other axes; raw removal is not, and "other axes" is how much of `difference` that edit along other axes takes
    (the median over the axes). Task is the mean expected match over the other six ops, as trained and under
    the edit. {spread_key("runs")}
"""
_e1_sites_alt = """
    In every condition the states lie furthest along e1 at the answers, for difference more than for the other ops.
    On the update the peaks at the answers are higher than on the backprop, for both, and with the focus over
    slices the other ops lie as far as difference at slice 1. Between the answers, the update mask slice by slice
    leaves a little more on the axis than the backprop mask. Line charts by position, one row per slice and one
    column per condition.
"""

rf"""
## The mask on the update (E1)

Does the focused mask still place the op on $e_1$ when it acts on each block's own update? The main measure is removal, with spill beside it.

On the backprop, the mask at the leading slice also cut the off-axis gradient of the labelled contexts to every block before it, so all of those blocks learned the op only through $e_1$. On the update, each block is masked only at the slice it writes, so a block earlier than the leading slice learns from the labelled contexts as if there were no mask. It could then compute part of the op off the axis, where the edit cannot reach it, and removal would fall.

How the focus picks the leading position matters more here, so we ran it two ways. _Over slices_, as in the scout, the weights are compared over every pulled slice, and only the slice that leans most has a position with the whole mask. _Slice by slice_, they are compared within each slice, so every pulled slice has its own leading position, and every block that writes one is masked somewhere. The focus over slices ran at seeds 900 and 901 only.

{curves_draw(curves_data(E1), "e1", _e1_alt)}

The op went onto the axis in both forms. In all six runs the edit removed about as much of `difference` as on the backprop, nearly all of it before netting (table below), and the pull mask ended at the answers at every pulled slice. So the earlier blocks did not build a copy of the op off the axis that the edit would leave behind, at least not one large enough to show in removal. The model learned `difference` about as fast as on the backprop; in one run of each form it got there a little later.

Spill differed more. With the focus over slices it ended a little above the backprop runs in both runs. With the focus slice by slice it spread from about none to about twice the highest backprop run, and the high run is the one whose edited curve parts from the trained one in the last part of training (seed 903). In another run (seed 901) the HSV ops stalled, and the model learned them only near epoch 230; the backprop runs show nothing like it. Four runs cannot say whether the update mask spreads spill more widely, or these runs fell that way.

{end_table(E1, _table_caption)}

To see where the op lies, the next figure takes the size of the alignment with $e_1$ at every position of a held-out context at the end of training.

{sites_draw(sites_data(E1), _e1_sites_alt, "e1")}

On the update the states lie further along $e_1$ at the answers than on the backprop, `difference` and the other ops both. With the focus over slices, at slice 1, where the pull mask is weak, the other ops lie as far as `difference`, so at that slice the axis does not mark out the op. Slice by slice, every pulled slice has its own leading position, and there `difference` stands above the other ops at every slice, most clearly at slice 2.

So the update mask placed the op about as well as the backprop mask, with more of everything on the axis. These runs do not say why the update mask leaves more on the axis.
"""

# %%

if not (len(UPD_MUTE) == 4 and len(BACKPROP_MUTE) == 4 and all(lab in G for lab in UPD_MUTE)):
    stop("Results to come.")

E2 = BACKPROP_MUTE + UPD_EACH + UPD_MUTE
_e2_alt = """
    With the mute, on the backprop and on the update, the edited curve of the other ops stays on the trained one to
    the end, where without the mute one run parts from it late. Difference is learned about as fast in all three
    conditions, and the edit takes it to near zero from early on. In one run of each update condition the other ops
    are learned late, catching up near epoch 230. The mute weights sit flat under the curves, the first block above
    the last on the update. A grid of line charts over 400 epochs, one column per condition.
"""
_e2_sites_alt = """
    With the mute, on the backprop and on the update, almost nothing lies on e1 away from the answers at any slice,
    and at the answers difference lies well above the other ops. Without the mute, the update mask leaves more on
    the axis everywhere, the other ops included. Line charts by position, one row per slice and one column per
    condition.
"""

rf"""
## A mute on each block (E2)

Does the directional mute of the mask-push experiment work on the update mask too? The main measure is spill, with removal beside it.

On the backprop, the flat faint mute reduced the gradient at every slice by the same weight, 0.005. Gradient that travels back along the residual stream is reduced once at each slice it passes, so the first block was muted about four times as much as the last. On the update, each block takes its own weight. We gave each the weight that the flat faint mute adds up to at it: about 0.02 on the first block, falling by 0.005 a block to 0.005 on the last, and held flat for the whole run. The mute acts on the update mask slice by slice.

{curves_draw(curves_data(E2), "e2", _e2_alt)}

The mute worked on the update as well. Spill ended within the D2.2 criterion in three runs of four, and just over it in the fourth (table below), against a wide spread without the mute; on the backprop the flat faint mute kept all four within it. Removal ended a shade below the update mask alone, and level with or a little above the mute on the backprop. The edited curve of the other ops stayed on the trained one to the end in all four runs. In one run (seed 900) the HSV ops were again learned late, as at seed 901 without the mute, so this stall comes with the update mask at some seeds, with or without the mute.

{end_table(E2, _table_caption)}

{sites_draw(sites_data(E2), _e2_sites_alt, "e2")}

Where the states lie looks much like the mute on the backprop. At every slice almost nothing is left on $e_1$ away from the answers, and at the answers `difference` lies along the axis while the other ops lie well short of it. The mute took away most of the extra placement on the axis that the update mask showed in E1. One run (seed 900) puts more of `difference` on the axis at slice 1 and less at slice 3 than the others; it is also the run most fragile to an edit along any axis.

So with weights matched to what the backprop mute adds up to, the mute on the update did about what the mute on the backprop did. The weights match only for the part of the gradient that stays on $e_1$ along the residual stream, so the result fits the account that this part had most of the effect on the backprop, without showing it.
"""

# %%

if not (len(UPD_REV) == 2 and all(lab in G for lab in UPD_REV)):
    stop("Results to come.")

E3 = [lab for lab in UPD_EACH + UPD_MUTE if RUNS[lab]["model_seed"] in (900, 901)] + UPD_REV
_e3_alt = """
    With the weights reversed, the edited curve of the other ops parts from the trained one over training in both
    runs, by more at seed 901, where under the matched weights it stays on it. Difference is learned about as fast,
    and the edit takes it to near zero. In the weight panel the last slice is above slice 1. A grid of line
    charts over 400 epochs, one column per condition, two runs each.
"""
_e3_sites_alt = """
    With the weights reversed, the other ops lie as far along e1 as difference at the answers of slice 1, and
    clearly on the axis at slice 2, while at slices 3 and 4 little is left on the axis away from difference. Under
    the matched weights the other ops lie low at every slice. Line charts by position, one row per slice and one
    column per condition, two runs each.
"""

rf"""
## The weights reversed (E3)

On the update, each block takes its own mute weight. Does the order matter? We gave the blocks the weights of E2 in the other order: 0.005 on the first block, rising to about 0.02 on the last. A mute on the backprop cannot do this, since a weight at a late slice reaches every block before it. The main measure is spill. This ran at seeds 900 and 901, so the comparison is with the same two seeds of E1 and E2.

{curves_draw(curves_data(E3), "e3", _e3_alt)}

Spill came back. With the weights reversed it ended at about the level of the update mask with no mute at these seeds, where the matched weights had kept it within the criterion (table below). Removal and learning were about as under the matched weights.

{end_table(E3, _table_caption)}

{sites_draw(sites_data(E3), _e3_sites_alt, "e3")}

Where the states lie shows why the order might matter here. With the weights reversed, the late slices are clear of the other ops, but at slice 1 they lie as far along $e_1$ as `difference` at the answers, and at slice 2 they still lie clearly on the axis. Under the matched weights they lie low at every slice. In this model and task the other ops lie furthest along $e_1$ at slice 1, as the [mask-push experiment](/docs/m2/mask-push/report.py) also found, so the mute does most where it is heaviest on the first block. Two runs are few, but the pattern by slice is the same in both.
"""

# %%

r"""
## Discussion

The focused mask works on the update. Acting on each block once, with the gradient passed back to earlier blocks left plain, it placed the op on $e_1$ at the answers and the edit removed about as much of it as on the backprop. We had expected the blocks before the leading slice to learn part of the op off the axis, since nothing holds them back on the labelled contexts; removal gives no sign of that. With the focus slice by slice every block that writes a pulled slice is masked at a leading position of its own, which suits the update form, though over slices it also worked at two seeds.

The update mask left more on the axis than the backprop mask, for the other ops as well as for the op, and its spill spread more widely between runs. The directional mute took most of that away. Weighted block by block to match what the flat faint mute adds up to on the backprop, it gave about what that mute gave: spill near none, removal a shade lower, and the other ops cleared off the axis away from the answers. With the weights reversed, the late slices cleared and the early ones did not, and spill came back. So in this model the mute matters most on the first blocks, where the other ops lie furthest along the axis.

On the backprop, the shape of the mute over depth comes with the mechanism: a weight at any slice reaches every block before it, so the first blocks are always muted most. That shape suited this model. On the update the shape is a choice, so a model whose other content drifts onto the axis in later blocks could be given more weight there. These runs show that the order of the weights matters, and that the order the backprop gives was the better one here; they do not show that some other shape would do better.

In one run of each update condition the model learned the HSV ops late, catching up near epoch 230, at a different seed each time. The backprop runs at these seeds show nothing like it. Two runs in ten is too few to say whether the update mask causes it.

Each comparison here rests on four runs a condition, or two in E3 and for the focus over slices, at one label rate. The update mask costs one more forward pass of each block per step.
"""

# %%

r"""
## References

[masking-scout](/docs/m2/masking-scout/report.py)
:   A backprop mask on slices 1 to 3, focused on the size of the alignment and sharp by epoch 100, with the embedding table held off $e_1$, ended at the example answers in four runs of four, with removal near that of an oracle and a little spill.

[mask-push](/docs/m2/mask-push/report.py)
:   A faint directional mute on the contexts with no label, held flat at every slice of the backprop, kept spill within the D2.2 criterion in four runs of four, at a little less removal.

Cloud et al. 2024
:   [Gradient routing: masking gradients to localize computation in neural networks](https://arxiv.org/abs/2410.04332).
"""
