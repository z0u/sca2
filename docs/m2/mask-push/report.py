# ruff: noqa: B018
# title: A push for the focused mask: keeping other ops off e₁

# An exploratory study, a few runs at a time. `experiment.py` beside this script trains and scores the runs; the
# comparison runs come from the masking scout, at the same seeds.

r"""
# A push for the focused mask: keeping other ops off $e_1$

/// tip |
<!-- lede -->
We took the best focused mask from the masking scout and added a push meant to keep the other ops off $e_1$: on every context with no label, it turned down the gradient through $e_1$. Turned down in both directions, it left every state partly along $e_1$, and the edit broke every op. Turned down only where the gradient pointed away from zero, it kept almost everything off the axis before the last slice, the op included, and the model ended lower on every op. At a hundredth of that weight, the edit removed a little less of the op than with no push, and took less of the other ops.
///

The masking scout found a form of gradient routing[^routing] on $e_1$ that needs no oracle and places the op at the example answers. Its edit removed nearly all of `difference` in all four runs, with a little spill on the other ops that grew over the second half of training.

[^routing]: Gradient routing: masking the gradient during training so that a chosen part of the network learns a chosen thing (Cloud et al. 2024).

The anchor keeps other ops off $e_1$ with its anti term, a weak cost on every state that needs no labels. Here we try the same idea as a mask. On every context with no label, we turn down the gradient through $e_1$, so those contexts teach the model less to put anything on the axis.
"""

# %%

import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import experiment as ex
from mini.lit import memo, stop
from mini.store import project_store
from mini.vis import figure_html, light_dark, spread, spread_key, themed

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
    ex.BASE: "no push",
    "push-r2": "push",
    "push-out-r2": "outward push",
    "push-light-r2": "light push",
    "push-out-light-r2": "light outward push",
    "push-out-faint-r2": "faint outward push",
}


def of_condition(kind: str) -> list[str]:
    return sorted((lab for lab, r in RUNS.items() if r["kind"] == kind), key=lambda lab: RUNS[lab]["model_seed"])


NO_PUSH = of_condition(ex.BASE)
PUSH = of_condition("push-r2")
OUTWARD = of_condition("push-out-r2")
LIGHT = of_condition("push-light-r2")
OUT_LIGHT = of_condition("push-out-light-r2")
FAINT = of_condition("push-out-faint-r2")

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

- [The push and the edit (E1)](#the-push-and-the-edit-e1): with the push, the edit took `difference` and most of the other ops with it, in all four runs, so it no longer showed where the op was.
- [Other ops on the axis along training (E2)](#other-ops-on-the-axis-along-training-e2): every state gained a large component along $e_1$, the same on `difference` contexts as on the others, most of it in the first few epochs while the pull mask was still weak. The focus of the mask moved from the answers to the separators.
- [An outward push (E3)](#an-outward-push-e3): turning down only the part of the gradient that points away from zero kept the states off $e_1$ before the last slice, `difference` included. In two runs of four the edit took a third of the op at no cost to the others; in the other two it took little. The model ended lower on every op.
- [A lighter outward push (E4)](#a-lighter-outward-push-e4): at a hundredth of the E3 weight, the edit removed a little less of the op than with no push. Spill fell to about none in three runs of four, with no cost to learning. At a tenth of the weight, the edit removed less still.

## Scope and method

This is an exploratory study, with no preregistration and no gate. It has five conditions at seeds 900 to 903, one run per seed. Half the `difference` contexts are labelled, and the draw of which ones is fixed for the whole run. No context of another op has a label.
<!-- REVIEW: was "Half the contexts are labelled". The draw is taken over every context but a label counts only on a `difference` context (`drew = fixed_draw[line] & is_anchored` in sca.anchoring; n_labelled is about 21,400 of 42,891 `difference` contexts in the stored runs). So the push reaches every context of the six other ops and half of the `difference` ones. Verify: `n_labelled` and `n_anchored` in the results ref. -->

No push
:   The best condition of the masking scout with no oracle. It has a backprop mask on slices 1 to 3, whose focus follows $|\alpha|$ over positions and slices and is sharp by epoch 100. The mask strength ramps in over 40 epochs and is held to the end. The embedding table is held off $e_1$, and there are no anchor terms. These are the scout runs, reused.

Push
:   The same, with a push on every context that has no label. At each slice, the gradient through $e_1$ that reaches the state from those contexts is multiplied by $1 - p$, where $p$ is the push weight. $p$ follows the schedule of the anti term in the recipe of record, doubled. It is 0.5 at every slice until about epoch 100. By epoch 360 it eases to weights that fall with depth (0.32 at slice 1 to 0.06 at the last slice), and is then held. The push acts at every position. It leaves the labelled contexts alone, and every direction off the axis. Nothing is reversed or amplified.

Outward push
:   The same push, on the same contexts and schedule, but only on the part of the gradient that points away from zero along $e_1$. Where a step would move a state further out along the axis, that component is turned down by $1 - p$. Where it would move the state back toward zero, it passes whole. We added it after the first push had run, to keep the gradient that pulls a state back off the axis.

Light and faint outward push
:   The outward push at a tenth and at a hundredth of the weight (0.05 and 0.005 early). We added both after the outward push had run, since it kept the op off the axis too.

The push compounds with depth. The mask acts at every slice. So gradient on $e_1$ that travels back along the residual stream[^residual] is turned down once at each slice it passes. Early in training, what the last block writes onto $e_1$ keeps half of that gradient, and what the first block writes keeps about a sixteenth. Late in training the first block keeps about two fifths, and the last nearly all.

[^residual]: Residual stream: the running sum that each block reads from and adds to.

So the push is heaviest on the early blocks and early in training, more steeply so than the anti term. The anti term, a cost on the states, does not compound. The weight at the embedding slice acts on nothing here, since the embedding table is held off the axis.

The push also reaches the unlabelled half of the `difference` contexts, and a labelled context that the training window cuts short. Two costs could follow: the model may learn the op more slowly, or it may learn a copy of the op off the axis from those contexts, which the edit would then leave in place.

The conditions share seeds, but a shared seed fixes only the start, so we compare the runs as independent groups. With four runs each, only a difference larger than the spread over seeds counts as a lead; the scout also found that a few early epochs can send a run one way or another.

Left out: a two-way push at a lower weight, a push focused on the positions where the pull mask is on, slice weights taken batch by batch from the labelled contexts, and lower label rates.

## The measurements

The measurements are those of the masking scout, on the held-out set at the end of training unless a figure shows them along training.

Expected match
:   How well the model completes the query of a context, against the answers that the examples allow; 1 is perfect.

Edit
:   The $e_1$ component of the state projected out at every slice and position.

Removal
:   The share of the way from the trained score on `difference` to the target null that the edit takes it, net of the same edit along other axes. 1 is full removal; higher is better.

Spill
:   The largest drop on another op under the edit at any of four doses, net as for removal. Lower is better; the D2.2 criterion is 0.02.

Alignment ($\alpha$)
:   The cosine between a state and $e_1$ (1 when the state points along $e_1$, 0 when it is perpendicular, −1 when opposite). For the other ops it is the mean over held-out contexts of all six other ops at each position, recorded along training; E2 takes its size at each slice. A mean over ops can hide two ops placed with opposite signs.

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
def curves_draw(data: dict, name: str, alt_text: str, title: str = "with and without the push") -> str:  # noqa: C901
    """Draw the curves figure; `title` names the push in the caption."""

    @themed(
        name=f"mask-push-{name}-curves",
        alt_text=alt_text,
        caption=f"""
            **What the edit does along training, {title}.** One column per condition, its four
            runs drawn together, with a mark at the end of each line for the seed: circle 900, square 901,
            diamond 902, triangle 903. Top row: expected match on
            `difference`, as trained (solid) and with $e_1$ removed at every slice (dashed). Middle row: the same for
            the mean over the other six ops. The grey band is the range over eight controls, trained with no mask.
            Bottom row: the schedules, namely the learning rate as a share of its peak, the strength of the pull
            mask, and the push weight at slice 1 and at the last slice. The curves are measured on 200 held-out
            contexts per op, so they end a little away from the whole-set scores in the table.
        """,
    )
    def _plot() -> plt.Figure:  # noqa: C901 — three rows of panels in one pass
        conditions = data["conditions"]
        fig, axes = plt.subplots(
            3, len(conditions), figsize=(max(2.6 * len(conditions), 5.2), 4.6), layout="constrained", sharex=True,
            sharey="row", squeeze=False, height_ratios=(3, 3, 1.1),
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
            if max(run["push_first"]) > 0:
                ax.plot(run["epoch"], run["push_first"], "--", lw=0.9, color=neutral, label="push, slice 1")
                ax.plot(run["epoch"], run["push_last"], ":", lw=0.9, color=neutral, label="push, last slice")
            ax.set_ylim(-0.08, 1.08)
            ax.set_yticks([0, 1])
            ax.tick_params(labelsize=6)
            ax.set_xlabel("epoch", fontsize=7)
            if j == 0:
                ax.set_ylabel("schedules", fontsize=7)
        seen: dict[str, Any] = {}
        for ax in (axes[0, 0], *axes[2]):
            for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
                seen.setdefault(label, handle)
        fig.legend(list(seen.values()), list(seen), loc="outside upper center", ncols=3, frameon=False, fontsize=7)
        return fig

    return _plot()


def end_table(labels: list[str], caption: str) -> str:
    head = ["run", "`diff`", "removal ↑", "raw removal", "task", "task, edited", "spill ↓", "most mask at"]
    rows = [
        [
            f"{SHOWN[RUNS[lab]['kind']]}, seed {RUNS[lab]['model_seed']}",
            *(spread(G[lab][k]) for k in ("difference", "removal", "raw removal", "task", "task, edited", "spill")),
            leading_role(lab) if lab in SELECTION else "",
        ]
        for lab in labels
    ]
    if len(CONTROL_CLEAN):
        rows.insert(0, [f"control ({len(CONTROL_CLEAN)} runs)", spread(CONTROL_CLEAN[:, D]), "", "", spread(CONTROL_CLEAN[:, OTHER].mean(axis=1)), "", "", ""])  # fmt: skip
    return table_html(head, rows, caption)


def other_alpha(lab: str, series: str = "alpha_other") -> np.ndarray:
    """The size of the mean alignment with e₁ at each slice along training: the mean over positions of |α|, where α
    at a position is the mean over held-out contexts of the six other ops (`alpha_other`), or of `difference`
    (`alpha_anchored`).
    """
    a = np.asarray(RUNS[lab]["traj"][series], float)  # (records, slices, positions)
    return np.abs(a).mean(axis=2)


@memo
def alpha_draw(data: dict, alt_text: str, name: str = "e2", push: str = "push") -> str:
    """Draw alignment along training by slice; `push` names the colored condition in the caption."""

    @themed(
        name=f"mask-push-{name}-alpha",
        alt_text=alt_text,
        caption=f"""
            **How far the states sit along $e_1$ over training, slice by slice.** One panel per slice after the
            embedding. Each solid line is one run: the size of the alignment with $e_1$, averaged over the positions
            of held-out contexts of the six other ops (the alignment at a position is first averaged over those
            contexts). The dotted line is the same for held-out `difference` contexts. Grey: no push. Color: {push}.
            The mark at the end of a solid line gives the seed: circle 900, square 901, diamond 902, triangle 903.
        """,
    )
    def _plot() -> plt.Figure:
        n = len(data["slices"])
        fig, axes = plt.subplots(1, n, figsize=(2.0 * n, 2.1), layout="constrained", sharey=True, squeeze=False)
        inks = {
            "no push": ghost(),
            "push": ink_other(),
            "outward push": ink_diff(),
            "light push": light_dark("#444", "#ccc"),
            "light outward push": ink_diff(),
            "faint outward push": ink_other(),
        }
        for k, (ax, s) in enumerate(zip(axes[0], data["slices"], strict=True)):
            for run in data["runs"]:
                ink = inks[run["name"]]
                y = run["alpha"][s]
                ax.plot(run["epoch"], run["diff"][s], ":", lw=0.8, color=ink, label=f"{run['name']}, difference")
                ax.plot(run["epoch"], y, "-", lw=0.9, color=ink, label=f"{run['name']}, other ops")
                ax.plot(run["epoch"][-1], y[-1], SEED_MARKS[run["seed"]], ms=3, color=ink, clip_on=False)
            ax.set_title(f"slice {s}", fontsize=7)
            ax.set_xlabel("epoch", fontsize=7)
            ax.tick_params(labelsize=6)
            if k == 0:
                ax.set_ylabel("|α|", fontsize=7)
        seen: dict[str, Any] = {}
        for handle, label in zip(*axes[0, 0].get_legend_handles_labels(), strict=True):
            seen.setdefault(label, handle)
        fig.legend(list(seen.values()), list(seen), loc="outside upper center", ncols=4, frameon=False, fontsize=7)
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
                "alpha": {s: other_alpha(lab)[:, s].tolist() for s in (1, 2, 3, 4)},
                "diff": {s: other_alpha(lab, "alpha_anchored")[:, s].tolist() for s in (1, 2, 3, 4)},
            }
            for lab in labels
        ],
    }


# %%

_e1_alt = """
    Without the push, the edit takes difference to near zero from about epoch 64 and leaves the other ops close to
    their trained curve. With the push, the edit also takes difference to near zero, but the other ops under the
    edit fall far below their trained curve from early in training, and the gap widens to the end. A grid of line
    charts over 400 epochs, one column per condition with four seeds each; the end values are in the table below.
"""
_e1_caption = f"""
    **Each run at the end of training, on the whole held-out set.** Removal is net of the same edit along other
    axes; raw removal is not. Task is the mean expected match over the other six ops, as trained and under the edit.
    The last column is the role with the most pull mask at slices 2 and 3 of held-out `difference` contexts.
    {spread_key("seeds", "The control row gives")}
"""

rf"""
## The push and the edit (E1)

Does the push make the edit more selective? The main measure is spill, with removal beside it. If the push keeps other ops off the axis, spill falls and removal stays where it was. If the unlabelled `difference` contexts teach the op off the axis, removal falls.

The remaining spill may instead come from what the labelled contexts put on the axis, which the other contexts then use. A push on the unlabelled contexts cannot reach that, so spill would stay where it was, as with the unfocused mask in E3 of the masking scout.

{curves_draw(curves_data(E1), "e1", _e1_alt)}

The push made the edit far less selective. Without it, the edit cost the other ops little: spill was {span(G[lab]["spill"] for lab in NO_PUSH)}. With it, spill was {span(G[lab]["spill"] for lab in PUSH)}, and the edit left the other ops at {span(G[lab]["task, edited"] for lab in PUSH)}, where they had been trained to about {num(float(np.mean([G[lab]["task"] for lab in PUSH])))}. That held in all four runs, and the gap is many times the spread over seeds.

The cost appeared early: by epoch 100 the edit already took more from the other ops with the push than it did at the end of training without it, and the gap widened to the end.

Removal looks much the same: {span(G[lab]["removal"] for lab in PUSH)} with the push against {span(G[lab]["removal"] for lab in NO_PUSH)} without. With the push, though, the edit took all of `difference` and most of every other op, so removal no longer says where `difference` is held. (The net figure is a little lower because the edit along other axes also took more here.)

As trained, the push runs ended with the other ops where the runs without it did. Three of them ended with `difference` there too, and one (seed 902) a little lower, below the controls.

{end_table(E1, _e1_caption)}

So the push did not keep the other ops off the axis.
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
_e2_alt = """
    Without the push, the states stay near zero alignment with e1 at every slice for the whole run, on difference
    and on the other ops. With the push, both rise together: the alignment rises to between a third and two thirds by epoch 32, to between a half and three quarters by
    epoch 100, and stays there to the end. Line charts over 400 epochs, one panel per slice (1 to 4), one line per run.
"""

rf"""
## Other ops on the axis along training (E2)

How far do the other ops lie along $e_1$, slice by slice along training, with and without the push? We also check two costs: how soon the model learns `difference`, and whether the pull mask still ends at the answers.

In the scout runs that alignment was mostly in place by epoch 32 and changed little afterwards, while spill grew. So the late spill could come from more of the other ops on the axis or from more use of what is already there.

{alpha_draw(alpha_data(E1), _e2_alt)}

With the push, the states lay largely along $e_1$ at every slice. At the end of training the alignment of the other ops at slices 2 to 4 was {span(_end_alpha(PUSH))}, against {span(_end_alpha(NO_PUSH))} without the push. The `difference` contexts moved just as far. In each push run the two are close at every position, with one sign per run.

So the push did not draw the content of other ops onto the axis. Instead, every state gained a shared component along $e_1$ that does not depend on the op. The edit takes that component away, so it breaks every op. This looks like the latch the masking scout found in the embedding table. Here it is in the states, since the table is held off the axis.

The component came early. By epoch 8, with the pull mask at about 6% of its strength, the alignment at slices 2 to 4 was already {span(_early_alpha(PUSH))}, and in three runs of four most of the rise was over by epoch 32. So the pull mask can have done little to start it.

The focus of the pull mask moved too: with the push, it ended with the most mask at the separators of `difference` contexts in all four runs, where without the push it ended at the answers. At the last slice the separators and the `?` lie almost wholly along $e_1$.

Expected match on `difference` reached 0.6 at epoch {span(_reach(PUSH), ".0f")} with the push and {span(_reach(NO_PUSH), ".0f")} without; the slowest push run is seed 902, the one that ended lower.

Two accounts fit, and these runs do not separate them.

- The task gradient from the unlabelled contexts may keep the runs without the push off $e_1$: whatever reaches the axis without helping a context, the loss on that context pulls back off. The push turned that down on most contexts, so nothing pulled the states back, and a shared offset could grow unchecked.
- The optimizer may matter more than the size of the push. These runs train with AdamW, which scales the update of each weight by the typical size of its gradient, so turning a gradient down uniformly is mostly undone, and the push changes the mix instead. For the weights that write onto $e_1$, the unlabelled contexts (13 in 14) count for up to 16 times less, and the labelled `difference` contexts dominate. A shared offset that helps `difference` would then be learned, whatever the pull mask asks.

The early timing fits both. A push with no pull mask, or an optimizer that does not rescale, would tell them apart. E3 of the masking scout, where a push at full strength did no better than no push, is compatible with either: its runs were already unselective.
"""

# %%

# %%

_e3_alt = """
    With the outward push, the edit leaves difference where it is for about the first 150 epochs, as if nothing were
    on e1, and the model rises more slowly on difference and the other ops and ends lower than without the push and
    than the controls. Late in training the edit takes part of difference in two runs of four. A grid of line charts over 400 epochs,
    one column per condition with four seeds each; the end values are in the table below.
"""
_e3_alpha_alt = """
    With the outward push, the alignment with e1 stays near zero at slices 1 to 3 throughout training, on difference
    and on the other ops, while the runs with no push stay between about 0.03 and 0.12. At the last slice the outward
    runs rise from about epoch 80 to between 0.03 and 0.09, within the range of the runs with no push. Four line charts, one per slice.
"""
_e3_caption = f"""
    **The outward push at the end of training, beside the runs with no push.** As the table of E1.
    {spread_key("seeds", "The control row gives")}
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
## An outward push (E3)

The outward push leaves whole the pull back toward zero that the first push turned down. If the first push failed because it took away that pull, the outward push should keep the states near zero, with spill at or below the no-push runs. If the first push failed because the optimizer left the axis to the labelled contexts, a shared offset can still form here, since the outward part is still turned down.

{curves_draw(curves_data(NO_PUSH + OUTWARD), "e3", _e3_alt, "with the outward push and with none")}

The outward push kept the states off $e_1$ before the last slice, `difference` included: at the end of training the alignment at slices 2 and 3 was below 0.01 on every op, against up to {num(max(_alpha_23(NO_PUSH)))} without the push.

{alpha_draw(alpha_data(NO_PUSH + OUTWARD), _e3_alpha_alt, "e3", "outward push")}

At the last slice, where the push is lightest, a small component remained ({span(_alpha_last(OUTWARD))}), about the same on `difference` as on the other ops. The runs without the push have a component of a similar size there ({span(_alpha_last(NO_PUSH))}), so the push may not have caused it.

At seeds 900 and 903 the edit took about a third of `difference` net ({span(G[lab]["removal"] for lab in OUTWARD if RUNS[lab]["model_seed"] in (900, 903))}). At seeds 901 and 902 it took no more of `difference` than the same edit along any other axis (net removal of {span(G[lab]["removal"] for lab in OUTWARD if RUNS[lab]["model_seed"] in (901, 902))}). In all four runs it cost the other ops nothing (spill of {span(G[lab]["spill"] for lab in OUTWARD)}).

These runs were also fragile to any edit: the edit along other axes took {span(G[lab]["baseline"] for lab in OUTWARD)} of `difference`, against {span(G[lab]["baseline"] for lab in NO_PUSH)} without the push, so a net removal of a third rests on a large and varied baseline.

For about the first 150 epochs the edit took none of `difference` (the dashed lines in the top right panel). After that it took part of it at seeds 900 and 903, so some of the op came onto the axis late. The push weight eases over the same stretch, but the last-slice component starts to rise earlier, near epoch 80, so the timing does not show that the easing let it in.

The model also rose more slowly throughout, and ended lower: `difference` at {span(G[lab]["difference"] for lab in OUTWARD)} against {span(G[lab]["difference"] for lab in NO_PUSH)} without the push, and the other ops at {span(G[lab]["task"] for lab in OUTWARD)} against {span(G[lab]["task"] for lab in NO_PUSH)}. None of these runs reached the controls. With the learning rate at zero by the end, these runs cannot tell slower learning from learning less.

The pull mask ended with most of its weight at `=` in all four runs (table below). With the alignment near zero at slices 1 to 3, the focus was choosing among states that barely lie on the axis, so we read nothing into where it ended.

{end_table(NO_PUSH + OUTWARD, _e3_caption)}

Turning down only the outward part acted as a strong push toward zero, stronger than the pull mask on the labelled contexts. One possible account is that along $e_1$ the gradient from most contexts points either way about equally often. Removing part of every outward step then leaves a steady net pull toward zero. Unlike the two-way push, this does not scale a whole gradient down, so AdamW (E2) does not undo it: the pull keeps its size relative to the task gradient on the weights that write onto $e_1$, much as the gradient of a cost on the states would, and it grows with the weight.

We have not tested this, and it does not say why the model rose more slowly on the other ops. If it holds, the outward push is a push toward zero whose strength is set by the weight, and this weight was far too strong.
"""

# %%

_e4_alt = """
    With the faint outward push, the edit removes difference about as the runs with no push do, and the model learns
    every op as fast as without the push. With the light outward push, the edit removes a little less and difference ends a
    little lower. A grid of line charts over 400 epochs, one column per condition with four seeds each; the end
    values are in the table below.
"""
_e4_alpha_alt = """
    With the faint outward push, the alignment with e1 stays below the runs with no push for most of training at
    slices 1 to 3, on difference and on the other ops, and mostly below at the last slice. With the light outward
    push it stays near zero at slices 1 to 3 and rises a little at the last slice. Four line charts, one per slice.
"""
_e4_caption = f"""
    **The outward push at a tenth and a hundredth of the weight, beside the runs with no push.** As the table of E1.
    {spread_key("seeds", "The control row gives")}
"""


def _alpha_23_other(labels: list[str]) -> list[float]:
    """The size of the alignment of the other ops at slices 2 and 3 at the end of training."""
    return [float(v) for lab in labels for v in other_alpha(lab)[-1, 2:4]]


assert max(_alpha_23_other(OUT_LIGHT) or [0.0]) < 0.01, "the E4 text says below 0.01"


# REVIEW: the E4 alignment sentence is about the other ops but quoted the maxima of `_alpha_23`, which pools
# `difference` (0.07 against 0.12 were both `difference` values). It now gives the ranges over the other ops alone,
# which do not overlap at slices 1 to 3 and do overlap at the last slice. Verify: other_alpha(lab)[-1] by condition.
if not (len(OUT_LIGHT) == 4 and len(FAINT) == 4 and all(lab in G and lab in SELECTION for lab in OUT_LIGHT + FAINT)):
    stop("Results to come.")

rf"""
## A lighter outward push (E4)

How light can the outward push be and still keep the other ops off $e_1$? At the weight of E3 it kept everything off, the op included. If the account there holds, the pull toward zero grows with the weight, so a much lighter push should leave room for the pull mask to place the op. We ran it at a tenth of that weight (0.05 early, the _light_ outward push) and at a hundredth (0.005 early, the _faint_ one).

{curves_draw(curves_data(NO_PUSH + OUT_LIGHT + FAINT), "e4", _e4_alt, "with the outward push at two lighter weights and with none")}

The faint push traded a little removal for less spill (right column of the figure above, and the table below). Net removal was {span(G[lab]["removal"] for lab in FAINT)}, against {span(G[lab]["removal"] for lab in NO_PUSH)} with no push, and spill was {span(G[lab]["spill"] for lab in FAINT)}, against {span(G[lab]["spill"] for lab in NO_PUSH)}. Every faint run removed a little less than every run with no push, and spill fell by more than that.

Taking the conditions as independent groups, both differences are larger than the spread over seeds would give by chance (about 0.01 to 0.05 less removal, and 0.03 to 0.12 less spill). Four runs per condition are few, so the trade is a lead to confirm, on both sides. The model learned `difference` and the other ops as well as with no push, and the pull mask ended at the answers in all four runs.

The light push fell between the two. Spill was about {num(max(G[lab]["spill"] for lab in OUT_LIGHT))} in every run, but the edit removed less ({span(G[lab]["removal"] for lab in OUT_LIGHT)}), and the pull mask ended at the answers in three runs of four (at `=` at seed 902).

The light runs were also more fragile to any edit: the edit along other axes took {span(G[lab]["baseline"] for lab in OUT_LIGHT)} of `difference`. And `difference` ended a little lower ({span(G[lab]["difference"] for lab in OUT_LIGHT)}).

{end_table(NO_PUSH + OUT_LIGHT + FAINT, _e4_caption)}

{alpha_draw(alpha_data(NO_PUSH + OUT_LIGHT + FAINT), _e4_alpha_alt, "e4", "red, light outward push; blue, faint outward push")}

The figure above shows how far the states lay along $e_1$ under the faint push. The other ops lay less far than with no push at slices 1 to 3, and mostly at the last slice too (at slices 2 and 3 at the end, {span(_alpha_23_other(FAINT))} against {span(_alpha_23_other(NO_PUSH))}). The average alignment of `difference` over positions fell too, yet the edit still removed the op. That fits the op lying on $e_1$ at the answers, where the pull mask acts, with the push trimming the rest.

The light push shows the same more plainly: the other ops lay nearly as close to zero at slices 1 to 3 as in E3 (below 0.01 at slices 2 and 3 at the end), yet the edit still took most of the op. So the alignment averaged over positions says little about where the op lies.

Fragility to any edit grew with the weight, as did the loss in removal and in `difference`, so the weight sets how strongly the outward push acts: at a hundredth of the E3 weight it kept part of the other ops off without taking the op, and at the E3 weight it kept both off. That fits the account in E3, though three weights on one schedule are few.
"""

# %%

# REVIEW: claims review of the discussion. "A push has to act on the states" narrowed to "this form of push, at this
# weight and schedule, did not"; "a gentler mute would at best do less harm" cut (no run supports it); the hybrid as
# a next step cut. Verify: the report has one push schedule (three outward weights since E4).
# REVIEW (E4 claims round): faint-push removal is "a little less", not "about as well": every faint run (0.84-0.87)
# is below every no-push run (0.87-0.90), Welch interval -0.05 to -0.01; spill -0.12 to -0.03. "Closest to the anti
# term" became "what we meant it to do" (no anti-term run here). Verify: G[...]['removal'] for FAINT vs NO_PUSH.
r"""
## Discussion

At the weight of E1 and E3, neither push did what the anti term does, and they went wrong in opposite directions. With the two-way push, the states gained a shared component along $e_1$ early in training. The outward push at the same weight kept the states off the axis before the last slice, the op included. So the gradient that the unlabelled contexts send along $e_1$ matters a great deal here, in both directions, and the push decides which part of it reaches the model.

At a hundredth of that weight the outward push came closest to what we meant it to do: the op stayed where the pull mask put it, the other ops lay less far along the axis, and the edit took less of them, at a small cost in removal. The weight between gave results between, as the account in E3 predicts (the outward push acting as a pull toward zero whose strength the weight sets).

These runs do not say how light the push can go, or whether a weight between the faint and the light push does better still. They are four runs per condition at one label rate, with one push schedule.

The effects of the strong pushes on alignment and spill are large and the same in every run, so we are fairly sure of their direction. The trade under the faint push, a little less removal for less spill, is small on both sides, so it needs more seeds before anything rests on it. The accounts of why rest on the timing along training, and we have not run tests that separate them.
"""

# %%

r"""
## References

[masking-scout](/docs/m2/masking-scout/report.py)
:   A backprop mask on slices 1 to 3, focused on the size of the alignment and sharp by epoch 100, with the embedding table held off $e_1$, ended at the example answers in four runs of four, with removal near that of an oracle and a little spill.

[cooldown](/docs/m2/cooldown/report.py)
:   Dropping the anneal of the term weights over the last 40 epochs changed removal and spill of the anchor by a few thousandths.

[slice-terms](/docs/m2/slice-terms/report.py)
:   An anti weight that falls with depth, heavy at the embedding and light at the last slice, recovers removal with spill near the criterion.

Cloud et al. 2024
:   [Gradient routing: masking gradients to localize computation in neural networks](https://arxiv.org/abs/2410.04332).
"""
