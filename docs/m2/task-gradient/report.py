# ruff: noqa: B018
# title: How the task gradient along e₁ changes over training

# An exploratory re-analysis, with no new training: the gradient each loss term sends along e₁ at every slice, on the
# kept checkpoints of the fixed confirmation (the recipe of record at seeds 712 to 719), beside the anchor schedules.

import json
import tempfile
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np

import experiment as ex
from mini.lit import memo
from mini.store import project_store
from mini.vis import light_dark, themed


def fetch_json(ref: str) -> Any:
    store = project_store()
    art = store.get_refs([ref]).get(ref)
    assert art is not None, f"not published: {ref}"
    with tempfile.TemporaryDirectory() as tmp:
        return json.loads(Path(store.get(art, Path(tmp) / "results.json")).read_text())


BODY = fetch_json(ex.RESULTS_REF)
TRAJ = fetch_json(ex.fc.FINISHED_TRAJ_REF)
DESIGN = BODY["design"]
SEEDS: list[int] = DESIGN["seeds"]
EPOCHS: list[int] = DESIGN["epochs"]
LABELS = [ex.fc.label_of(s, None) for s in SEEDS]
N_SLICES = 5
SLICE_NAMES = ["emb", "1", "2", "3", "4"]
WIDTH = 64  # the width of the residual stream
# The mean |g·e| over |g| for a direction e that the gradient g does not single out: g spread evenly over the 63
# directions tangent to the sphere, so each component is about |g| √(2/π) / √63.
ISOTROPIC = float(np.sqrt(2 / np.pi) / np.sqrt(WIDTH - 1))
MUTE = 0.005  # the faint directional mute of the mask-push experiment, held flat


def table(key: str) -> np.ndarray:
    """(seeds, epochs, slices) of one measurement, or (seeds, epochs) for a scalar one."""
    by = {(r["label"], r["epoch"]): r[key] for r in BODY["runs"]}
    return np.asarray([[by[(lab, e)] for e in EPOCHS] for lab in LABELS], float)


TASK, ANTI, PULL = table("task"), table("anti"), table("pull")
TASK_OUT, TASK_SIGNED, TASK_NORM = table("task_out"), table("task_signed"), table("task_norm")
ANTI_W = table("anti_w")
PULL_W = table("pull_w")[..., None]
ANTI_PEAK = float(ANTI_W[:, 0].max())  # the anti weight at epoch 0, the same at every slice

# Each term's push along e₁, weighted by its schedule, as a share of the task's.
ANTI_SHARE = table("anti_sched") / TASK  # the per-slice weights inside the term, as training applies them
PULL_SHARE = np.where(PULL_W > 0, PULL * PULL_W / TASK, np.nan)  # none before the pull ramps in
FLAT_SHARE = ANTI * ANTI_PEAK / TASK  # the anti term held at its epoch-0 weight for the whole run
E1_SHARE = TASK / TASK_NORM  # the e₁ part of the task gradient, as a share of the whole


def at(epoch: int) -> int:
    return EPOCHS.index(epoch)


def med(x: np.ndarray) -> np.ndarray:
    return np.median(x, axis=0)


# The dense trajectories the fixed confirmation recorded every four epochs (schedules, rate, and alignment).
T0 = TRAJ[LABELS[0]]["traj"]
T_EPOCH = np.asarray(T0["epoch"], float)
T_LR = np.asarray(T0["lr"], float)
T_PULL_W = np.asarray(T0["weight"], float)
T_ANTI_W = np.asarray(T0["anti_weight"], float)  # (records, slices)
T_TAU = np.asarray(T0["tau"], float)  # (records, 2): positions, slices
# The largest over positions of the mean α over the probe contexts: of `difference`, and of the other ops.
ALPHA_MAX_D = np.asarray([np.abs(np.asarray(TRAJ[lab]["traj"]["alpha_anchored"])).max(-1) for lab in LABELS])
ALPHA_MAX_O = np.asarray([np.abs(np.asarray(TRAJ[lab]["traj"]["alpha_other"])).max(-1) for lab in LABELS])
ALPHA_MAX_BATCH = table("alpha_max")  # over the lines of the training batches, most of them other ops
ALPHA_MEAN_BATCH = table("alpha_abs")  # mean |α| over every position of the training batches

# --- Values the prose quotes -----------------------------------------------------------------------------------

JUMP = med(TASK[:, at(16)] / TASK[:, at(0)])  # per slice
LOW_EPOCH = [EPOCHS[1 + int(np.argmin(med(TASK)[1:, s]))] for s in range(N_SLICES)]
LATE_RISE = med(TASK[:, at(400)] / TASK[:, at(128)])  # per slice
E1_SHARE_RANGE = (float(med(E1_SHARE)[1:, 1:].min()), float(med(E1_SHARE)[1:, 1:].max()))  # trained, slices 1 to 4
OUT_RANGE = (float((TASK_OUT / TASK)[:, 1:].min()), float((TASK_OUT / TASK)[:, 1:].max()))
ANTI_FALL = med(ANTI_SHARE[:, at(64)] / ANTI_SHARE[:, at(352)])  # per slice, over the hold
FLAT_FALL = med(FLAT_SHARE[:, at(64)] / FLAT_SHARE[:, at(352)])
SCHEDULE_PART = ANTI_FALL / FLAT_FALL  # what the easing adds, per slice
COLLAPSE = med(ANTI_SHARE[:, at(0)] / ANTI_SHARE[:, at(16)])  # per slice, untrained model to epoch 16
FLAT_HOLD = med(FLAT_SHARE[:, at(16)] / FLAT_SHARE[:, at(352)])  # per slice, epoch 16 to the last held checkpoint
ANTI_FLAT_LATE = med(ANTI[:, at(64)] / ANTI[:, at(352)])  # the unweighted anti push, epoch 64 to 352
TASK_LATE = med(TASK[:, at(352)] / TASK[:, at(64)])
SIGNED_LATE = float(np.median(np.abs(TASK_SIGNED / TASK)[:, 1:]))  # the net task push, as a share of its size
ALPHA_DROP = med(ALPHA_MEAN_BATCH[:, at(0)] / ALPHA_MEAN_BATCH[:, at(64)])
E1_SHARE_EMB_LOW = float(med(E1_SHARE)[1:, 0].min())  # trained, the embedding
ANTI_START = med(ANTI_SHARE[:, at(0)])  # per slice, on the untrained model


def word(x: float) -> str:
    """A ratio as a plain multiplier."""
    return f"{x:.1f}×" if x < 10 else f"{x:.0f}×"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%" if x < 0.1 else f"{100 * x:.0f}%"


# --- Figures ---------------------------------------------------------------------------------------------------

# Inks are (light, dark) pairs, resolved with `light_dark` where a figure draws.
GHOST = ("#999", "#777")
RULE = ("#555", "#bbb")
TASK_INK = ("#08306b", "#9ecae1")
ANTI_INK = ("#a6611a", "#dfc27d")
FLAT_INK = ("#a6611a", "#dfc27d")
PULL_INK = ("#1b7837", "#a6dba0")
MUTE_INK = ("#7570b3", "#bcbddc")
D_INK = ("#b2182b", "#f4a582")
O_INK = ("#08306b", "#9ecae1")
# Ordered shades for the five slices, light to dark with depth.
SLICE_INK = [("#c6dbef", "#2b4c6f"), ("#9ecae1", "#3f6f99"), ("#6baed6", "#6a9ccc"), ("#3182bd", "#9cc3e6"), ("#08519c", "#d2e4f5")]  # fmt: skip


def runs(ax, x, y: np.ndarray, ink, marker: str, label: str, ls: str = "-"):
    """Each run as a hairline, the median over runs on top with markers at the measured epochs."""
    for row in y:
        ax.plot(x, row, color=light_dark(*ink), lw=0.4, alpha=0.45, ls=ls, zorder=2)
    (h,) = ax.plot(x, np.median(y, 0), color=light_dark(*ink), lw=1.3, ls=ls, marker=marker, ms=2.8, zorder=3, label=label)  # fmt: skip
    return h


def strips(axes, xlim) -> None:
    """The schedules under an epoch axis: both weights, both temperatures, and the learning rate."""
    a_w, a_t, a_lr = axes
    for s in range(N_SLICES):
        a_w.plot(T_EPOCH, T_ANTI_W[:, s], color=light_dark(*SLICE_INK[s]), lw=1.0)
    a_w.plot(T_EPOCH, T_PULL_W, color=light_dark(*PULL_INK), lw=1.3, ls="--")
    a_w.set_ylabel("weight", fontsize=6.5)
    a_w.text(0.995, 0.92, "anti, by slice (light: emb, dark: 4); pull dashed", transform=a_w.transAxes, ha="right", va="top", fontsize=5.5)  # fmt: skip
    a_t.plot(T_EPOCH, T_TAU[:, 0], color=light_dark(*RULE), lw=1.1, label="$\\tau_p$")
    a_t.plot(T_EPOCH, T_TAU[:, 1], color=light_dark(*RULE), lw=1.1, ls=":", label="$\\tau_\\ell$")
    a_t.set_ylabel("τ", fontsize=6.5)
    a_t.text(0.995, 0.92, "$\\tau_p$ solid, $\\tau_\\ell$ dotted", transform=a_t.transAxes, ha="right", va="top", fontsize=5.5)  # fmt: skip
    a_lr.plot(T_EPOCH, T_LR, color=light_dark(*RULE), lw=1.1)
    a_lr.set_ylabel("rate", fontsize=6.5)
    a_lr.set_xlabel("epoch", fontsize=7)
    for ax in axes:
        ax.set_xlim(*xlim)
        ax.tick_params(labelsize=6)


@memo
def slice_draw(name: str, series: list[dict], ylabel: str, ylim: tuple[float, float], log: bool, with_strips: bool,
               alt_text: str, caption: str) -> str:  # fmt: skip
    """One row per slice, each series drawn as runs (`runs`) or as a plain reference line; the schedules below."""

    @themed(name=name, alt_text=alt_text, caption=caption)
    def _plot() -> plt.Figure:
        n_strips = 3 if with_strips else 0
        fig, axes = plt.subplots(
            N_SLICES + n_strips, 1, figsize=(6.4, 1.05 * N_SLICES + 0.75 * n_strips), layout="constrained",
            sharex=True, height_ratios=[1.0] * N_SLICES + [0.7] * n_strips,
        )  # fmt: skip
        axes = cast(list, list(np.atleast_1d(axes)))
        handles: dict[str, Any] = {}
        for s in range(N_SLICES):
            ax = axes[s]
            for d in series:
                x = np.asarray(d["x"], float)
                y = np.asarray(d["y"], float)[..., s]
                if d.get("ref"):
                    (h,) = ax.plot(x, y, color=light_dark(*d["ink"]), lw=0.9, ls=d.get("ls", "--"), zorder=1)
                else:
                    h = runs(ax, x, y, d["ink"], d["marker"], d["label"], d.get("ls", "-"))
                handles.setdefault(d["label"], h)
            if log:
                ax.set_yscale("log")
            ax.set_ylim(*ylim)
            ax.tick_params(labelsize=6)
            ax.text(0.995, 0.92, f"slice {SLICE_NAMES[s]}", transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
        axes[N_SLICES // 2].set_ylabel(ylabel, fontsize=7)
        xlim = (-4, 404)
        if with_strips:
            strips(axes[N_SLICES:], xlim)
        else:
            axes[-1].set_xlabel("epoch", fontsize=7)
            axes[-1].set_xlim(*xlim)
        fig.legend(list(handles.values()), list(handles), loc="outside upper center", ncols=len(handles), frameon=False, fontsize=6.5)  # fmt: skip
        return fig

    return _plot()


def task_figure() -> str:
    series = [
        {"x": EPOCHS, "y": TASK.tolist(), "ink": TASK_INK, "marker": "o", "label": "task, along e₁"},
        {
            "x": EPOCHS,
            "y": (ISOTROPIC * TASK_NORM).tolist(),
            "ink": GHOST,
            "marker": "",
            "label": "task, along a direction it does not single out",
            "ls": "--",
        },  # fmt: skip
    ]
    alt = """
        Five stacked panels, one per slice, epoch 0 to 400 on a log scale. At every slice the task gradient along e₁
        rises about sixfold between epoch 0 and epoch 16, dips a little until about epoch 100, and then climbs to the
        end. The dashed line for a direction the gradient does not single out follows the same shape a little above it
        at the embedding and slice 1, and close to it at slices 2 to 4. The eight seeds lie close together.
    """
    return slice_draw(
        "task-gradient-along-e1",
        series,
        "Σ |g·e₁| over a batch",
        (0.05, 3.0),
        True,
        False,
        alt,
        """
        **The task gradient along e₁, by slice.** The size of the part of the task gradient along e₁ at each state,
        summed over the positions of a training batch and averaged over 32 batches (the same batches at every
        checkpoint of a run). Hairlines are the eight runs, the thick line their median, with markers at the
        checkpoints. The dashed line is the same sum for a direction the task gradient does not single out, worked
        out from the size of the whole gradient (see the measurements).
        """,
    )


def share_figure() -> str:
    mute = np.full_like(TASK, MUTE) * TASK_OUT / TASK
    series = [
        {"x": EPOCHS, "y": ANTI_SHARE.tolist(), "ink": ANTI_INK, "marker": "v", "label": "anti, as scheduled"},
        {
            "x": EPOCHS,
            "y": FLAT_SHARE.tolist(),
            "ink": FLAT_INK,
            "marker": "",
            "label": "anti, re-weighted to its start weight",
            "ls": ":",
        },  # fmt: skip
        {"x": EPOCHS, "y": PULL_SHARE.tolist(), "ink": PULL_INK, "marker": "^", "label": "pull, as scheduled"},
        {
            "x": EPOCHS,
            "y": med(mute).tolist(),
            "ink": MUTE_INK,
            "marker": "",
            "label": f"a flat mute at {MUTE}",
            "ref": True,
            "ls": "--",
        },  # fmt: skip
    ]
    alt = """
        Five stacked panels, one per slice, epoch 0 to 400 on a log scale, with the schedules underneath. The anti
        term's share starts between a tenth and a third depending on the slice, drops to about a percent or less by
        epoch 16, rises a little to epoch 32, and falls slowly to the end anneal at epoch 360, then drops again. Held at its start weight it falls less after epoch 64. The pull share rises
        from zero with its warm-up and then tracks the anti share. A flat mute stays at a quarter of a percent
        throughout. Under the panels the anti weights ease from 0.25 to their holds, the pull weight ramps to 0.1 by
        epoch 40, τ_p sharpens from 1 to 0.1 by epoch 40, τ_ℓ stays at 0.1, and the learning rate warms up and decays.
    """
    return slice_draw(
        "task-gradient-shares",
        series,
        "share of the task push along e₁",
        (3e-5, 1.0),
        True,
        True,
        alt,
        """
        **Each anchor term's push along e₁, as a share of the task's, by slice.** The same sum as in the first figure,
        for the anti term (its per-slice weights inside the term, as in training) and the pull at their scheduled
        weights, divided by the task's at the same checkpoint. The
        dotted line is the anti term re-weighted to its weight at epoch 0, on the same states. The dashed
        line is the share a directional mute at weight 0.005 removes, held flat (half the task push, times the
        weight). The pull acts on slices 1 to 3; its share at the embedding reaches it from above. Below: the
        weights, the two pool temperatures, and the learning rate along training, from the stored trajectories.
        """,
    )


@memo
def alpha_draw(name: str, alt_text: str, caption: str) -> str:
    @themed(name=name, alt_text=alt_text, caption=caption)
    def _plot() -> plt.Figure:
        fig, axes = plt.subplots(N_SLICES, 1, figsize=(6.4, 1.05 * N_SLICES), layout="constrained", sharex=True)
        handles: dict[str, Any] = {}
        for s, ax in enumerate(axes):
            h = runs(ax, T_EPOCH, ALPHA_MAX_D[:, :, s], D_INK, "", "`difference` probes")
            handles.setdefault("difference probes", h)
            h = runs(ax, T_EPOCH, ALPHA_MAX_O[:, :, s], O_INK, "", "other ops' probes")
            handles.setdefault("other probes", h)
            h = runs(ax, EPOCHS, ALPHA_MAX_BATCH[:, :, s], GHOST, "o", "training batches")
            handles.setdefault("training batches, largest per line", h)
            h = runs(ax, EPOCHS, ALPHA_MEAN_BATCH[:, :, s], GHOST, "s", "training batches, mean", ls=":")
            handles.setdefault("training batches, mean over positions", h)
            ax.set_ylim(0, 1)
            ax.tick_params(labelsize=6)
            ax.text(0.995, 0.92, f"slice {SLICE_NAMES[s]}", transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
        axes[N_SLICES // 2].set_ylabel("|α|", fontsize=7)
        axes[-1].set_xlabel("epoch", fontsize=7)
        axes[-1].set_xlim(-4, 404)
        fig.legend(list(handles.values()), list(handles), loc="outside upper center", ncols=2, frameon=False, fontsize=6.5)  # fmt: skip
        return fig

    return _plot()


def alpha_figure() -> str:
    return alpha_draw(
        "task-gradient-alpha",
        """
        Five stacked panels, one per slice, epoch 0 to 400. On the difference probes the largest alignment over
        positions climbs within the first forty epochs to near one at slice 3, to over a half at slices 2 and 4, and
        to about a quarter at slice 1, then keeps rising slowly; at the embedding it stays near zero. On the other ops'
        probes it stays under about a fifth. On the training batches the largest alignment per line settles near a
        third at slices 2 and 3, and the mean over positions drops from about a tenth at epoch 0 to a few hundredths.
        """,
        """
        **The alignment with e₁, by slice.** Red and blue: the mean α over the probe contexts of `difference` and of
        the other ops at each position, and the largest absolute value of those over positions, recorded every four
        epochs during training. Grey, solid: the largest |α| over the positions of each line of the training batches,
        averaged over lines; one context's own spread lifts it above the probe means. Grey, dotted: the mean |α| over
        every position of the batches, which sets the size of the anti push. Hairlines are runs, the thick line
        their median.
        """,
    )


# %%

r"""
# How the task gradient along e₁ changes over training

/// tip |
<!-- lede -->
We asked whether the gradient the task sends along the anchor direction quietens over training, so that the anchor schedule might be standing in for a weight tied to it. It grows instead. After the first epochs, an anti term on a flat weight would keep roughly a fixed share of it, and the recipe lowers that share by easing the weight.
///

In the [mask-push experiment](#ref-mask-push), a directional mute held flat for the whole run kept other ops off e₁. The mute scales down, on unlabelled contexts, the part of the task gradient that would move a state away from zero along e₁. The anchor, though, needs its anti term eased over training. A todo offers one account of the difference. A mute scales a gradient the task already sends, so it fades as that gradient fades. A loss term adds a gradient of its own, so on a flat weight it keeps acting at full strength. If the task gradient along e₁ falls over training as the anti schedule does, the schedule may have been doing by hand what a weight tied to the task gradient would do on its own.

This report checks that on stored runs, with no new training. It takes the gradient each loss term sends to the state at every slice, on the kept checkpoints of the [fixed confirmation](#ref-fixed-confirm), and compares the part along e₁ with the schedules of the anchor terms.
"""

# %%

rf"""
## Observations

- [The task push along e₁ grows (E1)](#the-task-push-along-e1-grows-e1): it rises {word(float(JUMP.min()))} to {word(float(JUMP.max()))} over the first 16 epochs, dips a little, then climbs to the end. The task gives e₁ about the share it gives any direction, and pushes states toward e₁ and away from it about equally.
- [The anti share falls in two steps (E2)](#the-anti-share-falls-in-two-steps-e2): the anti term starts at a tenth to a third of the task push, depending on the slice, and is down to about a percent or less by epoch 16, while its weight has barely moved. From there, at its start weight it would keep its share to within about a factor of two; the easing lowers it a few times more at the embedding and slice 1, and by an order of magnitude at slice 4.
- [How far the states lie along e₁ (E3)](#how-far-the-states-lie-along-e1-e3): the mean alignment of the states drops two to three times over the first 64 epochs and then holds, while the pull holds `difference` close to e₁ at slices 2 to 4; so the anti term has less to push on once the anchor has formed.

## Scope and method

This is an exploratory re-analysis, with no preregistration and no gate. It reads the recipe of record (`τ_ℓ fixed`) at the eight seeds of the fixed confirmation (712 to 719). Each run kept checkpoints at epochs 16, 32, 64, and every 32 epochs after, and its end checkpoint at epoch 400; the untrained model of each seed (epoch 0) is rebuilt from its seed. That gives fifteen checkpoints per run.

On each checkpoint we draw 32 training batches the way training draws them, labels included. Every checkpoint of a run gets the same draws, so a change along training is a change in the model and not in the batch.

For each loss term we take the gradient with respect to the state at every slice. This is the full gradient arriving there, through every block above it. The states live on a sphere, so we keep only the part of the gradient tangent to it. The pull is taken at weight 1, and its schedule is applied afterwards. The anti term is taken twice:
(a) with its per-slice weights at that epoch inside the term, as training applies them, so the gradient a slice gets from the slices above has their weights; and
(b) at weight 1, for the comparison at a flat weight.

The runs agree closely on everything here: the eight hairlines in each figure lie in a narrow band, so we describe the median and say where a run stands apart.

The optimizer (AdamW) rescales each parameter by the size of its own recent gradients. So the absolute size of a gradient along training says little about the step it causes; the share of one term in the sum does, because the terms are added before the optimizer sees them. E2 uses shares for that reason.

## The measurements

Task push along e₁
:   The size of the e₁ part of the task gradient at each state (|g·e₁|, with g the tangent gradient of the cross-entropy), summed over the positions of a batch and averaged over batches. The task loss is a mean over positions, so the sum is the push the batch as a whole gives along e₁.

Anti and pull push along e₁
:   The same sum for the anti term and the pull, at their scheduled weights at that epoch.

Share
:   A term's push along e₁ divided by the task push along e₁ at the same slice and checkpoint. Both are sums of sizes, so a share says how large one push is beside the other, not how they add: the task pushes toward e₁ and away from it about equally (E1), while the anti term always pushes toward zero.

A direction the task does not single out
:   The task push along a direction the gradient treats like any other: if the gradient were spread evenly over the {WIDTH - 1} directions tangent to the sphere, each would get about √(2/π)/√{WIDTH - 1} ≈ {ISOTROPIC:.2f} of its size. We sum that share of |g| over positions.

Outward part
:   The part of the task push whose descent step moves a state away from zero along e₁. A directional mute reduces this part.

Largest |α| over positions
:   The alignment α of a state with e₁ (its cosine), taken as the largest absolute value over the positions of a context. E3 shows it on the probe contexts, averaged per position first, and on the lines of the training batches.
"""

# %%

rf"""
## The task push along e₁ grows (E1)

Does the gradient the task sends along e₁ quieten over training? If it did, a mute that scales it would fade on its own. The figure shows the task push along e₁ at each slice, on a log scale. For comparison, it also shows the push that a direction the task does not single out would get. The push grows.

{task_figure()}

At every slice the push jumps {word(float(JUMP.min()))} to {word(float(JUMP.max()))} between the untrained model and epoch 16, presumably as the model starts to fit and its predictions sharpen. It then dips a little, to its lowest between epochs {min(LOW_EPOCH)} and {max(LOW_EPOCH)} depending on the slice, and climbs steadily to the end: from epoch 128 to 400 it rises by another {word(float(LATE_RISE.min()))} to {word(float(LATE_RISE.max()))}. The whole gradient follows the same shape, as the dashed line shows.

The task gives e₁ about the share it gives any other direction. At slices 1 to 4, e₁ gets {pct(E1_SHARE_RANGE[0])} to {pct(E1_SHARE_RANGE[1])} of the whole gradient, against {pct(ISOTROPIC)} for a direction the task does not single out. At the embedding it gets a little less (down to {pct(E1_SHARE_EMB_LOW)}).

The outward part is close to half of the push at every slice and checkpoint after the first ({pct(OUT_RANGE[0])} to {pct(OUT_RANGE[1])}). So the task pushes states toward e₁ and away from it about equally, with little net drift either way: the net push is about {pct(SIGNED_LATE)} of its size.

So the first half of the account does not hold for this recipe: the task gradient along e₁ grows over training, and a mute that scales it would push harder late, not less. We measured this on the recipe of record. The mask-push runs differ from it in more than their labels (one context in two, against one in fifty here): they route the gradient through a mask and have no anchor terms, so their task gradient may move differently.
"""

# %%

rf"""
## The anti share falls in two steps (E2)

If the anti schedule had been standing in for a weight tied to the task gradient, the anti term's share of the push along e₁ would hold roughly steady over training. The figure shows the share of each term at each slice, with the schedules underneath. It also shows the anti term re-weighted to its start weight on the same states, and the share a flat mute removes.

{share_figure()}

<!-- REVIEW: the scheduled anti series was first computed by weighting the gradient at each slice by that slice's weight after the backward pass; training puts the weights inside the term, so the gradient arriving from deeper slices has their lower weights. Re-measured with the weights inside (`anti_sched`); the falls after epoch 64 grew. Verify: `gradients_one`, `anti_subspace_term(..., slice_w=)`. -->
<!-- REVIEW: was "falls throughout" and "starts near a quarter of the task push at the embedding". The median share at epoch 0 is 36% at the embedding and 9% at slice 4, and it rises between epochs 16 and 32 at every slice before it falls again. Verify: `med(ANTI_SHARE)` at the first four checkpoints. -->
The share falls in two steps. The first comes before the schedule does anything. The share starts at {pct(float(ANTI_START[0]))} of the task push at the embedding and less with depth ({pct(float(ANTI_START[-1]))} at slice 4), and by epoch 16 it is {word(float(COLLAPSE.min()))} to {word(float(COLLAPSE.max()))} lower, about a percent or less. Over that stretch the anti weight has barely moved. Two things changed instead: the task push grew several times (E1), and the states left e₁, which shrinks the anti push (E3). The untrained model is a random start, and we have no checkpoint between it and epoch 16, so this step says little about the trained model.

<!-- REVIEW: the claims review asked to narrow "on a flat weight the anti term loses its share": on the re-weighted series, nearly all of the loss is the step from the untrained model to epoch 16. Verify: `FLAT_HOLD`. -->
From epoch 16 on, an anti term at its start weight would keep its share to within about a factor of two ({word(float(FLAT_HOLD.min()))} to {word(float(FLAT_HOLD.max()))} from epoch 16 to 352, by slice). After epoch 64 its own push barely changes ({word(float(ANTI_FLAT_LATE.min()))} to {word(float(ANTI_FLAT_LATE.max()))}), while the task push grows by {word(float(TASK_LATE.min()))} to {word(float(TASK_LATE.max()))}.

The scheduled share falls further. Epoch 352 is the last checkpoint before the end anneal. From epoch 64 to there, the scheduled share falls by {word(float(ANTI_FALL[0]))} at the embedding, {word(float(ANTI_FALL[3]))} at slice 3, and {word(float(ANTI_FALL[4]))} at slice 4, where at its start weight it would fall by about {word(float(np.median(FLAT_FALL)))}. So the second step is mostly the easing, and it is largest at the deep slices, whose holds are lowest. The pull share follows the same course after its warm-up.

These re-weighted series keep the states of the scheduled runs. A run trained on a flat weight would have other states: the late spill scout found that holding the anti weight lowers spill and removal, so its states would lie differently along e₁.

A flat mute removes a fixed fraction of the outward part, which stays at half the task push, so its share is fixed by how it is built, with no measurement needed. Note too that the faint mute of the mask-push experiment compounds over slices on the backward pass, so the dashed line is its share at one slice. Beside it, from epoch 16 on, a flat anti term would also keep a roughly fixed share. The recipe departs from both by easing the anti weight.
"""

# %%

rf"""
## How far the states lie along e₁ (E3)

What sets the size of the anti push? For a state weakly aligned with e₁, the anti term pushes it off e₁ in proportion to its alignment. So the anti push follows the mean alignment of all the states.[^alpha-push]

[^alpha-push]: Push on the sphere: strictly, the push is proportional to α(1 − α²), so a state near e₁ gets almost no push. The figure shows that mean on the training batches, with the largest alignment over positions for the anchored op and the rest.

{alpha_figure()}

The mean alignment over all positions drops {word(float(ALPHA_DROP[1:].min()))} to {word(float(ALPHA_DROP[1:].max()))} at slices 1 to 4 between the untrained model and epoch 64, and then barely moves. Most states belong to other ops, and their largest alignment stays low throughout. On the `difference` probes it climbs within the first forty epochs, to near one at slice 3 and over a half at slices 2 and 4, as the pull places the op, and keeps rising slowly after.

So once the anchor has formed, the anti term has little to push on. The states of other ops are only weakly aligned. The anti term barely moves the anchored op at the slices where it lies close to e₁. No run here drops the anti term, so we can't tell whether the states would leave e₁ without it. The anti term reduces the mean alignment, so its early drop may be the term doing its work at full weight.
"""

# %%

r"""
## Discussion

The cheap check asked whether the anti schedule falls together with the task gradient along e₁. It does not. The task push grows over training. The anti share falls in two steps: a large one in the first 16 epochs, before the weight moves, mostly because the task push grows; and a smaller one later, mostly from the easing, largest at the deep slices.

The todo's account has two halves, and they come out differently. The first, that the task gradient quietens, fails here. The second, that a loss term on a flat weight keeps acting at the same strength, holds in absolute terms after epoch 64: the anti push at a flat weight barely changes then. In shares the picture turns over, because the task push grows: a flat mute keeps its share by how it is built, and a flat anti term keeps a roughly fixed share too, from epoch 16 on.

So a weight that holds the anchor terms at a fixed share of the task push would behave, after the first few epochs, much like a flat anti weight; it would not reproduce the easing of the recipe, which lowers the share by a few times at the shallow slices and by an order of magnitude at the deepest. Earlier work speaks to a flat anti weight: holding it up late costs removal (the late spill scout), and a flat anti weight loses grading (ex-2.1.11). If those findings hold here, a fixed share would cost the same.

The mute and the anti term also differ in what they act on. The mute scales the task gradient itself, so it acts in proportion to whatever the task does at each state, including states far from e₁. The anti term acts in proportion to the alignment a state already has with e₁. A flat mute and a flat anti term therefore follow different curves for reasons that have little to do with schedules, which may be why one works flat and the other does not.

We measured gradients at the states, not at the parameters, and on one recipe. A share compares sizes, and the terms add with their signs. The task pushes toward e₁ and away from it in nearly equal amounts, so its net push along e₁ is about the size of the anti push, while the anti push is all one way. So the shares here likely understate how much the anti term steers the weights that write e₁, which fits the late spill scout finding that the anti weight changes spill late, when its share is well under a percent. The optimizer then rescales each parameter on its own, which loosens the link further.
"""

# %%

r"""
## References

<a id="ref-mask-push"></a>[mask-push](/docs/m2/mask-push/report.py)
:   A directional mute of the task gradient on unlabelled contexts, at a faint flat weight for the whole run, keeps spill within the criterion on all four runs with a small cost to removal.

<a id="ref-fixed-confirm"></a>[fixed confirmation](/docs/m2/fixed-confirm/report.py)
:   The recipe of record (`τ_ℓ fixed`) keeps the anchor on all eight runs at seeds 712 to 719, with no run near the spill criterion.

[late spill scout](/docs/m2/late-spill-scout/report.py)
:   Holding the anti weight at its epoch-64 level to the end lowers spill and costs removal on every seed.

[ex-2.1.11](/docs/m2/ex-2.1.11/report.py)
:   The shape of the anti schedule matters: a flat anti hold or a flat peak loses grading.
"""
