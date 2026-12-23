# ruff: noqa: B018
# title: How the task gradient along e₁ changes over training

# An exploratory re-analysis, with no new training: the gradient each loss term sends along e₁ at every slice, on the
# kept checkpoints of the fixed confirmation (the recipe of record at seeds 712 to 719), beside the anchor schedules.

import json
import tempfile
from pathlib import Path
from typing import Any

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


# The same measurements on held-out contexts, one op at a time (64 whole contexts each), with their sign.
BY_OP = fetch_json(ex.BY_OP_REF)
OPS: list[str] = BY_OP["design"]["ops"]
D = OPS.index(ex.ANCHORED_OP)
OTHERS = [i for i in range(len(OPS)) if i != D]
POOLED = (1, 2, 3)  # the slices the anchor term pools over


def op_table(key: str) -> np.ndarray:
    """(seeds, epochs, ops, slices) of one measurement on the held-out contexts."""
    by = {(r["label"], r["epoch"]): r[key] for r in BY_OP["runs"]}
    return np.asarray([[by[(lab, e)] for e in EPOCHS] for lab in LABELS], float)


OP_NET, OP_SIZE, OP_IN, OP_ANTI = op_table("task_net"), op_table("task"), op_table("task_in"), op_table("anti")
# Per op batch: `difference`, and the mean over the other six ops.
NET_D, NET_O = OP_NET[:, :, D], OP_NET[:, :, OTHERS].mean(2)
ANTI_D, ANTI_O = OP_ANTI[:, :, D], OP_ANTI[:, :, OTHERS].mean(2)
IN_D = OP_IN[:, :, D] / OP_SIZE[:, :, D]
IN_O = OP_IN[:, :, OTHERS].sum(2) / OP_SIZE[:, :, OTHERS].sum(2)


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
# `task_out` is the inward part (its descent step moves |α| up); the experiment named it for the move away from zero.
IN_RANGE = (float((TASK_OUT / TASK)[:, 1:].min()), float((TASK_OUT / TASK)[:, 1:].max()))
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
PULL_FALL = med(PULL[:, at(64), 1:4] / PULL[:, at(352), 1:4])  # the unweighted anchor-term gradient, epoch 64 to 352
# The scheduled anti gradient along e₁ over the scheduled anchor gradient, at the slices the anchor term pools over.
ANTI_OVER_PULL = med(table("anti_sched")[:, at(16) :, 1:4] / (PULL * PULL_W)[:, at(16) :, 1:4])
TRAINED = slice(at(32), at(352) + 1)  # past the first jump, before the end anneal
# The share of runs and checkpoints in which the task moves states inward on balance, at slices 1 to 4.
NET_D_IN = float((NET_D[:, TRAINED, 1:] > 0).mean())
NET_O_IN = float((NET_O[:, TRAINED, 1:] > 0).mean())
# How large the net outward drift of the task on other ops is beside the anti gradient there, per slice.
# A ratio of the means over those checkpoints, so the late checkpoints, where the anti gradient is small, don't lead it.
OUT_OVER_ANTI = med(-NET_O[:, TRAINED].mean(1) / ANTI_O[:, TRAINED].mean(1))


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
NORM_INK = ("#6baed6", "#3f6f95")
ANTI_INK = ("#a6611a", "#dfc27d")
PULL_INK = ("#1b7837", "#a6dba0")
MUTE_INK = ("#7570b3", "#bcbddc")
D_INK = ("#b2182b", "#f4a582")
O_INK = ("#08306b", "#9ecae1")
XLIM = (-6, 406)


def runs(ax, x, y: np.ndarray, ink, marker: str, label: str, ls: str = "-"):
    """Each run as a hairline, the median over runs on top with markers at the measured epochs."""
    for row in y:
        ax.plot(x, row, color=light_dark(*ink), lw=0.4, alpha=0.45, ls=ls, zorder=2)
    (h,) = ax.plot(x, np.median(y, 0), color=light_dark(*ink), lw=1.3, ls=ls, marker=marker, ms=2.8, zorder=3, label=label)  # fmt: skip
    return h


def strips(axes, s: int, first: bool) -> None:
    """The schedules under the epoch axis of slice *s*: its anti weight and the anchor weight, both temperatures, and
    the learning rate.
    """
    a_w, a_t, a_lr = axes
    a_w.plot(T_EPOCH, T_ANTI_W[:, s], color=light_dark(*ANTI_INK), lw=1.1)
    if s in POOLED:
        a_w.plot(T_EPOCH, T_PULL_W, color=light_dark(*PULL_INK), lw=1.1, ls="--")
    a_w.set_ylim(0, 0.27)
    a_t.plot(T_EPOCH, T_TAU[:, 0], color=light_dark(*RULE), lw=1.0)
    a_t.plot(T_EPOCH, T_TAU[:, 1], color=light_dark(*RULE), lw=1.0, ls=":")
    a_t.set_yscale("log")
    a_lr.plot(T_EPOCH, T_LR, color=light_dark(*RULE), lw=1.0)
    a_lr.set_ylim(0, None)
    a_lr.set_xlabel("epoch", fontsize=6.5)
    if first:
        a_w.set_ylabel("weight", fontsize=6.5)
        a_t.set_ylabel("τ", fontsize=6.5)
        a_lr.set_ylabel("rate", fontsize=6.5)
    for ax in axes:
        ax.set_xlim(*XLIM)
        ax.tick_params(labelsize=5.5)
        ax.yaxis.get_offset_text().set_fontsize(5.5)


def draw_series(ax, d: dict, s: int):
    x = np.asarray(d["x"], float)
    y = np.asarray(d["y"], float)[..., s]
    if d.get("ref"):
        (h,) = ax.plot(x, y, color=light_dark(*d["ink"]), lw=0.9, ls=d.get("ls", "--"), zorder=1, label=d["label"])
        return h
    return runs(ax, x, y, d["ink"], d.get("marker", ""), d["label"], d.get("ls", "-"))


def style_panel(ax, r: dict) -> None:
    if r.get("zero"):
        ax.axhline(0, color=light_dark(*RULE), lw=0.5, zorder=0)
    scale = r.get("scale", "linear")
    if scale == "symlog":
        ax.set_yscale("symlog", linthresh=r["linthresh"], linscale=0.6)
    else:
        ax.set_yscale(scale)
    ax.set_ylim(*r["ylim"])
    ax.tick_params(labelsize=5.5)


@memo
def cols_draw(name: str, rows: list[dict], with_strips: bool, alt_text: str, caption: str) -> str:
    """One column per slice (the embedding on the left, slice 4 on the right), one row per panel in *rows*, each a dict
    of `series` (drawn as runs, or as a plain reference line), `ylabel`, `ylim` and `scale`; the schedules below each
    column when *with_strips*.
    """

    @themed(name=name, alt_text=alt_text, caption=caption)
    def _plot() -> plt.Figure:
        n_strips = 3 if with_strips else 0
        heights = [r.get("height", 1.0) for r in rows] + [0.32] * n_strips
        fig, axes = plt.subplots(
            len(heights), N_SLICES, figsize=(6.6, 1.75 * sum(heights) + 0.45), layout="constrained",
            sharex=True, sharey="row", height_ratios=heights, squeeze=False,
        )  # fmt: skip
        handles: dict[str, Any] = {}
        for i, r in enumerate(rows):
            for s in range(N_SLICES):
                ax = axes[i, s]
                for d in r["series"]:
                    h = draw_series(ax, d, s)
                    handles.setdefault(d["label"], h)
                style_panel(ax, r)
                if i == 0:
                    ax.set_title(f"slice {SLICE_NAMES[s]}", fontsize=7)
            axes[i, 0].set_ylabel(r["ylabel"], fontsize=6.5)
        if with_strips:
            for s in range(N_SLICES):
                strips(axes[len(rows) :, s], s, s == 0)
        else:
            for s in range(N_SLICES):
                axes[-1, s].set_xlabel("epoch", fontsize=6.5)
        axes[-1, 0].set_xlim(*XLIM)
        fig.legend(list(handles.values()), list(handles), loc="outside upper center", ncols=min(len(handles), 3), frameon=False, fontsize=6.5)  # fmt: skip
        return fig

    return _plot()


STRIP_KEY = """
Below each column: the anti weight at that slice (brown) and the anchor weight (green, dashed, on the slices it pools
over); τ_p (solid) and τ_ℓ (dotted) on a log scale; and the learning rate, from the stored trajectories.
"""


def task_figure() -> str:
    # The task gradient along e₁ if it followed the anti schedule at that slice: the weight, scaled to meet the median
    # at epoch 64.
    w64 = T_ANTI_W[np.searchsorted(T_EPOCH, 64)]
    follow = T_ANTI_W / w64 * med(TASK)[at(64)]
    rows = [
        {
            "series": [
                {"x": EPOCHS, "y": TASK_NORM, "ink": NORM_INK, "marker": "s", "label": "Σ|g|, the whole gradient"},
                {"x": EPOCHS, "y": TASK, "ink": TASK_INK, "marker": "o", "label": "Σ|g₁|, its part along e₁"},
                {
                    "x": T_EPOCH,
                    "y": follow,
                    "ink": ANTI_INK,
                    "ref": True,
                    "ls": ":",
                    "label": "Σ|g₁| if it followed the anti schedule",
                },  # fmt: skip
            ],
            "ylabel": "sum over a batch",
            "ylim": (0.03, 40),
            "scale": "log",
            "height": 1.3,
        },
        {
            "series": [
                {"x": EPOCHS, "y": E1_SHARE, "ink": TASK_INK, "marker": "o", "label": "Σ|g₁| / Σ|g|"},
                {
                    "x": EPOCHS,
                    "y": np.full_like(E1_SHARE[0], ISOTROPIC),
                    "ink": GHOST,
                    "ref": True,
                    "ls": "--",
                    "label": "a direction g does not single out",
                },  # fmt: skip
            ],
            "ylabel": "share along e₁",
            "ylim": (0, 0.16),
        },
    ]
    alt = """
        Five columns, one per slice from the embedding to slice 4, epoch 0 to 400, with the schedules underneath. Top
        row, log scale: the whole task gradient and its part along e₁ both rise about sixfold to tenfold between epoch 0
        and epoch 16, dip a little until about epoch 100, and climb to the end; a dotted line showing the anti schedule
        scaled to meet the e₁ part at epoch 64 instead falls from epoch 100 to 360. Second row: the e₁ part as a share of
        the whole stays between about 8% and 12% at slices 1 to 4, close to the 10% line for a direction the gradient
        does not single out, and a little lower at the embedding. The eight runs lie close together.
    """
    return cols_draw(
        "task-gradient-along-e1",
        rows,
        True,
        alt,
        f"""
        **The task gradient and its part along e₁, by slice.** Top: Σ|g| and Σ|g₁| on a log scale, summed over the
        positions of a training batch and averaged over 32 batches (the same batches at every checkpoint of a run);
        the dotted line is the anti weight at that slice, scaled to meet the median Σ|g₁| at epoch 64. Middle: the
        ratio of the two, with a dashed line at √(2/π)/√63 ≈ {ISOTROPIC:.2f}, the share each of the 63 tangent directions
        would get if g were spread evenly over them. Hairlines are the eight runs, the thick line their median, with
        markers at the checkpoints (epochs 0, 16, 32, 64, then every 32, and 400). {STRIP_KEY}
        """,
    )


def drift_figure() -> str:
    lin = 0.003
    rows = [
        {
            "series": [
                {"x": EPOCHS, "y": NET_D, "ink": D_INK, "marker": "o", "label": "task, net, on `difference`"},
                {
                    "x": EPOCHS,
                    "y": -ANTI_D,
                    "ink": D_INK,
                    "marker": "v",
                    "ls": ":",
                    "label": "anti term on `difference`",
                },  # fmt: skip
            ],
            "ylabel": "`diff`: Σ g₁, inward +",
            "ylim": (-0.3, 0.3),
            "scale": "symlog",
            "linthresh": lin,
            "zero": True,
            "height": 1.3,
        },
        {
            "series": [
                {"x": EPOCHS, "y": NET_O, "ink": O_INK, "marker": "o", "label": "task, net, on other ops"},
                {"x": EPOCHS, "y": -ANTI_O, "ink": O_INK, "marker": "v", "ls": ":", "label": "anti term on other ops"},
            ],
            "ylabel": "others: Σ g₁, inward +",
            "ylim": (-0.3, 0.3),
            "scale": "symlog",
            "linthresh": lin,
            "zero": True,
            "height": 1.3,
        },
        {
            "series": [
                {"x": EPOCHS, "y": IN_D, "ink": D_INK, "marker": "o", "label": "inward part of the task, `difference`"},
                {"x": EPOCHS, "y": IN_O, "ink": O_INK, "marker": "o", "label": "inward part of the task, other ops"},
                {"x": EPOCHS, "y": np.full_like(IN_D[0], 0.5), "ink": GHOST, "ref": True, "ls": "--", "label": "half"},
            ],
            "ylabel": "share of Σ|g₁|",
            "ylim": (0.4, 0.65),
        },
    ]
    alt = """
        Five columns, one per slice from the embedding to slice 4, epoch 0 to 400, three rows. Top row, on the
        `difference` contexts: the net task gradient is inward (above zero) at slices 1 to 3 from epoch 16 on, at a few
        hundredths, larger than the anti term, which is drawn below zero; at slice 4 it is inward at most checkpoints
        and dips below zero at three. Middle row, on the other ops: the net task
        gradient is outward (below zero) at slices 1 to 4 from epoch 32 on (but for one checkpoint at slice 4), at about
        a hundredth to a few hundredths,
        and larger than the anti term there, more so with depth. At the embedding both scatter about zero. Single runs
        swing widely between checkpoints. Bottom row: the inward part of the task
        gradient stays close to half on both, a little over half on `difference` at slices 1 to 3.
    """
    return cols_draw(
        "task-gradient-drift",
        rows,
        False,
        alt,
        f"""
        **Which way the task moves states along e₁, by op and slice.** On held-out contexts, 64 of one op per batch:
        Σ g₁ signed so that positive means the descent step moves states toward ±e₁ (inward), on a scale that is
        linear within ±{lin} and logarithmic beyond. Top: `difference`; middle: the mean over the other six ops. Solid:
        the task, net; dotted: the anti term at its scheduled weights, drawn below zero as if all of it moved states
        outward (the part a slice gets from the slices above was not signed). Bottom: the inward part of the task, as a share of Σ|g₁|. Hairlines are runs, the thick
        line their median.
        """,
    )


def share_figure() -> str:
    mute = np.full_like(TASK, MUTE) * TASK_OUT / TASK
    rows = [
        {
            "series": [
                {"x": EPOCHS, "y": ANTI_SHARE, "ink": ANTI_INK, "marker": "v", "label": "anti term, as scheduled"},
                {
                    "x": EPOCHS,
                    "y": FLAT_SHARE,
                    "ink": ANTI_INK,
                    "ls": ":",
                    "label": "anti term, at its epoch-0 weight throughout",
                },  # fmt: skip
                {"x": EPOCHS, "y": PULL_SHARE, "ink": PULL_INK, "marker": "^", "label": "anchor term, as scheduled"},
                {
                    "x": EPOCHS,
                    "y": med(mute),
                    "ink": MUTE_INK,
                    "ref": True,
                    "ls": "--",
                    "label": f"a flat directional mute at {MUTE}",
                },  # fmt: skip
            ],
            "ylabel": "share of Σ|g₁| of the task",
            "ylim": (1e-5, 1.0),
            "scale": "log",
            "height": 1.6,
        },
        {
            "series": [
                {
                    "x": EPOCHS,
                    "y": np.where(PULL_W > 0, table("anti_sched") / (PULL * PULL_W), np.nan),
                    "ink": ANTI_INK,
                    "marker": "v",
                    "label": "anti over anchor, both as scheduled",
                },  # fmt: skip
                {"x": EPOCHS, "y": np.ones_like(TASK[0]), "ink": GHOST, "ref": True, "ls": "--", "label": "equal"},
            ],
            "ylabel": "anti / anchor",
            "ylim": (0.1, 10),
            "scale": "log",
            "height": 0.8,
        },
    ]
    alt = """
        Five columns, one per slice from the embedding to slice 4, epoch 0 to 400, the share on a log scale, with the
        schedules underneath. The anti term's share starts between a tenth and a third depending on the slice, drops to
        about a percent or less by epoch 16, rises a little to epoch 32, and then declines to the end anneal at epoch
        360, more at the deeper slices, and drops again. At its epoch-0 weight it declines much less after epoch 64. The
        anchor term's share rises from zero with its warm-up and then declines too. A flat mute stays at a quarter of a
        percent throughout. A second row shows the anti term over the anchor term: it stays between about a half and one and a half from epoch 16 to the end at slices 1 to 3. Under the panels the anti weight eases from 0.25 to its hold at that slice, the anchor weight
        ramps to 0.1 by epoch 40, τ_p sharpens from 1 to 0.1 by epoch 40, τ_ℓ stays at 0.1, and the learning rate warms
        up and decays.
    """
    return cols_draw(
        "task-gradient-shares",
        rows,
        True,
        alt,
        f"""
        **The anchor and anti terms along e₁, as a share of the task, by slice.** Σ|g₁| of each term at its scheduled
        weight (for the anti term, its per-slice weights inside the term, as in training), divided by Σ|g₁| of the task
        at the same checkpoint. Dotted: the anti term at its epoch-0 weight on every slice, on the same states. Dashed:
        the share a directional mute at weight {MUTE} removes, held flat (the inward part of the task, times the weight).
        The anchor term acts on slices 1 to 3; its share at the embedding reaches it from above. Lower row: Σ|g₁| of the anti term over that of the anchor term, both at their scheduled weights, where the anchor weight is above zero. {STRIP_KEY}
        """,
    )


def alpha_figure() -> str:
    rows = [
        {
            "series": [
                {"x": T_EPOCH, "y": ALPHA_MAX_D, "ink": D_INK, "label": "`difference` probes, largest over positions"},
                {"x": T_EPOCH, "y": ALPHA_MAX_O, "ink": O_INK, "label": "other probes, largest over positions"},
                {
                    "x": EPOCHS,
                    "y": ALPHA_MAX_BATCH,
                    "ink": GHOST,
                    "marker": "o",
                    "label": "training batches, largest per line",
                },  # fmt: skip
                {
                    "x": EPOCHS,
                    "y": ALPHA_MEAN_BATCH,
                    "ink": GHOST,
                    "marker": "s",
                    "ls": ":",
                    "label": "training batches, mean over positions",
                },  # fmt: skip
            ],
            "ylabel": "|α|",
            "ylim": (0, 1),
            "height": 1.4,
        },
    ]
    return cols_draw(
        "task-gradient-alpha",
        rows,
        False,
        """
        Five columns, one per slice from the embedding to slice 4, epoch 0 to 400. On the difference probes the largest
        alignment over positions climbs within the first forty epochs to near one at slice 3, to over a half at slices
        2 and 4, and to about a quarter at slice 1, then keeps rising slowly; at the embedding it stays near zero. On the
        other ops' probes it stays near a fifth at slice 1 and lower deeper. On the training batches the largest alignment per line settles
        near a third at slices 2 and 3, and the mean over positions drops from about a tenth at epoch 0 to a few
        hundredths.
        """,
        """
        **The alignment with e₁, by slice.** Red and blue: the mean α over the probe contexts of `difference` and of
        the other ops at each position, and the largest absolute value of those over positions, recorded every four
        epochs during training. Grey, solid: the largest |α| over the positions of each line of the training batches,
        averaged over lines; one context's own spread lifts it above the probe means. Grey, dotted: the mean |α| over
        every position of the batches, which sets the size of the anti gradient. Hairlines are runs, the thick line
        their median.
        """,
    )


# %%

r"""
# How the task gradient along e₁ changes over training

/// tip |
<!-- lede -->
We asked whether the gradient the task sends along the anchor direction quietens over training. If so, the anchor schedule could be derived from that gradient during training. But it grows instead, and from epoch 16 on an anti term on a constant weight would stay at a roughly fixed size beside it; the recipe of record makes the anti term smaller beside it by easing the weight.
///

In the [mask-push experiment](#ref-mask-push), a directional mute held flat for the whole run kept other ops off e₁. (The mute scales down, on unlabeled contexts, the part of the task gradient that would move a state toward ±e₁.) The anchor, though, needs its anti term eased over training.

A todo offers one account of the difference. A mute scales a gradient the task already sends, so the mute's effect fades as that gradient fades; a loss term adds a gradient of its own, so on a flat weight it keeps full strength. If the task gradient along e₁ falls as the anti schedule does, the schedule may have been doing by hand what a weight tied to the task gradient would do on its own.

We check this on stored runs, with no new training. On the kept checkpoints of the [fixed confirmation](#ref-fixed-confirm), we take the gradient each loss term sends to the state at every slice, and compare the part along e₁ with the schedules of the anchor and anti terms.
"""

# %%

rf"""
## Observations

- [The task gradient along e₁ grows (E1)](#the-task-gradient-along-e1-grows-e1): it rises {word(float(JUMP.min()))} to {word(float(JUMP.max()))} over the first 16 epochs, dips a little, then climbs slowly to the end, whereas the anti schedule falls. The task gives e₁ about the share of its gradient that it gives any direction.
- [Which way the task moves states along e₁ (E2)](#which-way-the-task-moves-states-along-e1-e2): on balance, the task moves `difference` states inward (toward ±e₁) and the states of other ops outward, after the embedding. On other ops, that outward drift is larger than the anti gradient at slices 1 to 4 from epoch 32 on.
- [The anti share drops, then declines (E3)](#the-anti-share-drops-then-declines-e3): the anti gradient starts at a tenth to a third of the task gradient along e₁, depending on the slice, and drops to about a percent or less by epoch 16, as the task gradient grows and the states leave e₁. From there a constant anti weight would hold its share within about a factor of two, while the easing of the recipe makes the share fall gradually, a few times at the embedding and slice 1 and by an order of magnitude at slice 4.
- [How far the states lie along e₁ (E4)](#how-far-the-states-lie-along-e1-e4): the mean alignment of the states drops two to three times over the first 64 epochs and then holds, while the anchor term holds `difference` close to e₁ at slices 2 to 4. So once the anchor has formed, the anti term has only weakly aligned states of other ops left to act on.

## Scope and method

This is an exploratory re-analysis, with no preregistration and no gate. It reads the recipe of record (`τ_ℓ fixed`) at the eight seeds of the fixed confirmation (712 to 719). Each run kept checkpoints at epochs 16, 32, 64, and every 32 epochs after (evenly spaced from 64 on), and its end checkpoint at epoch 400; the untrained model of each seed (epoch 0) is rebuilt from its seed. That gives fifteen checkpoints per run. The kept checkpoints hold the weights only, so the optimizer state along training is not available.

We measure on two sets of contexts. The first is 32 training batches per checkpoint, drawn the way training draws them, labels included; every checkpoint of a run gets the same draws, so a change along training is a change in the model and not in the batch. These batches mix the ops, and the anchor term acts on the labeled `difference` contexts among them (one in fifty). The second is held-out contexts, 64 of each op, as one batch per op, so that `difference` and the other ops can be compared. Both kinds of `difference` context pass through the same model, whose geometry the anchor and anti terms have shaped, and the model sees no label at its input. So the task gradient on labeled and unlabeled `difference` contexts should differ little, apart from anything the model kept of the particular contexts that were labeled in training, and the held-out set needs no labels.

For each loss term we take the gradient with respect to the state at every slice: the full gradient arriving there, through every block above it. The states live on a sphere, so we keep only the part of the gradient tangent to it (the part that moves a state along the sphere rather than off it). The anchor term is taken at weight 1, and its schedule is applied afterwards. The anti term is taken twice:
(a) with its per-slice weights at that epoch inside the term, as training applies them, so the gradient a slice gets from the slices above has their weights; and
(b) at weight 1, for the comparison at a constant weight.

The runs agree closely on the sizes: in the figures of E1, E3, and E4 the eight hairlines lie in a narrow band, so we describe the median and say where a run stands apart. The net drift of E2 is a small difference of two large sums, and there single runs scatter widely about the median.

The optimizer (AdamW) rescales each parameter by the size of its own recent gradients. So the absolute size of a gradient says little about the step it causes; the share of one term in the sum does, because the terms are added before the optimizer sees them. That is why E3 compares shares.

## Definitions and measurements

The terms
:   The *task* is the cross-entropy of next-token prediction. The *anchor term* pulls the pooled states of labeled `difference` contexts toward e₁, over slices 1 to 3. The *anti term* is the mean of α² over the states of every context at every slice, so its descent step moves each state toward zero along e₁. Each term has a weight on a schedule over training.

α and inward
:   α is the alignment of a state with e₁ (its cosine). We call a move *inward* when it raises |α|, so that the state moves toward ±e₁, into the subspace reserved for the concept, and *outward* when it lowers |α|.

g and g₁
:   g is the tangent gradient of a term with respect to the state at one position and slice, and g₁ = g·e₁ its part along e₁. A descent step moves the state by −g, so it moves the state inward along e₁ when −g₁ has the sign of α.

Σ|g₁| and Σ|g|
:   The size of g₁, or of the whole g, summed over the positions of a batch and averaged over batches. The task loss is a mean over positions, so the sum is the gradient the batch as a whole sends.

Share along e₁
:   Σ|g₁| / Σ|g| for the task. If g were spread evenly over the {WIDTH - 1} directions tangent to the sphere, each would get about √(2/π)/√{WIDTH - 1} ≈ {ISOTROPIC:.2f} of it, worked out from that assumption rather than measured.

Net drift
:   Σ g₁ with the sign of each term chosen so that positive means inward: the move along e₁ that a descent step makes on balance.

Inward part
:   The part of Σ|g₁| from positions where the descent step moves the state inward. A directional mute reduces this part.

Share of the task
:   Σ|g₁| of the anchor or anti term, at its scheduled weight, divided by Σ|g₁| of the task at the same slice and checkpoint. Both are sums of sizes, so a share says how large one gradient is beside the other, not how they add: the task moves states inward and outward in nearly equal amounts (E2), while the anti term moves each state outward at its own slice. The part of the anti gradient that reaches a state from the slices above has no fixed sign along e₁, and we did not sign it, so Σ|g₁| is the most the anti term can move states outward.

Largest |α| over positions
:   The largest absolute α over the positions of a context. E4 shows it on the probe contexts, averaged per position first, and on the lines of the training batches.
"""

# %%

rf"""
## The task gradient along e₁ grows (E1)

If the task gradient along e₁ quietened as the anti schedule does, Σ|g₁| would fall with the dotted line in the figure: the anti weight at that slice, scaled to meet the measured curve at epoch 64. It grows instead, at every slice. The figure shows Σ|g₁| and the whole Σ|g| on a log scale, and their ratio below.

{task_figure()}

At every slice Σ|g₁| jumps {word(float(JUMP.min()))} to {word(float(JUMP.max()))} between the untrained model and epoch 16, presumably as the model starts to fit and its predictions sharpen.

It then dips a little, to its lowest between epochs {min(LOW_EPOCH)} and {max(LOW_EPOCH)} depending on the slice, and climbs steadily to the end: from epoch 128 to 400 it rises by another {word(float(LATE_RISE.min()))} to {word(float(LATE_RISE.max()))}. The whole gradient follows the same shape.

The task gives e₁ about the share it gives any other direction. At slices 1 to 4, e₁ gets {pct(E1_SHARE_RANGE[0])} to {pct(E1_SHARE_RANGE[1])} of the whole gradient, against {pct(ISOTROPIC)} if it were spread evenly. At the embedding it gets a little less (down to {pct(E1_SHARE_EMB_LOW)}).

So the first half of the account fails for this recipe: a mute that scales the task gradient would act harder late. The mask-push runs differ from the recipe of record in more than their labels (one context in two, against one in fifty here): they route the gradient through a mask and have no anchor or anti terms, so their task gradient may move differently.
"""

# %%

rf"""
## Which way the task moves states along e₁ (E2)

On the training batches the inward part is close to half of Σ|g₁| at every slice and checkpoint after the first ({pct(IN_RANGE[0])} to {pct(IN_RANGE[1])}), so the net drift is small beside the size. But those batches mix the ops, and the anti term is there to counter a drift of the other ops toward e₁. So we split the held-out contexts by op and keep the sign.

{drift_figure()}

<!-- REVIEW: narrowed three things in this section. (1) "inward at slices 1 to 4" on `difference` is weaker at slice 4 (inward in 61% of runs and checkpoints, against 92% at slice 1; the median is below zero at epochs 64, 96, and 352). (2) The other-ops series is a mean over six op batches, so it is steadier than the single `difference` batch; on one op alone the net drift is inward in 22% to 53%. (3) The ratio to the anti gradient grows with depth because the anti gradient shrinks (its weights ease, most at the deep slices), while the outward drift is about the same size at every slice; the mean of the per-checkpoint ratio (7.6× at slice 3) is led by the late checkpoints, and the ratio of time-means there is about 3×. Verify: `(OP_NET[:, TRAINED] > 0).mean((0, 1))`, `med(NET_O)`, `med(ANTI_O)`. -->
On balance the task moves `difference` states inward and the states of other ops outward, at slices 1 to 4. The net drift on `difference` is inward in {pct(NET_D_IN)} of the runs and checkpoints from epoch 32 to 352 at those slices, most reliably at slices 1 and 2 and least at slice 4; on the other ops it is inward in only {pct(NET_O_IN)}. Single runs swing widely from one checkpoint to the next, since the net drift is a few percent of Σ|g₁| and each op has only 64 contexts, but the median is steady. The series for the other ops is a mean over six such batches, which steadies it: on any one of those ops the outward drift is less regular. Averaged over those checkpoints, the mean over the six is outward in every run at slices 1 to 4. At the embedding the net drift scatters about zero. At epoch 16 the other ops still drift inward at slices 1 and 2 in most runs.

On other ops the outward drift of the task is larger than the anti gradient, more so with depth and late in training: about {word(float(OUT_OVER_ANTI[1]))} at slice 1 and {word(float(OUT_OVER_ANTI[3]))} at slice 3, comparing their means over epochs 32 to 352. The outward drift is about the same size at every slice, so the ratio grows because the anti gradient shrinks as its weights ease. So at the states of other ops, the task already moves them off e₁, and the anti term adds a little to that. The inward part on `difference` is a little over half, and on other ops a little under, which is where the net drift comes from.

So the drift the anti term counters does not show in the net state gradient of the other ops from epoch 32 on. The net sums over every position of a context, and nearly half of Σ|g₁| on other ops is inward, so an inward drift at a few positions (the ones a spill measurement would pick up) could hide in it. The anti term may also do most of its work before epoch 32 (E4), where we have two checkpoints.

There is a further possible account. The anchor term and the task, on `difference` contexts, change weights that every op shares (the embedding table, the attention and MLP weights), and the states of other ops move with those weights. A state gradient sees only the change a term asks of the state, so it would miss this; a measurement at the parameters would show it. If this account holds, the signal to tie a weight to would be the inward drift on `difference`, or the gradient at the shared weights that write e₁, rather than the task gradient on the other ops.
"""

# %%

rf"""
## The anti share drops, then declines (E3)

If the anti schedule stood in for a weight tied to the task gradient, the share of the anti term would hold roughly steady over training. The figure shows the share of each term at each slice, with the schedules underneath each column. The dotted line is the anti gradient on the same states with the weight held at its epoch-0 value (0.25 at every slice); the dashed line is the share a flat mute removes.

{share_figure()}

<!-- REVIEW: the scheduled anti series was first computed by weighting the gradient at each slice by that slice's weight after the backward pass; training puts the weights inside the term, so the gradient arriving from deeper slices has their lower weights. Re-measured with the weights inside (`anti_sched`); the falls after epoch 64 grew. Verify: `gradients_one`, `anti_subspace_term(..., slice_w=)`. -->
<!-- REVIEW: was "falls throughout" and "starts near a quarter of the task push at the embedding". The median share at epoch 0 is 36% at the embedding and 9% at slice 4, and it rises between epochs 16 and 32 at every slice before it falls again. Verify: `med(ANTI_SHARE)` at the first four checkpoints. -->
The share falls in two stages. The first is a sharp drop before the schedule does anything: the share starts at {pct(float(ANTI_START[0]))} of the task at the embedding and less with depth ({pct(float(ANTI_START[-1]))} at slice 4), and by epoch 16 it is {word(float(COLLAPSE.min()))} to {word(float(COLLAPSE.max()))} lower, about a percent or less.

Over that stretch the anti weight has barely moved. Two things lower the share: the task gradient along e₁ grows several times (E1), and the states leave e₁, which shrinks the anti gradient (E4). The untrained model is a random start, and we have no checkpoint between it and epoch 16, so this drop says little about the trained model.

<!-- REVIEW: the claims review asked to narrow "on a flat weight the anti term loses its share": on the re-weighted series, nearly all of the loss is the drop from the untrained model to epoch 16. Verify: `FLAT_HOLD`. -->
From epoch 16 on, an anti term at its epoch-0 weight would hold its share to within about a factor of two: from epoch 16 to 352 its share changes by {word(float(FLAT_HOLD.min()))} to {word(float(FLAT_HOLD.max()))}, depending on the slice. After epoch 64 the anti gradient at that weight barely changes ({word(float(ANTI_FLAT_LATE.min()))} to {word(float(ANTI_FLAT_LATE.max()))}, by slice), while the task gradient grows by {word(float(TASK_LATE.min()))} to {word(float(TASK_LATE.max()))}.

<!-- REVIEW: three corrections in the paragraphs below. The drop after the end anneal was "at the embedding most of all"; it is 10.3× to 10.5× at every slice, the fall of the weights. "Nothing reads slice 4 ... so its weight bears little on the anchor" is lowered to "may bear less": the anti term at slice 4 sends gradient to the states below it (the weights sit inside the term), and no measurement here separates that. "The anti share at its epoch-0 weight tracks the anchor share closely at slices 1 and 2" is replaced: that series ends 1.6× to 1.8× above the anchor share, while the scheduled share stays within 0.5× to 1.3× of it at slices 1 to 3. Verify: `med(ANTI_SHARE[:, at(352)] / ANTI_SHARE[:, at(400)])`, `med(ANTI_SHARE / PULL_SHARE)`, `med(FLAT_SHARE / PULL_SHARE)`. -->
The second stage is the gradual decline of the scheduled share. From epoch 64 to 352 (the last checkpoint before the end anneal), it falls by {word(float(ANTI_FALL[0]))} at the embedding, {word(float(ANTI_FALL[3]))} at slice 3, and {word(float(ANTI_FALL[4]))} at slice 4, while at the epoch-0 weight it would fall by about {word(float(np.median(FLAT_FALL)))} (the median over slices). So the easing adds most of this decline at the deep slices, whose holds are lowest; at the embedding and slice 1 it adds less. The share at the embedding falls more than its own weight does, because most of the anti gradient there arrives from the slices above. Slice 4 departs furthest from a fixed share, but the anchor term acts on slices 1 to 3 and not on slice 4, so the weight at slice 4 may bear less on the anchor, though the anti gradient at slice 4 also reaches the slices below it; slice 3 is less clear.

After the end anneal at epoch 360 every share drops again, by about ten times at every slice, as the weights do. The learning rate is near zero by then, so these last checkpoints change the model little.

The share of the anchor term also declines after its warm-up, though its weight is constant. Its gradient on the `difference` states shrinks as they align with e₁ ({word(float(PULL_FALL.min()))} to {word(float(PULL_FALL.max()))} from epoch 64 to 352 at slices 1 to 3), which fits a pull toward a point on the sphere weakening as the state nears it, and the task gradient grows beside it. The scheduled anti term falls with it. At slices 1 to 3, the anti gradient along e₁ stays close to the anchor gradient along e₁ from epoch 16 to the end ({word(float(ANTI_OVER_PULL.min()))} to {word(float(ANTI_OVER_PULL.max()))} of it, over slices and checkpoints), as the lower row of the figure shows. So the hand-designed schedule keeps the two in rough balance, though nothing in it was set to do so; these runs can't tell whether the recipe works because of that balance.

These re-weighted series keep the states of the scheduled runs. A run trained on a constant weight would have other states: the late spill scout found that holding the anti weight at its epoch-64 level to the end lowers spill and removal, so the states of such a run would lie differently along e₁. A weight tied to the task gradient would also feed back on the states it is measured on, and these stored runs can't show how that loop would settle.

A flat mute removes a fixed fraction of the inward part, which stays at half of Σ|g₁|, so the share of the mute is fixed by how it is built. The faint mute of the mask-push experiment compounds over slices on the backward pass, so the dashed line is its share at one slice.
"""

# %%

rf"""
## How far the states lie along e₁ (E4)

For a state weakly aligned with e₁, the anti gradient is in proportion to its alignment, so the anti gradient follows the mean alignment of all the states.[^alpha-push] The figure shows that mean on the training batches, with the largest alignment over positions for the anchored op and for the other ops.

[^alpha-push]: On the sphere: strictly, the anti gradient along e₁ is proportional to α(1 − α²), so a state near e₁ gets almost none.

{alpha_figure()}

The mean alignment over all positions drops {word(float(ALPHA_DROP[1:].min()))} to {word(float(ALPHA_DROP[1:].max()))} at slices 1 to 4 between the untrained model and epoch 64, and then barely moves. Most states belong to other ops, and their largest alignment stays low throughout. On the `difference` probes the largest alignment climbs within the first forty epochs, to near one at slice 3 and over a half at slices 2 and 4, as the anchor term places the op, and keeps rising slowly after.

So once the anchor has formed, the anti term has little to act on: the states of other ops are only weakly aligned, and at the slices where the anchored op lies close to e₁ the term barely moves it.

No run here drops the anti term, so we can't tell whether the states would leave e₁ without it. Since the anti term reduces the mean alignment, the early drop in alignment may be the term doing its work at full weight.
"""

# %%

r"""
## Discussion

The two halves of the todo account come out differently. The first, that the task gradient quietens, fails here. The second, that a loss term on a constant weight keeps acting at the same strength, holds in absolute terms after epoch 64, when the anti gradient at a constant weight barely changes.

In shares the picture turns over, because the task gradient grows: from epoch 16 on, a constant anti weight keeps a roughly fixed share, as a flat mute always does.

So a weight that holds the anti term at a fixed share of the task gradient would behave, from epoch 16 on, much like a constant anti weight. It would not reproduce the easing of the recipe, which lowers the share a few times at the shallow slices and by an order of magnitude at the deepest.

Earlier work speaks to a constant anti weight. On the current recipe, a weight of 0.17 at every slice and epoch did about as well as the recipe, though higher weights cost removal on some seeds (the flat-anti experiment). Holding the weight at its epoch-64 level to the end lowers removal (the late spill scout), and on an older recipe a flat anti weight lost grading (ex-2.1.11). So a fixed share may work in a narrow band of levels.

<!-- REVIEW: "likely acts through the shared weights" lowered to "may": E2 measures only the net over all positions on held-out contexts, from epoch 32 on, and no measurement here is taken at the parameters. Verify: a per-role split of `task_net`, or a parameter gradient, would let this firm up. -->
The task gradient on the states of other ops moves them outward on balance, more strongly than the anti term does (E2). So whatever draws other ops toward e₁ may act through the shared weights, out of sight of a state gradient, or at a few positions that the sum over a context hides. A signal for a self-tuning weight may then be found at the parameters that write e₁, or in the inward drift on `difference`, rather than in the size of the task gradient.

The mute and the anti term also differ in what they act on. The mute scales the task gradient, so it acts wherever the task does, including on states far from e₁; the anti term acts in proportion to the alignment a state already has with e₁. Held flat, the two therefore follow different curves for reasons that have little to do with schedules, which may be why one works flat and the other does not. The anti term is the mean of α², so its gradient fades as α does; a lower power would act more strongly on weakly aligned states.

We measured gradients at the states, not at the parameters, and on one recipe, and the optimizer rescales each parameter on its own, which loosens the link between a gradient and the step it causes. That fits the late spill scout finding that the anti weight changes spill late, when its share is well under a percent.
"""

# %%

r"""
## References

<a id="ref-mask-push"></a>[mask-push](/docs/m2/mask-push/report.py)
:   A directional mute of the task gradient on unlabeled contexts, at a faint flat weight for the whole run, keeps spill within the criterion on all four runs, while lowering removal a little.

<a id="ref-fixed-confirm"></a>[fixed confirmation](/docs/m2/fixed-confirm/report.py)
:   The recipe of record (`τ_ℓ fixed`) keeps the anchor on all eight runs at seeds 712 to 719, with no run near the spill criterion.

[flat-anti](/docs/m2/flat-anti/report.py)
:   On the current recipe, an anti weight of 0.17 at every slice and every epoch met the bar for doing about as well as the recipe at eight seeds; a higher one cost removal on some seeds.

[late spill scout](/docs/m2/late-spill-scout/report.py)
:   Holding the anti weight at its epoch-64 level to the end lowers spill and removal on every seed.

[ex-2.1.11](/docs/m2/ex-2.1.11/report.py)
:   The shape of the anti schedule matters: a flat anti hold or a flat peak loses grading.
"""
