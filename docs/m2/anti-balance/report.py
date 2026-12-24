# ruff: noqa: B018
# title: The anti and anchor gradients on the flat-anti runs

# An exploratory re-analysis, with no new training: the balance of the anti gradient against the anchor gradient along
# e₁, at the states and at the weights, on the kept checkpoints of the flat-anti runs (eight anti weights at seeds 720
# to 727), beside the outcomes of those runs.

import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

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


STATE, PARAMS, BY_OP = fetch_json(ex.STATE_REF), fetch_json(ex.PARAMS_REF), fetch_json(ex.BY_OP_REF)
DESIGN = STATE["design"]
SEEDS: list[int] = DESIGN["seeds"]
EPOCHS: list[int] = DESIGN["epochs"]
OPS: list[str] = DESIGN["ops"]
D = OPS.index(ex.ANCHORED_OP)
OTHERS = [o for o in range(len(OPS)) if o != D]
POOLED = slice(1, 4)  # slices 1 to 3, where the anchor term pools

# In the order the flat-anti report shows them: the annealed conditions, then the constant weights from low to high.
CONDITIONS = ["recipe", "flat-0.115", "from-0.17", "flat-0.2", "level-0.115", "level-0.14", "level-0.17", "level-0.2"]
assert sorted(CONDITIONS) == sorted(DESIGN["conditions"])
LEVELS = {"level-0.115": 0.115, "level-0.14": 0.14, "level-0.17": 0.17, "level-0.2": 0.2}
SHOWN = {c: c.replace("-", " ") for c in CONDITIONS}
COND = {c.name: c for c in ex.CONDITIONS}
HELD = slice(EPOCHS.index(64), EPOCHS.index(352) + 1)  # epochs 64 to 352: the anchor has formed, before the end anneal


def table(body: dict, f) -> dict[str, np.ndarray]:
    """(seeds, epochs) of *f* of each stored row, by condition."""
    by = {(r["kind"], r["model_seed"], r["epoch"]): f(r) for r in body["runs"]}
    return {c: np.asarray([[by[(c, s, e)] for e in EPOCHS] for s in SEEDS], float) for c in CONDITIONS}


# --- At the states: Σ|g₁| summed over slices 1 to 3 ------------------------------------------------------------

ANCHOR = table(STATE, lambda r: r["pull_w"] * sum(r["pull"][POOLED]))  # at its scheduled weight
ANTI_1 = table(STATE, lambda r: sum(r["anti"][POOLED]))  # at weight 1 on every slice
ANTI_S = table(STATE, lambda r: sum(r["anti_sched"][POOLED]))  # at its scheduled weights
with np.errstate(divide="ignore", invalid="ignore"):
    RATIO = {c: ANTI_S[c] / ANCHOR[c] for c in CONDITIONS}  # anti over anchor; none before the anchor ramps in
    W_BAL = {c: ANCHOR[c] / ANTI_1[c] for c in CONDITIONS}  # the weight on every slice that would give a ratio of 1
ALPHA_ABS = table(STATE, lambda r: np.mean(r["alpha_abs"][POOLED]))
# The share of the anti gradient on the held-out `difference` contexts, beside the six other ops.
ANTI_D = table(BY_OP, lambda r: sum(r["anti"][D][POOLED]))
ANTI_O = table(BY_OP, lambda r: sum(sum(r["anti"][o][POOLED]) for o in OTHERS))
ANTI_ON_D = {c: ANTI_D[c] / (ANTI_D[c] + ANTI_O[c]) for c in CONDITIONS}


# --- At the weights --------------------------------------------------------------------------------------------

TERMS = DESIGN["terms"]
T, A, U, S_ = (TERMS.index(k) for k in ("task", "pull", "anti", "anti_sched"))


def balance(key: str, i: int):
    """−⟨∇anti, ∇(task + anchor)⟩ / ‖∇anti‖² over every weight, with the anti gradient *i* (`U` at weight 1 on every
    slice, so the result is a weight; `S_` at its scheduled weights, so the result scales the schedule).
    """

    def f(r: dict) -> float:
        g = np.sum([np.asarray(r[key][grp]) for grp in ex.GROUPS], axis=0)
        return -(g[i, T] + r["pull_w"] * g[i, A]) / g[i, i]

    return f


LAMBDA = table(PARAMS, balance("gram_p", U))  # with the AdamW stand-in scaling
KAPPA = table(PARAMS, balance("gram_p", S_))
LAMBDA_RAW = table(PARAMS, balance("gram", U))
KAPPA_RAW = table(PARAMS, balance("gram", S_))


def whole_over_anti(r: dict) -> float:
    """The length of the whole gradient at the scheduled weights over the length of the scheduled anti gradient, both
    under the AdamW stand-in scaling.
    """
    g = np.sum([np.asarray(r["gram_p"][grp]) for grp in ex.GROUPS], axis=0)
    v = np.zeros(len(TERMS))
    v[[T, A, S_]] = 1.0, r["pull_w"], 1.0
    return float(np.sqrt((v @ g @ v) / g[S_, S_]))


WHOLE_OVER_ANTI = table(PARAMS, whole_over_anti)


# --- The outcomes of the flat-anti runs ------------------------------------------------------------------------

_AX = {r["label"]: r for r in fetch_json(ex.fa.AXES_REF)["runs"]}
CRITERION = 0.02  # the spill criterion of the D2.2 design


def outcome(c: str, s: int) -> tuple[float, float]:
    """Removal and spill at the end of a run, scored as the flat-anti report scores them (the e₁ edit less the median
    over the other 63 axes of the run).
    """
    r = _AX[ex.fa.label_of(COND[c], s)]
    drop = np.asarray(r["drop"])
    net = drop[0] - np.median(drop[1:], axis=0)  # (doses, ops)
    return float(net[-1, D] / (r["clean"][D] - r["null"][D])), float(net[:, OTHERS].max())


REMOVAL = {c: np.array([outcome(c, s)[0] for s in SEEDS]) for c in CONDITIONS}
SPILL = {c: np.array([outcome(c, s)[1] for s in SEEDS]) for c in CONDITIONS}


# --- Values the prose quotes -----------------------------------------------------------------------------------


def held(x: dict[str, np.ndarray], c: str) -> np.ndarray:
    """The mean over epochs 64 to 352, per run."""
    return x[c][:, HELD].mean(1)


def word(x: float) -> str:
    return f"{x:.1f}×" if x < 10 else f"{x:.0f}×"


RATIO_MED = {c: float(np.median(held(RATIO, c))) for c in CONDITIONS}
RATIO_SPAN = (min(RATIO_MED.values()), max(RATIO_MED.values()))
RATIO_RUNS = np.concatenate([held(RATIO, c) for c in CONDITIONS])
W = np.concatenate([[w] * len(SEEDS) for w in LEVELS.values()])


def fit(x: dict[str, np.ndarray]):
    """A line through the balance weight of each run at a constant weight, against that weight."""
    return stats.linregress(W, np.concatenate([held(x, c) for c in LEVELS]))


FIT_STATE, FIT_PARAMS = fit(W_BAL), fit(LAMBDA)


def fixed_point(setpoint: float) -> float:
    """Where a controller that held the ratio at *setpoint* would settle: w = setpoint × balance weight(w)."""
    return setpoint * FIT_STATE.intercept / (1 - setpoint * FIT_STATE.slope)


FIXED_STATE = fixed_point(1.0)


def fixed_point_range(n: int = 10_000) -> tuple[float, float]:
    """The 2.5th and 97.5th percentiles of the fixed point, resampling the runs within each weight. A resample whose
    slope reaches one has no fixed point, and counts as infinite.
    """
    rng = np.random.default_rng(0)
    y = np.stack([held(W_BAL, c) for c in LEVELS])  # (weights, runs)
    w = np.asarray(list(LEVELS.values()))[:, None]
    ys = np.stack([rng.choice(row, (n, len(row))) for row in y], 1)  # (n, weights, runs)
    my = ys.mean((1, 2))
    slope = ((w - w.mean()) * (ys - my[:, None, None])).sum((1, 2)) / (ys.shape[2] * ((w - w.mean()) ** 2).sum())
    cut = my - slope * w.mean()
    at = np.where(slope < 1, cut / np.where(slope < 1, 1 - slope, 1.0), np.inf)
    lo, hi = np.percentile(at, [2.5, 97.5])
    return float(lo), float(hi)


FIXED_RANGE = fixed_point_range()
W_BAL_MED = {c: float(np.median(held(W_BAL, c))) for c in LEVELS}
LAMBDA_MED = {c: float(np.median(held(LAMBDA, c))) for c in LEVELS}
KAPPA_MED = {c: float(np.median(held(KAPPA, c))) for c in CONDITIONS}
KAPPA_RAW_MED = {c: float(np.median(held(KAPPA_RAW, c))) for c in CONDITIONS}
WHOLE_MED = {c: float(np.median(held(WHOLE_OVER_ANTI, c))) for c in CONDITIONS}
W_BAL_SPREAD = float(np.mean([np.ptp(held(W_BAL, c)) for c in LEVELS]))


def gmean(x: np.ndarray) -> float:
    return float(np.exp(np.log(x).mean()))


# REVIEW: these three were quotients of medians over runs (1.3×, 1.2×, and 1.3×), which don't compose: 1.74 / (1.27 ×
# 1.17) is 1.17, not the 1.28 quoted for the ratio. Geometric means over runs compose (the ratio of a run is
# its weight × anti at weight 1 / anchor), and give 1.2×, 1.2×, and 1.2×. Verify: 0.2 / 0.115 / (ANCHOR_UP *
# ANTI_DOWN) equals RATIO_UP to rounding.
ANCHOR_UP = gmean(held(ANCHOR, "level-0.2")) / gmean(held(ANCHOR, "level-0.115"))
ANTI_DOWN = gmean(held(ANTI_1, "level-0.115")) / gmean(held(ANTI_1, "level-0.2"))
RATIO_UP = gmean(held(RATIO, "level-0.2")) / gmean(held(RATIO, "level-0.115"))
assert abs(0.2 / 0.115 / (ANCHOR_UP * ANTI_DOWN) - RATIO_UP) < 0.02
_SHOWN_EPOCHS = slice(1, EPOCHS.index(352) + 1)
_LOW, _HIGH = (np.median(RATIO[c], 0)[_SHOWN_EPOCHS] for c in ("level-0.115", "level-0.2"))
ABOVE_EPOCHS = (int((_HIGH > _LOW).sum()), len(_LOW))  # checkpoints where the median at 0.2 is over the one at 0.115
ABOVE_SEEDS = int((held(RATIO, "level-0.2") > held(RATIO, "level-0.115")).sum())
# Labeled positions per batch, by seed: under one context of 24 tokens means many batches hold no labeled context.
_PULLED = sorted({r["n_pulled"] for r in STATE["runs"]})
N_PULLED = (min(_PULLED), max(_PULLED))
CONTEXT_TOKENS = 24
ON_D = float(np.median(np.concatenate([held(ANTI_ON_D, c) for c in CONDITIONS])))
HIGH = ("flat-0.2", "level-0.2")
REST = [c for c in CONDITIONS if c not in HIGH]


def rank_corr(conds) -> tuple[float, float]:
    """Spearman correlation of the ratio with removal over the runs of *conds*, each centred on its condition."""
    x = np.concatenate([held(RATIO, c) - np.median(held(RATIO, c)) for c in conds])
    r = stats.spearmanr(x, np.concatenate([REMOVAL[c] for c in conds]))
    return float(r.statistic), float(r.pvalue)


CORR_HIGH, CORR_REST = rank_corr(HIGH), rank_corr(REST)
LOW_RUNS = [(c, s) for c in HIGH for i, s in enumerate(SEEDS) if REMOVAL[c][i] < 0.75]
LOW_RATIO = float(np.median([held(RATIO, c)[SEEDS.index(s)] for c, s in LOW_RUNS]))
OTHER_RATIO = float(np.median([held(RATIO, c)[i] for c in HIGH for i, s in enumerate(SEEDS) if (c, s) not in LOW_RUNS]))  # fmt: skip
OVER = [(c, s) for c in CONDITIONS for i, s in enumerate(SEEDS) if SPILL[c][i] > CRITERION]
assert len(OVER) == 3, "the prose says three runs"
OVER_PCTL = [float(stats.percentileofscore(held(RATIO, c), held(RATIO, c)[SEEDS.index(s)])) for c, s in OVER]
# How widely λ* scatters between runs at the same constant weight, with and without the AdamW stand-in.
SPREAD_RAW = float(np.mean([np.std(held(LAMBDA_RAW, c)) for c in LEVELS]))
SPREAD_SCALED = float(np.mean([np.std(held(LAMBDA, c)) for c in LEVELS]))
LATE_LOW = {c: float(np.median(RATIO[c][:, EPOCHS.index(352)])) for c in ("recipe", "flat-0.115")}


def num(v: float, spec: str = ".2f") -> str:
    """A number with a typographic minus."""
    return f"{v:{spec}}".replace("-", "−")


def ordinal_list(xs: list[float]) -> str:
    words = [f"{x:.0f}th" for x in xs]
    return ", ".join(words[:-1]) + f" and {words[-1]}" if len(words) > 1 else words[0]


# --- Figure ----------------------------------------------------------------------------------------------------

RULE = ("#555", "#bbb")
GHOST = ("#999", "#777")
# Constant weights in a light-to-dark blue ramp, annealed conditions in browns, dashed.
INK = {
    "recipe": ("#222", "#eee"),
    "flat-0.115": ("#dfc27d", "#8c6d31"),
    "from-0.17": ("#bf812d", "#bf812d"),
    "flat-0.2": ("#8c510a", "#dfc27d"),
    "level-0.115": ("#9ecae1", "#2b5a7a"),
    "level-0.14": ("#6baed6", "#3f7fb0"),
    "level-0.17": ("#3182bd", "#6baed6"),
    "level-0.2": ("#08519c", "#9ecae1"),
}
MARK = {"level-0.115": "o", "level-0.14": "s", "level-0.17": "^", "level-0.2": "D"}


@memo
def balance_draw(alt_text: str, caption: str) -> str:
    @themed(name="anti-balance", alt_text=alt_text, caption=caption)
    def _plot() -> plt.Figure:
        fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6), layout="constrained", width_ratios=(1.6, 1))
        shown = slice(1, EPOCHS.index(352) + 1)  # from epoch 16 to the last checkpoint before the end anneal
        x = np.asarray(EPOCHS, float)[shown]
        for row, (series, ylab) in enumerate(((RATIO, "anti / anchor"), (KAPPA, "κ*"))):
            ax = axes[row, 0]
            ax.axhline(1, color=light_dark(*RULE), lw=0.6, zorder=0)
            ax.axhline(0, color=light_dark(*GHOST), lw=0.4, zorder=0)
            for c in CONDITIONS:
                y = np.median(series[c], 0)[shown]
                ls = "-" if c in LEVELS or c == "recipe" else "--"
                ax.plot(x, y, color=light_dark(*INK[c]), lw=1.1, ls=ls, marker=MARK.get(c, ""), ms=2.5,
                        label=SHOWN[c])  # fmt: skip
            ax.set_ylim(0, 2) if row == 0 else ax.set_ylim(-1, 3)
            ax.set_xlim(10, 358)
            ax.set_ylabel(ylab, fontsize=7)
            ax.tick_params(labelsize=6)
        axes[1, 0].set_xlabel("epoch", fontsize=7)
        axes[0, 0].set_title("at the states, by epoch", fontsize=7)
        axes[1, 0].set_title("at the weights, by epoch", fontsize=7)
        for row, (series, ylab) in enumerate(((W_BAL, "balance weight"), (LAMBDA, "λ*"))):
            ax = axes[row, 1]
            ax.plot([0.1, 0.21], [0.1, 0.21], color=light_dark(*GHOST), lw=0.7, ls=":", zorder=0)
            f = fit(series)
            xs = np.array([0.105, 0.21])
            ax.plot(xs, f.intercept + f.slope * xs, color=light_dark(*RULE), lw=0.8, zorder=1)
            rng = np.random.default_rng(0)
            for c, w in LEVELS.items():
                y = held(series, c)
                ax.scatter(w + rng.uniform(-0.003, 0.003, len(y)), y, s=9, marker=MARK[c],
                           color=light_dark(*INK[c]), zorder=2, linewidths=0)  # fmt: skip
            ax.set_xlim(0.1, 0.215)
            ax.set_ylim(-0.1, 0.4)
            ax.set_ylabel(ylab, fontsize=7)
            ax.tick_params(labelsize=6)
        axes[1, 1].set_xlabel("constant anti weight", fontsize=7)
        axes[0, 1].set_title("runs at a constant weight, epochs 64–352", fontsize=7)
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="outside upper center", ncols=4, frameon=False, fontsize=6.5)
        return fig

    return _plot()


def balance_figure() -> str:
    alt = f"""
        Four panels. Top left: the anti gradient along e₁ over the anchor gradient along e₁, at slices 1 to 3, by
        epoch from 16 to 352, one line per condition (the median over eight runs), on a scale from zero to two. Every
        condition stays between about 0.7 and 1.3 throughout, the constant weights from 0.115 to 0.2 close together, 0.2 mostly the highest and 0.115 mostly the lowest; the
        recipe falls to about 0.7 after epoch 200. Top right: for each run at a constant weight, the weight that would put that ratio at one,
        averaged over epochs 64 to 352, against the weight the run trained at; the points rise with the weight, a
        little less steeply than the dotted diagonal, crossing it near {FIXED_STATE:.2f}, with a spread of about
        {W_BAL_SPREAD:.2f} within each weight. Bottom left: the factor that would scale the anti schedule to balance
        the task and anchor gradients at the weights, by epoch from 16 to 352; the medians scatter widely about one in
        every condition, from near zero to a little over two at single checkpoints. Bottom right: the balancing weight at the weights for each run at a constant weight; the
        points scatter widely, from below zero to about 0.35, with no clear trend.
    """
    return balance_draw(
        alt,
        """
        **The balance of the anti term against the anchor term, by condition.** Top left: Σ|g₁| of the anti term at its
        scheduled weights over Σ|g₁| of the anchor term at its scheduled weight, both summed over slices 1 to 3, median
        over eight runs. Top right: the anchor Σ|g₁| over the anti Σ|g₁| at weight 1 on every slice, the constant weight
        that would put the ratio at one on the states of that run, averaged over epochs 64 to 352, one point per run
        (jittered across); the dotted line is the diagonal, the solid line a least-squares fit. Bottom left: κ\\*, the
        factor on the scheduled anti weights that cancels the part of the task and anchor gradients along the anti
        gradient at the weights. Bottom right: λ\\*, the same for a weight on every slice. Both bottom rows use the
        AdamW stand-in scaling. Solid lines: constant weights and the recipe; dashed: the annealed flat holds.
        """,
    )


def summary_table() -> str:
    head = "| condition | anti / anchor | balance weight | κ* | removal | over spill |\n|---|--:|--:|--:|--:|--:|\n"
    rows = []
    for c in CONDITIONS:
        bw = held(W_BAL, c)
        rows.append(
            f"| `{SHOWN[c]}` | {np.median(held(RATIO, c)):.2f} | {np.median(bw):.3f} | {KAPPA_MED[c]:.2f} | "
            f"{REMOVAL[c].mean():.2f} | {int((SPILL[c] > CRITERION).sum())} of {len(SEEDS)} |"
        )
    return head + "\n".join(rows)


# %%

rf"""
# The anti and anchor gradients on the flat-anti runs

/// tip |
<!-- lede -->
<!-- REVIEW: was "The two terms come into balance on their own, so the balance does not pick out a weight" and "At the weights, the balance holds at every weight too"; E1 shows about two thirds of a change in weight absorbed over a 1.7× range, not all of it, and E4 shows the balance at the weights only under the stand-in scaling, around a whole gradient that is not small. Verify: RATIO_UP beside 0.2 / 0.115, and KAPPA_RAW_MED beside KAPPA_MED. -->
On the flat-anti runs, the anti gradient along e₁ stays close to the anchor gradient along e₁ at every anti weight from 0.115 to 0.2, as it did on the recipe. The two terms absorb most of a change in weight, so within that range the balance does not pick out a weight, and a controller that held it would drift with little to steer it. At the weights, the anti gradient roughly cancels the others along it in every condition too, as a term that has leveled off would at any weight.
///

The [task-gradient](#ref-task-gradient) report found that on the recipe of record the anti gradient along e₁ stays within about a factor of two of the anchor gradient along e₁, at slices 1 to 3, from epoch 16 to the end. Nothing in the schedule was set to keep them in balance. If the balance marks a good weight, a weight set during training to hold it could replace the hand-made schedule.

We test that on the [flat-anti](#ref-flat-anti) runs, which trained the recipe under eight anti weights at seeds 720 to 727, five of them held constant, with known outcomes. If the balance marked a good weight, it would sit near one at the weights that did well and move away at the others; and the runs that did badly within a weight would stand out.

## Observations

- [The ratio moves little across the weights (E1)](#the-ratio-moves-little-across-the-weights-e1): the median ratio of anti to anchor over epochs 64 to 352 is between {RATIO_SPAN[0]:.2f} and {RATIO_SPAN[1]:.2f} in every condition. Raising the constant weight {word(0.2 / 0.115)} raises the ratio only {word(RATIO_UP)}, because the anchor gradient grows and the anti gradient per unit weight shrinks.
- [A controller would have little to steer by (E2)](#a-controller-would-have-little-to-steer-by-e2): the weight that would put the ratio at one rises with the weight a run trained at, a little less steeply, so the fitted line has a fixed point near {FIXED_STATE:.2f}, but the slope is within two standard errors of one, so the fixed point is weak if it is there at all, beside a range of about {W_BAL_SPREAD:.2f} over the runs at one weight.
- [Outcomes (E3)](#outcomes-e3): at 0.2, the seeds that removed least had the anti term a little ahead of the anchor; at the lower weights the ratio says nothing about which runs end well.
- [At the weights (E4)](#at-the-weights-e4): under the AdamW stand-in, the anti gradient cancels the part of the task and anchor gradients along it at about the scheduled weight in every condition, as a term that has stopped changing would at any weight; without the stand-in it would take {min(KAPPA_RAW_MED.values()):.1f} to {max(KAPPA_RAW_MED.values()):.1f} times the schedule. The weight that would balance them scatters too widely to set a weight by.

## Scope and method

This is an exploratory re-analysis of stored runs, with no new training and no gate. The state measurements are the ones of the task-gradient report, taken the same way on the same kind of training batches (see its [Definitions and measurements](/docs/m2/task-gradient/report.py#definitions-and-measurements)); here we sum them over slices 1 to 3, where the anchor term acts. The outcomes are the end removal and spill of each run, scored as the flat-anti report scores them.

Ratio of anti to anchor
:   Σ|g₁| of the anti term at its scheduled weights over Σ|g₁| of the anchor term at its scheduled weight, summed over slices 1 to 3. One means the two terms move the states along e₁ by about the same amount. It compares sizes, not signed moves, so one marks no particular equilibrium.

Balance weight
:   The constant anti weight that would put the ratio at one on the states of a checkpoint: the anchor Σ|g₁| over the anti Σ|g₁| at weight 1 on every slice. On a run trained at a constant weight w, the ratio is w over the balance weight.

At the weights
:   The gradient of each term with respect to every weight of the model, the mean over the 32 batches, made tangent to the sphere for the matrices that nGPT keeps on it. λ* is the weight on the anti term, the same at every slice, at which the anti gradient cancels the part of the task and anchor gradients that lies along it: λ* = −⟨∇anti, ∇(task + anchor)⟩ / ‖∇anti‖². κ* is the same with the scheduled anti weights in place of weight 1, so it is the factor that would scale the schedule, and one means the schedule is at the balance.

AdamW rescales each weight by the size of its recent gradients, and the kept checkpoints hold no optimizer state. So we weight each coordinate by one over the root mean square, over the 32 batches, of the gradient of the whole loss at the scheduled weights, as a stand-in for that rescaling. Without it, a few large coordinates dominate the inner products, and λ* scatters {word(SPREAD_RAW / SPREAD_SCALED)} as widely between runs at the same weight, so we show only the scaled version.
"""

# %%

rf"""
## The ratio moves little across the weights (E1)

If the balance picked out a weight, the ratio would sit near one at a good weight and move away from it at the others. The top left of the figure shows the ratio by epoch for each condition.

{balance_figure()}

Every condition stays near one from epoch 16 on; the recipe and `flat 0.115` drift down late, to {LATE_LOW["recipe"]:.2f} and {LATE_LOW["flat-0.115"]:.2f} at epoch 352, as their weights ease. <!-- REVIEW: was "The constant weights interleave: the ratio at 0.115 is not reliably below the ratio at 0.2"; the median at 0.2 is above the median at 0.115 at 11 of the 12 checkpoints shown and in all eight seeds, and the next paragraph gives the size. Verify: ABOVE_EPOCHS, ABOVE_SEEDS. --> The constant weights stay close but in order: the median ratio at 0.2 is above the one at 0.115 at {ABOVE_EPOCHS[0]} of the {ABOVE_EPOCHS[1]} checkpoints, and in all {ABOVE_SEEDS} seeds over epochs 64 to 352, by much less than the {word(0.2 / 0.115)} between the weights. The table gives the medians over epochs 64 to 352, and the outcomes the flat-anti report found.

{summary_table()}

Two things absorb the weight (sizes here are geometric means over the runs, so that they multiply out). The anchor gradient along e₁ grows: at 0.2 it is {word(ANCHOR_UP)} its size at 0.115. And the anti gradient per unit weight shrinks ({word(ANTI_DOWN)} smaller), since a higher weight leaves the states less aligned with e₁ (the mean |α| at slices 1 to 3 falls from {np.median(held(ALPHA_ABS, "level-0.115")):.3f} to {np.median(held(ALPHA_ABS, "level-0.2")):.3f}). So a {word(0.2 / 0.115)} change in weight moves the ratio by {word(RATIO_UP)}: about two thirds of the change is absorbed and a third is not.

<!-- REVIEW: added the scope of "holds at every weight". The weights span 1.7×, so with nothing absorbed the ratio would still lie inside the 0.5× to 1.4× that task-gradient called balance; the evidence for self-balancing is the 1.2× response, and it covers this range only. Verify: RATIO_UP, and FIT_STATE.slope between zero (nothing absorbed) and a line through the origin (all absorbed). -->
The weights tried span less than a factor of two, so the ratio would have stayed within a factor of two of one here even with nothing absorbed. The self-balancing shows in the size of the response, and with a third of each change passed on, a weight several times outside this range would likely move the ratio well away from one.

<!-- REVIEW: was "which raises the anchor pull on them until the two roughly cancel, at whatever weight ... this account leaves part of the balance unexplained"; the ratio sums sizes over all positions, three quarters of the anti gradient is on other ops, and the anchor acts only on labeled `difference` contexts, so equal sums are not the two terms cancelling on the same states, and no arm here tests the account. Verify: ON_D; a signed measurement on the labeled states alone would test it. -->
One account, which fits the direction of both changes without being tested here: the states of `difference` that the anchor term pulls toward e₁ are where both terms meet. A larger anti weight pushes them off e₁ a little, which raises the anchor pull on them. But this does not explain why the ratio is near one. The ratio compares sizes summed over every position, and on held-out contexts the `difference` states take only {ON_D:.0%} of the anti gradient at slices 1 to 3 (about twice their share of the contexts), while the anchor term acts on labeled `difference` contexts alone. So equal sums are not the two terms cancelling on the same states, and the task gradient, much the largest of the three along e₁, acts on those states as well.
"""

# %%

rf"""
## A controller would have little to steer by (E2)

A controller that set the anti weight to hold the ratio at one would move the weight toward the balance weight. It would settle where the balance weight equals the weight it trained at, and it would hold there only if the balance weight rises less steeply than the weight. The top right of the figure plots this for the runs at a constant weight.

<!-- REVIEW: was "so the line crosses the diagonal near 0.20, at the top of the range tried" with no interval; the slope is 1.9 standard errors from one, and the fixed point is intercept / (1 − slope), so it is poorly placed. Resampling runs within each weight gives 0.17 to 1.6, and about 2% of resamples have no fixed point. E4 calls a slope of 0.83 ± 0.52 unable to tell a fixed point from none; the same standard applies here, less severely. Verify: FIXED_RANGE, and (1 − FIT_STATE.slope) / FIT_STATE.stderr. -->
The balance weight rises with the weight, with a slope of {FIT_STATE.slope:.2f} (standard error {FIT_STATE.stderr:.2f}), so the fitted line crosses the diagonal near {FIXED_STATE:.2f}, at the top of the range tried. That slope is within two standard errors of one, and the crossing moves a long way for a small change in slope: resampling the runs within each weight puts it anywhere from {FIXED_RANGE[0]:.2f} to {FIXED_RANGE[1]:.1f}. So the runs suggest a fixed point at or above the top of the range, without placing it. The medians by weight are {", ".join(f"{W_BAL_MED[c]:.3f} at {w}" for c, w in LEVELS.items())}.

A slope near one means a weak pull toward the fixed point: at 0.115 the balance weight is only {W_BAL_MED["level-0.115"] / 0.115 - 1:.0%} above the weight. Over the eight runs at one weight the balance weight has a range of about {W_BAL_SPREAD:.2f}, which is about the whole range the flat-anti report tried. So on one run, the measurement as taken here can't place the weight more finely than that range. Some of that spread may come from the 32 batches and not from the run: a seed has the same batches in every condition, and its balance weight is high or low in all of them, so the two can't be separated here. The fixed point also depends on the setpoint of one, which nothing here fixes: on the fitted line, a setpoint of 0.8 would move it to {fixed_point(0.8):.2f}, and 1.2 to {fixed_point(1.2):.2f}.

These are runs at a fixed weight, measured afterwards. A controller would change the weight along training, and the states would follow it with a lag, so the loop could also swing. That needs a training run to see.
"""

# %%

rf"""
## Outcomes (E3)

Within a condition the ratio varies from run to run. If the balance marked a good run, the runs that ended badly would have the ratio far from one.

At 0.2, it does a little. The runs at `flat 0.2` and `level 0.2` that removed less than 0.75 had a median ratio of {LOW_RATIO:.2f} over epochs 64 to 352, against {OTHER_RATIO:.2f} for the others; the rank correlation of the ratio with removal over those sixteen runs, each centered on its condition, is {num(CORR_HIGH[0])} (p = {CORR_HIGH[1]:.2f}). So where the weight was too high for some seeds, those seeds had the anti term a little ahead of the anchor. <!-- REVIEW: was "This was picked out after looking, on sixteen runs"; the two conditions share seeds, and both the ratio and the low removal follow the seed (725 and 726 are low in both), so the sixteen runs are not sixteen independent draws. By seed the rank correlation is −0.79 (p = 0.02) on eight points, so the hint stands at the same strength. Verify: spearmanr of the per-seed means of the centered ratio and of removal over HIGH. --> This was picked out after looking, and it rests on eight seeds more than on sixteen runs: the two conditions share their seeds, and the same seeds are high in the ratio and low in removal in both.

At the other weights the correlation is {num(CORR_REST[0])} (p = {CORR_REST[1]:.2f}). The three runs that ended over the spill criterion sit at the {ordinal_list(OVER_PCTL)} percentiles of the ratio within their condition, so the ratio did not mark them either.
"""

# %%

rf"""
## At the weights (E4)

The task-gradient report asked whether a measurement at the weights would show what the state gradients miss, since the anchor term and the task can move other ops through the weights they share. At the weights the balance needs no setpoint: λ* is the weight at which the anti gradient cancels the part of the other two along it.

The bottom left of the figure shows κ*, the factor on the schedule. It scatters about one in every condition: the medians over epochs 64 to 352 run from {min(KAPPA_MED.values()):.2f} to {max(KAPPA_MED.values()):.2f}. So at every weight, the anti term cancels the part of the other gradients along it at about the weight it trained at.

<!-- REVIEW: was "Any loss does this near a point where its whole gradient is small: no direction of the combined loss has much left to push, whatever the weights of its parts"; the whole gradient measured here is not small (14 to 21 times the anti gradient, nearly all of it task), so the checkpoints are not shown to be near a stationary point. κ* = 1 − ⟨∇anti, ∇whole⟩ / ‖∇anti‖², so κ* near one needs only that the whole gradient have little along the anti gradient, which is the same as the anti term not changing under a step. Also added the unscaled values, which the method paragraph left out: they sit above one in every condition. Verify: WHOLE_MED, KAPPA_RAW_MED. -->
A term that has stopped changing looks like this at any weight. κ* is one less the part of the whole gradient along the anti gradient, in units of the anti gradient, so it is one when a step down the whole gradient leaves the anti term where it is. The whole gradient is not small at these checkpoints: the mean over 32 batches is {min(WHOLE_MED.values()):.0f} to {max(WHOLE_MED.values()):.0f} times as long as the anti gradient, nearly all of it from the task, and much of that is likely the noise of 32 batches. So κ* is a small projection of a large vector, and it scatters accordingly. We can't say from this that the runs are near a stationary point, only that the anti term is roughly level.

The level of one also leans on the stand-in. Without it the medians run from {min(KAPPA_RAW_MED.values()):.1f} to {max(KAPPA_RAW_MED.values()):.1f}, above one in every condition, and the stand-in is built from the same whole gradient that κ* projects on, so it is not an independent choice. With it, most medians are still a little above one, which would mean the anti term is slowly losing ground at these epochs; the scatter is too wide to be sure.

The bottom right shows λ* for each run at a constant weight. The medians by weight are {", ".join(f"{LAMBDA_MED[c]:.2f} at {w}" for c, w in LEVELS.items())}, and the runs scatter from below zero to about 0.35. The fitted slope is {FIT_PARAMS.slope:.2f} (standard error {FIT_PARAMS.stderr:.2f}), so it can't tell a fixed point from none.
"""

# %%

rf"""
## Discussion

<!-- REVIEW: was "follows from training at a weight, of whatever size"; the weights tried span 1.7× and a third of that change reached the ratio, so the claim holds for this range. Verify: RATIO_UP. -->
The anti and anchor gradients stay near balance at every weight we tried, at the states and, less firmly, at the weights. So the balance task-gradient found on the recipe would have appeared at any weight in this range, and the schedule did not need to aim for it. The range is narrow, a factor of 1.7, and the terms absorb about two thirds of a change, so this says little about weights far outside it.

<!-- REVIEW: was "would sit near the high end of the range tried" and "The flat-anti report found that ... 0.17 ... was hard to tune to; the falloff over depth was easier"; the fixed point is not placed (E2), and the flat-anti report does not say which was easier to tune, so that part is now given as our experience. Verify: FIXED_RANGE; grep "tune" in the flat-anti report. -->
A controller that held the balance would settle, if it settles, at or above the high end of the range tried, held there weakly and pushed around by a spread between runs as large as the range. The flat-anti report found that 0.2 cost removal on two or three seeds in eight, and that a constant 0.17 did about as well as the recipe. In our experience that constant was harder to tune to than the falloff over depth. So this measurement doesn't offer an easier way to that weight.

The one hint is at 0.2: seeds where the anti term ran a little ahead of the anchor removed less. A controller that lowered the weight when that happened would push those runs back, if the ratio is a cause there rather than a mark of those seeds. It rests on eight seeds, picked after looking.

<!-- REVIEW: was "The doubt that a ratio near one depends on the rate of labels is partly settled by the terms themselves ... the per-batch sizes don't scale with the number of labels"; that holds only for a batch with at least one labeled context. `pooled_anchor_term` is zero on a batch with none, and at this rate a batch averages under one: redrawing the measurement batches gives 0.7 to 1.1 labeled contexts a batch and 10 to 15 of 32 batches with none, at every seed (the redraw reproduces the stored n_pulled). So the anchor gradient averaged over batches, here and in training, scales with the share of batches holding a label. Verify: N_PULLED against a context of 24 tokens; count distinct line_id under mask in the batches of `gradients_one`. -->
A ratio near one does depend on the rate of labels. The anchor term is a mean over the labeled contexts of a batch, so its size does not grow with their number, but it is zero on a batch with none. At one label in fifty a batch averages {N_PULLED[0]:.0f} to {N_PULLED[1]:.0f} labeled positions, less than one context of {CONTEXT_TOKENS} tokens, so a good share of batches have no label. The anchor gradient averaged over batches then scales with the share of batches that hold a label, which at this rate rises nearly in step with the label rate, while the anti term, a mean over positions, stays as it is. The label rate also shapes the states. We only have runs at one in fifty, so the setpoint of one is tied to that rate.
"""

# %%

r"""
## References

<a id="ref-task-gradient"></a>[task-gradient](/docs/m2/task-gradient/report.py)
:   On the recipe of record, the task gradient along e₁ grows over training; from epoch 16 a flat anti weight would keep a roughly fixed share of it, and the scheduled anti gradient stays within about a factor of two of the anchor gradient at slices 1 to 3.

<a id="ref-flat-anti"></a>[flat-anti](/docs/m2/flat-anti/report.py)
:   On the current recipe, an anti weight of 0.17 at every slice and every epoch met the bar for doing about as well as the recipe at eight seeds; a higher one cost removal on some seeds, and lower ones each let one run in eight over the spill criterion.
"""
