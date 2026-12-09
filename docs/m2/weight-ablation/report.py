# ruff: noqa: B018
# title: Weight ablation, and the anchor at the mid-block states

# An exploratory study. `experiment.py` beside this script scores weight ablation of e₁ along every coordinate axis on
# the stored recipe of record (fixed-confirm, seeds 712 to 719) and on new runs at seeds 920 to 923: the recipe again,
# as a control, and the recipe with the anchor and anti terms acting at the mid-block states too.

import json
import re
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import experiment as ex
from mini.lit import memo
from mini.store import project_store
from mini.vis import figure_html, light_dark, themed

# --- The stored results ---------------------------------------------------------------------------------------


def fetch_json(ref: str) -> Any:
    store = project_store()
    art = store.get_refs([ref]).get(ref)
    assert art is not None, f"not published: {ref}"
    with tempfile.TemporaryDirectory() as tmp:
        return json.loads(Path(store.get(art, Path(tmp) / "results.json")).read_text())


ABLATION = {r["label"]: r for r in fetch_json(ex.ABLATION_REF)["runs"]}
EDITS = {r["label"]: r for r in fetch_json(ex.EDITS_REF)["runs"]}
TRAJ: dict[str, dict] = fetch_json(ex.TRAJ_REF)
ROUTES = {r["label"]: r for r in fetch_json(ex.ROUTES_REF)["runs"]}
EVIDENCE = {r["label"]: r for r in fetch_json(ex.EVIDENCE_REF)["runs"]}
GRADED = {r["label"]: r for r in fetch_json(ex.GRADED_REF)["runs"]}
STORED_EDITS = {f"fixed-s{r['model_seed']}": r for r in fetch_json(ex.mbe.RESULTS_REF)["runs"]}
OPS: tuple[str, ...] = tuple(ex.OP_NAMES)
D = OPS.index(ex.ANCHORED_OP)
OTHER = [o for o in range(len(OPS)) if o != D]
CRITERION = 0.02  # the selectivity criterion of the D2.2 design
E1 = 0  # the anchored axis, in code
SUBSTEPS: list[str] = ex.mbe.SUBSTEPS
SUBSTEP_TICK = ["emb", *(f"{p} {i}" for i in range(1, ex.N_LAYER + 1) for p in ("attn", "mlp"))]
A1 = SUBSTEPS.index("attn1")
NEW_SEEDS = list(ex.SEEDS)

GROUPS: dict[str, list[str]] = {
    "recipe": [f"fixed-s{s}" for s in ex.STORED_SEEDS] + [f"recipe-s{s}" for s in NEW_SEEDS],
    "mid-anti": [f"mid-anti-s{s}" for s in NEW_SEEDS],
    "mid-both": [f"mid-both-s{s}" for s in NEW_SEEDS],
    "mid-anti-b1": [f"mid-anti-b1-s{s}" for s in NEW_SEEDS + list(ex.B1_SEEDS)],
    "mid-anti-half": [f"mid-anti-half-s{s}" for s in NEW_SEEDS + list(ex.B1_SEEDS)],
}
GROUPS = {g: [lab for lab in labels if lab in ABLATION] for g, labels in GROUPS.items()}
GROUPS = {g: labels for g, labels in GROUPS.items() if labels}
MID = [g for g in GROUPS if g != "recipe"]


def net_of(drop) -> np.ndarray:
    """The drop under the e₁ intervention less the median drop along the other axes: *drop* is (axes, ops), e₁ first."""
    drop = np.asarray(drop)
    return drop[E1] - np.median(drop[1:], axis=0)


def scores(drop, clean, null) -> dict[str, Any]:
    net = net_of(drop)
    worst = OTHER[int(net[OTHER].argmax())]
    return {"removal": float(net[D] / (clean[D] - null[D])), "spill": float(net[worst]), "op": OPS[worst]}


def edit_record(label: str) -> dict:
    return STORED_EDITS[label] if label.startswith("fixed-") else EDITS[label]


INTERVENTIONS = ["between blocks", "mid-block", "weight ablation"]


def score_of(label: str, how: str) -> dict[str, Any]:
    if how == "weight ablation":
        r = ABLATION[label]
        return scores(r["drop"], r["clean"], r["null"])
    r = edit_record(label)
    return scores(r["drop"][how], r["clean"], r["null"])


SCORES = {lab: {h: score_of(lab, h) for h in INTERVENTIONS} for g in GROUPS.values() for lab in g}


def removal(group: str, how: str) -> np.ndarray:
    return np.array([SCORES[lab][how]["removal"] for lab in GROUPS[group]])


def spill(group: str, how: str) -> np.ndarray:
    return np.array([SCORES[lab][how]["spill"] for lab in GROUPS[group]])


def over(group: str, how: str) -> int:
    return int((spill(group, how) > CRITERION).sum())


LOW = 0.75  # removal under the edit between blocks below which a run counts as low; the recipe runs all sit above 0.83


def low_runs(group: str) -> list[str]:
    return [lab for lab in GROUPS[group] if SCORES[lab]["between blocks"]["removal"] < LOW]


def ok_runs(group: str) -> list[str]:
    return [lab for lab in GROUPS[group] if SCORES[lab]["between blocks"]["removal"] >= LOW]


def ablation_median(label: str) -> np.ndarray:
    """The median drop per op under weight ablation along the axes other than e₁."""
    return np.median(np.asarray(ABLATION[label]["drop"])[1:], axis=0)


def alignment(label: str, site: str, ops: str) -> np.ndarray:
    return np.asarray(edit_record(label)["alignment"]["clean"][site][ops])


def eem_end(label: str) -> np.ndarray:
    return np.asarray(TRAJ[label]["traj"]["eem_per_op"][-1])


def num(v: float, spec: str = ".2f") -> str:
    """A number with a typographic minus, and no sign on one that prints as zero."""
    half = 0.5 * 10 ** -int(spec[-2])
    return f"{0.0 if abs(v) < half else v:{spec}}".replace("-", "−")


def rng(values, spec: str = ".2f") -> str:
    v = np.asarray(list(values), float)
    return f"{num(v.min(), spec)} to {num(v.max(), spec)}"


def fmt(values, spec: str = ".2f") -> str:
    v = np.asarray(list(values), float)
    return f"{num(float(v.mean()), spec)} ({rng(v, spec)})"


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


# Theme inks are functions: `light_dark` picks by the theme active when it is called.


def ink(group: str) -> str:
    return {
        "recipe": light_dark("#555", "#bbb"),
        "mid-anti": light_dark("#1f6fb4", "#7ab8f0"),
        "mid-both": light_dark("#6c3483", "#c39bd3"),
        "mid-anti-b1": light_dark("#1e8449", "#7dcea0"),
        "mid-anti-half": light_dark("#b9770e", "#f5b041"),
    }[group]


def ghost() -> str:
    return light_dark("#00000030", "#ffffff30")


def shade() -> str:
    return light_dark("#00000010", "#ffffff14")


MARKER = {"recipe": "o", "mid-anti": "^", "mid-both": "D", "mid-anti-b1": "v", "mid-anti-half": "s"}


def dots(ax, data: dict[str, list[float]], lows: dict[str, list[bool]]) -> None:
    """One column per condition: the seed range as a thin bar, each run as a faded point (hollow for a low run), and
    the median over every run as the condition marker.
    """
    for i, (g, v) in enumerate(data.items()):
        v = np.asarray(v)
        low = np.asarray(lows[g], bool)
        jitter = np.linspace(-0.14, 0.14, len(v)) if len(v) > 1 else np.zeros(1)
        ax.plot([i, i], [v.min(), v.max()], color=ink(g), lw=3, alpha=0.18, solid_capstyle="butt")
        ax.scatter(i + jitter[~low], v[~low], s=10, color=ink(g), alpha=0.55, lw=0, marker=MARKER[g])
        ax.scatter(i + jitter[low], v[low], s=12, facecolor="none", edgecolor=ink(g), lw=0.7, marker=MARKER[g])
        ax.plot([i], [np.median(v)], marker=MARKER[g], color=ink(g), ms=6, mec=light_dark("white", "black"))
    ax.set_xticks(range(len(data)), list(data), fontsize=7)
    ax.set_xlim(-0.5, len(data) - 0.5)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)


# --- E1: weight ablation on the recipe of record --------------------------------------------------------------


@memo
def recipe_draw(removal: dict, spill: dict, alt_text: str) -> str:
    @themed(
        name="weight-ablation-recipe",
        alt_text=alt_text,
        caption="""
            **Removal and spill on the recipe of record under three interventions on e₁**, one point per run
            (twelve runs), with the seed range as a bar and the median as the large marker. Both are net of the
            median over the other 63 axes of the run. **Left:** removal, as a share of the way to the target null.
            **Right:** the largest spill on another op; the dashed line is the selectivity criterion.
        """,
    )
    def _plot() -> plt.Figure:
        fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4), layout="constrained")
        for ax, data in zip(axes, (removal, spill), strict=True):
            for i, (_how, v) in enumerate(data.items()):
                v = np.asarray(v)
                jitter = np.linspace(-0.14, 0.14, len(v))
                ax.plot([i, i], [v.min(), v.max()], color=ink("recipe"), lw=3, alpha=0.18, solid_capstyle="butt")
                ax.scatter(i + jitter, v, s=10, color=ink("recipe"), alpha=0.55, lw=0)
                ax.plot([i], [np.median(v)], "o", color=ink("recipe"), ms=6, mec=light_dark("white", "black"))
            ax.set_xticks(range(len(data)), [h.replace(" ", "\n", 1) for h in data], fontsize=7)
            ax.set_xlim(-0.5, len(data) - 0.5)
            ax.tick_params(labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("removal", fontsize=8)
        axes[0].set_ylim(0, 1)
        axes[1].set_ylabel("worst spill", fontsize=8)
        axes[1].axhline(CRITERION, color=ghost(), lw=0.8, ls="--")
        return fig

    return _plot()


def recipe_figure() -> str:
    alt = (
        "Two dot plots over three interventions on the recipe of record: the edit between blocks, the edit at the "
        "mid-block states, and weight ablation. Removal has medians "
        f"{', '.join(num(np.median(removal('recipe', h))) for h in INTERVENTIONS)}; spill passes the criterion on "
        f"{', '.join(f'{over("recipe", h)} of {len(GROUPS["recipe"])}' for h in INTERVENTIONS)} runs."
    )
    return recipe_draw(
        {h: removal("recipe", h).tolist() for h in INTERVENTIONS},
        {h: spill("recipe", h).tolist() for h in INTERVENTIONS},
        alt,
    )


def recipe_table() -> str:
    rows = []
    for lab in GROUPS["recipe"]:
        s = SCORES[lab]
        rows.append(
            [
                lab.replace("fixed-s", "").replace("recipe-s", ""),
                *(num(s[h]["removal"]) for h in INTERVENTIONS),
                *(num(s[h]["spill"], ".3f") for h in INTERVENTIONS),
                f"`{s['weight ablation']['op']}`",
            ]
        )
    return table_html(
        ["seed", *(f"removal, {h} ↑" for h in INTERVENTIONS), *(f"spill, {h} ↓" for h in INTERVENTIONS), "worst op"],
        rows,
        """**Each recipe run.** Removal and the largest spill on another op under each intervention, net of the
        median over the other 63 axes of the run, and the op that weight ablation spills on most. Seeds 712 to 719
        are the runs of fixed-confirm; 920 to 923 are the control trained here.""",
    )


MEDIAN_ABL = np.array([ablation_median(lab) for lab in GROUPS["recipe"]])  # (runs, ops)
LD = [OPS.index("lighten"), OPS.index("darken")]
STORED_MEDIAN_EDIT = np.array(
    [np.median(np.asarray(edit_record(lab)["drop"]["between blocks"])[1:], axis=0) for lab in GROUPS["recipe"]]
)
RAW_ABL_OTHER = np.array([np.asarray(ABLATION[lab]["drop"])[E1, OTHER].max() for lab in GROUPS["recipe"]])

# --- E2: the anti term at the mid-block states ----------------------------------------------------------------------


def attn1_other(label: str) -> float:
    """α after the attention of block 1, at the example answers of the contexts of the other ops."""
    return float(alignment(label, "example answers", "other")[A1])


def attn1_diff(label: str) -> float:
    return float(alignment(label, "example answers", "difference")[A1])


@memo
def mid_draw(attn: dict, removal_edit: dict, removal: dict, spill: dict, lows: dict, alt_text: str) -> str:
    @themed(
        name="weight-ablation-mid",
        alt_text=alt_text,
        caption="""
            **What the mid-block terms change**, one column per condition and one point per run (hollow: a low run,
            E3), with the seed range as a bar and the median over every run as the large marker. **First:** α
            after the attention of block 1, at the example answers of the other ops. **Second:** removal under the
            edit between blocks; the dashed line is the low line of E3. **Third:** removal under weight ablation.
            **Fourth:** the largest spill on another op under weight ablation, net of the baseline; the dashed line
            is the selectivity criterion.
        """,
    )
    def _plot() -> plt.Figure:
        fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.6), layout="constrained")
        for ax, data in zip(axes, (attn, removal_edit, removal, spill), strict=True):
            dots(ax, data, lows)
            ax.set_xticks(range(len(data)), [g.replace("-", "-\n") for g in data], fontsize=6)
        axes[0].set_ylabel("α after attention 1, other ops", fontsize=8)
        axes[0].set_ylim(bottom=0)
        axes[1].set_ylabel("removal, edit between blocks", fontsize=8)
        axes[1].axhline(LOW, color=ghost(), lw=0.8, ls="--")
        axes[2].set_ylabel("removal, weight ablation", fontsize=8)
        for ax in axes[1:3]:
            ax.set_ylim(-0.1, 1)
        axes[3].set_ylabel("worst spill, weight ablation", fontsize=8)
        axes[3].axhline(CRITERION, color=ghost(), lw=0.8, ls="--")
        return fig

    return _plot()


def is_low(label: str) -> bool:
    return SCORES[label]["between blocks"]["removal"] < LOW


def mid_figure() -> str:
    alt = (
        f"Four dot plots over {len(GROUPS)} conditions: the recipe and the mid-block conditions. After the attention "
        f"of block 1, α on the other ops has median {num(np.median([attn1_other(lab) for lab in GROUPS['recipe']]))} "
        "on the recipe and "
        + ", ".join(f"{num(np.median([attn1_other(lab) for lab in GROUPS[g]]))} on {g}" for g in MID)
        + ". Removal under the edit between blocks falls below the low line on "
        + ", ".join(f"{len(low_runs(g))} of {len(GROUPS[g])} runs of {g}" for g in GROUPS)
        + ". Weight ablation spills past the criterion on "
        + ", ".join(f"{over(g, 'weight ablation')} of {len(GROUPS[g])} runs of {g}" for g in GROUPS)
        + "."
    )
    return mid_draw(
        {g: [attn1_other(lab) for lab in GROUPS[g]] for g in GROUPS},
        {g: removal(g, "between blocks").tolist() for g in GROUPS},
        {g: removal(g, "weight ablation").tolist() for g in GROUPS},
        {g: spill(g, "weight ablation").tolist() for g in GROUPS},
        {g: [is_low(lab) for lab in GROUPS[g]] for g in GROUPS},
        alt,
    )


def mid_table() -> str:
    shown = ["between blocks", "weight ablation"]
    rows = []
    for g in GROUPS:
        rows.append(
            [
                f"`{g}`",
                str(len(GROUPS[g])),
                num(np.median([attn1_other(lab) for lab in GROUPS[g]])),
                *(num(np.median(removal(g, h))) for h in shown),
                *(f"{over(g, h)}" for h in shown),
                f"{len(low_runs(g))}",
            ]
        )
    return table_html(
        [
            "condition",
            "runs",
            "α, attn 1",
            "removal, edit ↑",
            "removal, ablation ↑",
            "spill, edit ↓",
            "spill, ablation ↓",
            "low ↓",
        ],  # fmt: skip
        rows,
        """**Each condition.** Medians over every run of α after the attention of block 1 at the example answers of
        the other ops, and of removal under the edit between blocks and under weight ablation; then counts of runs:
        how many spill past the criterion under each (spill net of the baseline), and how many are low (E3). The
        recipe has twelve runs, eight of them from fixed-confirm.""",
    )


def clean_of(label: str) -> np.ndarray:
    """The clean score per op on the held-out contexts, before any intervention."""
    return np.asarray(ABLATION[label]["clean"])


def task_table() -> str:
    rows = []
    for g in GROUPS:
        c = np.array([clean_of(lab) for lab in GROUPS[g]])
        rows.append(
            [
                f"`{g}`",
                str(len(GROUPS[g])),
                num(np.median(c[:, D])),
                rng(c[:, D]),
                num(np.median(c[:, OTHER].mean(1))),
                rng(c[:, OTHER].mean(1)),
            ]
        )
    return table_html(
        ["condition", "runs", "`difference`", "range", "other ops", "range"],
        rows,
        """**Task scores of each condition**, on the held-out contexts with no intervention: the score on
        `difference` and the mean score over the other six ops, as the median over every run and the range.""",
    )


B1 = "mid-anti-b1"
HALF = "mid-anti-half"
FULL_MID = [g for g in MID if g != HALF]  # the mid-block conditions at the recipe's weight
MID_LOWS = sum(len(low_runs(g)) for g in FULL_MID)
MID_N = sum(len(GROUPS[g]) for g in FULL_MID)
MID_OVER = sum(over(g, "weight ablation") for g in MID)
ALL_MID_N = sum(len(GROUPS[g]) for g in MID)


# --- E3: runs where the edit removes less ---------------------------------------------------------------------------

NEW_LABELS = [lab for g in GROUPS.values() for lab in g if lab in ROUTES]
LOW_LABELS = [lab for lab in NEW_LABELS if is_low(lab)]
NORMAL_LABELS = [lab for lab in NEW_LABELS if not is_low(lab)]


def raw(label: str, edit: str) -> float:
    """Raw removal: the share of the way to the target null that a route edit (`routes_one`) takes `difference`, with
    no baseline subtracted.
    """
    return float(ROUTES[label]["edits"][edit][D])


FULL = "full"
ANS1 = "full and answers cleared, slice 1"
OTH1 = "full and other example positions cleared, slice 1"


def e1_share(label: str, s: str = "3") -> float:
    return float(EVIDENCE[label]["slices"][s]["e1_share_of_mean_difference"])


def ren(label: str, cls: str) -> float:
    return float(EVIDENCE[label]["slices"]["3"]["renormalized_coordinate"][cls])


# No figure beside this table: six low runs against one mean row, with columns on different scales, read best as numbers.
def routes_table() -> str:
    def row(name: str, labels: list[str]) -> list[str]:
        return [
            name,
            num(np.mean([SCORES[lab]["between blocks"]["removal"] for lab in labels])),
            num(np.mean([raw(lab, FULL) for lab in labels])),
            num(np.mean([raw(lab, ANS1) for lab in labels])),
            num(np.mean([raw(lab, OTH1) for lab in labels])),
            num(np.mean([e1_share(lab) for lab in labels])),
            num(np.mean([ren(lab, "not") for lab in labels])),
        ]

    rows = [row(f"`{lab}`", [lab]) for lab in LOW_LABELS]
    rows.append(row(f"other {len(NORMAL_LABELS)} (mean)", NORMAL_LABELS))
    return table_html(
        [
            "run",
            "removal ↑",
            "raw ↑",
            "raw, answers cleared",
            "raw, others cleared",
            "e₁ share",
            "non-fitting, off-axis",
        ],  # fmt: skip
        rows,
        """**The low runs beside the rest.** Removal under the edit between blocks; raw removal (the same with no
        baseline subtracted) under the full e₁ edit, alone and with the whole state also cleared at slice 1 at the
        example answers or at the other example positions (the route edits of the low-runs re-analysis); at slice 3, the share
        of the difference between the mean states of fitting and non-fitting example answers that lies along e₁; and
        the mean coordinate of the non-fitting answers along the off-axis direction that separates the two (after
        taking out e₁ and renormalizing).""",
    )


LOW_COUNTS = {g: len(low_runs(g)) for g in GROUPS}
ANS_LOWS = [lab for lab in LOW_LABELS if 1 - raw(lab, ANS1) < 0.5 * (1 - raw(lab, FULL))]
OTH_LOWS = [lab for lab in LOW_LABELS if lab not in ANS_LOWS]
LOW_SEED_N = len({lab.rsplit("-s", 1)[1] for lab in LOW_LABELS})
MID_SEED_N = len({lab.rsplit("-s", 1)[1] for g in FULL_MID for lab in GROUPS[g]})
RAW_MID_OTHER = np.array([np.asarray(ABLATION[lab]["drop"])[E1, OTHER].max() for g in MID for lab in GROUPS[g]])
MEDIAN_ABL_MID = np.array([ablation_median(lab)[OTHER].max() for g in MID for lab in GROUPS[g]])


# --- E4: partial weight ablation ------------------------------------------------------------------------------------

GRADED_GROUPS = {g: [lab for lab in GROUPS[g] if lab in GRADED] for g in ex.GRADED_CONDITIONS}
DOSES = [0.0, *ex.GRADED_DOSES, 1.0]
HOWS = {"weight ablation": "ablation", "between blocks": "edit"}


def graded_score(label: str, how: str, dose: float) -> dict[str, Any]:
    """Removal and spill at *dose*: zero at dose 0, the full-dose scores of E1 and E2 at dose 1."""
    if dose == 0.0:
        return {"removal": 0.0, "spill": 0.0}
    if dose == 1.0:
        return SCORES[label][how]
    r = GRADED[label]
    return scores(r[HOWS[how]][str(dose)], r["clean"], r["null"])


def graded_curve(group: str, how: str, key: str) -> np.ndarray:
    """(runs, doses) of *key* for every graded run of *group*."""
    return np.array([[graded_score(lab, how, d)[key] for d in DOSES] for lab in GRADED_GROUPS[group]])


@memo
def graded_draw(curves: dict, alt_text: str) -> str:
    @themed(
        name="weight-ablation-graded",
        alt_text=alt_text,
        caption="""
            **Removal and spill against the dose**, for weight ablation (solid) and the edit between blocks (dashed),
            one hairline per run and the median as the heavy line, both net of the median over the other 63 axes.
            A dose of 0.5 halves the e₁ component of the weights or of the stream. **Left:** removal. **Right:** the
            largest spill on another op; the dashed line is the selectivity criterion.
        """,
    )
    def _plot() -> plt.Figure:
        fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.6), layout="constrained", sharex=True)
        for ax, key in zip(axes, ("removal", "spill"), strict=True):
            for (g, how), c in curves.items():
                v = np.asarray(c[key])
                ls = "-" if how == "weight ablation" else "--"
                for run in v:
                    ax.plot(DOSES, run, color=ink(g), lw=0.5, alpha=0.25, ls=ls)
                ax.plot(DOSES, np.median(v, 0), color=ink(g), lw=1.6, ls=ls, marker=MARKER[g], ms=4,
                        label=f"{g}, {'ablation' if how == 'weight ablation' else 'edit'}")  # fmt: skip
            ax.set_xticks(DOSES, [f"{d:g}" for d in DOSES])
            ax.set_xlabel("dose", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("removal", fontsize=8)
        axes[0].legend(fontsize=6, frameon=False)
        axes[1].set_ylabel("worst spill", fontsize=8)
        axes[1].axhline(CRITERION, color=ghost(), lw=0.8, ls="--")
        return fig

    return _plot()


def graded_figure() -> str:
    med = {(g, h): np.median(graded_curve(g, h, "removal"), 0) for g in GRADED_GROUPS for h in HOWS}
    alt = (
        "Two line plots against the dose, 0 to 1, for weight ablation and the edit between blocks on the recipe and "
        f"{HALF}. Median removal under weight ablation on the recipe is "
        + ", ".join(num(v) for v in med[("recipe", "weight ablation")])
        + "; under the edit, "
        + ", ".join(num(v) for v in med[("recipe", "between blocks")])
        + ". Spill under partial weight ablation rises with the dose on the recipe and stays near zero on "
        + f"{HALF}; under the partial edit it stays below zero."
    )
    return graded_draw(
        {
            (g, h): {k: graded_curve(g, h, k).tolist() for k in ("removal", "spill")}
            for g in GRADED_GROUPS
            for h in HOWS
        },
        alt,
    )


def graded_table() -> str:
    rows = []
    for g in GRADED_GROUPS:
        for h in HOWS:
            rem, sp = graded_curve(g, h, "removal"), graded_curve(g, h, "spill")
            rows.append(
                [
                    f"`{g}`",
                    "ablation" if h == "weight ablation" else "edit",
                    *(num(np.median(rem[:, i])) for i in range(1, len(DOSES))),
                    *(str(int((sp[:, i] > CRITERION).sum())) for i in range(1, len(DOSES))),
                ]
            )
    head = ["condition", "intervention", *(f"removal, {d:g}" for d in DOSES[1:]), *(f"spill, {d:g}" for d in DOSES[1:])]
    return table_html(
        head,
        rows,
        """**Each condition and intervention by dose.** Median removal over the runs, then how many runs spill past the
        criterion, at doses 0.25, 0.5, 0.75 and 1. Both are net of the median over the other 63 axes.""",
    )


def med_at(group: str, how: str, dose: float, key: str = "removal") -> float:
    return float(np.median(graded_curve(group, how, key)[:, DOSES.index(dose)]))


def over_at(group: str, how: str, dose: float) -> int:
    return int((graded_curve(group, how, "spill")[:, DOSES.index(dose)] > CRITERION).sum())


GRADED_N = {g: len(v) for g, v in GRADED_GROUPS.items()}


# %%

rf"""
# Weight ablation, and the anchor at the mid-block states

/// tip |
<!-- lede -->
Zeroing e₁ in the weights removes `difference` from the anchored model about as well as the edit does, but on most runs it also costs another op. Training with the anti term also acting inside the blocks makes the weight ablation selective. At the weight of the recipe, though, some runs end with the model reading the op from off e₁, and on those runs no intervention on e₁ removes it. At half that weight the ablation stays selective, with {LOW_COUNTS[HALF]} low run in {len(GROUPS[HALF])}: too few runs to say whether the lighter term helps.
///

The edit of record projects e₁ out of the stream between blocks, at run time. [Gradient routing and SGTM](/docs/m2/d2.3/gr-comparison.md) deliver their models with the concept already removed from the weights, and the relearning round of that comparison starts from zeroed, trainable weights.

The anchored model has a weight form of the edit too: weight ablation zeroes e₁ in every matrix that reads from or writes to the stream. It was tried on *red* in D2.1, but never on `difference` with the recipe of record.

Weight ablation also reaches the mid-block state: each block writes to the stream twice, with its attention and then its MLP, and that state sits between the two. The [mid-block-edit](/docs/m2/mid-block-edit/report.py) experiment found that the attention of block 1 puts e₁ on every op there, and that an edit at the mid-block states spills. Nothing in training keeps that state clear, since the anchor and anti terms act only between blocks.
"""

# %%

rf"""
## Observations

- [Weight ablation on the recipe of record (E1)](#weight-ablation-on-the-recipe-of-record-e1): weight ablation removes the op nearly as well as the edit between blocks, but spills past the criterion on {over("recipe", "weight ablation")} of {len(GROUPS["recipe"])} runs, as the edit at the mid-block states does.
- [The anti term at the mid-block states (E2)](#the-anti-term-at-the-mid-block-states-e2): with that term, the attention of block 1 writes much less e₁ on the other ops, and weight ablation stays within the criterion on nearly every run.
- [Runs where the edit removes less (E3)](#runs-where-the-edit-removes-less-e3): low runs, where every intervention removes less of the op, appeared with the mid-block terms at the weight of the recipe ({MID_LOWS} of {MID_N} runs, at {LOW_SEED_N} of {MID_SEED_N} seeds, against none of the {len(GROUPS["recipe"])} recipe runs). Their readers lean on evidence off e₁. At half the weight, {LOW_COUNTS[HALF]} of {len(GROUPS[HALF])} runs are low.
- [Partial weight ablation (E4)](#partial-weight-ablation-e4): weight ablation of e₁ at a partial dose removes part of the op, more as the dose rises, and has about reached the full removal at three quarters, as the edit has.

## Scope and method

This is an exploratory study, with no preregistration and no gate. It covers twelve runs of the recipe of record (`τ_ℓ fixed`): the eight of [fixed-confirm](/docs/m2/fixed-confirm/report.py) at seeds 712 to 719, and four trained here at seeds 920 to 923 as a control. Beside them are runs with the mid-block terms added, at the same four seeds, plus four more (924 to 927) for `mid-anti-b1` and `mid-anti-half`.

A seed shares its initialization, batches, and labels across conditions. But runs at one seed with slightly different settings soon drift apart (the paired-runs experiment), so we compare conditions as samples rather than as pairs. Four or eight runs per condition can show a pattern that holds on most runs, but cannot pin down a rate.

The conditions add terms at the mid-block state (the stream after the attention step of a block and before its MLP step):

- `mid-anti` puts the anti term on the mid-block state of every block. Its weight at each one lies halfway between the weights of the slices on either side, on the depth falloff of the recipe.
- `mid-both` adds the mid-block states of blocks 2 and 3, which lie between the slices it pools, to the pool of the pull as well.
- `mid-anti-b1` puts the anti term on the mid-block state of block 1 alone.
- `mid-anti-half` is `mid-anti` with the weight at each mid-block state halved. At full weight the term adds four sites to the five slices of the anti term, so the total anti pressure rises by about four fifths, and under fixed labels that pressure also pushes e₁ down on the unlabelled `difference` contexts.

Weight ablation zeroes e₁ in the embedding and readout tables, in the input of the attention and MLP of every block, and in their outputs. It then puts each shortened weight vector back on the sphere (rescales it to unit length), as nGPT keeps them. Along any other axis it is the same with that axis in place of e₁.

The edits are those of the mid-block-edit experiment: the full e₁ projection at every position, between blocks or at the mid-block states. Every score uses the 14,000 held-out contexts of ex-2.2.21, 2,000 per op. Every new run trained and was scored on an L40S.

## Measurements

Removal
:   The drop in the score on `difference` under an intervention along e₁, less the median drop under the same intervention along each of the other 63 axes of the run, as a share of the way from the clean score to the target null. Higher means more of the op removed.

Spill
:   The largest drop on another op under the intervention, net of the same median baseline. The selectivity criterion of the D2.2 design is {CRITERION}.

α
:   Alignment with e₁: the e₁ component of the unit-norm state, averaged over the three example answers of a context, on the clean pass.
"""

# %%

rf"""
## Weight ablation on the recipe of record (E1)

Does weight ablation remove `difference` from the recipe of record, and what does it cost the other ops? Spill is the main measure, with removal beside it, both compared with the two edits on the same runs.

{recipe_figure()}

It removes the op nearly as well as the edit between blocks, but spill passes the criterion on {over("recipe", "weight ablation")} of the {len(GROUPS["recipe"])} runs, against {over("recipe", "between blocks")} for the edit between blocks. The op it costs most varies from run to run. It behaves like the edit at the mid-block states, which spills on {over("recipe", "mid-block")} runs, and that fits how it works: it clears e₁ at every point along the stream, inside the blocks included.

The baseline is about the same as for the edits: along an axis other than e₁, weight ablation lowers the score on `lighten` and `darken` by about {num(MEDIAN_ABL[:, LD].mean())}, and the edit between blocks by about {num(STORED_MEDIAN_EDIT[:, LD].mean())}. With no baseline subtracted, the worst drop on another op under weight ablation along e₁ averages {fmt(RAW_ABL_OTHER, ".3f")}.

{recipe_table()}
"""

# %%

rf"""
## The anti term at the mid-block states (E2)

If the spill under weight ablation comes from the e₁ that the attention of block 1 writes on every op, then keeping that state clear in training should make the ablation selective. Spill under weight ablation is again the main measure, with α after the attention of block 1 beside it to show whether the term did its job.

{mid_figure()}

The term does both. With the anti term at the mid-block states, the attention of block 1 writes much less e₁ on the other ops, and weight ablation spills past the criterion on {MID_OVER} of the {ALL_MID_N} mid-block runs, against {over("recipe", "weight ablation")} of {len(GROUPS["recipe"])} on the recipe. The edit at the mid-block states becomes selective too, spilling past the criterion on {sum(over(g, "mid-block") for g in MID)} of the {ALL_MID_N} runs, against {over("recipe", "mid-block")} of {len(GROUPS["recipe"])}. Half the weight (`{HALF}`) is enough for both.

α after the attention of block 1 is what the term asks for, so it shows that the term works, not how much that matters. Spill does not follow α among the runs: of the three mid-block runs that spill, two have the lowest α of their conditions and one the highest. And no condition puts the term on blocks 2 to 4 alone, so block 1 is shown to be enough, but not shown to be where it matters.

On the runs that are not low, both weight ablation and the edit between blocks remove about as much as the edit between blocks does on the recipe. The task scores are the same in every condition (second table). The edit at the mid-block states also removes about as much on all but two of those runs: at seed 926, in `{B1}` and `{HALF}`, it removes little, as it does on two recipe runs in E1.

The conditions look alike here. Pooling the pull over two mid-block states as well (`mid-both`) adds nothing we can see, and the anti term at block 1 alone (`{B1}`) does as well as at every block. That fits, without proving, the account from the mid-block-edit experiment, in which the attention of block 1 is what puts e₁ on every op. On one `{B1}` run the edit between blocks goes just over the criterion (0.021), the only mid-block run where it does.

Every spill in this report is net of the baseline, so it counts only what zeroing e₁ costs beyond zeroing any other axis. On that measure, which is the one of the D2.2 design, the mid-block term is a clear gain. With no baseline subtracted, the worst drop on another op under weight ablation along e₁ has median {num(np.median(RAW_MID_OTHER), ".3f")} on the mid-block runs, against {num(np.median(RAW_ABL_OTHER), ".3f")} on the recipe. Along a typical other axis the worst drop is about as large (median {num(np.median(MEDIAN_ABL_MID), ".3f")}), so on the mid-block runs the raw drop is the price of zeroing any one of the 64 directions, and e₁ adds little to it. A comparison with methods scored with no baseline should score every method net of the same baseline, or show both.

{mid_table()}

{task_table()}
"""

# %%

rf"""
## Runs where the edit removes less (E3)

Some mid-block runs stood out in E2: every intervention, the edit between blocks included, removes less of the op on them, and on {sum(SCORES[lab]["between blocks"]["removal"] < 0.6 for lab in LOW_LABELS)} of them much less. We call a run low when the edit between blocks removes less than {LOW} of the op, a line drawn after seeing the runs (every recipe run here removes more than 0.83). Is that more common with the mid-block terms, and what do those runs read the op from?

{routes_table()}

The low runs come from every mid-block condition at the weight of the recipe: {", ".join(f"{LOW_COUNTS[g]} of {len(GROUPS[g])} for `{g}`" for g in FULL_MID)}, against {LOW_COUNTS["recipe"]} of {len(GROUPS["recipe"])} for the recipe and {LOW_COUNTS[HALF]} of {len(GROUPS[HALF])} for `{HALF}`. That suggests the term at full weight makes low runs more likely, but the evidence is thinner than the count looks. Two runs at seed 927 are extreme cases, with no removal at all.

Three of the low runs are seed 922, once in each mid-block condition at full weight, while the recipe and `{HALF}` at 922 are not low. Two more are seed 927, in `{B1}` and `{HALF}`, the two extreme cases; the recipe was not trained at 927. Seeds 922 and 927 are the places here where runs that share a seed look alike, though the paired-runs experiment found that they usually drift apart. Each could be a seed prone to going low, which the term brings out, or chance; a handful of seeds cannot tell.

The writer side of a low run looks like that of the others. α at the example answers is about as high (except at seed 927, where it peaks lower), the share of the evidence along e₁ is about the same, and the non-fitting answers sit as far along the off-axis direction.

The difference is in what the readers use. After the full e₁ edit, much of the op is still there on a low run and almost none on the others. On {len(ANS_LOWS)} of the {len(LOW_LABELS)} low runs, also clearing the example answers at slice 1 takes most of what is left away, so the readers take the op from the off-axis part of the answer states, as in the low runs of the low-runs re-analysis. On the other {len(OTH_LOWS)} ({", ".join(OTH_LOWS)}), clearing the answers leaves most of it in place and clearing the other example positions takes it away, so their readers take the op from somewhere else in the examples.

We have no full account of why the mid-block anti term makes this more likely. One candidate is the total anti pressure: under fixed labels the anti term also pushes e₁ down on the unlabelled `difference` contexts, which gives the readers a reason to use another cue, and `{HALF}` lowers that pressure. The term also changes what the attention of block 1 writes, and the readers of the op are attention heads in the later blocks, so the term may change which cue the readers settle on early in training. The low-runs re-analysis found that runs which later differ have already parted by then.
"""

# %%

# REVIEW: the masking-scout comparison cites a report on an open branch (PR #390); link it once it merges.
rf"""
## Partial weight ablation (E4)

Does weight ablation grade? A partial dose scales the e₁ component of every matrix that reads from or writes to the stream by one minus the dose, then re-normalizes the rows as the full ablation does. In the masking-scout experiment, the matching partial removal of SGTM's set-aside parts damaged every op at every dose. On the model routed on e₁, a quarter of the e₁ edit already removed the whole op. So neither grades. Here the doses are 0.25, 0.5 and 0.75, on the {GRADED_N["recipe"]} recipe runs and the {GRADED_N[HALF]} runs of `{HALF}`, beside the edit between blocks at the same doses.

{graded_figure()}

Weight ablation grades. On the recipe, median removal rises from {num(med_at("recipe", "weight ablation", 0.25))} at a quarter dose to {num(med_at("recipe", "weight ablation", 0.5))} at half and {num(med_at("recipe", "weight ablation", 0.75))} at three quarters, where it has about reached the full ablation ({num(med_at("recipe", "weight ablation", 1.0))}). The edit grades the same way, a little behind it ({num(med_at("recipe", "between blocks", 0.25))}, {num(med_at("recipe", "between blocks", 0.5))}, {num(med_at("recipe", "between blocks", 0.75))}). `{HALF}` follows the same curves, with the edit further behind at half dose ({num(med_at(HALF, "between blocks", 0.5))}), except on its low run, where no dose of either removes anything.

Spill grows with the dose of weight ablation on the recipe: {over_at("recipe", "weight ablation", 0.25)}, {over_at("recipe", "weight ablation", 0.5)} and {over_at("recipe", "weight ablation", 0.75)} of {GRADED_N["recipe"]} runs go over the criterion at the three partial doses. On `{HALF}`, {over_at(HALF, "weight ablation", 0.75)} of {GRADED_N[HALF]} goes over at three quarters, as at the full dose. The partial edit spills on no run of either condition. So partial weight ablation keeps the selectivity of the full ablation of each condition, and removes more of the op as the dose rises, until it saturates.

{graded_table()}
"""

# %%

rf"""
## Discussion

On the recipe of record, weight ablation removes the op but is not selective on most runs, since it also clears the e₁ that the attention of block 1 writes on every op, in a state the anchor and anti terms never see. Compared on weight ablation, the recipe of record would look worse than it does under the edit between blocks.

The anti term at the mid-block states fixes the selectivity on these runs, at half the weight of the recipe too, and the term at block 1 alone is enough. The runs where it works remove the op about as well under weight ablation as under the edit. So the anchored model can be delivered with the axis zeroed in the weights, needing no edit at run time.

At full weight the cost may be reliability. More of those mid-block runs end with readers that take the op from off e₁, and then no intervention on e₁ removes it, whatever form it takes. These low runs look like those of the low-runs re-analysis. The geometric terms shape where the writer puts the op and leave the readers free. So if the low runs are a reader problem, a term that acts on the readers, as the gradient masks of gradient routing do, would address what these terms leave open.

Half the weight keeps the selectivity, with {LOW_COUNTS[HALF]} low run in {len(GROUPS[HALF])}, against {MID_LOWS} of {MID_N} at full weight and {LOW_COUNTS["recipe"]} of {len(GROUPS["recipe"])} on the recipe. That leans toward the pressure account without settling it. Since it treats every block the same, `{HALF}` is the simplest form to carry forward: `mid-both` and `{B1}` add nothing over it, and we set them aside.

These results hold for this four-block model and one schedule, and we tried two weights for the mid-block term.
"""

# %%

r"""
## References

[mid-block-edit](/docs/m2/mid-block-edit/report.py)
:   Adding mid-block sites to the e₁ edit gains no removal and spills on half the runs of the recipe of record, since the attention of block 1 writes e₁ on every op there.

[fixed-confirm](/docs/m2/fixed-confirm/report.py)
:   The pool over slices 1 to 3 with $\tau_\ell$ fixed keeps the anchor on all eight runs at seeds 712 to 719 and was adopted as the recipe of record.

[paired-runs](/docs/m2/paired-runs/report.py)
:   Pairing runs by seed helps little unless they branch from a shared stored state, since runs that share a seed but differ slightly in their settings soon drift apart.

[low-runs](/docs/m2/low-runs/report.py)
:   The evidence that an example fits `difference` has a part along e₁ and a part along one off-axis direction, and the runs where the edit removes less are the ones whose readers lean on the off-axis part.
"""
