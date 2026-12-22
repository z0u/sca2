# ruff: noqa: B018
# title: Gradient masking on our task: SGTM and gradient routing on e₁

# An exploratory study that grows a section at a time: each section runs one of the gradient-masking methods of the
# GR comparison plan (`docs/m2/d2.3/gr-comparison.md`) at one or two fresh seeds, and compares the runs with the stored
# controls and sans-diff runs. `experiment.py` beside this script trains and scores the runs.

import json
import re
import tempfile
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import experiment as ex
from mini.lit import memo, stop
from mini.store import project_store
from sca.anchoring import pool_temperature
from mini.vis import figure_html, light_dark, spread, spread_key, themed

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
ANCHORED_TRAJ = {
    lab: r["traj"] for lab, r in fetch_json(ac.FINISHED_TRAJ_REF).items() if lab.startswith("anneal")
}  # the anchored runs of the same experiment (labels redrawn at every visit), for a reference curve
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
        "removal, quarter": float(net[0, D] / way),
        "spill, quarter": float(net[0, OTHER].max()),
        "baseline": float(np.median(drop[1:], axis=0)[-1, D] / way),
    }


G = {lab: edit_measures(r["axes"]) for lab, r in RUNS.items() if r.get("axes")}
# The anchor under a fixed draw at 1 in 10, the highest label rate the fixed-labels experiment ran.
ANCHOR = [edit_measures(r) for r in fetch_json(ex.fl.AXES_REF)["runs"] if "-r10-" in r["label"]]
ANCHOR50 = [edit_measures(r) for r in fetch_json(ex.fl.AXES_REF)["runs"] if r.get("rate") == "r50"]
CONTROL_EDIT = [edit_measures(r) for r in CONTROL]  # the same edit on the controls, which have nothing placed on e₁
_FL_TRAJ = fetch_optional(ex.fl.FINISHED_TRAJ_REF) or {}


def _emb_alpha_of(traj: dict) -> float:
    a = np.asarray(traj["alpha_other"][-1][0])
    return float(a[np.abs(a).argmax()])


CONTROL_EMB = [_emb_alpha_of(t) for t in CONTROL_TRAJ.values()]
ANCHOR_EMB = [_emb_alpha_of(r["traj"]) for lab, r in _FL_TRAJ.items() if "-r10-" in lab]
ANCHOR50_EMB = [_emb_alpha_of(r["traj"]) for r in _FL_TRAJ.values() if r.get("rate") == "r50"]


def emb_alpha(lab: str) -> float:
    """The mean alignment with e₁ at the position of the embedding slice where it is largest in size, with its sign,
    at the end of training. A token embedding can come to lie along −e₁ as well as along e₁.
    """
    return _emb_alpha_of(RUNS[lab]["traj"])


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
    "gr-push1-r2": "push, weight 0",
    "gr-push175-r2": "push, weight −0.75",
    "gr-hybrid-r2": "hybrid",
    "gr-hybrid-r10": "hybrid, 1 in 10",
    "gr-hybrid-r50": "hybrid, 1 in 50",
    "gr-pull-r50": "pull mask alone, 1 in 50",
    "anchor-r50": "anchor, 1 in 50",
    "anchor-mask-r50": "anchor with the pull mask, 1 in 50",
    "anchor-readers-r50": "anchor with the reader mask, 1 in 50",
    "anchor-both-r50": "anchor with both masks, 1 in 50",
    "gr-equals-r2": "mask at every =, 1 in 2",
    "gr-answers-r2": "mask at the answers, 1 in 2",
    "gr-focus-r2": "focused e₁ gradient, 1 in 2",
    "gr-answers-r50": "mask at the answers, 1 in 50",
    "gr-focus-t03-r2": "focused e₁ gradient, τ 0.3",
    "gr-focus-t1-r2": "focused e₁ gradient, τ 1.0",
    "gr-focus-sharpen-r2": "focused e₁ gradient, τ 1.0 to 0.1",
    "gr-focus-sharpest-r2": "focused e₁ gradient, τ 1.0 to 0.01",
    "gr-select-40-r2": "focused mask, shield, sharp by 40",
    "gr-select-200-r2": "focused mask, shield, sharp by 200",
    "gr-select-40-open-r2": "focused mask, no shield, sharp by 40",
    "gr-select-sharp-open-r2": "focused mask, no shield, sharp from the start",
    "gr-select-slices-open-r2": "focused mask over slices, no shield",
    "gr-select-40-open-kept-r2": "slice by slice, seeds 902 and 903",
    "gr-select-slices-open-kept-r2": "over slices, seeds 902 and 903",
    "gr-select-slices-ramp-r2": "focused mask over slices, ramped",
    "control-r2": "control",
    "gr-select-slices-clean-r2": "ramped, table off the axis",
    "gr-answers-clean-r2": "oracle, table off the axis",
    "gr-select-slices-clean-100-r2": "focus on α, sharp by 100",
    "gr-select-slices-abs-r2": "focus on |α|",
    "gr-select-slices-abs-100-r2": "focus on |α|, sharp by 100",
    "gr-select-slices-abs-step64-r2": "focus on |α|, step at 64",
    "gr-select-slices-abs-from128-r2": "focus on |α|, mask from 128",
    "gr-select-slices-abs-100-ramp100-r2": "focus on |α|, sharp by 100, ramp 100",
    "sgtm-added-r2": "SGTM with added parts",
    "control-added": "enlarged control",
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


def curves_data(
    labels: list[str],
    removed: str = "eem_per_op_removed",
    names: dict[str, str] | None = None,
    by: Callable[[str], str] | None = None,
) -> dict:
    """Expected match along training, on `difference` and averaged over the other ops, grouped by condition: each run
    clean and with the concept removed (the trajectory series *removed*), with its mask strength and push along
    training; beside them the range over the controls, the mean over the anchored runs of the anneal-confirm
    experiment, and the range of the sans-diff runs at the end of training. *by* names the column of a run, where
    the columns are not the conditions.
    """

    def pair(e) -> dict:
        e = np.asarray(e)
        return {"difference": e[:, D].tolist(), "other": e[:, OTHER].mean(axis=1).tolist()}

    def strip(lab: str) -> dict:
        t = RUNS[lab]["traj"]
        lr = (np.asarray(t["lr"]) / np.max(t["lr"])).tolist()
        if RUNS[lab]["kind"].startswith("sgtm"):  # the masks of SGTM are fixed for the whole run
            return {"mask": [1.0] * len(t["epoch"]), "push_hi": None, "push_lo": None, "lr": lr, "tau": None}
        push = np.asarray(t["anti_weight"])
        c = ex.CONDITIONS[RUNS[lab]["kind"]]
        tau = None  # the temperature of a focus on the mask, where the condition sets one
        if c.get("tau") is not None and not c.get("no_mask"):
            tau = [c["tau"]] * len(t["epoch"])
            if "tau_start" in c:
                waited = np.maximum(np.asarray(t["epoch"]) - c.get("focus_delay", 0.0), 0.0)
                tau = pool_temperature(waited, c["tau_start"], c["tau"], c["tau_anneal_end"]).tolist()
        return {
            "mask": t["weight"],
            "push_hi": push.max(axis=1).tolist(),
            "push_lo": push.min(axis=1).tolist(),
            "lr": lr,
            "tau": tau,
        }

    control = [pair(t["eem_per_op"]) for t in CONTROL_TRAJ.values()]
    anchored = [pair(t["eem_per_op"]) for t in ANCHORED_TRAJ.values()]
    epochs = next(iter(CONTROL_TRAJ.values()))["epoch"]
    column = by or (lambda lab: (names or {}).get(RUNS[lab]["kind"], SHOWN[RUNS[lab]["kind"]]))
    columns = list(dict.fromkeys(column(lab) for lab in labels))
    return {
        "control": {
            "epoch": epochs,
            **{
                k: {"lo": np.min([c[k] for c in control], axis=0).tolist(), "hi": np.max([c[k] for c in control], axis=0).tolist()}
                for k in ("difference", "other")
            },
        },
        "anchored": {
            "epoch": next(iter(ANCHORED_TRAJ.values()))["epoch"],
            **{k: np.mean([a[k] for a in anchored], axis=0).tolist() for k in ("difference", "other")},
        },
        "sans": {
            "difference": [float(SANS_CLEAN[:, D].min()), float(SANS_CLEAN[:, D].max())],
            "other": [float(SANS_CLEAN[:, OTHER].mean(axis=1).min()), float(SANS_CLEAN[:, OTHER].mean(axis=1).max())],
        },
        "conditions": [
            {
                "name": name,
                "runs": [
                    {
                        "seed": RUNS[lab]["model_seed"],
                        "epoch": RUNS[lab]["traj"]["epoch"],
                        "clean": pair(RUNS[lab]["traj"]["eem_per_op"]),
                        "removed": pair(RUNS[lab]["traj"][removed]),
                        "strip": strip(lab),
                    }
                    for lab in labels
                    if column(lab) == name
                ],
            }
            for name in columns
        ],
    }  # fmt: skip


CURVES_CAPTION = """
    **What each condition can do along training, with and without {what}.** One column per condition, with its runs
    drawn together; the mark at the end of a line tells the seeds apart (a circle for the first seed, a square for the second). Top
    row: expected match on `difference`. Middle row: the mean over the other six ops. The grey band is the range
    over the eight controls, which train with no anchor and no mask. The dotted line is the mean over eight stored
    runs of the anchor, with labels redrawn at every visit. The bar at the right edge is the range of the sans-diff
    runs at the end of training. Bottom row: the schedules, namely the learning rate as a share of its peak, the
    strength of the mask, the temperature of its focus where it has one, and, where there is a push, its weight at
    the embedding and at the last slice. The curves are measured on 200 held-out contexts per
    op, so they end a little away from the whole-set scores in the table.
"""
CURVES_CAPTION_BRIEF = """
    **What each condition can do along training, with and without {what}.** As the curves figure of E12.
"""
SEED_MARKS = {900: "o", 901: "s", 902: "o", 903: "s"}


@memo
def curves_draw(data: dict, name: str, alt_text: str, what: str, how: str, brief: bool = False) -> str:  # noqa: C901 — one figure
    caption = (CURVES_CAPTION_BRIEF if brief else CURVES_CAPTION).format(what=what, how=how)

    @themed(name=f"masking-scout-{name}-curves", alt_text=alt_text, caption=caption)
    def _plot() -> plt.Figure:  # noqa: C901 — three rows of panels drawn in one pass
        conditions = data["conditions"]
        fig, axes = plt.subplots(
            3, len(conditions), figsize=(max(2.5 * len(conditions), 5.0), 4.6), layout="constrained", sharex=True,
            sharey="row", squeeze=False, height_ratios=(3, 3, 1.1),
        )  # fmt: skip
        c, a, sans = data["control"], data["anchored"], data["sans"]
        neutral = light_dark("#666", "#aaa")
        for j, condition in enumerate(conditions):
            for i, (key, ink) in enumerate((("difference", ink_diff()), ("other", ink_other()))):
                ax = axes[i, j]
                ax.fill_between(c["epoch"], c[key]["lo"], c[key]["hi"], color=ghost(), alpha=0.5, lw=0, zorder=1)
                ax.plot(a["epoch"], a[key], ":", lw=0.8, color=neutral, zorder=2, label="anchor, mean")
                ax.plot([408, 408], sans[key], "-", lw=2.2, color=neutral, zorder=2, clip_on=False, label="sans-diff")
                for run in condition["runs"]:
                    mark = SEED_MARKS.get(run["seed"], "o")
                    for series, style, label in (("clean", "-", "as trained"), ("removed", "--", how)):
                        y = run[series][key]
                        ax.plot(run["epoch"], y, style, lw=1.0, color=ink, zorder=3, label=label)
                        ax.plot(run["epoch"][-1], y[-1], mark, ms=3.2, color=ink, zorder=4, clip_on=False)
                ax.tick_params(labelsize=6)
                if i == 0:
                    ax.set_title(condition["name"], fontsize=7)
                if j == 0:
                    ax.set_ylabel("difference" if key == "difference" else "other ops, mean", fontsize=7)
            ax = axes[2, j]
            for run in condition["runs"][:1]:
                strip = run["strip"]
                ax.plot(run["epoch"], strip["lr"], "-", lw=0.7, color=ghost(), label="learning rate, of its peak")
                ax.plot(run["epoch"], strip["mask"], "-", lw=1.0, color=neutral, label="mask strength")
                if strip["tau"] is not None:
                    ax.plot(run["epoch"], strip["tau"], "-", lw=1.0, color=ink_diff(), label="τ of the focus")
                if strip["push_hi"] is not None and max(strip["push_hi"]) > 0:
                    ax.plot(run["epoch"], strip["push_hi"], "--", lw=0.9, color=neutral, label="push, embedding")
                    ax.plot(run["epoch"], strip["push_lo"], ":", lw=0.9, color=neutral, label="push, last slice")
            ax.set_ylim(-0.08, 1.08)
            ax.set_yticks([0, 1])
            ax.tick_params(labelsize=6)
            ax.set_xlabel("epoch", fontsize=7)
            if j == 0:
                ax.set_ylabel("schedules", fontsize=7)
        axes[0, 0].set_ylim(0, 0.8)
        axes[1, 0].set_ylim(0, 0.8)
        seen: dict[str, Any] = {}
        for ax in (axes[0, 0], *axes[2]):
            for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
                seen.setdefault(label, handle)
        fig.legend(list(seen.values()), list(seen), loc="outside upper center", ncols=4, frameon=False, fontsize=7)
        return fig

    return _plot()


def curves_figure(labels: list[str], name: str, names: dict[str, str] | None = None) -> str:
    data = curves_data(labels, names=names)
    what, how = "the set-aside parts", "the set-aside parts removed"
    alt = """
        With the set-aside parts removed, expected match on difference stays near zero for the whole of every run,
        while the other ops follow the trained model a little way below it. A grid of line charts over 400 epochs,
        one column per condition with its seeds drawn together; the end values are in the table that follows.
    """
    return curves_draw(data, name, alt, what, how)


EDIT_CURVES_LEAD = """
        Under the full e₁ edit, expected match on difference stays near zero for the whole of every run, and the other
        ops fall a long way too: to under half with fixed masks, and to near zero with our schedules.
"""


def edit_curves_figure(
    labels: list[str],
    name: str,
    lead: str = EDIT_CURVES_LEAD,
    by: Callable[[str], str] | None = None,
    brief: bool = False,
) -> str:
    data = curves_data(labels, "eem_per_op_edited", by=by)
    alt = f"""
        {lead.strip()} A grid
        of line charts over 400 epochs, one column per condition with its seeds drawn together; the end values are in the table that follows.
    """
    return curves_draw(data, name, alt, "the $e_1$ edit", "e₁ removed at every slice", brief=brief)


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
            **Removing the set-aside parts by degrees.** Expected match at the end of training against the dose of
            the removal: how far the output of the set-aside parts is turned down, from not at all (0) to switched
            off (1).
        """,
    )
    def _plot() -> plt.Figure:
        runs = data["runs"]
        fig, axes = plt.subplots(1, len(runs), figsize=(2.3 * len(runs), 2.1), layout="constrained", sharey=True)
        for ax, run in zip(np.atleast_1d(axes), runs, strict=True):
            ax.plot(data["doses"], run["difference"], "-o", ms=3, lw=1.0, color=ink_diff(), label="difference")
            ax.plot(data["doses"], run["other"], "-s", ms=3, lw=1.0, color=ink_other(), label="other ops, mean")
            ax.set_title(run["name"], fontsize=7)
            ax.set_xlabel("dose", fontsize=7)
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
        Turning the set-aside parts down part of the way costs the other ops far more than switching them off: their
        mean dips at the middle doses and recovers at full removal. Line charts, one panel per run, at doses
        {", ".join(num(d) for d in data["doses"])}. {rows}.
    """
    return dose_draw(data, name, alt)


def end_table(labels: list[str], caption: str, unmasked: tuple[str, ...] = ()) -> str:
    """The runs as trained and with the set-aside parts removed. *unmasked* runs have nothing to remove."""
    head = [
        "run",
        "`diff`",
        "`diff`, edited ↓",
        "raw removal ↑",
        "task",
        "task, edited",
        "spill ↓",
    ]
    rows = [
        [
            f"control ({len(CONTROL_CLEAN)} runs)",
            spread(CONTROL_CLEAN[:, D]),
            "",
            "",
            spread(CONTROL_CLEAN[:, OTHER].mean(axis=1)),
            "",
            "",
        ],
        [
            f"sans-diff ({len(SANS_CLEAN)} runs)",
            spread(SANS_CLEAN[:, D]),
            "",
            "",
            spread(SANS_CLEAN[:, OTHER].mean(axis=1)),
            "",
            "",
        ],
    ]
    for lab in labels:
        m = M[lab]
        rows.append(
            [
                run_name(lab),
                spread(m["difference"]),
                spread(m["difference, removed"]),
                spread(m["removal"]) if m["difference"] > 0.1 else "",
                spread(m["task"]),
                spread(m["task, removed"]),
                spread(m["spill"]),
            ]
        )
    for lab in unmasked:
        rows.append([run_name(lab), spread(G[lab]["difference"]), "", "", spread(G[lab]["task"]), "", ""])
    return table_html(head, rows, caption)


def edit_table(
    labels: list[str], caption: str, anchor50: bool = False, split: bool = True, controls: Sequence[str] = ()
) -> str:
    """The runs under the full and the quarter edit. *split* gives two narrower tables, for long run names.
    *controls* are runs of this harness with no mask and no term, counted in the control row.
    """
    head = [
        "run", "`diff`", "raw removal ↑", "removal ↑", "task", "task, edited", "spill ↓",
        "removal, quarter edit ↑", "spill, quarter edit ↓", "α at emb",
    ]  # fmt: skip
    keys = ("difference", "raw removal", "removal", "task", "task, edited", "spill", "removal, quarter", "spill, quarter")  # fmt: skip
    control = CONTROL_EDIT + [G[lab] for lab in controls]
    control_emb = CONTROL_EMB + [emb_alpha(lab) for lab in controls]
    rows = [
        [f"control ({len(control)} runs)", *(spread(c[k] for c in control) for k in keys), spread(control_emb)],
        [f"anchor, 1 in 10 ({len(ANCHOR)} runs)", *(spread(a[k] for a in ANCHOR) for k in keys), spread(ANCHOR_EMB)],
    ]  # fmt: skip
    if anchor50:
        rows.append([f"anchor, 1 in 50 ({len(ANCHOR50)} runs)", *(spread(a[k] for a in ANCHOR50) for k in keys), spread(ANCHOR50_EMB)])  # fmt: skip
    for lab in labels:
        rows.append([f"{run_name(lab)}", *(spread(G[lab][k]) for k in keys), num(emb_alpha(lab))])
    if split:
        quarter = "**The same runs under a quarter of the edit**, with the alignment of the embedding slice."
        full = table_html(head[:7], [row[:7] for row in rows], caption)
        return full + "\n\n" + table_html([head[0], *head[7:]], [[row[0], *row[7:]] for row in rows], quarter)
    return table_html(head, rows, caption)


def reference_left(lab: str) -> np.ndarray:
    """What each reference removal (another head with eight units of its own) leaves of `difference`."""
    return np.array(RUNS[lab]["score"]["reference"])[:, D]


E1_HALF = of_condition("sgtm-r2")
E1_ALL = of_condition("sgtm-r1")
E1 = E1_HALF + E1_ALL
E2_FIXED = of_condition("gr-fixed-r2")
E2_SCHED = of_condition("gr-sched-r2")
E2 = E2_FIXED + E2_SCHED
E3_ZERO = of_condition("gr-push1-r2")
E3_NEG = of_condition("gr-push175-r2")
E3_HYBRID = of_condition("gr-hybrid-r2")
E3 = E3_ZERO + E3_NEG + E3_HYBRID
E4_TENTH = of_condition("gr-hybrid-r10")
E4_FIFTIETH = of_condition("gr-hybrid-r50")
E4_PULL = of_condition("gr-pull-r50")
E4 = E4_TENTH + E4_FIFTIETH + E4_PULL
E5_ANCHOR = of_condition("anchor-r50")
E5_MASK = of_condition("anchor-mask-r50")
E5 = E5_ANCHOR + E5_MASK
_READERS = of_condition("anchor-readers-r50")
E6_READERS = [lab for lab in _READERS if lab.endswith(("-s900", "-s901"))]
E7 = [lab for lab in _READERS if lab not in E6_READERS]  # seeds 902 to 917
E6_BOTH = of_condition("anchor-both-r50")
E6 = E6_READERS + E6_BOTH
E8_EQUALS = of_condition("gr-equals-r2")
E8_ANSWERS = of_condition("gr-answers-r2")
E8_FOCUS = of_condition("gr-focus-r2")
E8_FEW = of_condition("gr-answers-r50")
E8 = E8_EQUALS + E8_ANSWERS
E8_TAU = [lab for kind in ("gr-focus-t03-r2", "gr-focus-t1-r2", "gr-focus-sharpen-r2", "gr-focus-sharpest-r2") for lab in of_condition(kind)]  # fmt: skip
E9 = of_condition("sgtm-added-r2")
E12_KINDS = ("gr-select-40-r2", "gr-select-200-r2", "gr-select-40-open-r2", "gr-select-sharp-open-r2", "gr-select-slices-open-r2")  # fmt: skip
E12_SHIELD = [lab for kind in E12_KINDS[:2] for lab in of_condition(kind)]
E12_OPEN = [lab for kind in E12_KINDS[2:] for lab in of_condition(kind)]
E12 = E12_SHIELD + E12_OPEN
E12_KEPT_KINDS = ("gr-select-40-open-kept-r2", "gr-select-slices-open-kept-r2")
E12_KEPT = [lab for kind in E12_KEPT_KINDS for lab in of_condition(kind)]
E13 = of_condition("gr-select-slices-ramp-r2")
E13_PLAIN = of_condition("control-r2")
E14 = of_condition("gr-select-slices-clean-r2")
E15_ORACLE = of_condition("gr-answers-clean-r2")
E15_SLOW = of_condition("gr-select-slices-clean-100-r2")
E15_ABS = of_condition("gr-select-slices-abs-r2")
E15_ABS_SLOW = of_condition("gr-select-slices-abs-100-r2")
E15_STEP = of_condition("gr-select-slices-abs-step64-r2")
E15_LATE = of_condition("gr-select-slices-abs-from128-r2")
E15 = E15_ORACLE + E15_SLOW + E15_ABS + E15_ABS_SLOW
E15_RAMP = of_condition("gr-select-slices-abs-100-ramp100-r2")
E15_WHEN = E15_ABS_SLOW + E15_RAMP + E15_STEP + E15_LATE
E9_CONTROL = of_condition("control-added")
N_DIFF = next(iter(RUNS.values()))["n_anchored"] if RUNS else 0

# %%

# REVIEW: the lede said SGTM with added parts "kept the other ops", which could be taken as the removal sparing them.
# It now says "learned the other ops on both runs", as the E9 line does. Removal still cost them (spill of 0.12 and
# 0.07, against 0.04 and 0.11 in E1). Verify: the E9 table.
# REVIEW: the lede said each method "needed changes to do it without a large cost". E9, the one change tried for SGTM,
# left `difference` learned as slowly as in E1, so the two methods are now described apart. Verify: the E9 table.
# REVIEW: the last sentence of the lede said the routing mask "moved less of the op onto the axis ... none at 1 in
# 50". It now says what the edit removed, and that one routing setup was run at those rates. The edit is the only
# evidence of where the op is (E2), and E4 ran only the shielded fixed-mask setup of E3. Verify: the E4 table.
r"""
# Gradient masking on our task: SGTM and gradient routing on $e_1$

/// tip |
<!-- lede -->
We tried two published methods that confine a concept to one part of a model by masking gradients, SGTM and gradient routing, on the task where the anchor was developed. D2.3 will compare them with Sparse Concept Anchoring, and this report prepares that comparison: it looks for a setup of each method that works on our model, so that the comparison is fair to them. Both removed the `difference` op when half of its contexts were labelled. SGTM did it as published, but the model learned the op more slowly, and adding capacity did not fix that. Gradient routing needed changes to do it without a large cost to the other ops. The main obstacle is specific to our task. The op is never a token, so gradient routing needs a rule for which positions to mask, and the rules we tried find the right positions in some runs only. The observations below give the result of each step.
///

D2.3 will compare Sparse Concept Anchoring with gradient routing and SGTM. The [plan for that comparison](/docs/m2/d2.3/gr-comparison.md) asks for a few short exploratory steps first. That way each masking method gets a careful setup on our model before the comparison is fixed. This report holds those steps, one per section.
"""

# %%

# REVIEW: the E10 line said "the off-axis evidence goes unused under the edit". The off-axis AUC is taken from states
# of the unedited pass, and the edit removes e₁ at every slice, so the line now names both readings; see the note above
# the E10 cell.
# REVIEW: the E6 line said "a labelled context teaches the blocks that read the pulled slices only how to use e₁" and
# "it did no visible harm". The first is now scoped to the task loss and the input weights, and the second to learning,
# with the spill of the reader mask alone on seed 901 named; see the note above the E6 cell.
# REVIEW: the E4 line said "the edit cost the other ops little". Spill on the hybrid at 1 in 10, seed 900, is 0.09,
# against −0.01 to 0.02 for the anchor at that rate and a D2.2 criterion of 0.02, so the line now separates the two
# rates. It also gained "still growing when training ended" (see the note above the E4 cell) and "at other seeds".
# REVIEW: the E11 line set the masked runs against "the low runs without it". Nine of the twelve runs without the
# mask lost as much as the masked runs when the columns were zeroed, so the line now says so; see the note above the
# E11 cell.
rf"""
## Observations

| Section | Masks | Anchor terms | Labels |
| --- | --- | --- | --- |
| E1 | SGTM: an update mask onto set-aside parts | none | 1 in 2, and every context |
| E2 | GR on $e_1$: a backprop mask for the pull, and in one condition for the push | none | 1 in 2 |
| E3 | GR on $e_1$: a backprop mask for the pull; the push as a mask, or as the anti term | anti term, in the hybrid | 1 in 2 |
| E4 | GR on $e_1$: a backprop mask for the pull | anti term, in the hybrid | 1 in 10, 1 in 50 |
| E5 | none, or a backprop mask for the pull | pull and anti terms | 1 in 50 |
| E6 | an update mask on the readers, alone or with the backprop mask for the pull | pull and anti terms | 1 in 50 |
| E7 | an update mask on the readers, at 16 more seeds | pull and anti terms | 1 in 50 |
| E8 | GR on $e_1$: a backprop mask for the pull, at chosen positions only | none | 1 in 2, 1 in 50 |
| E9 | SGTM, with the set-aside parts added to the model | none | 1 in 2 |
| E10 | the runs of E5 to E7, with no new training | pull and anti terms | 1 in 50 |
| E11 | the same runs, with the $e_1$ columns of the reader weights zeroed | pull and anti terms | 1 in 50 |
| E12 | GR on $e_1$: a backprop mask for the pull, with its strength at each position set by the pooling weights | none | 1 in 2 |
| E13 | the mask of E12 over slices, with its strength ramped in over the first epochs | none | 1 in 2 |
| E14 | the mask of E13, with the embedding table held off $e_1$ for the whole run | none | 1 in 2 |
| E15 | the setup of E14 with the oracle mask, with a slower sharpening, with the focus on the magnitude of the alignment, and with both of the last two | none | 1 in 2 |
| E16 | the best condition of E15 with a ramp of 100 epochs, with a step in the focus at epoch 64, and with the mask arriving at epoch 128 | none | 1 in 2 |

/// caption
**What each section uses.** The two kinds of mask are defined in Scope and method.
///

- [SGTM as published, at 1 in 2 labels (E1)](#sgtm-as-published-at-1-in-2-labels-e1): removing the set-aside parts left almost nothing of `difference` on held-out contexts, from the first epochs to the last. This held even though the unlabelled half of the `difference` contexts trained every parameter. The cost was in learning. `difference` ended well under the controls on both runs, and on one run the other ops did too. With every `difference` context labelled, the model never learned the op. Removal by degrees does not work: a partial removal costs every op.
- [Gradient routing on $e_1$, at 1 in 2 labels (E2)](#gradient-routing-on-e_1-at-1-in-2-labels-e2): the $e_1$ edit removed `difference` completely in all four runs, from the first epochs on. But it was not selective. With fixed masks it took away more than half of the other ops. A quarter of the edit already removed the whole op, at much less cost. With our schedules the edit took everything. Most likely the `=` embedding had moved onto $e_1$, so the edit erased the token. Routing moves the op onto $e_1$, and nothing in it keeps the other ops off the axis. The routed runs were also fragile to an edit along any axis. An edit along a typical other axis removed a fifth to a quarter of `difference`, against a tenth in anchored runs.
- [A push for gradient routing (E3)](#a-push-for-gradient-routing-e3): switching off or reversing the gradient through $e_1$ on the other contexts did not make the edit selective. The hybrid combines the pull mask with the anti term of the anchor. Through the middle of training its edit cost the other ops far less than under either mask, but not by the end.
- [Fewer labels (E4)](#fewer-labels-e4): at 1 label in 10 the edit of the hybrid removed under half of `difference`. At 1 in 50 it removed nothing, with or without the anti term. At 1 in 10 the removal was still growing when training ended. In stored runs at other seeds, the anchor removes most of the op at both rates. These runs learned every op as well as the controls. At 1 in 50 the edit cost the other ops almost nothing. At 1 in 10, one run of two spilled several times as much as the anchor.
- [The anchor with a pull mask (E5)](#the-anchor-with-a-pull-mask-e5): two comparisons at 1 label in 50. First, we added the pull term of the anchor to the hybrid of E4. Removal went from nothing to nearly all of the op on both runs, which is evidence that the pull does most of the placing at this rate. Second, we trained the full anchor with and without the pull mask. The mask did no visible harm to learning or to selectivity, and both runs with it reached full removal sooner. One of the two runs without it ended lower, as some stored anchor runs do. Two seeds can't say whether the mask is the reason.
- [A mask on the readers (E6)](#a-mask-on-the-readers-e6): an update mask can reach the readers, which a backprop mask cannot. Take the blocks that read the pulled slices. With this mask, the task loss on a labelled context updates their input weights only where they read $e_1$. We added it to the anchor at 1 label in 50, alone or with the pull mask. It did no visible harm to learning, and all four runs ended with most of the op removed. One run with the reader mask alone spilled 0.04 onto `lighten`. That is more than any stored run of the anchor at this rate (the fixed-labels experiment, on the recipe of record). There are eight runs of the anchor at these seeds. The six with a mask of either kind ended at 0.85 or more, and one of the two without a mask ended at 0.67. That leans toward the masks, but at two seeds it is still within chance.
- [More seeds of the reader mask (E7)](#more-seeds-of-the-reader-mask-e7): sixteen more runs of the anchor with the reader mask all ended with most of the op removed. With the two runs of E6, eighteen of eighteen ended at 0.87 net or more, where three of the ten anchor runs with no mask ended at 0.67 or less. A few masked runs spilled more than the anchor does; the anti weights were tuned without the mask.
- [Gradient routing at chosen positions (E8)](#gradient-routing-at-chosen-positions-e8): the masks of E2 covered every position of a labelled context. With the mask at the example answers alone, routing with no anchor terms learned every op as the controls do, and the edit removed most of `difference` with more spill than the anchor. The positions came from an oracle that knows the corpus layout. When the pooling weights of the anchor chose the positions in place of the oracle, one token embedding moved onto the axis and the edit erased every op, at every temperature tried. And at 1 label in 50 the mask at the answers removed nothing.
- [SGTM with added parts (E9)](#sgtm-with-added-parts-e9): with the set-aside head and units added to the model, both runs learned the other ops, and removal stayed complete. `difference` was learned as slowly as in E1, though the enlarged model learns it at the usual pace when no mask is on.
- [The off-axis evidence in a masked run (E10)](#the-off-axis-evidence-in-a-masked-run-e10): in the runs with the reader mask, the evidence for `difference` is off the axis as much as in the other anchor runs, and the edit still removes nearly all of the op. So the mask did not visibly change what is written at the example answers, and the op does not survive the edit on the off-axis evidence. These measurements can't say whether that evidence goes unused under the edit or is no longer written once $e_1$ is gone.
- [Readers that cannot see $e_1$ (E11)](#readers-that-cannot-see-e_1-e11): zeroing the $e_1$ columns of the reader input weights, with the stream left alone, removed as much of `difference` as the full edit in every run. With the reader mask the readers depended on $e_1$ for nearly all of the op, as they did in most runs without it; in the three low runs, about a quarter of the op got through another way.
- [A focused mask (E12)](#a-focused-mask-e12): the pooling weights of the anchor set the strength of the backprop mask at each position, so the rest of a labelled context keeps its gradient as under the oracle of E8. With the embedding table open to labelled contexts, the mask ended at the example answers in eight of ten runs. The edit was selective in few of them: three removed at least 0.85 of the op at a spill of 0.15 to 0.32, against 0.04 and 0.13 for the oracle, and at two of the four seeds a syntax token embedding ended along $-e_1$ and the edit erased every op.
- [A ramp on the mask strength (E13)](#a-ramp-on-the-mask-strength-e13): the focused mask of E12 over slices, with its strength ramped in as the anchor ramps its pull weight. At two seeds the edit was as selective as the best run of E12. At the other two a syntax token embedding ended along $-e_1$ again. Controls at those two seeds show a small lean of that embedding in the first epochs, which plain training removes; with the mask it grew, even while the mask was weak. So the ramp did not prevent the latch.
- [The embedding table held off the axis (E14)](#the-embedding-table-held-off-the-axis-e14): the token embeddings that latched began with a small chance component along $-e_1$ at initialization. With every token embedding held at zero on $e_1$ for the whole run, no run could latch, and the edit cost the other ops little in all four runs. Removal then followed where the mask ended: most of the op where it ended at the answers (two runs), less where it ended at `=` or at an operand.
- [The sign of the placement (E15)](#the-sign-of-the-placement-e15): routing placed `difference` at the answers along $e_1$ in some runs and along $-e_1$ in others, and the focus of E12 to E14 follows the signed alignment, so it missed the answers where they leaned negative. With the focus on the magnitude of the alignment, the mask ended at the answers in three of four runs, of either sign, and at the operands in the fourth. When that focus also sharpened later, by epoch 100 in place of epoch 40, the mask ended at the answers in four of four runs, and the edit removed most of the op at a spill near that of the oracle.
- [When the focus decides and when the mask arrives (E16)](#when-the-focus-decides-and-when-the-mask-arrives-e16): a longer ramp on the mask strength and an abrupt sharpening at epoch 64 did no better than the best condition of E15. With a mask that arrived only at epoch 128, after most of the op was learned, the edit still came to remove the op within some 30 epochs, at more cost to the other ops.

## Scope and method

This is an exploratory study, with no preregistration and no gate. Every run uses the model, corpus, batches, and learning-rate schedule of the recipe of record, for 400 epochs. E1 and E2 leave out the anchor terms and use a masking method in their place. The hybrid of E3 and E4 keeps the anti term. E5 to E7 keep both anchor terms, with a mask in all but two runs of E5, and E10 and E11 score those runs again. The other sections have no anchor terms. Each run draws its labels once and keeps them for the whole run, at the rate each section names. Most conditions run at seeds {ex.SEEDS[0]} and {ex.SEEDS[1]}. E12 to E16 add 902 and 903 for some or all of their conditions, and E7 runs 902 to 917. They are kept apart from the seeds of D2.2 and of the comparison D2.3 will run.

Most conditions have one to four runs. So a difference means something only when it is large compared with the range of two sets of stored runs. The controls are the {len(CONTROL_CLEAN)} runs of the anneal-confirm experiment that train with no anchor and no mask. The sans-diff runs are the {len(SANS_CLEAN)} runs of the filtered-corpus experiment that train with no loss on `difference` contexts. They are the model a perfect filter would give, and so the target for any removal.

SGTM
:   Selective gradient masking (Shilov, Cloud et al. 2025). A few parts of the model are set aside for the concept: here one attention head of eight and 8 of the 256 MLP units, in every block. A context labelled `difference` updates only those parts. A context labelled "not `difference`" (one in ten of the other contexts) runs with those parts switched off, so the rest of the model learns to work without them. Every other context trains as usual. Removal switches the set-aside parts off for good.

GR on $e_1$
:   Gradient routing (Cloud et al. 2024), set up as a twin of the anchor. Take a context labelled `difference`. Its gradient flows back through the residual stream (the running state that each block reads from and adds to). At slices 1 to 3, the gradient keeps only its component along $e_1$, the first axis of the stream. So whatever that context teaches the earlier blocks and the embedding table to write, they write onto $e_1$. The forward pass is unchanged. Removal is the edit of the anchor: take the $e_1$ component off every state at every slice.

Both methods are gradient routing in the broad sense: a mask on gradients decides where a concept is learned. Neither paper names the two kinds of mask apart, so we name them by what they limit.

Backprop mask
:   A mask on the gradient as it flows back through a state. It limits what everything upstream of that state can learn from the context. GR on $e_1$ uses one, at slices 1 to 3.

Update mask
:   A mask on the gradient of a parameter, applied just before the update. It limits that parameter alone, and nothing upstream of it. SGTM uses one, on every parameter outside the set-aside parts.

Two more terms come up from E8 on.

Oracle mask
:   A backprop mask at the example answers alone, placed from the known layout of a line. No method could use it on real text; it shows what the mask can do when its positions are right.

Focus
:   The rule that sets the strength of a backprop mask at each position, and from E12 at each slice, from the states of the context itself: a state has the whole mask when it lies furthest along $e_1$ in its context, and less the further it is behind. A temperature sets how fast the strength falls off behind the leader. It is soft at 1, where nearly every position is masked, and sharp at 0.1; "sharp by 100" means it reaches 0.1 at epoch 100.

Labels are given as rates: 1 in 2 means half of the `difference` contexts are labelled. The papers mostly test high rates. SGTM labels 60% or more of its forget data (the data the model should later lose). The unlearning runs of the GR paper sweep the share of forget stories that are labelled. Its one test of very sparse labels is in reinforcement learning, with oversight on 1% to 10% of episodes. The anchor was developed at 1 in 50.

## The measurements

Every measurement is taken on the 14,000 held-out contexts of ex-2.2.21, which no run trains on, so none of them has a label.

Expected match
:   How often the model gives the right answer to the query of a context. An answer counts as right when the op of the context could have produced it. Earlier reports call it expected exact match, or EEM. It is given per op, or as a mean over ops.

Task {{.manual}}
:   Expected match on the clean pass, averaged over the six ops other than `difference`.

Raw removal
:   How far the score on `difference` drops when the method removes the concept. It is a share of the distance from the clean score to the target null, which is the score of a model that knows every op but `difference`. Higher is better, and 1 is the whole way.

Removal
:   Raw removal minus a baseline, as in D2.2. For the $e_1$ edit, the baseline is the median drop when the same edit is made along each of the other 63 axes.

Spill
:   How much the edit costs the other ops: the largest drop on any other op, over four doses of the edit, minus the same baseline. Lower is better; the D2.2 criterion for the anchor was 0.02.

Dose
:   How much of a removal is applied, from none (0) to all of it (1): the share of the $e_1$ component taken off, or how far the output of the set-aside parts is turned down.

SGTM is scored with raw removal and raw spill (E1). Its nearest baseline would be the drop from removing another head along with eight units of its own. But that removal takes half or more of every op away, so subtracting it would say little.
"""

# %%

if not E1:
    stop("Results to come.")

# REVIEW: "about a hundred epochs late" (other ops, seed 900) became "later than all but the slowest control". The
# mean over the other ops first passes 0.45 at epoch 208 in that run and at epochs 84 to 204 in the eight controls
# (control seed 712 at 204), so the run is about 80 epochs behind the typical control and level with the slowest.
# Verify: `eem_per_op` in the run trajectory against `CONTROL_TRAJ`.
_half, _all = [M[lab] for lab in E1_HALF], M[E1_ALL[0]]
_seeds = [RUNS[lab]["model_seed"] for lab in E1_HALF]
_n_lab = round(RUNS[E1_HALF[0]]["n_labelled"], -2)
_ctl_d, _sans_d = span(CONTROL_CLEAN[:, D]), span(SANS_CLEAN[:, D])
_half_d, _half_removed = both(m["difference"] for m in _half), both(m["difference, removed"] for m in _half)
_spill = span(M[lab]["spill"] for lab in E1).replace(" to ", " and ")
_short = span(SANS_CLEAN[:, OTHER].mean() - M[lab]["task, removed"] for lab in E1)
_partial = num(max(M[lab]["spill, partial"] for lab in E1))
_ref_left = span(v for lab in E1_HALF for v in reference_left(lab))
_table_caption = f"""
**Each run at the end of training, beside the stored runs.** Expected match on the held-out contexts. "Edited" is the
model with the set-aside parts switched off. Task is the mean over the six other ops. {spread_key("seeds", "A stored row gives")}
"""

rf"""
## SGTM as published, at 1 in 2 labels (E1)

*Uses: SGTM (an update mask onto set-aside parts). No anchor terms. Labels at 1 in 2, and on every context.*

Does SGTM, set up as its paper describes and scaled to our model, localize `difference` here? We started generous, with a label on one `difference` context in two (about {_n_lab:,} of {N_DIFF:,}). That is near the edge of the range the paper tested. One more run labelled every `difference` context, to show what the method does when no label is missing.

{curves_figure(E1, "e1")}

Removal worked throughout training. With the set-aside parts removed, the two runs at 1 in 2 scored {_half_removed} on `difference` at the end, where sans-diff runs score {_sans_d}. The dashed line in the top row never leaves the floor, so at no point could the rest of the model produce `difference` on its own. Expected match is a strict measure, though. It shows that the rest of the model cannot give the answers, which is less than showing that it holds nothing about the op.

The paper calls this absorption. The unlabelled half of the `difference` contexts updated every parameter, yet what they taught still came to depend on the set-aside parts. (Depending on them is not quite the same as living in them; see the end of this section.)

The cost was in how fast the model learned. The controls reach about 0.5 on `difference` within about 60 epochs. The SGTM runs climbed slowly for the whole run and ended at {_half_d}, against {_ctl_d} for the controls. The curves look as if they would level off below the controls, though the decaying learning rate makes that hard to judge.

On seed {_seeds[0]} the other ops ended inside the control range, though they got there later than all but the slowest control. On seed {_seeds[1]} they ended far under it: the three HSV ops had not yet been learned by epoch 400. Controls learn in steps too, but none of the eight is that late.

{end_table(E1, _table_caption)}

With every context labelled, the model never learned `difference`: it ended at {num(_all["difference"])} with nothing removed. One head and eight units per block seem too little to learn the op when the rest of the model gets no update from it. So at full labels SGTM acted here as a filter, and removal had nothing to remove. It follows that at 1 in 2 the labelled half could not have taught the op alone. The unlabelled half had to teach the rest of the model.

Removal also cost the other ops something, on top of the slower learning. The spill was between {_spill} over the three runs. After removal every run was short of sans-diff on the other ops, by {_short}.

{dose_figure(E1, "e1")}

Removal by degrees does not work. Turning the output of the set-aside parts down by a quarter or a half cost the other ops far more than switching them off (a drop of up to {_partial} on one op). That may be because the model has only ever run with those parts fully on or fully off, so the states in between are new to it. D2.2, by contrast, graded the anchor edit by dose.

What we make of it. SGTM does what it sets out to do on this task at 1 in 2. After removal the model scores on `difference` like one that never saw it. On seed {_seeds[0]} it is close to such a model on the other ops too. Two things qualify that.

First, the cost in learning. The size of the set-aside parts may explain it: one head is an eighth of our attention, where it was a thirty-second in the paper. If so, a smaller set-aside part, or one in fewer blocks, would cost less. E9 tries a set-aside part that is added to the model.

Second, what "localized" means. Removing any other head, with eight units of its own, typically took half or more of every op away, `difference` included. So `difference` failing without the set-aside head does not by itself show that the op lives there. It may be that only the other ops were trained to survive the removal.

The set-aside removal is the more complete, though. Over the two runs the other removals left {_ref_left} of `difference` standing, and the set-aside removal left {_half_removed}. The outcome is the same either way. A probe for the op after removal, or relearning, would tell the two explanations apart.
"""

# %%

if not E2:
    stop("Results to come.")

# REVIEW: the claims review found that the full edit undersells the fixed masks and oversells the comparison with the
# anchor, and the section now says both. At a quarter of the edit the fixed-mask runs already lose all of
# `difference` with a much smaller spill; and net of the baseline, removal is inside the anchor range, because an edit
# along a typical other axis also removes a fifth to a quarter of `difference` in the routed runs. Verify: the
# quarter-edit and removal columns of the E2 table, and `edit_measures(...)["baseline"]`.
# REVIEW: "about half of the other ops" became "more than half" for the fixed masks. Task went 0.51 to 0.22 on seed
# 900 and 0.50 to 0.11 on seed 901 under the full edit, a loss of 57% and 78%. Verify: the "task" and "task, edited"
# columns of the E2 table.
# REVIEW: "focusing probably feeds it" was withdrawn. With fixed masks and no focusing the `?` embedding reached
# α 0.89 at epoch 40 on seed 901 before easing to 0.45, and the two conditions differ in ramp, focusing and push at
# once. Verify: `alpha_other` at slice 0 along the trajectory of the fixed-mask run at seed 901.
_g_fixed, _g_sched = [G[lab] for lab in E2_FIXED], [G[lab] for lab in E2_SCHED]
_g_all = _g_fixed + _g_sched
_raw = span(g["raw removal"] for g in _g_all)
_net = span(g["removal"] for g in _g_all)
_base = span(g["baseline"] for g in _g_all)
_g_d = span(g["difference"] for g in _g_all)
_g_task = span(g["task"] for g in _g_all)
_ctl_task = span(CONTROL_CLEAN[:, OTHER].mean(axis=1))
_fixed_edited, _sched_edited = both(g["task, edited"] for g in _g_fixed), both(g["task, edited"] for g in _g_sched)
_fixed_task = both(g["task"] for g in _g_fixed)
_fixed_q_rem, _fixed_q_spill = (
    both(g["removal, quarter"] for g in _g_fixed),
    both(g["spill, quarter"] for g in _g_fixed),
)
_fixed_spill = both(g["spill"] for g in _g_fixed)
_emb_sched = both(emb_alpha(lab) for lab in E2_SCHED)
_anchor_raw, _anchor_net = span(a["raw removal"] for a in ANCHOR), span(a["removal"] for a in ANCHOR)
_anchor_base = span(a["baseline"] for a in ANCHOR)
_margin = num(max(RUNS[lab]["traj"]["m_span"][-1] for lab in E2), ".3f")
_edit_caption = f"""
**Each run at the end of training, beside the stored runs.** Expected match on the held-out contexts, and the $e_1$
edit scored as in D2.2. Task is the mean over the six other ops, as trained and under the full edit. The quarter edit
takes a quarter of the $e_1$ component off. "α at emb" is the mean alignment with $e_1$ at the position of the embedding slice
where it is largest in size, with its sign. The anchor runs are those of the fixed-labels experiment at 1 label in 10.
{spread_key("seeds", "A stored row gives")}
"""

rf"""
## Gradient routing on $e_1$, at 1 in 2 labels (E2)

*Uses: GR on $e_1$ (a backprop mask). No anchor terms. Labels at 1 in 2.*

Does routing the gradient of the labelled contexts through $e_1$ put `difference` there, so that the edit of the anchor removes it? We ran GR on $e_1$ two ways, at the same label rate and seeds as E1.

With fixed masks, we followed the stream experiment of the GR paper. Routing runs at full strength from the first step, and nothing is done to the other contexts. One thing differs. The paper masks only at the positions that predict its target token. Our labels cover a whole context, so the mask is the same at every position of a labelled context. E8 tries masks at chosen positions.

With our schedules, a twin of the anchor, three things change:
(a) Routing ramps in to full strength over 40 epochs and eases off over the last 40.
(b) Each labelled context focuses its routed gradient on the positions and slices whose states already lean toward $e_1$. The pull term of the anchor already has such weights: it scores each position and slice by how far the state is from $e_1$, and a softmin (a smooth version of "pick the closest") turns the scores into weights that favor the closest. Routing reuses those weights, with both temperatures fixed at 0.1.
(c) On every other context, the gradient through $e_1$ is turned down by the weight of the anti term. Like that term, this makes it more costly for the model to use $e_1$.[^push]

[^push]: Push schedule: 0.25 at first. By epoch 360 it has eased to 0.2 at the embedding and 0.03 at the last slice. A push of 0.25 leaves 75% of the gradient through $e_1$; a labelled context at full routing keeps all of it. These weights were tuned for a term in the loss. Their timing may suit a mask too, but there is no reason their size should. E3 tries a push at full size.

{edit_curves_figure(E2, "e2")}

The full edit removed `difference` completely, in all four runs and from early on. Raw removal was {_raw}, so the edited model scores what a model that never learned the op would. But the edit removed a great deal else too. With fixed masks the other ops fell from {_fixed_task} to {_fixed_edited}. With our schedules they fell to zero ({_sched_edited}).

{edit_table(E2, _edit_caption)}

With fixed masks, a much lighter edit does nearly as well. Taking a quarter of the $e_1$ component off already removed all of `difference` (removal of {_fixed_q_rem}). Its spill was {_fixed_q_spill}, where the full edit spilled {_fixed_spill}. So the op depends on $e_1$ far more than the other ops do, and that is the best evidence here that routing moved it. The spill is still several times that of the anchor.

Two measurements temper this. First, net of the baseline, removal was {_net}, inside the range of the anchor ({_anchor_net}). That is because the routed runs are fragile to an edit along any axis. An edit along a typical other axis removed {_base} of `difference`, against {_anchor_base} in the anchor runs.

Second, the states of `difference` contexts do not lean toward $e_1$ more than those of other contexts (alignment with $e_1$, the α of earlier reports, ended at most {_margin} higher on `difference` contexts than on the others). Routing does not ask for that lean, so this does not contradict the edit. But it leaves the edit as the only evidence of where the op is.

With our schedules the edit says nothing about where the op is, because it erases a token. From about epoch 20 on, the embedding slice at the query `=` lies almost wholly on $e_1$ (α of {_emb_sched}), and the answer is scored at that token. We met this with the anchor, in the spill-by-position experiment, and called it a latch: one token embedding comes to lie on $e_1$, and the edit then erases that token on every context.

We can't say which of the three changes brought it on. With fixed masks, on seed 901, a token also went nearly onto the axis and then eased off. With our schedules it stayed.

Why do the other ops use $e_1$ with fixed masks? These runs can't separate two explanations. One: nothing in that setup keeps other ops off the axis, and the labelled contexts send all of their gradient there, so it may simply become an axis everything uses. Two: the route may be through the embedding table. On a labelled context, the table receives only the gradient that came back through the $e_1$ component of slice 1. Each block adds its output to the state it was given, so much of that gradient passes straight back through the blocks to the $e_1$ component of the embeddings. The color embeddings came to share a component there, and over the four runs spill went up with α at the embedding.

The runs learned `difference` more slowly than the controls ({_g_d}, about where SGTM ended on seed 900), and the other ops ended a little short of them ({_g_task} against {_ctl_task}).

What we make of it. Going by the quarter edit, routing moved `difference` onto $e_1$. It did nothing to keep the other ops off the axis. In the terms of the plan, these are the pull and the push. The pull mask does its part; a push at the weights of the anti term does not.

Does routing leave less for the readers off the axis than the anchor does? That can't be judged until the edit is selective. Also, these runs used five times the labels of the anchor runs beside them.

The mask acts on the writers only. A block that reads the routed slices keeps its full gradient. [Why the mask leaves the readers free](#why-the-mask-leaves-the-readers-free) explains this with a diagram.
"""

# %%

if not E3:
    stop("Results to come.")

_h = [G[lab] for lab in E3_HYBRID]
_z = [G[lab] for lab in E3_ZERO]
_n = [G[lab] for lab in E3_NEG]
_mask_spill = span(g["spill"] for g in _z + _n)
_mask_edited = span(g["task, edited"] for g in _z + _n)
_mask_task = span(g["task"] for g in _z + _n)
_h_spill, _h_q_spill = both(g["spill"] for g in _h), both(g["spill, quarter"] for g in _h)
_e3_lead = """
Five runs with a push. With either mask the edited curves fall to near zero on difference and on the other ops alike.
In the two hybrid runs the edited curve of the other ops stays near the trained one through the middle of training and
falls away later.
"""
_e3_caption = """
**Each run at the end of training, beside the stored runs.** As the table of E2. Every run here has fixed masks, no
focusing, and the embedding table shielded from the labelled contexts.
"""


def _mid(lab: str, lo: float, hi: float) -> tuple[float, float, float, float]:
    """Means over epochs *lo* to *hi* of the trajectory: `difference` and the other ops, as trained and edited."""
    t = RUNS[lab]["traj"]
    ep, e, ed = np.array(t["epoch"]), np.array(t["eem_per_op"]), np.array(t["eem_per_op_edited"])
    w = (ep >= lo) & (ep <= hi)
    return (
        float(e[w][:, D].mean()),
        float(ed[w][:, D].mean()),
        float(e[w][:, OTHER].mean()),
        float(ed[w][:, OTHER].mean()),
    )


_mid_runs = [_mid(lab, 100, 200) for lab in E3_HYBRID]
_mid_d = both(m[0] for m in _mid_runs)
_mid_d_ed = both(m[1] for m in _mid_runs)
_mid_o = both(m[2] for m in _mid_runs)
_mid_o_ed = both(m[3] for m in _mid_runs)

rf"""
## A push for gradient routing (E3)

*Uses: GR on $e_1$ (a backprop mask for the pull; the push as a mask, or as the anti term of the anchor). Labels at 1 in 2.*

Can a push make the $e_1$ edit selective? We tried three pushes, on fixed masks with no focusing, at the same label rate. Two are masks, as in the GR paper. On every context with no label, the gradient through $e_1$ is either switched off (a weight of 0) or reversed (a weight of −0.75, the value in the Expand-Route-Ablate runs of that paper).

The third is the hybrid: the pull mask, with the anti term of the anchor in the loss on its usual schedule. Since E2 pointed at the embedding table, in all three a labelled context no longer updates it.

{edit_curves_figure(E3, "e3", _e3_lead)}

Neither mask helped. The full edit still took the other ops from {_mask_task} down to {_mask_edited} (a spill of {_mask_spill}), as bad as with no push at all.

{edit_table(E3, _e3_caption)}

With the reversed push, a token embedding ended along $-e_1$ (the last column of the second table). A latch can have either sign.

We think this reflects what a mask on the gradient can and can't do. It stops the other contexts from teaching the writers to put anything on $e_1$. But the same weights serve every context, and a `difference` context looks like any other until its examples have been read.

So the labelled contexts teach the writers to put something on $e_1$, and in the forward pass that something is there on the other contexts too. Their readers are free to use it. A mask changes no state, so it cannot take that away. The anti term can, since it is a cost on the states themselves.

The hybrid shows that for a while. In the middle of training (epochs 100 to 200) the edit took `difference` from {_mid_d} to {_mid_d_ed}. It cost the other ops much less: {_mid_o_ed} against {_mid_o} as trained.

It did not last. On seed 901 the query `=` embedding moved onto $e_1$ between epochs 200 and 300, and the edit then erased everything (the latch again). This happened even though no labelled context was updating the table. On seed 900 the other ops under the edit sagged over the last 100 epochs, with no latch to explain it. The runs ended with a spill of {_h_spill}.

What we make of it. For the push, a geometric term (a cost on the states themselves) does something a mask does not. The hybrid of the pull mask with the anti term is the only form here that was selective at any point. It was not stable, and nothing in these runs says yet whether it can be made so. Shielding the embedding table from the labelled contexts was not enough to stop the latch.
"""

# %%

if not E4:
    stop("Results to come.")

_t, _f, _p = [G[lab] for lab in E4_TENTH], [G[lab] for lab in E4_FIFTIETH], [G[lab] for lab in E4_PULL]
_t_raw, _t_net, _t_spill = (both(g[k] for g in _t) for k in ("raw removal", "removal", "spill"))
_f_raw = span(g["raw removal"] for g in _f + _p)
_f_net = span(g["removal"] for g in _f + _p)
_f_spill = span(g["spill"] for g in _f + _p)
_a50_net, _a50_raw = span(a["removal"] for a in ANCHOR50), span(a["raw removal"] for a in ANCHOR50)
_e4_d = span(g["difference"] for g in _t + _f + _p)
_e4_task = span(g["task"] for g in _t + _f + _p)
_ctl_d = span(CONTROL_CLEAN[:, D])
_n_t = both((RUNS[lab]["n_labelled"] for lab in E4_TENTH), ",.0f")
_n_f = both((RUNS[lab]["n_labelled"] for lab in E4_FIFTIETH), ",.0f")
_e4_caption = """
**Each run at the end of training, beside the stored runs.** As the table of E2, with the anchor at 1 label in 50
added. Every run here has fixed masks, no focusing, and the embedding table shielded from the labelled contexts.
"""

_e4_lead = """
        Under the full e₁ edit, expected match on difference stays well above zero in every run. At 1 label in 10 the
        edited curve stops rising near 0.5, and on seed 900 falls back to 0.4, while the trained curve keeps rising, so the gap between them widens to the
        end of training; at 1 in 50 the edited curve follows the trained one just below it. The other ops are nearly
        the same with and without the edit.
"""

# REVIEW: claims review of E4. Each item changes what the section asserts.
# (1) Added that at 1 in 10 the gap between the trained and edited curves was still widening at epoch 400. Means of
#     trained minus edited `difference` over 50-epoch windows from epoch 100: 0.11, 0.14, 0.17, 0.20, 0.27, 0.32 on
#     seed 900 and 0.14, 0.17, 0.19, 0.21, 0.24, 0.26 on seed 901; at 1 in 50 the same gap is flat (about 0.03, 0.055,
#     and 0.02 for the three runs). So "under half" is the value at epoch 400, and the explanation paragraph now names
#     slower placement beside a lower ceiling. Verify: `traj["eem_per_op"]` against `traj["eem_per_op_edited"]`.
# (2) The 1 in 50 comparison set raw removal beside the net removal of the anchor; the net value is now given too.
# (3) "What we make of it" said "the routing mask needs a high label rate to place the op, and the geometric pull does
#     not ... the pull places the op". It is now scoped to the setup of E3 and to 400 epochs, and the role of
#     the pull is given as fitting the comparison. The anchor runs are stored runs at seeds 712 to 719 that differ from
#     the hybrid in schedule and focusing as well as in the pull, and no run here adds the pull to routing. Verify: a
#     run with the pull added to the mask, or the anchor with the pull removed, at 1 in 50 would isolate it.
# (4) The alt text of the E4 figure had the headline of the E2 figure ("stays near zero ... other ops fall a long
#     way"), which is the opposite of what E4 shows. `edit_curves_figure` now takes the headline; E3 still has the E2
#     one.
rf"""
## Fewer labels (E4)

*Uses: GR on $e_1$ (a backprop mask for the pull), with the anti term of the anchor in the hybrid. Labels at 1 in 10 and 1 in 50.*

Does the pull mask still move the op onto $e_1$ with fewer labels? We ran the hybrid of E3 at 1 label in 10 ({_n_t} labelled contexts of {N_DIFF:,d}) and at 1 in 50 ({_n_f}). At 1 in 50 we added one more run with the pull mask alone, so that the effect of the anti term can be told apart from that of the label rate.

{edit_curves_figure(E4, "e4", _e4_lead)}

The edit removed less with each step down in label rate. This is clearest on raw removal and on the quarter edit. At 1 in 10, raw removal was {_t_raw} ({_t_net} net of the baseline), against {_anchor_net} net for the anchor at that rate. At 1 in 50 it was {_f_raw} in all three runs ({_f_net} net), with the anti term and without it. The anchor removes {_a50_net} net at that rate.

At 1 in 10, on both seeds, the gap between the trained and edited curves was still widening when training ended. So a removal of under half is where the runs stood at epoch 400, and a longer run might remove more. At 1 in 50 the gap was flat from epoch 100 on.

{edit_table(E4, _e4_caption, anchor50=True)}

The other measurements improved as the edit removed less. `difference` ended at {_e4_d} and the other ops at {_e4_task}, both inside the ranges of the controls ({_ctl_d} and {_ctl_task}). So the slow learning of E2 and E3 went away. Spill was {_t_spill} at 1 in 10 and {_f_spill} at 1 in 50, and no token embedding came to lie on $e_1$.

One explanation fits all three rates, though these runs don't test it. The mask asks for nothing on $e_1$; it only limits what the labelled contexts can teach. The unlabelled `difference` contexts teach the op with their full gradient, wherever that leads. What they teach serves the labelled contexts too.

So the fewer the labelled contexts, the less loss is left on them to send along the axis. That could mean the op is placed more slowly, or that less of it is ever placed. The widening gap at 1 in 10 fits either. The pull of the anchor works differently. It is a cost on the states of the labelled contexts, and it stays in force however well the op has been learned elsewhere.

At 1 in 10, the effect of the anti term is not separated from that of the label rate, since no run there has the pull mask alone. At 1 in 50, the run without the anti term removed as little as the two with it.

What we make of it. On this task the backprop mask, set up as in E3, placed the op within 400 epochs only at a high label rate. The anchor places it at both lower rates. But the anchor runs are stored ones at other seeds, and they differ from the hybrid in schedule and focusing as well as in the pull.

So these runs fit the idea that the pull does the placing at the label rates the comparison will use, without isolating it. [E5](#the-anchor-with-a-pull-mask-e5) adds the pull to routing. It also asks the reverse: does a mask on the labelled contexts add anything to the full anchor?
"""

# %%

if not E5:
    stop("Results to come.")

_a5, _m5 = [G[lab] for lab in E5_ANCHOR], [G[lab] for lab in E5_MASK]
_a5_net, _a5_raw = both(g["removal"] for g in _a5), both(g["raw removal"] for g in _a5)
_m5_net, _m5_raw = both(g["removal"] for g in _m5), both(g["raw removal"] for g in _m5)
_e5_spill = span(g["spill"] for g in _a5 + _m5)
_e5_d, _e5_task = span(g["difference"] for g in _a5 + _m5), span(g["task"] for g in _a5 + _m5)
_h50_net = both(G[lab]["removal"] for lab in E4_FIFTIETH)


def _floor_epoch(lab: str) -> str:
    """The first recorded epoch from which `difference` under the edit stays below 0.05, or a dash if it never does."""
    t = RUNS[lab]["traj"]
    ep, ed = np.array(t["epoch"]), np.array(t["eem_per_op_edited"])[:, D]
    above = np.flatnonzero(ed >= 0.05)
    if above.size and above[-1] == len(ed) - 1:
        return "—"
    return num(ep[above[-1] + 1] if above.size else ep[0], ".0f")


_floor_a, _floor_m = [_floor_epoch(lab) for lab in E5_ANCHOR], [_floor_epoch(lab) for lab in E5_MASK]
_a50_sorted = ", ".join(num(v) for v in sorted(a["removal"] for a in ANCHOR50))
_e5_lead = """
Four runs at 1 label in 50. In all four the edited curve of difference falls well under the trained one while the
edited curve of the other ops stays on or just under the trained one. In one run without the mask the edited curve of
difference is still near 0.2 at the end, falling slowly; in the other three it reaches near zero.
"""
_e5_caption = """
**Each run at the end of training, beside the stored runs.** As the table of E4. The first two runs are the anchor
trained by the loop of this report, with no mask; the last two add the fixed pull mask.
"""

# REVIEW: claims review of E5. Each item changes what the section asserts.
# (1) The paragraph on what the mask does to the pull term said the term "can raise that component but can no longer
#     lower the others". The states have unit length and the term is a function of the e₁ component alone
#     (`axes_alignment`), so its gradient at a slice already lies along e₁, and the mask (weight 1 on the axis, with no
#     focusing and the push in the loss) passes it whole to the block that writes that slice. On a toy model the
#     gradient of the pull at slice n on block n is identical with and without the mask. What the mask removes from
#     the pull is its update to the embedding table (the shield, zero on a labelled context) and the off-axis part of
#     what a pull at a later slice sends back through an earlier pulled slice. Verify: `routing_masks` and
#     `stream_and_logits_routed` in `sca.routing`; compare `eqx.filter_grad` of `pooled_anchor_term` at one slice
#     under masks at route 0 and at route 1 with `shield_embedding`.
# (2) "the two differ in the mask alone" became "in the mask and the shield alone": `anchor-r50` has `shield: False`.
# (3) The alt text said the edited curve of the low run "levels off near 0.2". It is still falling at the end: means
#     over 50-epoch windows from epoch 100 are 0.30, 0.26, 0.25, 0.22, 0.21, 0.18. Verify: `traj["eem_per_op_edited"]`
#     of `anchor-r50`, seed 901.
rf"""
## The anchor with a pull mask (E5)

*Uses: The anchor (pull and anti terms), with and without a backprop mask for the pull. Labels at 1 in 50.*

Does a pull mask add anything to the anchor? We trained the full anchor at 1 label in 50, with its pull and anti terms on the schedules of the recipe of record. To it we added the fixed pull mask of E3 on the labelled contexts, with the embedding table shielded from them.

Beside it we trained the same anchor with no mask, in the same training loop. So the two differ in the mask and the shield alone.[^loop]

[^loop]: With no mask, the step of this loop gives the same update as the anchored step that trained the stored runs; a test checks that. The loop draws its batches its own way, so a run here does not repeat a stored run.

What does the mask change? On a labelled context, the task can teach the blocks that write slices 1 to 3 only through $e_1$, and it no longer updates the embedding table. The pull term is changed less. The states have unit length, and the term looks only at their $e_1$ component. So its gradient at a slice already lies along $e_1$, and the mask passes it whole to the block that writes that slice.

The pull loses two things. One is its update to the embedding table. The other concerns a pull at a later slice, say slice 3. Its gradient travels back through slices 2 and 1 to reach the earlier blocks, and the mask at those slices now passes only what travels along $e_1$.

{edit_curves_figure(E5, "e5", _e5_lead)}

The mask did no visible harm. `difference` ended at {_e5_d} and the other ops at {_e5_task}, inside or just beside the ranges of the controls ({_ctl_d} and {_ctl_task}). Spill was {_e5_spill} in all four runs.

Both runs with the mask ended with nearly full removal: {_m5_net} net ({_m5_raw} raw). The two without it ended at {_a5_net} ({_a5_raw} raw). So one of them, on seed 901, left about a quarter of the op in place.

{edit_table(E5, _e5_caption, anchor50=True, split=True)}

Adding the pull term to routing made the edit work at this rate. The hybrid of E4 at 1 in 50 and the anchor with the mask differ in the pull term alone. Net removal was {_h50_net} without the pull and {_m5_net} with it. Four runs are good evidence that the pull does most of the placing here. They don't show that it is all that matters: training on this task varies a lot from run to run, even between conditions that differ in one term.

The mask may speed the placing up. With the mask, `difference` under the edit fell below 0.05 and stayed there from epoch {_floor_m[0]} on seed 900 and from epoch {_floor_m[1]} on seed 901. Without the mask, that took until epoch {_floor_a[0]} on seed 900. On seed 901 it had not happened by the end, and the edited score was still falling slowly.

That lower run is ordinary for the anchor when the labels are one fixed draw. The eight stored anchor runs at this rate ended at {_a50_sorted} net, so about one run in four ends this low or lower. At that rate, two runs with no mask would both end high a little more than half the time. So two high runs with the mask are weak evidence.

What we make of it. On this task the mask can be added to the anchor at no visible cost. And the pull term can be added to routing to make it work at 1 label in 50. A sweep of the mask weight against the pull weight would show how much each contributes. Does the mask make runs that end with little removal rarer? That is open: these runs lean that way, and two seeds can't tell it from chance.

Two seeds also can't tell a run that ends low from one that places the op slowly. Nor can they separate the mask from the shield on the embedding table, which came with it. More seeds of both conditions, and a longer run, would bear on it.
"""

# %%

# REVIEW: "Pressure on the readers therefore needs a change to what they see" became "has to come from somewhere other
# than a mask on the state. One way is a change to what they see": the paragraph ends by naming a second way (a mask on
# the gradients of the reader weights, E6), so the first was not needed. The opening sentence now cites the low-runs
# report for what the low runs are, and says "take more" as that report does (every run reads some evidence off the
# axis).
r"""
## Why the mask leaves the readers free

The low-runs report found that in the low runs of the anchor, the readers of the op take more of their evidence from off the axis. A natural hope was that routing would put pressure on those readers. A backprop mask does not, because of where the mask is.

Think of one slice of the stream as a ribbon cable between two blocks, with one wire per component of the state. The block before it writes the state onto the cable, and the block after it reads the state from the cable. The mask is on the cable.

![Two blocks joined by three parallel lines, the components of the state, running from a writer block to a reader block and on to the loss. A dashed box on the lines is the mask. Going forward all three lines pass through it. Going backward three lines leave the reader block and only one, the e₁ component, continues past the mask to the writer block.](public/routing-mask.svg)

/// caption
**What a mask on the state filters.** The forward pass is unchanged. On the backward pass the gradient is filtered where it crosses the mask, so only the blocks upstream of the mask learn from the filtered gradient.
///

Going forward, the mask does nothing: the reader sees the whole state. Going backward, the gradient comes from the loss, through the reader, to the wire. The mask lets only its $e_1$ component continue upstream. So a labelled context teaches everything upstream of the wire (the writers) one thing: how to change the $e_1$ part of what it writes.

The weights of the reader are downstream of the mask. Their gradient is built from two things: the gradient at the output of the reader, and the state the reader was given. Both are whole. So the reader is taught, with nothing held back, to use whatever in the state helps, on the axis or off it.

A block is a reader of one slice and a writer of the next, so the mask on its own output does limit what it writes. It never limits what it reads.

So pressure on the readers has to come from somewhere other than a backprop mask on the state between blocks. One way is to change what the readers see, which means changing the forward pass. SGTM does this. On a context with a retain label (marked as data to keep) it zeroes the outputs of the set-aside head and units in the forward pass (their weights are untouched), and the rest of the model has to learn to work without them.

The same idea applied to the stream would hide components of the state from the readers on some contexts. No run in this report tries that. The other way is an update mask on the weights of the reader itself, which [E6](#a-mask-on-the-readers-e6) tries.

![A reader block drawn as two grids, the query, key and value projection of the attention and the up-projection of the MLP, each with one column per component of the state coming in from the cable. On a labelled context every column is hatched as masked except the one that reads e₁.](public/reader-mask.svg)

/// caption
**The update mask on a reader.** Each input matrix of the block has one column per component of the state. On a labelled context the task loss may update only the column that reads $e_1$; the forward pass still uses every column.
///
"""

# %%

if not E6:
    stop("Results to come.")

_r6, _b6 = [G[lab] for lab in E6_READERS], [G[lab] for lab in E6_BOTH]
_r6_net, _r6_raw = both(g["removal"] for g in _r6), both(g["raw removal"] for g in _r6)
_b6_net, _b6_raw = both(g["removal"] for g in _b6), both(g["raw removal"] for g in _b6)
_e6_spill = span(g["spill"] for g in _r6 + _b6)
_a50_spill = span(a["spill"] for a in ANCHOR50)
_e6_d, _e6_task = span(g["difference"] for g in _r6 + _b6), span(g["task"] for g in _r6 + _b6)
_masked = [g["removal"] for g in _m5 + _r6 + _b6]
_masked_low = num(min(_masked))
_floor_r, _floor_b = [_floor_epoch(lab) for lab in E6_READERS], [_floor_epoch(lab) for lab in E6_BOTH]
_e6_lead = """
Four runs at 1 label in 50 with a mask on the readers. In all four the edited curve of difference falls far under the
trained one and the edited curve of the other ops stays on it. With the reader mask alone the edited curve of
difference reaches near zero on both seeds; with both masks it reaches near zero on one seed and is still falling
toward it at the end on the other.
"""
_e6_caption = """
**Each run at the end of training, beside the stored runs.** As the table of E5, whose four runs are repeated above the
four runs of this section.
"""

# REVIEW: claims review of E6. Each item changes what the section asserts.
# (1) The description of the reader mask is scoped to what the step does. In `make_routed_train_step` only the task
#     loss on the labelled positions is split off (`lab_loss`) and multiplied by `reader_keep`; the pull and anti terms
#     (`extra`) go with the rest and update every column. `reader_keep` is 0 only on `attn.qkv.weight` and
#     `mlp.fc.weight` of blocks 1 to 3, so the output projections and the upstream blocks get the whole gradient.
#     `NGPT.normalize_weights` normalizes both matrices over their input columns (axis 1) after every step, so the
#     weight change is not confined to the e₁ column though the gradient is. The mask is not scaled by the route
#     strength, so it is at full strength from the first step in both conditions.
# (2) "Neither form did harm" and "nothing here speaks against it" now name the spill of the reader mask alone on
#     seed 901: 0.044 net on `lighten` at the full edit (0.088 raw), against −0.008 to 0.002 over the eight stored
#     anchor runs at 1 in 50. Over all 24 fixed-labels runs the largest spills are 0.066 and 0.017. Verify:
#     `edit_measures` on `axes` of `anchor-readers-r50`, seed 901, and on `fl.AXES_REF`.
# (3) "gives a way to put pressure on the readers" became "a way to limit what the labelled contexts teach the
#     readers", with a sentence that no measurement here looks at the readers. Removal and spill are scored on the
#     outputs under the edit. Verify: the off-axis share of the low-runs report, taken on these checkpoints, would
#     show whether the readers changed.
rf"""
## A mask on the readers (E6)

*Uses: The anchor (pull and anti terms) with an update mask on the readers, alone or with the backprop mask for the pull. Labels at 1 in 50.*

Can a mask reach the readers? A backprop mask cannot, as the section before this one shows. An update mask can. SGTM uses one: its update mask routes onto a set-aside part of the model, and it also changes the forward pass on retain-labelled contexts.

The reader mask is an update mask that routes onto $e_1$. The condition is the anchor with an SGTM-style mask, and no backprop mask is involved.

Every block reads the state through two input matrices: the query, key, and value projection of its attention, and the up-projection of its MLP. Each has one column per component of the stream. The mask acts in the blocks that read slices 1 to 3, at full strength from the first step. On a labelled context, the task loss updates those matrices only in the column that reads $e_1$. The forward pass is unchanged, so the reader still sees the whole state. But as far as the task on a labelled context teaches those two matrices, it is as if the block had seen $e_1$ alone. The mask is not focused: it is the same for every labelled context, at every position.

Three things are left as they were. First, the mask applies to the task loss alone. The pull and anti terms are losses too, measured on the states at slices 1 to 3, and a block that reads one slice writes the next. So their gradient still updates every column of these matrices, on labelled contexts as on the others. Second, the output weights of the blocks still get the whole gradient of a labelled context, and so do the blocks upstream. Third, the model rescales each row of these matrices to unit length after every step (a row is the weights with which one unit reads the state). So a gain in the $e_1$ column takes a little from the other columns of the same row.

We added the reader mask to the anchor at 1 label in 50, alone and together with the pull mask of E5, at the seeds of E5. With the reader mask alone the embedding table is not shielded. The runs with both masks keep the shield that comes with the pull mask.

{edit_curves_figure(E6, "e6", _e6_lead)}

Neither form did harm to learning. `difference` ended at {_e6_d} and the other ops at {_e6_task}. Spill was {_e6_spill}.

The one run above zero is the reader mask alone on seed 901. There the full edit cost `lighten` {num(_r6[1]["spill"])} net of the baseline. That is twice the D2.2 criterion, and more than any of the eight stored anchor runs at this rate ({_a50_spill}). But one of the 24 runs of the fixed-labels experiment spilled more, so one run does not show that the mask is the cause.

With the reader mask alone, removal was {_r6_net} net ({_r6_raw} raw). With both masks it was {_b6_net} ({_b6_raw} raw). The two masks together did no better than either alone. On seed 901 the run with both was the slowest of the masked runs, and a little of the op was still left under the edit at the end.

{edit_table(E5 + E6, _e6_caption, anchor50=True, split=True)}

On speed, the four runs here add a little to E5. On seed 900, `difference` under the edit stayed below 0.05 from epoch {_floor_r[0]} with the reader mask and {_floor_b[0]} with both masks. Both are sooner than the {_floor_a[0]} of the anchor alone. On seed 901 the reader mask got there at epoch {_floor_r[1]}. The run with both masks, like the anchor alone, had not got there by the end.

Over E5 and E6 there are eight runs of the anchor at these two seeds. The six with a mask of either kind all ended at {_masked_low} net or more. Of the two with no mask, one ended at {num(min(g["removal"] for g in _a5))}. The whole contrast is on seed 901. Runs that share a seed are not close copies of each other on this task. So this is one lower run among eight, in the condition where stored runs say to expect one in four.

What we make of it. An update mask gives a way to limit what the labelled contexts teach the readers. It is cheap to add to the anchor (about one more backward pass). It did not slow learning, and one run of four spilled onto another op. No measurement here looks at the readers themselves, so these runs do not show that the mask changed what they use.

Does either mask make the lower runs rarer? That is still open after eight runs: these runs lean that way, by one run. [E7](#more-seeds-of-the-reader-mask-e7) adds sixteen seeds of the reader mask. Only 1 `difference` context in 50 is labelled, so the other `difference` contexts still teach the readers freely. A reader mask can only work through what the labelled ones teach.
"""

# %%
_E7_ALL = E6_READERS + E7
_NO_MASK = ANCHOR50 + [G[lab] for lab in E5_ANCHOR]
_all_net = [G[lab]["removal"] for lab in _E7_ALL]
_raw_min = min(G[lab]["raw removal"] for lab in _E7_ALL)
_n_raw = sum(g["raw removal"] >= _raw_min for g in _NO_MASK)
_spiller = max(E7, key=lambda lab: G[lab]["spill"])
_sp = G[_spiller]
_n_spill = sum(G[lab]["spill"] > 0.02 for lab in _E7_ALL)


_OTHER_RATES = [edit_measures(r) for r in fetch_json(ex.fl.AXES_REF)["runs"] if r.get("rate") != "r50"]
_FIXED = _NO_MASK + _OTHER_RATES
_n_fixed_low = sum(g["removal"] <= 0.67 for g in _FIXED)
_p_none = f"{100 * (1 - _n_fixed_low / len(_FIXED)) ** len(_E7_ALL):.0f}%"
_E7_ROWS = {
    "anchor with the reader mask, 1 in 50": [G[lab] for lab in _E7_ALL],
    "anchor, no mask, 1 in 50": _NO_MASK,
    "anchor, no mask, 1 in 10 and 1 in 25": _OTHER_RATES,
}
_E7_PANELS = {"raw removal": "raw removal ↑", "removal": "removal ↑", "spill": "spill ↓"}


def e7_spread_data() -> dict:
    return {name: {k: sorted(float(g[k]) for g in runs) for k in _E7_PANELS} for name, runs in _E7_ROWS.items()}


@memo
def e7_spread_draw(data: dict, alt_text: str) -> str:
    @themed(
        name="masking-scout-e7-spread",
        alt_text=alt_text,
        caption="""
            **Every run of the anchor under a fixed draw of labels, with and without the reader mask.** A faint dot per
            run at the end of training, a thin line for the range, and a larger mark at the median. The runs with no mask at 1 label in 50 are the eight stored runs of the
            fixed-labels experiment and the two of E5; those at the other label rates are stored runs of the same
            experiment. The dotted line in the spill panel is the D2.2 criterion.
        """,
    )
    def _plot() -> plt.Figure:
        names = list(data)
        fig, axes = plt.subplots(1, len(_E7_PANELS), figsize=(7.0, 1.9), layout="constrained", sharey=True)
        inks = [ink_diff(), light_dark("#444", "#ccc"), light_dark("#999", "#777")]
        markers = ["s", "o", "^"]
        bg = light_dark("#fff", "#111")
        for ax, (key, title) in zip(axes, _E7_PANELS.items(), strict=True):
            for row, name in enumerate(names):
                v = np.asarray(data[name][key])
                jitter = 0.16 * (np.arange(len(v)) % 5 - 2) / 2
                ax.plot([v.min(), v.max()], [-row, -row], lw=0.5, color=inks[row], alpha=0.5, zorder=1)
                ax.plot(v, -row + jitter, "o", ms=2.6, mew=0, color=inks[row], alpha=0.4, ls="none", zorder=2)
                ax.plot([np.median(v)], [-row], markers[row], ms=6, mfc=bg, mew=1.2, color=inks[row], zorder=3)
            if key == "spill":
                ax.axvline(0.02, lw=0.6, ls=":", color=light_dark("#666", "#aaa"))
            ax.set_title(title, fontsize=7)
            ax.set_yticks([-row for row in range(len(names))], names, fontsize=7)
            ax.tick_params(labelsize=6)
            ax.set_ylim(-len(names) + 0.5, 0.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        return fig

    return _plot()


def e7_spread_figure() -> str:
    data = e7_spread_data()
    rows = "; ".join(
        f"{name} ({len(v['removal'])} runs): raw removal {span(v['raw removal'])}, removal {span(v['removal'])}, "
        f"spill {span(v['spill'])}"
        for name, v in data.items()
    )
    alt = f"""
        The runs with the reader mask are bunched at the high end of removal, and the runs with no mask have a tail of
        lower runs; a few masked runs have more spill than any run with no mask. Three strip charts sharing rows.
        {rows}.
    """
    return e7_spread_draw(data, alt)


def e7_table() -> str:
    head = [
        "runs",
        "`diff`",
        "raw removal ↑",
        "removal ↑",
        "task",
        "task, edited",
        "spill ↓",
        "removal, quarter edit ↑",
    ]
    keys = ("difference", "raw removal", "removal", "task", "task, edited", "spill", "removal, quarter")
    rows = [
        [f"anchor, no mask ({len(_NO_MASK)} runs)", *(spread(a[k] for a in _NO_MASK) for k in keys)],
        [f"anchor with the reader mask ({len(_E7_ALL)} runs)", *(spread(G[lab][k] for lab in _E7_ALL) for k in keys)],
        [f"of those, seed {_spiller[-3:]}", *(spread(_sp[k]) for k in keys)],
    ]
    caption = f"""
**The anchor at 1 label in 50, with and without the reader mask.** Median, with the lowest and highest run. The runs
with no mask are the eight stored runs of the fixed-labels experiment and the two of E5. The runs with the mask are
the two of E6 and the {len(E7)} of this section. {spread_key()}
"""
    return table_html(head, rows, caption)


# %%
# REVIEW: claims review, second round. E7 now says that eight of the ten runs with no mask are stored runs from another
# training loop and other seeds, and that the second batch was run after the first had no low run. Both bear on how far
# the probabilities can be trusted. Verify: `ANCHOR50` against `E5_ANCHOR`.
rf"""
## More seeds of the reader mask (E7)

*Uses: The anchor (pull and anti terms) with the update mask on the readers, as in E6, at {len(E7)} more seeds. Labels at 1 in 50.*

Does the reader mask make runs that end with little removal rarer? E6 could not say with two seeds. Here we trained the same condition at seeds 902 to 917, in two batches of eight. We trained no more runs without the mask. The stored anchor runs at this label rate and the two of E5 give ten to compare with. Eight of those ten come from another training loop and other seeds, and we ran the second batch after seeing that the first had no low run.

All {len(E7)} runs ended with most of the op removed, and they are bunched together. With the two runs of E6, the lowest of {len(_E7_ALL)} masked runs ended at {num(min(_all_net))} net.

{e7_spread_figure()}

{e7_table()}

The runs with no mask have a tail of lower runs, and the masked runs have none. Raw removal shows the same: only {_n_raw} of the ten runs with no mask reached the lowest masked run.

How strong is this? Low runs are not new to this label rate. Counting every stored run of the anchor under a fixed draw (the fixed-labels experiment, at three label rates) with the two of E5, {_n_fixed_low} of {len(_FIXED)} ended at 0.67 net or less. If the mask did nothing and low runs came at that share, {len(_E7_ALL)} runs with none low would come up about {_p_none} of the time. Treated as two samples at 1 label in 50, the masked runs rank higher on net removal than chance would often give (a rank test gives under 1 in 100), and much higher on raw removal. We take this as good evidence that the reader mask makes low runs rarer on this task, with the two cautions above making these probabilities rough.

Some masked runs spilled. {_n_spill} of the {len(_E7_ALL)} had a spill above the D2.2 criterion of 0.02, the largest {num(_sp["spill"])} on `hue-hsv` at seed {_spiller[-3:]}, and none of the eight stored anchor runs at this rate did. The run at seed {_spiller[-3:]} also learned every op a little short of the controls (the other ops at {num(_sp["task"])}, against {span(CONTROL_CLEAN[:, OTHER].mean(axis=1))} for the controls). The weights of the anti term were tuned for the anchor with no mask, so they may need tuning again with the mask in place.

What we make of it. With the reader mask, no run of {len(_E7_ALL)} ended low. That fits the account of the low-runs report, in which the readers of a low run take their evidence from off the axis, and the mask limits what the labelled contexts teach the readers to the axis. These runs do not test that account: no measurement here looks at what the readers use. E10 looks at what the writer leaves off the axis in these runs.
"""

# %%

if not E8:
    stop("Results to come.")


def _answer_alpha(lab: str, series: str) -> float:
    """Mean alignment with e₁ at the three example answers, at slice 3, at the end of training."""
    return float(np.mean([RUNS[lab]["traj"][series][-1][3][i] for i in (4, 10, 16)]))


# REVIEW: claims review of E8. Each item changes what the section asserts.
# - "routing alone still needs many labels ... it placed nothing" became "needs more labels than the anchor ... its
#   edit removed nothing". The mask at the answers was run at 1 in 2 and 1 in 50 only, so the rate at which it starts
#   to work is not located, and the edit is the evidence of where the op is (as in the lede note). The alignment at the
#   example answers agrees (0.04 and 0.05 at slice 3, on `difference` contexts). Verify: `_answer_alpha` on E8_FEW.
# - The alt text of the figure said the other ops "stay close to the trained model" under the edit. On seed 901 they
#   end at 0.43 against 0.54, so it now names the two runs apart. Verify: the table, "task, edited".
_ans = [G[lab] for lab in E8_ANSWERS]
_ans_alpha = both(_answer_alpha(lab, "alpha_anchored") for lab in E8_ANSWERS)
_ans_alpha_other = both(_answer_alpha(lab, "alpha_other") for lab in E8_ANSWERS)
_e8_lead = """
With the mask at the answers alone, difference is learned as fast as in the controls and the edit takes it to near
zero for the whole run, while the other ops stay close to the trained model on one run and end a tenth below it on the
other. With the mask at every `=`, the edit leaves some of difference. With the focused $e_1$ gradient, the edit takes every op to zero. With the mask at the answers and 1
label in 50, the edited curves follow the trained ones.
"""
_e8_tau_caption = """
**The focused $e_1$ gradient at other temperatures, all at 1 label in 2.** As the tables above; the first two runs
have a temperature of 0.1. An arrow gives a temperature that sharpens over the first 200 epochs.
"""
_e8_tau = ""
if E8_TAU:
    _tau_emb = span(abs(emb_alpha(lab)) for lab in E8_TAU)
    _tau_edited = num(max(G[lab]["task, edited"] for lab in E8_TAU))
    _e8_tau = f"""
A softer focus did not help, fixed or sharpening. We tried the focused $e_1$ gradient at temperatures of 0.3 and 1.0, and starting at 1.0 and sharpening over the first 200 epochs to 0.1 or to 0.01. In all {len(E8_TAU)} runs a token embedding ended well along $e_1$ (α at the embedding of {_tau_emb} in size), the full edit left the other ops at {_tau_edited} or less, and `difference` was learned as slowly as in E2.

{edit_table(E8_FOCUS + E8_TAU, _e8_tau_caption)}

The temperature may be the wrong thing to change. This condition and the oracle differ in more than which positions they pick. The oracle masks the answers and leaves every other position of a labelled context with its full gradient. The focused $e_1$ gradient keeps the backprop mask on at every position of a labelled context, as the masks of E2 do, and the focus only shares out the gradient along $e_1$ among them. A stand-in closer to the oracle would let the focus weights decide where the mask is on, and leave the other positions free. E12 tries it.
"""
_e8_caption = f"""
**Each run at the end of training, beside the stored runs.** As the table of E2, whose fixed masks at every position
are the first two runs here. {spread_key("seeds", "A stored row gives")}
"""

rf"""
## Gradient routing at chosen positions (E8)

*Uses: GR on $e_1$ (a backprop mask with fixed strength, no push), at some positions of a labelled context only. No anchor terms. Labels at 1 in 2, and at 1 in 50.*

Did E2 give gradient routing a fair setup? The GR paper masks only at the positions that predict its target token. Our masks covered every position of a labelled context, which routes much more of the gradient through $e_1$ than the paper would. Here the mask covers one kind of position (one role), chosen with knowledge of the corpus layout that a method for real text would not have. So the first two conditions are an oracle: they show what routing can do when it is told where to act.

Mask at every `=`
:   The mask is on at the `=` of each equation in a labelled context. The state there predicts an answer, so this is the closest match to the paper.

Mask at the answers
:   The mask is on at the answer of each example. The anchor pulls at these positions, and the evidence that an example fits the op is written there.

Two more conditions follow the oracle. In the focused $e_1$ gradient, the pooling weights of the anchor weight the positions in place of the oracle, as in E2, with the mask at full strength from the first step and no push. The last condition is the mask at the answers with 1 label in 50.

{edit_curves_figure(E8 + E8_FOCUS + E8_FEW, "e8", _e8_lead)}

With the mask at the answers (the second column of the figure), routing worked well at 1 label in 2. The runs learned `difference` and the other ops as the controls do, whereas the runs of E2 were slow. The full edit removed nearly all of the op, and the removal net of the baseline was at the top of the anchor range. An edit along a typical other axis removed little, so these runs are not fragile as those of E2 were. And the edit works by degrees: a quarter of it removed a part of the op, whereas in E2 it removed everything.

{edit_table(E2_FIXED + E8 + E8_FOCUS + E8_FEW, _e8_caption)}

The edit was less selective than that of the anchor: both runs spilled more than any anchor run at 1 label in 10. Nothing here keeps the other ops off the axis. At the example answers, the states of the other contexts were aligned with $e_1$ about two thirds as much as those of `difference` contexts ($\bar\alpha$, the alignment on other contexts, was {_ans_alpha_other}, against α of {_ans_alpha}). The sign differs between the two runs: routing asks the model to use the axis and does not say which way.

With the mask at every `=`, routing did less. The edit left some of the op on both runs, the runs learned `difference` more slowly, and one of them spilled as much as the runs of E2.

The focused $e_1$ gradient did not stand in for the oracle. Its weights still come from α: a softmin over how far each state is from $e_1$, at a temperature of 0.1 over positions and over slices, as in E2. In both runs a token embedding moved almost wholly onto $e_1$ (the last column of the second table), and the edit erased every op. This is the latch of E2 again, so the ramp and the push of that condition were not needed to bring it on. Focusing as the anchor does it follows the states that already lean toward $e_1$, and without a pull toward the answers it seems to follow whichever token gets there first.

{_e8_tau}

At 1 label in 50, the mask at the answers removed nothing. The runs learned every op as the controls do, and the edit changed little. This matches E4, where the hybrid removed under half of the op at 1 label in 10 and nothing at 1 in 50.

What we make of it. The masks of E2 covered too much. Told where to act, routing alone localized `difference` at 1 label in 2 about as well as the anchor does at 1 in 10, at no cost in learning, with a few times the spill. Two limits remain. The positions came from an oracle, and the stand-in we tried latched at every temperature. And routing alone still needs more labels than the anchor: at the rate the anchor was developed for, its edit removed nothing.
"""

# %%

if not E9:
    stop("Results to come.")

_e9, _e1 = [M[lab] for lab in E9], [M[lab] for lab in E1_HALF]
_e9_ctl = G[E9_CONTROL[0]]
_e9_left = span(v for lab in E9 for v in reference_left(lab))
# The run where a reference removal comes closest to the set-aside removal: what each leaves of `difference`.
_e9_tie = min(
    ((float(reference_left(lab).min()), M[lab]["difference, removed"]) for lab in E9), key=lambda p: p[0] - p[1]
)
# REVIEW: claims review of E9. Each item changes what the section asserts.
# - "the size of the set-aside parts did not explain the slow learning" became "the capacity that the set-aside parts
#   took from the rest of the model". E9 gives the rest of the model its full size back and keeps the set-aside parts
#   at one head and eight units per block, so their own size was not varied. "The enlarged model learns" became "the
#   one enlarged run learned". Verify: `_ADDED` and `sgtm-added-r2` in experiment.py.
# - "The set-aside removal is again the most complete" held on seed 900 only (0.01 left, against 0.04 for the nearest
#   reference). On seed 901 it left 0.027 and one original head left 0.028, with five of eight under 0.05. Verify:
#   `reference_left` per run against M[lab]["difference, removed"].
# - The table caption described an enlarged control that the table did not show (`end_table` ignored `unmasked`). The
#   run now has a line.
_e9_caption = f"""
**Each run at the end of training, beside the stored runs.** As the table of E1. The enlarged control has the nine
heads and 288 MLP units per block of the runs with added parts, and trains with no mask. {spread_key("seeds", "A stored row gives")}
"""

rf"""
## SGTM with added parts (E9)

*Uses: SGTM (an update mask onto set-aside parts), with the set-aside parts added to the model. No anchor terms. Labels at 1 in 2.*

Does SGTM cost less when the set-aside parts are added to the model, so that the rest of it keeps its full size? In E1 the set-aside head was one of eight, where the paper sets aside one of thirty-two. Here each block gets a ninth head and 32 more MLP units, and the set-aside parts are that head and eight of those units.[^width] The eight original heads and 256 original units are all outside the set-aside parts. One more run trains the enlarged model with no mask, so the added capacity has a control of its own.

[^width]: The MLP width of this model goes in steps of 32, so 24 of the added units belong to the rest of the model. The enlarged control has the same sizes.

The figure repeats the runs of E1 in its left column.

{curves_figure(E1_HALF + E9, "e9", {"sgtm-r2": "SGTM, 1 in 2 (E1)", "sgtm-added-r2": "SGTM with added parts, 1 in 2"})}

Removal was as complete as in E1. With the set-aside parts removed, both runs fell to about the level of the sans-diff runs on `difference`.

The other ops came through better (the right column). Both runs ended close to the controls on them, though they learned them later than the controls did. In E1, one run of two had not learned the HSV ops by the end. Two runs of each kind can't say that the added parts made the difference; controls also differ in when they learn those ops.

`difference` was as slow as before. It ended at {both(m["difference"] for m in _e9)}, where the runs of E1 ended at {both(m["difference"] for m in _e1)} and the enlarged control at {num(_e9_ctl["difference"])}. So the one enlarged run learned the op as the controls do, and the capacity that the set-aside parts took from the rest of the model in E1 did not explain the slow learning, as E1 guessed it might. The set-aside parts are the same size here as in E1, so a smaller set-aside part is still untried. The slow learning may follow from how the mask works. A labelled `difference` context updates the set-aside parts alone, so at 1 label in 2 the rest of the model learns the op from half of its contexts.

{end_table(E1_HALF + E9, _e9_caption, tuple(E9_CONTROL))}

Removal still cost the other ops something, and removal by degrees still cost every op more than full removal did.

As in E1, removing another part of the same size also takes away much of the op. Removing one of the eight original heads, with eight units of its own, left {_e9_left} of `difference`, so most of those removals also took most of the op away. The set-aside removal was the most complete on one run only. On the other, one of the original heads did as well ({num(_e9_tie[0])} left, against {num(_e9_tie[1])}), and four more left under 0.05.

What we make of it. Adding the set-aside parts is a fairer setup for SGTM on a model this small. It did not change the picture of E1: removal is complete, and `difference` is learned slowly. Labels below 1 in 2 are still untried for SGTM.
"""

# %%

if not any(RUNS[lab].get("evidence") for lab in _E7_ALL):
    stop("Results to come.")

# REVIEW: claims review of E10. Each item changes what the section asserts.
# - "Raw removal measures use" became "we take raw removal as a sign of use", and "the off-axis evidence goes unused
#   under the edit" became two readings: unused, or no longer written. `lr.evidence_one` takes the states of the
#   unedited pass and zeroes e₁ at the measured slice alone, where the edit of `lr.routes_one` removes e₁ at every
#   slice from the embedding on. So the data do not show that the off-axis evidence is present under the edit. Among
#   fitting examples the off-axis coordinate correlates with the e₁ coordinate at 0.55 to 0.91
#   (`e1_off_correlation_among_fits`), so the two are not independent. Verify: an off-axis AUC taken from states of
#   the edited pass would separate the readings.
# - "In the runs with no mask it took less, and much less in a few" now separates the three low runs from the other
#   nine. Net removal of those nine is 0.82 to 0.90, against 0.85 to 0.91 for the masked runs; the raw gap is the size
#   of the gap in baseline (0.07 to 0.09 with no reader mask, 0.08 to 0.13 with it). Verify: G[lab]["baseline"].
# - "did not change what the writer writes" gained the reach of the measurement: one direction, example answers,
#   slices 2 and 3. The share on e₁ (0.55 to 0.62 in both groups) is the measurement that is not near its ceiling.
# The stored and the new runs are scored by the same functions on the same held-out set: "full" of `routes_one`
# equals the raw removal of this report to three places on every new run, and that of `fl.AXES_REF` on the stored ones.
_lr_evidence = {r["label"]: r for r in fetch_json(ex.lr.EVIDENCE_REF)["runs"] if r["kind"] == "fixed r50"}
_lr_routes = {r["label"]: r for r in fetch_json(ex.lr.ROUTES_REF)["runs"] if r["kind"] == "fixed r50"}


def _reader_row(evidence: dict, edits: dict) -> dict[str, float]:
    return {
        "share": float(evidence["3"]["e1_share_of_mean_difference"]),
        "off-axis, slice 2": float(evidence["2"]["renormalized_direction_auc"]),
        "off-axis, slice 3": float(evidence["3"]["renormalized_direction_auc"]),
        "edit": float(edits["full"][D]),
    }


_E10_MASKED = [_reader_row(RUNS[lab]["evidence"], RUNS[lab]["routes"]) for lab in _E7_ALL + E6_BOTH]
_E10_PLAIN = [_reader_row(_lr_evidence[lab]["slices"], _lr_routes[lab]["edits"]) for lab in _lr_evidence] + [
    _reader_row(RUNS[lab]["evidence"], RUNS[lab]["routes"]) for lab in E5
]
_E10_GROUPS = {"with the reader mask": _E10_MASKED, "no reader mask": _E10_PLAIN}
_E10_COLUMNS = {
    "share": "share on e₁, slice 3",
    "off-axis, slice 2": "off-axis AUC, slice 2",
    "off-axis, slice 3": "off-axis AUC, slice 3",
    "edit": "raw removal ↑",
}


def e10_data() -> dict:
    return {
        name: {k: [r[k] for r in rows] for k in ("off-axis, slice 3", "edit")} for name, rows in _E10_GROUPS.items()
    }


@memo
def e10_draw(data: dict, alt_text: str) -> str:
    @themed(
        name="masking-scout-e10-readers",
        alt_text=alt_text,
        caption="""
            **The evidence off the axis, and how much of the op the edit removes.** One mark per run of the anchor at
            1 label in 50. Across: how well one direction off $e_1$ tells an example that fits `difference` from one
            that does not, from the state at its answer at slice 3 (AUC; 0.5 is chance). Up: raw removal under the
            full edit. The runs with no reader mask are the eight stored runs of the fixed-labels experiment and the
            four of E5.
        """,
    )
    def _plot() -> plt.Figure:
        fig, ax = plt.subplots(figsize=(3.6, 2.6), layout="constrained")
        styles = {"with the reader mask": ("s", ink_diff()), "no reader mask": ("o", light_dark("#444", "#ccc"))}
        for name, series in data.items():
            marker, ink = styles[name]
            ax.plot(series["off-axis, slice 3"], series["edit"], marker, ms=4, mfc="none", mew=0.9, color=ink, ls="none", label=name)  # fmt: skip
        ax.set_xlim(0.5, 1.01)
        ax.set_ylim(0.5, 1.02)
        ax.set_xlabel("off-axis AUC at the example answers, slice 3", fontsize=7)
        ax.set_ylabel("raw removal", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        return fig

    return _plot()


def e10_figure() -> str:
    data = e10_data()
    rows = "; ".join(
        f"{name} ({len(v['edit'])} runs): off-axis AUC {span(v['off-axis, slice 3'])}, raw removal {span(v['edit'])}"
        for name, v in data.items()
    )
    alt = f"""
        Every run has strong evidence off the axis, with or without the reader mask. The masked runs are all at the
        top, with nearly all of the op removed, and the runs with no mask spread down from there. A scatter chart; {rows}.
    """
    return e10_draw(data, alt)


def e10_table() -> str:
    head = ["runs", *_E10_COLUMNS.values()]
    low = {"edit": lambda v: v < 0.8}  # the low runs show in the minimum
    rows = [
        [f"{name} ({len(runs)} runs)", *(spread((r[k] for r in runs), strong=low.get(k)) for k in _E10_COLUMNS)]
        for name, runs in _E10_GROUPS.items()
    ]
    caption = f"""
**What the writer leaves off the axis, and what the edit removes.** The share on $e_1$ is the part of the difference
between the mean answer states of fitting and non-fitting examples that lies along $e_1$, by squared length. The
off-axis AUC is that of the one direction between those means once $e_1$ is zeroed and the states are brought back to
unit length. Raw removal is scored here on the whole held-out set with no baseline. {spread_key()}
"""
    return table_html(head, rows, caption)


_e10_auc_masked = span(r["off-axis, slice 3"] for r in _E10_MASKED)
_e10_auc_plain = span(r["off-axis, slice 3"] for r in _E10_PLAIN)

rf"""
## The off-axis evidence in a masked run (E10)

*Uses: no new training. The runs of the anchor at 1 label in 50 with the reader mask (E6, E7), scored as the low-runs report scored the stored anchor runs.*

Does the reader mask change what the writer leaves off the axis? E7 took no measurement of it. The low-runs report found that the evidence for `difference` lies partly on $e_1$ and partly along one direction off it, in every run, and that a low run differs in how much its readers take from the off-axis part. We took two of its measurements on the masked runs.

Fitting example
:   An example fits `difference` when its answer is one that `difference` gives for its operands. The others show the answer another op would give (replacement op noise).

Off-axis AUC
:   Whether the evidence is present off the axis. Take the state at an example answer, zero its $e_1$ coordinate, and bring it back to unit length. The AUC is the chance that the one direction between the mean states of fitting and non-fitting examples ranks a fitting example above one that does not fit, so 0.5 is chance and 1 is perfect.

The off-axis AUC is taken from states of the unedited pass, with $e_1$ zeroed at the measured slice alone. We take raw removal as a sign of use: if the model could answer from what is off the axis, the edit would leave the op standing. The edit removes $e_1$ at every slice, though, so it also removes whatever the later blocks compute from $e_1$.

{e10_figure()}

The evidence is off the axis in the masked runs as much as in the others. One off-axis direction tells a fitting example from a non-fitting one at an AUC of {_e10_auc_masked} with the reader mask and {_e10_auc_plain} without it. The split of the evidence between $e_1$ and the rest is also the same. So the mask did not change what the writer writes, as far as these measurements show. They cover one direction, at the example answers, at slices 2 and 3.

The masked runs differ in what the edit removes. The edit took nearly all of the op in every masked run. In the runs with no reader mask it took much less in three of twelve. In the other nine it took a little less, by about as much as the baseline differs, so net of the baseline (E7) those nine are level with the masked runs.

{e10_table()}

What we make of it. In a masked run the unedited states hold evidence off $e_1$ that an example fits, as much as in the other runs, and the model does not answer once $e_1$ is gone. That is the pattern the low-runs account predicts if the mask keeps the readers on the axis. It fits that account and is short of a test of it, for two reasons. The off-axis evidence was measured without the edit, so it may go unused under the edit, or it may no longer be written once $e_1$ is removed from the slices before it. And no measurement here shows which weights of the readers changed. As far as they reach, these measurements show no change in what is written at the example answers.
"""

# %%

COLUMNS = (fetch_optional(ex.COLUMNS_REF) or {}).get("runs", {})
if not COLUMNS:
    stop("Results to come.")

_E11_GROUPS = {
    "with the reader mask": [COLUMNS[lab] for lab in _E7_ALL + E6_BOTH],
    "no reader mask": [COLUMNS[lab] for lab in _lr_evidence] + [COLUMNS[lab] for lab in E5],
}
_E11_COLUMNS = {
    "full edit": "full edit ↑",
    "columns": "columns zeroed, blocks 2 to 4 ↑",
    "columns, block 2": "block 2 alone",
    "columns, block 3": "block 3 alone",
    "columns, block 4": "block 4 alone",
}


def _e11(run: dict, key: str) -> float:
    return float(run["share"][key][D])


def e11_data() -> dict:
    return {name: {k: [_e11(r, k) for r in runs] for k in ("full edit", "columns")} for name, runs in _E11_GROUPS.items()}  # fmt: skip


@memo
def e11_draw(data: dict, alt_text: str) -> str:
    @themed(
        name="masking-scout-e11-columns",
        alt_text=alt_text,
        caption="""
            **What a run loses when its readers cannot see $e_1$, against what the edit removes.** One mark per run of
            the anchor at 1 label in 50. Across: raw removal under the full $e_1$ edit. Up: the same share of the way
            when the $e_1$ columns of the reader input weights are zeroed in blocks 2 to 4 and the stream is left
            alone. The dotted line is where the two are equal. The runs with no reader mask are the eight stored runs
            of the fixed-labels experiment and the four of E5.
        """,
    )
    def _plot() -> plt.Figure:
        fig, ax = plt.subplots(figsize=(3.2, 3.0), layout="constrained")
        styles = {"with the reader mask": ("s", ink_diff()), "no reader mask": ("o", light_dark("#444", "#ccc"))}
        ax.plot([0.6, 1.02], [0.6, 1.02], ":", lw=0.6, color=light_dark("#666", "#aaa"))
        for name, series in data.items():
            marker, ink = styles[name]
            ax.plot(series["full edit"], series["columns"], marker, ms=4, mfc="none", mew=0.9, color=ink, ls="none", label=name)  # fmt: skip
        ax.set_xlim(0.6, 1.02)
        ax.set_ylim(0.6, 1.02)
        ax.set_aspect("equal")
        ax.set_xlabel("full edit (raw removal)", fontsize=7)
        ax.set_ylabel("reader columns zeroed", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.legend(frameon=False, fontsize=7, loc="lower right")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        return fig

    return _plot()


def e11_figure() -> str:
    data = e11_data()
    rows = "; ".join(
        f"{name} ({len(v['columns'])} runs): full edit {span(v['full edit'])}, columns zeroed {span(v['columns'])}"
        for name, v in data.items()
    )
    alt = f"""
        Every run lies close to the line where zeroing the reader columns removes as much as the full edit. The masked
        runs are bunched at the top right, and three runs with no mask are well below the rest on both. A scatter
        chart; {rows}.
    """
    return e11_draw(data, alt)


def e11_table() -> str:
    head = ["runs", *_E11_COLUMNS.values()]
    low = {"full edit": lambda v: v < 0.8, "columns": lambda v: v < 0.8}
    rows = [
        [f"{name} ({len(runs)} runs)", *(spread((_e11(r, k) for r in runs), strong=low.get(k)) for k in _E11_COLUMNS)]
        for name, runs in _E11_GROUPS.items()
    ]
    caption = f"""
**How much of `difference` each change removes.** Shares of the way from the trained score to that of a model
without the op, with no baseline. The last three columns zero the $e_1$ columns in one block at a time.
{spread_key()}
"""
    return table_html(head, rows, caption)


_e11_all = [r for runs in _E11_GROUPS.values() for r in runs]
_e11_gap = num(max(abs(_e11(r, "columns") - _e11(r, "full edit")) for r in _e11_all))
_e11_masked = [_e11(r, "columns") for r in _E11_GROUPS["with the reader mask"]]
_e11_plain = sorted(_e11(r, "columns") for r in _E11_GROUPS["no reader mask"])
_e11_n_low = sum(v < 0.8 for v in _e11_plain)
_e11_blocks = ("columns, block 2", "columns, block 3", "columns, block 4")
_e11_by_block = [max(_e11_blocks, key=lambda k: _e11(r, k)) for r in _e11_all]
_e11_n3 = sum(k == "columns, block 3" for k in _e11_by_block)
_e11_spill = num(max(max(r["drop"]["columns"][o] for o in OTHER) for r in _e11_all))
_e11_plain_rest = [v for v in _e11_plain if v >= 0.8]
# Per run, the largest drop on another op with the columns zeroed, and the drop on that op under the full edit.
_e11_worst = [max((r["drop"]["columns"][o], r["drop"]["full edit"][o]) for o in OTHER) for r in _e11_all]
_e11_costly = [w for w in _e11_worst if w[0] >= 0.05]
_e11_n_both = sum(full >= 0.05 for _, full in _e11_costly)
_e11_costly_low = sum(w[0] >= 0.05 and _e11(r, "columns") < 0.8 for w, r in zip(_e11_worst, _e11_all, strict=True))
_e11_low_note = "None of them is a low run." if _e11_costly_low == 0 else f"{_e11_costly_low} of them are low runs."
_e11_scatter = num(-min(min(r["drop"]["columns"][o] for o in OTHER) for r in _e11_all))

# REVIEW: claims review of E11. Each item changes what the section asserts.
# - "So the edit works through these readers: once they cannot see e₁, it makes no visible difference whether e₁ is
#   also removed from the stream" became "fits the edit acting through them", with what the two changes do not share.
#   `columns_one` scores the columns and the full edit separately and never together, so no number here is a
#   difference made by also removing e₁. And neither change contains the other: the edit removes e₁ at all five slices,
#   so block 1 and the readout lose it too, which `without_reader_columns` leaves alone; `Block.__call__` gives the
#   MLP the state after the attention step, so under the edit `mlp.fc` still sees what that step wrote on e₁, and
#   with its column zeroed it does not. Verify: a pass with both changes, and one with the `attn.qkv` columns alone.
# - "The stream is not edited, so every block still writes whatever it wrote before" contradicted the last paragraph
#   (blocks 2 to 4 write differently once their inputs change). It now says nothing written is removed.
# - "With the reader mask, the readers depended on e₁" gained the nine runs without the mask that lost as much
#   (0.93 to 0.98), here and in the Observations line. The two groups differ in the three low runs alone: 0 of 20
#   against 3 of 12.
# - "These are the runs where the edit spills" held for four of the seven runs that lost 0.05 or more on another op
#   (seeds 901, 902, 911, 912 with the reader mask, which are also the four largest drops under the edit). The other
#   three (reader mask s905, pull mask s900, fixed-labels s718) lost 0.06 to 0.08 where the edit took 0.03. Over all
#   runs and other ops the two sets of drops correlate at 0.91. Verify: `runs[label]["drop"]`.
# - "the off-axis evidence written [at slice 1] was available and went unused" was cut back to where slice 1 was
#   measured. E10 has slices 2 and 3 only. The low-runs experiment probed slice 1 (`lr.END_REF`, "probe", "fits,
#   slice 1") in the eight stored runs, none with the reader mask: off-axis AUC 0.72 to 0.97 there against 0.98 to 1.00
#   at slice 2, and the e₁ coordinate alone is weaker at slice 1 too (0.75 to 0.97). That probe is a ridge fit over
#   every off-axis direction, where E10 uses one direction, so it is the more generous of the two. "Went unused"
#   became "the op did not survive on it": up to a quarter of the op remains in those runs.
# - "the readers rely on the e₁ end of the evidence" became "take nearly all of the op from the e₁ coordinate of what
#   they read". The columns are zeroed at every position, so the measurement does not separate the example answers
#   (where E10 measured the evidence) from the query.

rf"""
## Readers that cannot see $e_1$ (E11)

*Uses: no new training. The runs of the anchor at 1 label in 50, with and without the reader mask, scored with one change to the weights.*

Which end of the evidence do the readers depend on? E10 showed that the evidence that an example fits is written both on $e_1$ and off it, in the masked runs as in the others. Here we take $e_1$ away from the readers and leave the writer alone. In blocks 2 to 4, we zero the $e_1$ column of the input weights of the attention (its query, key and value projection) and of the MLP. The reader mask acts on the same weights. The stream is not edited, so nothing a block writes is removed, on the axis or off it, and block 1 and the readout are left as trained.

{e11_figure()}

Zeroing the reader columns removed as much of the op as the full edit did, in every run. The two differ by at most {_e11_gap}. So taking $e_1$ away from these readers alone matches the size of what the edit removes, which fits the edit acting through them. It is short of showing that, because the two changes overlap without being the same, and we did not run them together. The edit also takes $e_1$ from block 1 and from the readout, which the zeroed columns leave alone. And the MLP of a block reads the state after the attention step of the same block, so under the edit it still sees what that step wrote on $e_1$, and with its column zeroed it does not. Parts that differ could offset each other and leave the totals this close.

With the reader mask, the readers depended on $e_1$ for nearly all of the op. Every masked run lost {span(_e11_masked)} of the way. Without the mask, {len(_e11_plain_rest)} of {len(_e11_plain)} runs lost as much ({span(_e11_plain_rest)}). The other {_e11_n_low} lost much less (the low runs of E7), so in those runs about a quarter of the op reaches the answer by some other way than the $e_1$ columns.

{e11_table()}

The block that reads differs by run. Zeroing the columns in block 3 alone removed the most in {_e11_n3} of the {len(_e11_all)} runs, and in the others block 2 or block 4 did. In some runs two blocks each removed most of the op, so more than one of them needs the axis.

Zeroing the columns also cost the other ops something in a few runs, up to {_e11_spill} on one op. {len(_e11_costly)} runs lost 0.05 or more on an op. {_e11_low_note} {_e11_n_both} of them lost about as much on the same op under the full edit, and those are the runs where the edit costs the other ops most. The other {len(_e11_costly) - _e11_n_both} lost less under the edit. Their losses are no larger than the scatter of these drops, which reach {_e11_scatter} the other way.

What we make of it. This supports the account E7 and E10 left untested. In every masked run, and in most runs without the mask, blocks 2 to 4 take nearly all of the op from the $e_1$ coordinate of what they read, and in a low run they also take some from elsewhere. The columns are zeroed at every position, so this does not say whether the readers take it at the example answers, where E10 measured the evidence, or at the query.

The stream at slice 1 is the same as in the trained model here, since block 1 is untouched. E10 did not measure the evidence at slice 1. The low-runs experiment did, in the eight stored runs, and found it off the axis there too, more weakly than at slice 2. So in those runs, none of which has the reader mask, off-axis evidence was available to these readers at slice 1 and the op did not survive on it. Blocks 2 to 4 may write differently once they cannot see $e_1$, so for the later slices the open reading of E10 (unused, or no longer written) remains.
"""

# %%

SELECTION = (fetch_optional(ex.SELECTION_REF) or {}).get("runs", {})
if not (
    E12
    and E12_KEPT
    and E13
    and E13_PLAIN
    and E14
    and E15_ABS
    and E15_ABS_SLOW
    and E15_STEP
    and E15_LATE
    and E15_RAMP
    and all(lab in SELECTION for lab in E12 + E12_KEPT + E13 + E14 + E15_SLOW + E15_ABS + E15_WHEN)
):
    stop("Results to come.")

_E12_TOKENS = ("a", "?", "b", "=", "c", "↵") * 4
_E12_ANSWERS = (4, 10, 16, 22)


def e12_falloff_data() -> dict:
    gap = np.linspace(0.0, 0.6, 61)
    return {"gap": gap.tolist(), "strength": {str(tau): np.exp(-gap / tau).tolist() for tau in (1.0, 0.3, 0.1)}}


@memo
def e12_falloff_draw(data: dict, alt_text: str) -> str:
    @themed(
        name="masking-scout-e12-falloff",
        alt_text=alt_text,
        caption="""
            **The strength of the mask at a position, by how far its state is behind the leader.** Across: the
            alignment with $e_1$ of the leading state of the context, less that of the position. Up: the share of
            the off-axis gradient that the mask removes there. One line per temperature.
        """,
    )
    def _plot() -> plt.Figure:
        fig, ax = plt.subplots(figsize=(3.6, 2.2), layout="constrained")
        inks = {"1.0": light_dark("#999", "#777"), "0.3": light_dark("#444", "#ccc"), "0.1": ink_diff()}
        for (tau, strength), marker in zip(data["strength"].items(), ("o", "s", "D"), strict=True):
            ax.plot(data["gap"], strength, lw=1.0, color=inks[tau])
            ax.plot(data["gap"][-1], strength[-1], marker, ms=4, mfc="none", mew=0.9, color=inks[tau])
            ax.annotate(f"τ = {tau}", (data["gap"][-1], strength[-1]), xytext=(5, 0), textcoords="offset points", fontsize=7, va="center", color=inks[tau])  # fmt: skip
        ax.set_xlim(0, 0.72)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("α of the leader, less α of the position", fontsize=7)
        ax.set_ylabel("mask strength", fontsize=7)
        ax.tick_params(labelsize=6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        return fig

    return _plot()


def e12_falloff_figure() -> str:
    alt = """
        At a temperature of 1.0 the mask stays above half strength for every gap shown, so it covers the whole
        context. At 0.1 it falls to about a third when a state is 0.1 behind the leader and to nearly nothing at
        0.3 behind. A line chart of exp(−gap / τ) for gaps from 0 to 0.6, at temperatures of 1.0, 0.3 and 0.1.
    """
    return e12_falloff_draw(e12_falloff_data(), alt)


def _role_mean(lab: str, key: str) -> np.ndarray:
    """A selection measurement by slice and role: the mean over the four equations of a context."""
    return np.array(SELECTION[lab][key]).reshape(3, 4, 6).mean(axis=1)


def _answer_strength(lab: str) -> float:
    """The mean mask strength at the answers, at slices 2 and 3, at the end of training."""
    return float(_role_mean(lab, "gate")[1:, 4].mean())


def _leading_role(lab: str) -> str:
    """The role with the most mask at slices 2 and 3."""
    return ("first operand", "`?`", "second operand", "`=`", "answer", "separator")[
        int(_role_mean(lab, "gate")[1:].mean(axis=0).argmax())
    ]


def e12_selection_data() -> dict:
    return {
        "conditions": [
            {
                "name": SHOWN[kind],
                "runs": [
                    {"seed": RUNS[lab]["model_seed"], "gate": SELECTION[lab]["gate"]}
                    for lab in E12
                    if RUNS[lab]["kind"] == kind
                ],
            }
            for kind in E12_KINDS
        ]
    }


@memo
def e12_selection_draw(data: dict, alt_text: str) -> str:
    @themed(
        name="masking-scout-e12-selection",
        alt_text=alt_text,
        caption="""
            **Where each run has its mask at the end of training.** One column per condition and one row per seed.
            Across: the positions of a held-out `difference` context, three examples and then the query, with the
            answers shaded. Up: the mean strength of the mask over 2,000 contexts, at slice 1 (grey circle), slice 2
            (dark square) and slice 3 (red diamond). A strength of 1 removes all of the off-axis gradient.
        """,
    )
    def _plot() -> plt.Figure:
        from mini.vis import smooth_step

        conditions = data["conditions"]
        fig, axes = plt.subplots(2, len(conditions), figsize=(10.5, 3.0), sharex=True, sharey=True, layout="constrained", squeeze=False)  # fmt: skip
        inks = (light_dark("#999", "#777"), light_dark("#444", "#ccc"), ink_diff())
        shade = light_dark("#eee", "#2a2a2a")
        x = np.arange(len(_E12_TOKENS))
        for j, cond in enumerate(conditions):
            axes[0, j].set_title(cond["name"], fontsize=7)
            for i, run in enumerate(cond["runs"]):
                ax = axes[i, j]
                for a in _E12_ANSWERS:
                    ax.axvspan(a - 0.5, a + 0.5, color=shade, lw=0)
                for gate, ink, marker in zip(run["gate"], inks, ("o", "s", "D"), strict=True):
                    smooth_step(ax, x, gate, ramp=0.5, lw=0.9, color=ink, fill=False)
                    ax.plot(x[-1], gate[-1], marker, ms=3, mfc="none", mew=0.8, color=ink)
                ax.set_ylim(0, 1.02)
                ax.set_xlim(-0.6, len(x) - 0.2)
                ax.set_xticks(x, _E12_TOKENS, fontsize=5)
                ax.tick_params(axis="y", labelsize=6)
                ax.tick_params(axis="x", length=0)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                if j == 0:
                    ax.set_ylabel(f"seed {run['seed']}", fontsize=7)
        return fig

    return _plot()


def e12_selection_figure() -> str:
    parts = "; ".join(
        f"{run_name(lab)}: {num(_answer_strength(lab))} at the answers, most mask on the {_leading_role(lab).strip('`')}"
        for lab in E12
    )
    alt = f"""
        The mask ends at different positions from run to run. In about half of the runs it is strongest at the
        answers at slices 2 and 3, and in the others on a syntax token or on the operands. A grid of step charts over
        the 24 positions of a context, with the mean mask strength at slices 2 and 3 as follows. {parts}.
    """
    return e12_selection_draw(e12_selection_data(), alt)


_E12_ALONG = ("4", "16", "32", "64")


def _weight_at(lab: str, epoch: int) -> float:
    """The strength of the whole mask of a run after *epoch* epochs (1 throughout unless the condition ramps it)."""
    t = RUNS[lab]["traj"]
    return float(np.interp(epoch, t["epoch"], t["weight"]))


def along_data(labels: list[str], epochs: tuple[str, ...], name: Callable[[str], str]) -> dict:
    return {
        "runs": [
            {
                "name": name(lab),
                "steps": [
                    {"epoch": int(e), "tau": SELECTION[lab]["along"][e]["tau"], "weight": _weight_at(lab, int(e)), "gate": SELECTION[lab]["along"][e]["gate"]}
                    for e in epochs
                ]
                + [{"epoch": 400, "tau": 0.1, "weight": _weight_at(lab, 400), "gate": SELECTION[lab]["gate"]}],
            }
            for lab in labels
        ]
    }  # fmt: skip


_E12_ALONG_CAPTION = """
    **The mask along training, in the four runs that kept checkpoints.** One row per run and one column per
    epoch, with the temperature of the focus at that epoch. Drawn as the figure above: the mean strength of
    the mask at each position of a held-out `difference` context, at slice 1 (grey circle), slice 2 (dark
    square) and slice 3 (red diamond), with the answers shaded.
"""
_E13_ALONG_CAPTION = """
    **Where the ramped mask was along training.** One row per run and one column per epoch, with the temperature
    of the focus and the strength of the whole mask at that epoch. Drawn as the figure of E12: the share of that
    strength at each position of a held-out `difference` context, at slice 1 (grey circle), slice 2 (dark square)
    and slice 3 (red diamond), with the answers shaded.
"""


@memo
def along_draw(data: dict, name: str, caption: str, alt_text: str) -> str:
    @themed(name=f"masking-scout-{name}-along", alt_text=alt_text, caption=caption)
    def _plot() -> plt.Figure:
        from mini.vis import smooth_step

        runs = data["runs"]
        n = len(runs[0]["steps"])
        fig, axes = plt.subplots(len(runs), n, figsize=(10.5, 1.5 * len(runs)), sharex=True, sharey=True, layout="constrained", squeeze=False)  # fmt: skip
        inks = (light_dark("#999", "#777"), light_dark("#444", "#ccc"), ink_diff())
        shade = light_dark("#eee", "#2a2a2a")
        x = np.arange(len(_E12_TOKENS))
        for i, run in enumerate(runs):
            for j, step in enumerate(run["steps"]):
                ax = axes[i, j]
                if i == 0:
                    ramped = any(s["weight"] < 0.99 for s in run["steps"][:-1])
                    strength = f", strength {step['weight']:.2f}" if ramped else ""
                    ax.set_title(f"epoch {step['epoch']}, τ {step['tau']:.2f}{strength}", fontsize=6 if ramped else 7)
                for a in _E12_ANSWERS:
                    ax.axvspan(a - 0.5, a + 0.5, color=shade, lw=0)
                for gate, ink, marker in zip(step["gate"], inks, ("o", "s", "D"), strict=True):
                    smooth_step(ax, x, gate, ramp=0.5, lw=0.9, color=ink, fill=False)
                    ax.plot(x[-1], gate[-1], marker, ms=3, mfc="none", mew=0.8, color=ink)
                ax.set_ylim(0, 1.02)
                ax.set_xlim(-0.6, len(x) - 0.2)
                ax.set_xticks(x, _E12_TOKENS, fontsize=5)
                ax.tick_params(axis="y", labelsize=6)
                ax.tick_params(axis="x", length=0)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                if j == 0:
                    ax.set_ylabel(run["name"], fontsize=6)
        return fig

    return _plot()


def e12_along_figure() -> str:
    alt = """
        In all four runs the mask starts near full strength at every position, and by epoch 32 it is nearly off
        everywhere but the answers, where it stays to the end. With the focus over slices it ends mostly at one
        slice. A grid of step charts over the 24 positions of a context, four runs by five epochs (4, 16, 32, 64 and
        400), as the temperature falls from 0.98 to 0.1.
    """
    name = lambda lab: (
        f"{'over slices' if 'slices' in RUNS[lab]['kind'] else 'slice by slice'}, seed {RUNS[lab]['model_seed']}"
    )  # noqa: E731
    return along_draw(along_data(E12_KEPT, _E12_ALONG, name), "e12", _E12_ALONG_CAPTION, alt)


_E13_ALONG = ("4", "8", "16", "32", "64")


_E14_ALONG_CAPTION = """
    **Where the mask was along training, with the embedding table held off the axis.** As the figure of E13.
"""


def e14_along_figure() -> str:
    alt = """
        In all four runs the mask is spread over the whole context while it is weak. At seeds 900 and 902 it has
        drawn back to the answers by epoch 32 and stays there, mostly at slices 2 and 3. At seed 901 it ends at the
        equals signs at slice 3, and at seed 903 at the first operand at slice 3. A grid of step charts over the 24
        positions of a context, four runs by six epochs (4, 8, 16, 32, 64 and 400).
    """
    return along_draw(
        along_data(E14, _E13_ALONG, lambda lab: f"seed {RUNS[lab]['model_seed']}"), "e14", _E14_ALONG_CAPTION, alt
    )


_E15_ALONG_CAPTION = """
    **Where the mask was along training, with the focus on the magnitude of the alignment.** As the figure of E13.
"""


def e15_along_figure() -> str:
    alt = """
        In all four runs the mask is spread over the whole context while it is weak. At seeds 900, 901 and 903 it
        is strongest at the answers by epoch 32, mostly at slices 2 and 3; at seed 901 part of it stays on other
        positions to the end. At seed 902 it goes to the operands and stays there. A grid of step charts over the 24 positions of a context, four runs by six
        epochs (4, 8, 16, 32, 64 and 400).
    """
    data = along_data(E15_ABS, _E13_ALONG, lambda lab: f"seed {RUNS[lab]['model_seed']}")
    return along_draw(data, "e15", _E15_ALONG_CAPTION, alt)


_E15_SLOW_ALONG_CAPTION = """
    **Where the mask was along training, with the focus on the magnitude of the alignment and sharp by epoch 100.**
    As the figure of E13.
"""


def e15_slow_along_figure() -> str:
    alt = """
        In all four runs the mask is spread over the whole context up to epoch 16. At epoch 32 it is still on every
        position at about half strength or more, and strongest at the answers. By epoch 64 it has drawn back to
        the answers, and it ends there in all four runs, mostly at slices 2 and 3. At seed 902 a smaller part
        stays on the operands and the equals signs at slice 3. A grid of step charts over the
        24 positions of a context, four runs by six epochs (4, 8, 16, 32, 64 and 400).
    """
    data = along_data(E15_ABS_SLOW, _E13_ALONG, lambda lab: f"seed {RUNS[lab]['model_seed']}")
    return along_draw(data, "e15-slow", _E15_SLOW_ALONG_CAPTION, alt)


_E15_WHEN_ALONG = ("32", "64", "128", "256")
_E15_STEP_ALONG_CAPTION = """
    **Where the mask was along training, with the focus stepping from soft to sharp just after epoch 64.** As the figure
    of E13, at later epochs.
"""
_E15_LATE_ALONG_CAPTION = """
    **Where the mask was along training, with the mask coming on just after epoch 128.** As the figure of E13, at
    later epochs. The mask has no strength at epochs 32, 64 and 128; the panels there show where the focus would put it.
"""


def e15_step_along_figure() -> str:
    alt = """
        At epochs 32 and 64 the mask is on every position at more than half strength, a little stronger at the
        answers. At epoch 128, after the step, it is narrow. It ends strongest at the answers at seeds 900 and
        903, spread thinly with a little more at the answers and the equals signs at seed 901, and strongest at
        the second operand at slice 3 at seed 902. A grid of step charts over the 24 positions of a context, four
        runs by five epochs (32, 64, 128, 256 and 400).
    """
    data = along_data(E15_STEP, _E15_WHEN_ALONG, lambda lab: f"seed {RUNS[lab]['model_seed']}")
    return along_draw(data, "e15-step", _E15_STEP_ALONG_CAPTION, alt)


def e15_late_along_figure() -> str:
    alt = """
        At epoch 128, as the mask arrives, the focus is spread over the whole context. By epoch 256 it is
        strongest at the answers in all four runs, and it ends there; at seeds 902 and 903 one operand at slice 3
        has about as much mask as the answers. A grid of step charts over the 24 positions of a context, four
        runs by five epochs (32, 64, 128, 256 and 400).
    """
    data = along_data(E15_LATE, _E15_WHEN_ALONG, lambda lab: f"seed {RUNS[lab]['model_seed']}")
    return along_draw(data, "e15-late", _E15_LATE_ALONG_CAPTION, alt)


def e13_along_figure() -> str:
    alt = """
        In all four runs the mask is spread over the whole context while its strength is small, and by epoch 32
        most of it is at the answers. At seeds 900, 901 and 902 it stays at the answers to the end, mostly at
        slice 3; at seed 903 it ends at the operands at slice 3. A grid of step charts over the
        24 positions of a context, four runs by six epochs (4, 8, 16, 32, 64 and 400).
    """
    return along_draw(
        along_data(E13, _E13_ALONG, lambda lab: f"seed {RUNS[lab]['model_seed']}"), "e13", _E13_ALONG_CAPTION, alt
    )


_LEAN_ROLES = (("`?`", 1, "o"), ("`=`", 3, "s"), ("separator", 5, "D"))
_LEAN_FORMS = ("no mask", "mask, no ramp", "mask, ramped")


def _lean_form(lab: str) -> str:
    kind = RUNS[lab]["kind"]
    return _LEAN_FORMS[0 if kind.startswith("control") else 2 if "ramp" in kind else 1]


def lean_data(labels: list[str]) -> dict:
    """The alignment with e₁ at the embedding slice along training, by role, with the schedules of the mask."""

    def run(lab: str) -> dict:
        t = RUNS[lab]["traj"]
        a = np.asarray(t["alpha_other"])[:, 0, :6]
        c = ex.CONDITIONS[RUNS[lab]["kind"]]
        tau = None
        if "tau_start" in c and not c.get("no_mask"):
            tau = pool_temperature(t["epoch"], c["tau_start"], c["tau"], c["tau_anneal_end"])
        return {
            "form": _lean_form(lab),
            "seed": RUNS[lab]["model_seed"],
            "epoch": t["epoch"],
            "syntax": {role: a[:, i].tolist() for role, i, _ in _LEAN_ROLES},
            "colors": [a[:, i].tolist() for i in (0, 2, 4)],
            "weight": t["weight"],
            "tau": None if tau is None else np.asarray(tau).tolist(),
        }

    return {"runs": [run(lab) for lab in labels]}


@memo
def lean_draw(data: dict, alt_text: str) -> str:  # noqa: C901 — one figure
    @themed(
        name="masking-scout-e13-lean",
        alt_text=alt_text,
        caption="""
            **The lean of the token embeddings along training.** One column per seed and one row per form: no mask,
            the mask of E12 over slices at full strength from the start, and that mask ramped. Each panel shows the
            alignment with $e_1$ at the embedding slice. The last column has the schedules of each form. The epochs
            are on a log scale, because the lean starts early. No run with no mask was made at seeds 900 and 901.
        """,
    )
    def _plot() -> plt.Figure:  # noqa: C901 — a grid of panels drawn in one pass
        from matplotlib.lines import Line2D

        runs = data["runs"]
        seeds = sorted({r["seed"] for r in runs})
        by = {(r["form"], r["seed"]): r for r in runs}
        fig, axes = plt.subplots(
            len(_LEAN_FORMS), len(seeds) + 1, figsize=(7.2, 4.2), layout="constrained", sharex=True, squeeze=False,
            width_ratios=(*[1.0] * len(seeds), 0.8),
        )  # fmt: skip
        inks = (ink_diff(), light_dark("#444", "#ccc"), light_dark("#888", "#888"))
        neutral = light_dark("#444", "#ccc")
        for i, form in enumerate(_LEAN_FORMS):
            for j, seed in enumerate(seeds):
                ax = axes[i, j]
                run = by.get((form, seed))
                if i == 0:
                    ax.set_title(f"seed {seed}", fontsize=7)
                if j == 0:
                    ax.set_ylabel(f"{form}\nα at the embedding", fontsize=6.5)
                ax.set_ylim(-1.02, 1.02)
                ax.tick_params(labelsize=6, labelleft=j == 0)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                if run is None:
                    ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", va="center", fontsize=6.5, color=ghost())  # fmt: skip
                    continue
                x = np.asarray(run["epoch"])
                keep = x >= 4
                ax.axhline(0, color=ghost(), lw=0.5)
                for y in run["colors"]:
                    ax.plot(x[keep], np.asarray(y)[keep], color=ghost(), lw=0.6)
                for (role, _, marker), ink in zip(_LEAN_ROLES, inks, strict=True):
                    y = np.asarray(run["syntax"][role])
                    ax.plot(x[keep], y[keep], color=ink, lw=1.0)
                    ax.plot(x[-1], y[-1], marker, ms=3.5, mfc="none", mew=0.9, color=ink, clip_on=False)
            low = axes[i, -1]
            run = next((r for r in runs if r["form"] == form), None)
            if i == 0:
                low.set_title("schedules", fontsize=7)
            if run is not None:
                x = np.asarray(run["epoch"])
                keep = x >= 4
                low.plot(x[keep], np.asarray(run["weight"])[keep], color=neutral, lw=1.0)
                if run["tau"] is not None:
                    low.plot(x[keep], np.asarray(run["tau"])[keep], color=neutral, lw=0.8, ls="--")
            low.set_ylim(-0.05, 1.05)
            low.yaxis.tick_right()
            low.tick_params(labelsize=6)
            for side in ("top", "left"):
                low.spines[side].set_visible(False)
        for ax in axes[-1]:
            ax.set_xscale("log")
            ax.set_xticks([4, 16, 64, 400], ["4", "16", "64", "400"])
            ax.minorticks_off()
            ax.set_xlabel("epoch", fontsize=7)
        handles = [
            *(
                Line2D([], [], color=ink, lw=1.0, marker=marker, ms=3.5, mfc="none", mew=0.9, label=role.strip("`"))
                for (role, _, marker), ink in zip(_LEAN_ROLES, inks, strict=True)
            ),
            Line2D([], [], color=ghost(), lw=0.6, label="color tokens (operands, answer)"),
            Line2D([], [], color=neutral, lw=1.0, label="mask strength"),
            Line2D([], [], color=neutral, lw=0.8, ls="--", label="τ of the focus"),
        ]
        fig.legend(handles=handles, loc="outside upper center", ncols=6, frameon=False, fontsize=6.5)
        return fig

    return _plot()


_E13_NO_RAMP = [lab for lab in E12_KEPT if "slices" in RUNS[lab]["kind"]] + of_condition("gr-select-slices-open-r2")
E13_LEAN = E13_PLAIN + _E13_NO_RAMP + E13


def e13_lean_figure() -> str:
    alt = """
        At seed 902 the embedding of the question mark starts at about −0.16 in all three runs. With no mask it
        dips to about −0.3 by epoch 8 and returns to zero by epoch 64. With the mask, ramped or not, it falls to
        about −0.8 by epoch 16 and stays near −0.95. At seed 903 the embedding of the equals sign starts at −0.16;
        with no mask it decays to zero, and with the mask it falls to about −0.9, later under the ramp. At seeds
        900 and 901 the syntax embeddings start a little above zero, rise to about 0.5 under the ramped mask and
        less with no ramp, and end within 0.35 of zero. A grid of line charts over 400 epochs on a log scale, three rows of forms by four
        columns of seeds, with a fifth column for the mask strength and temperature of each form.
    """
    return lean_draw(lean_data(E13_LEAN), alt)


_e12_lead = """
With the embedding table shielded, the edit takes every op to near zero by the end of training, at either sharpening
schedule. With no shield the other ops keep part of their score under the edit, least on one run of the mask that is
sharp from the start, and most with the focus over slices.
"""
_e12_caption = f"""
**Each run at the end of training, beside the oracle and the stored runs.** As the tables of E8, whose mask at the
answers is the first two runs here. {spread_key("seeds", "A stored row gives")}
"""
_e12_kept_lead = """
At seeds 902 and 903 the runs learn every op as the controls do, and the edit takes difference to zero. It takes
the other ops to a tenth or less too, by epoch 64 in all four runs.
"""
_e12_kept_caption = f"""
**The four runs at seeds 902 and 903, at the end of training.** As the tables above. {spread_key("seeds", "A stored row gives")}
"""
_e12_shield, _e12_open = [G[lab] for lab in E12_SHIELD], [G[lab] for lab in E12_OPEN]
_e12_kept = [G[lab] for lab in E12_KEPT]
_e12_all_open = _e12_open + _e12_kept
_e12_good = [g for g in _e12_all_open if g["removal"] >= 0.85 and g["spill"] < 0.35]
_e12_on_answers = [lab for lab in E12_OPEN if _leading_role(lab) == "answer"]
_e12_elsewhere = [lab for lab in E12_OPEN if lab not in _e12_on_answers]

rf"""
## A focused mask (E12)

*Uses: GR on $e_1$ (a backprop mask, no push), focused: the strength of the mask at each position is set by the pooling weights of the anchor. No anchor terms. Labels at 1 in 2.*

Can the pooling weights stand in for the oracle of E8 if they choose where the mask is on? The focused $e_1$ gradient of E8 used them another way. It kept the mask at full strength at every position of a labelled context, and the weights only shared out the gradient along $e_1$. They average 1 over a context, so the gradient along $e_1$ was scaled up at the favored positions, many times over under a sharp focus, and down at the rest. The oracle differs from that in a second respect: it leaves every position but the answers with its whole gradient. Here the weights set the strength of the mask itself, so a position that does not lean toward $e_1$ keeps nearly all of its gradient, as under the oracle.

### The mask

Take one labelled context and one pulled slice $\ell$. The state at position $t$ has alignment $\alpha_{{\ell,t}}$ with $e_1$ (its cosine). The anchor (which these runs do not use) pools the distances $1 - \alpha$ over the $T$ positions of the context with a soft minimum at temperature $\tau_p$:

$$
m_\ell = -\tau_p \log \frac{{1}}{{T}} \sum_t \exp\!\left(-\frac{{1 - \alpha_{{\ell,t}}}}{{\tau_p}}\right)
$$

In an anchored run this pool is the pull term of the loss. The runs here have no such term, and no loss is taken on $m_\ell$. They borrow only the weights that come with it. The weight of a position is how much the pool responds to it, which is a softmax of $\alpha / \tau_p$:

$$
w_{{\ell,t}} = \frac{{\exp(\alpha_{{\ell,t}} / \tau_p)}}{{\sum_{{t'}} \exp(\alpha_{{\ell,t'}} / \tau_p)}}
$$

The strength of the mask at a position is its weight over the largest weight in the context. The sum cancels, and the strength depends only on how far the state is behind the leader:

$$
g_{{\ell,t}} = \frac{{w_{{\ell,t}}}}{{\max_{{t'}} w_{{\ell,t'}}}} = \exp\!\left(-\frac{{\max_{{t'}} \alpha_{{\ell,t'}} - \alpha_{{\ell,t}}}}{{\tau_p}}\right)
$$

On the way back through the state, the gradient along $e_1$ passes whole and the rest is scaled by $1 - g_{{\ell,t}}$. Nothing is scaled up: every factor is between 0 and 1. No gradient flows through $g$. So in every labelled context one position per pulled slice has the whole mask, and the temperature sets how many others share it.

{e12_falloff_figure()}

At a temperature of 1.0 the mask covers the whole context at more than half strength, which is close to the fixed masks of E2. At 0.1 it is nearly off for a state 0.3 behind the leader. A temperature that starts at 1.0 and sharpens to 0.1 therefore begins as a mask on everything and ends as a mask on a few positions.

The anchor also pools over slices, at a temperature $\tau_\ell$: a slice has the weight $p_\ell \propto \exp(-m_\ell / \tau_\ell)$. In the default form above these weights cancel, because each slice is divided by its own largest weight. The last condition here divides by the largest of $w_{{\ell,t}}\,p_\ell$ over the positions and the pulled slices together. With the two temperatures equal, as in these runs, that is the same falloff measured from the leader over all three slices, so a slice where no state leans toward $e_1$ keeps most of its gradient.

### The runs

Focused mask, shield
:   The mask above, with the temperature sharpening from 1.0 to 0.1 by epoch 40 or by epoch 200. The embedding table is shielded: a labelled context does not update it, as in E3.

Focused mask, no shield
:   The same with the embedding table open to labelled contexts, as under the oracle. Sharp by epoch 40, or at 0.1 from the first step.

Focused mask over slices, no shield
:   The focus over positions and slices together, sharp by epoch 40.

{edit_curves_figure(E12, "e12", _e12_lead)}

In the first ten runs (four with the shield, six without) no token embedding lay along the axis by the end. The alignment of a token embedding with $e_1$ was at most {num(max(abs(emb_alpha(lab)) for lab in E12))} in size, against {span(abs(emb_alpha(lab)) for lab in E8_FOCUS + E8_TAU)} for the focused $e_1$ gradient of E8, and `difference` ended at {span(g["difference"] for g in _e12_shield + _e12_open)}, which reaches from the range of the controls ({_ctl_d}) to a tenth under it.

{edit_table(E8_ANSWERS + E12, _e12_caption)}

With the shield, the edit was not selective. It removed nearly all of `difference` and most of every other op (spill of {span(g["spill"] for g in _e12_shield)}), and an edit along a typical other axis removed about half of `difference` too (a baseline of {span(g["baseline"] for g in _e12_shield)}). So these runs were more fragile to any edit than the fixed masks of E2.

With no shield, the fragility mostly went away: the baseline was {span(g["baseline"] for g in _e12_open)}, against {span(G[lab]["baseline"] for lab in E8_ANSWERS)} for the oracle. Removal net of the baseline was {span(g["removal"] for g in _e12_open)}, with {sum(g["removal"] >= 0.85 for g in _e12_open)} of the {len(_e12_open)} runs at 0.85 or more, where the oracle runs are. The spill was larger than under the oracle, at {span(g["spill"] for g in _e12_open)} against {both(G[lab]["spill"] for lab in E8_ANSWERS)}.

The next figure shows where the mask was at the end of training, measured on held-out `difference` contexts with the weights of the trained model.

{e12_selection_figure()}

The mask ended at different positions from run to run. In {len(_e12_on_answers)} of the {len(_e12_open)} runs with no shield, the role with the most mask at slices 2 and 3 was the answer. In the other {len(_e12_elsewhere)} it was a syntax token, and those runs had the lowest removal of the six ({span(G[lab]["removal"] for lab in _e12_elsewhere)}). With the focus slice by slice, slice 1 often had its mask on a syntax token or an operand. With the focus over slices, one run left slice 1 nearly free and masked the answers at slices 2 and 3; the other masked the separator.

### Two more seeds, with checkpoints

The runs above kept no checkpoints, so they cannot show how the mask got to where it ended. We ran two of the forms with no shield again, at seeds 902 and 903, keeping a checkpoint after epochs {", ".join(str(e) for e in ex.KEEP_EPOCHS[:-1])} and {ex.KEEP_EPOCHS[-1]}: the focus slice by slice and the focus over slices, both sharp by epoch 40.

{e12_along_figure()}

The mask found the answers in all four runs. While the focus is soft it covers the whole context at most of its strength, as the falloff figure says it should. By epoch 32 it has drawn back to the answers, and it stays there. With the focus over slices the mask at slice 1 ends nearly off.

{edit_curves_figure(E12_KEPT, "e12-kept", _e12_kept_lead)}

All four runs latched, in the other direction. A syntax token embedding ended along $-e_1$ (α at the embedding of {span(emb_alpha(lab) for lab in E12_KEPT)}): `?` and the separator on seed 902, `=` on seed 903. The lean grew over the first 32 epochs, most of it while the mask still covered much of the context, and from epoch 64 on the edit left a tenth or less of the other ops (spill of {span(g["spill"] for g in _e12_kept)}). The two forms latched on the same token at each seed. They differ little while the focus is soft, so we count this as two seeds and not as four separate runs.

{edit_table(E12_KEPT, _e12_kept_caption)}

The focus did not respond to that latch, because it follows the signed alignment: a state along $-e_1$ is as far behind the leader as a state can be, so it gets no mask. The mask stayed on the answers while the token lay on the axis. Routing itself does not set the sign, as E8 noted. A labelled context sends the embedding table only the gradient along $e_1$ at masked positions, in either direction, and in the soft phase nearly every position is masked. That is the setup of E2, where a token embedding also moved onto the axis. The runs that were sharp from the first step had no soft phase. A token embedding still leaned part of the way toward the axis in both (α of {both(emb_alpha(lab) for lab in E12_OPEN if RUNS[lab]["kind"] == "gr-select-sharp-open-r2")}), and one of them spilled nearly as much as a latched run.

What we make of it. The focus does what it was built to do: with the rest of a labelled context left its gradient, it put the mask on the answers in {len(_e12_on_answers) + len(E12_KEPT)} of the {len(_e12_all_open)} runs with no shield, with no knowledge of the corpus layout. That did not make the edit selective. {len(_e12_good)} of those {len(_e12_all_open)} runs removed most of the op at a spill under 0.35, and none matched the spill of the oracle on its better run. The others either had the mask elsewhere and removed less, or had a token embedding on the axis and lost every op under the edit. Two things are untried and may matter: a shield or a cost that keeps the embedding table off the axis without the fragility the full shield brought, and a focus on the magnitude of the alignment in place of its signed value. These are four seeds, at 1 label in 2 alone.
"""

# %%


def _lean_at(lab: str, role: int, epoch: int) -> float:
    """The alignment with e₁ at the embedding slice for the token at position *role*, after *epoch* epochs."""
    t = RUNS[lab]["traj"]
    i = int(np.argmin(np.abs(np.asarray(t["epoch"]) - epoch)))
    return float(np.asarray(t["alpha_other"])[i, 0, role])


def _lean_peak(lab: str) -> float:
    """The largest size of that alignment over the syntax tokens and the whole run."""
    return float(np.abs(np.asarray(RUNS[lab]["traj"]["alpha_other"])[:, 0, [1, 3, 5]]).max())


_e13 = [G[lab] for lab in E13]
_e13_ok = [lab for lab in E13 if RUNS[lab]["model_seed"] in (900, 901)]
_e13_latched = [lab for lab in E13 if RUNS[lab]["model_seed"] in (902, 903)]
_e13_902, _e13_903 = _e13_latched
_plain_902, _plain_903 = E13_PLAIN
_noramp_902, _noramp_903 = (lab for lab in _E13_NO_RAMP if RUNS[lab]["model_seed"] in (902, 903))
_e13_lead = """
At seeds 900 and 901 the runs learn every op as the controls do, the edit takes difference to near zero, and the other
ops keep most of their score under the edit. At seeds 902 and 903 the edit takes every op to zero from about epoch 64
on.
"""
_e13_caption = f"""
**The ramped runs at the end of training.** As the tables of E12, beside the oracle of E8. The control row counts the
eight stored controls and the two at seeds 902 and 903. {spread_key("seeds", "A stored row gives")}
"""

# REVIEW: claims review, second round. "A ramp therefore delays the latch at most" is scoped to the one ramp that was
# run. The anchor comparison names the three tokens `_lean_peak` covers; with the newline counted, the largest
# alignment in those two runs is 0.036. Verify: `alpha_other` at slice 0, position 23.
rf"""
## A ramp on the mask strength (E13)

*Uses: the focused mask of E12 over slices, no shield, with the strength of the whole mask ramped in. No anchor terms. Labels at 1 in 2. Two more controls for reference.*

Does the latch of E12 need a strong mask while the focus is still soft? In the kept runs of E12 a syntax token embedding moved toward $-e_1$ over the first 32 epochs, when the mask was at full strength and covered most of the context. The anchor has no strong term that early. Its pull weight $\lambda_a$ starts at zero and rises over the first 40 epochs. Here the mask follows that schedule: the strength of E12 at each position is multiplied by a weight of {num(_weight_at(E13[0], 4))} at epoch 4, {num(_weight_at(E13[0], 8))} at epoch 8, {num(_weight_at(E13[0], 16))} at epoch 16, and 1 from epoch 40, when the focus is sharp. The weight then holds at 1 and drops to {num(_weight_at(E13[0], 400), ".1f")} over the last 40 epochs. That drop is the end anneal of the stored schedule, which this harness reuses. The recipe of record has since left it out, after the [cooldown](/docs/m2/cooldown/report.py) experiment found that it changes nothing for the anchor. We have not tested whether it matters for a mask.

Focused mask over slices, ramped
:   The mask of E12 with the focus over positions and slices together, times the ramp. The focus is sharp, over positions and over slices, by epoch 40. Four runs, at seeds 900 to 903, with checkpoints.

Control
:   Plain training with no mask and no anchor term in the loss, on the same batches, at seeds 902 and 903. These are controls like the eight stored ones, at the seeds of interest. They show what the token embeddings do there when nothing is routed.

{edit_curves_figure(E13, "e13", _e13_lead, by=lambda lab: "seeds 900 and 901" if lab in _e13_ok else "seeds 902 and 903", brief=True)}

All four runs learned every op as the controls do (`difference` at {span(g["difference"] for g in _e13)}). The edit differed by seed.

{edit_table(E8_ANSWERS + E13, _e13_caption, controls=E13_PLAIN)}

At seeds 900 and 901 the edit was fairly selective. Net of the baseline it removed {both(G[lab]["removal"] for lab in _e13_ok)} of `difference`, where the oracle removed {both(G[lab]["removal"] for lab in E8_ANSWERS)}. The spill was {both(G[lab]["spill"] for lab in _e13_ok)}, and that of the oracle {both(G[lab]["spill"] for lab in E8_ANSWERS)}. These two runs are as selective as the best run of E12.

At seeds 902 and 903 a syntax token embedding ended along $-e_1$ again (α at the embedding of {both(emb_alpha(lab) for lab in _e13_latched)}), and the edit removed most of every op (spill of {both(G[lab]["spill"] for lab in _e13_latched)}), as in the runs of E12 at those seeds. The next figure shows how the token embeddings got there, beside runs with no ramp and controls with no mask.

{e13_lean_figure()}

The lean starts before any mask. At seed 902 the `?` embedding had an alignment of {num(_lean_at(_plain_902, 1, 4))} with $e_1$ after epoch 4 in the control, and at seed 903 the `=` embedding had {num(_lean_at(_plain_903, 3, 4))}. The three runs at each seed agree on those values, so they come from the seed and from the first epochs of plain training. With no mask the lean went away: by epoch 64 both embeddings were within {num(max(abs(_lean_at(_plain_902, 1, 64)), abs(_lean_at(_plain_903, 3, 64))))} of zero, and the edit of those runs removed almost nothing.

With the mask the lean grew, and a weak mask was enough. At seed 902 the ramped run had `?` at {num(_lean_at(_e13_902, 1, 16))} after epoch 16, when the mask had reached {num(_weight_at(_e13_902, 16))} of its strength; the run with the mask at full strength from the start had {num(_lean_at(_noramp_902, 1, 16))}, and the run with no mask {num(_lean_at(_plain_902, 1, 16))}. At seed 903 the ramp delayed the move. The `=` embedding held near its starting value until about epoch 16 and was at {num(_lean_at(_e13_903, 3, 32))} after epoch 32, against {num(_lean_at(_noramp_903, 3, 32))} with no ramp. By epoch 64 the two runs were level, and both ended along $-e_1$.

Plain training removes the lean and the routed gradient grows it, so how strong the mask is should decide which of the two wins. These runs do not show where that point is. A third of full strength was past it at seed 902, and no run held the mask below full strength for long.

Seeds 900 and 901 began with a lean of a similar size in the other direction: the `=` embedding was at {both(_lean_at(lab, 3, 4) for lab in _e13_ok)} after epoch 4. In the ramped runs it grew too, to about {num(max(_lean_peak(lab) for lab in _e13_ok), ".1f")} at its largest in both, and then came back toward zero. With no ramp the syntax embeddings at those seeds moved less.

{e13_along_figure()}

The mask itself found the answers in three of the four runs. At seeds 900, 901 and 902 it was spread over the context while it was weak and had drawn back to the answers by epoch 32, mostly at slice 3. At seed 903 it was at the answers at epoch 32 and ended at the operands at slice 3. As in E12, a token along $-e_1$ gets no mask, so the mask figure does not show the latch.

What we make of it. These runs are evidence that the latch comes from a feedback and not from the soft phase alone. A token embedding that starts with a small lean along the axis, in either direction, loses it in plain training. When labelled contexts send the embedding table gradient along $e_1$ only, the lean grows instead, and at seed 902 a mask at a third of its strength or less was enough. So this ramp delayed the latch at most. In these four seeds the leans toward $-e_1$ grew into a latch under every form of the focused mask we tried, and the leans toward $+e_1$ did not reach a full latch, though with the focus sharp from the start one reached 0.86 before easing and another held at 0.40. The two signs are at different seeds. The focus is not symmetric in that sign: a state along $+e_1$ leads its context and gets the mask, and a state along $-e_1$ gets none. We have not tested whether that explains the difference. Where no token latched, the ramped runs were as selective as the best of E12. That is two runs, and could be chance.

The anchor has the same early lean available to it and does not latch at these seeds: in the anchor runs of E7 at seeds 902 and 903 the alignment of the `?`, `=`, or `,` embedding was never more than {num(max(_lean_peak(lab) for lab in E7 if RUNS[lab]["model_seed"] in (902, 903)))} in size. Its anti term acts on the embedding slice from the first step, and routing here has no counterpart to it. An anti term at the embedding slice alone, beside the focused mask, would be the counterpart. We did not run it; E14 removes the lean at its source.
"""

# %%

_e14 = [G[lab] for lab in E14]
_e14_answers = [lab for lab in E14 if _leading_role(lab) == "answer"]
_e14_elsewhere = [lab for lab in E14 if lab not in _e14_answers]
_e14_lead = """
With the embedding table held off the axis, all four runs learn every op as the controls do, and the other ops keep
nearly all of their score under the edit for the whole run. The edit takes difference to near zero at seeds 900 and
902, to about a quarter of its score at seed 901, and removes only a third of it at seed 903.
"""
_e14_caption = f"""
**The runs with the embedding table held off the axis, at the end of training.** As the tables of E13, beside the
oracle of E8 and the ramped runs of E13. {spread_key("seeds", "A stored row gives")}
"""

rf"""
## The embedding table held off the axis (E14)

*Uses: the ramped focused mask of E13, with every token embedding held at zero on $e_1$ for the whole run. No anchor terms. Labels at 1 in 2.*

Does the latch go away if no token embedding can have a component on $e_1$? E13 traced the latch to a small lean that a syntax token embedding had in the first epochs. That lean is the random initialization. We inspected the initial weights at seeds 902 and 903: the `?` embedding at seed 902 starts with an alignment of −0.12 with $e_1$, and the `=` embedding at seed 903 with −0.15, against {num(_lean_at(_plain_902, 1, 4))} and {num(_lean_at(_plain_903, 3, 4))} after epoch 4. A random unit vector in 64 dimensions has about that much on any one axis.

`difference` is a latent concept: no token marks it, so no token embedding needs a component on the axis that holds it. This condition removes that component. At initialization, and again after every step, the $e_1$ component of every token embedding is set to zero and the embedding is scaled back to unit length. The readout table is separate and is left alone. Everything else is the ramped mask of E13, at seeds 900 to 903, with checkpoints.

{edit_curves_figure(E14, "e14", _e14_lead, by=lambda lab: "seeds 900 and 901" if RUNS[lab]["model_seed"] < 902 else "seeds 902 and 903", brief=True)}

{edit_table(E8_ANSWERS + E13 + E14, _e14_caption)}

The edit cost the other ops little in all four runs. The spill was {span(g["spill"] for g in _e14)}, in the range of the oracle ({both(G[lab]["spill"] for lab in E8_ANSWERS)}) and at or under the lowest spill of E12 and E13. All four learned every op as the controls do (`difference` at {span(g["difference"] for g in _e14)}), and the baseline was {span(g["baseline"] for g in _e14)}.

Removal varied a lot: {span(g["removal"] for g in _e14)} net of the baseline. The next figure shows where the mask was.

{e14_along_figure()}

Removal followed the mask. In the two runs where the mask ended at the answers, the edit removed {both(G[lab]["removal"] for lab in _e14_answers)} of `difference`. In the other two it ended at `=` (seed 901) and at the first operand (seed 903), and the edit removed {both(G[lab]["removal"] for lab in _e14_elsewhere)}. At seed 903 the mask of E13 also ended at the operands, so where the mask ends may depend on the seed more than on the table.

What we make of it. Holding the table off the axis did what the ramp did not: no run latched, and none could. With the latch gone, the edit cost the other ops little, and what is left to fix is the position rule. In these four runs the focus found the answers at two seeds and removed most of the op there, a little less than the oracle; at the other two it routed states that hold less of the op, and the edit left much of `difference` in place. Over E12 to E14, the focus ended at the answers in most runs and not in all. E15 looks at why. These are four runs at 1 label in 2.
"""

# %%


def _placed(lab: str, epoch: int = 400) -> float:
    """Mean alignment with e₁ at the three example answers of `difference` contexts, over slices 2 and 3."""
    t = RUNS[lab]["traj"]
    i = int(np.argmin(np.abs(np.asarray(t["epoch"]) - epoch)))
    return float(np.asarray(t["alpha_anchored"])[i][2:4][:, [4, 10, 16]].mean())


def _role_alpha(lab: str, epoch: int, role: int, series: str = "alpha_anchored") -> float:
    """Mean alignment with e₁ at slice 3 at one role of the first equation, after *epoch* epochs."""
    t = RUNS[lab]["traj"]
    i = int(np.argmin(np.abs(np.asarray(t["epoch"]) - epoch)))
    return float(np.asarray(t[series])[i][3][role])


def _where(lab: str) -> str:
    return "oracle: answers" if lab in E15_ORACLE else _leading_role(lab)


def sign_table(labels: list[str], caption: str) -> str:
    head = ["run", "α at the answers, epoch 32", "at the end", "most mask at", "removal ↑", "spill ↓"]
    rows = [
        [run_name(lab), num(_placed(lab, 32)), num(_placed(lab)), _where(lab), num(G[lab]["removal"]), num(G[lab]["spill"])]
        for lab in labels
    ]  # fmt: skip
    return table_html(head, rows, caption)


_e15_o, _e15_s, _e15_a, _e15_as = ([G[lab] for lab in labs] for labs in (E15_ORACLE, E15_SLOW, E15_ABS, E15_ABS_SLOW))
_signed = E14 + E15_SLOW
_signed_pos = [lab for lab in _signed if _placed(lab, 32) > 0]
_signed_neg = [lab for lab in _signed if _placed(lab, 32) <= 0]
_abs_hit = [lab for lab in E15_ABS if _leading_role(lab) == "answer"]
_abs_miss = [lab for lab in E15_ABS if lab not in _abs_hit]
_abs_slow_hit = [lab for lab in E15_ABS_SLOW if _leading_role(lab) == "answer"]
_abs_slow_neg = [lab for lab in E15_ABS_SLOW if _placed(lab, 32) < 0]
assert (len(_signed_pos), len(_signed_neg), len(_abs_hit), len(_abs_slow_hit), len(_abs_slow_neg)) == (
    4,
    4,
    3,
    4,
    2,
), "the E15 text counts these runs in words"
_e15_st, _e15_la, _e15_ra = ([G[lab] for lab in labs] for labs in (E15_STEP, E15_LATE, E15_RAMP))
_ramp_spilled = [lab for lab in E15_RAMP if G[lab]["spill"] > 0.2]
assert [RUNS[lab]["model_seed"] for lab in _ramp_spilled] == [902], "the E15 text names this run"
_step_hit = [lab for lab in E15_STEP if _leading_role(lab) == "answer"]
_late_hit = [lab for lab in E15_LATE if _leading_role(lab) == "answer"]
assert (len(_step_hit), len(_late_hit)) == (3, 4), "the E15 text counts these runs in words"
_e15_when_lead = """
With the focus sharp by epoch 100, all four runs remove difference from about epoch 64 on at little cost to the
other ops. With the ramp of 100 epochs as well, the edit takes hold a little later, and in one run it costs
the other ops much more. With the focus stepping at epoch 64, the edit removes difference for the whole run, and one run
leaves a little of it at the end. With the mask from epoch 128, the edit removes little before the
mask arrives and nearly all of difference within some 30 epochs after; the other ops lose more under the edit than in the
other two conditions.
"""
_e15_when_caption = f"""
**When the focus decides and when the mask arrives, at the end of training.** As the tables of E14.
{spread_key("seeds", "A stored row gives")}
"""
_e15_when_sign_caption = """
**The sign of the placement and where the mask ended, for the other schedules.** As the table above.
"""
_e15_lead = """
With the oracle mask and the table off the axis, the edit takes difference to near zero and leaves the other ops
nearly whole. With the focus on the signed alignment and a slower sharpening, two runs do the same and two lose
part of the removal after epoch 100. With the focus on the magnitude of the alignment, three runs remove difference for
the whole run at little cost to the other ops; in the fourth the edit removes part of difference for most of the
run and costs the other ops more. With that focus and the slower sharpening, all four runs remove difference
from about epoch 64 on at little cost to the other ops.
"""
_e15_sign_caption = """
**The sign of the placement and where the mask ended.** One row per run with the table held off the axis: the four
of E14 and the runs of this section. The alignment is the mean over the three example answers of held-out
`difference` contexts at slices 2 and 3.
"""
_e15_caption = f"""
**The runs of this section at the end of training.** As the tables of E14. {spread_key("seeds", "A stored row gives")}
"""

# REVIEW: claims review, second round. Two statements did not match the stored trajectories. (1) At seed 902 under the
# focus on |α| (sharp by 40) the alignment at the answers never became larger in `difference` contexts than in the
# others, at slice 2 or 3; it does under sharp by 100, by epoch 64. Verify: `alpha_anchored` against `alpha_other` at
# roles 4, 10, 16. (2) Its spill of 0.32 is not the largest with the table off the axis: a ramp-100 run of E16 has 0.36.
rf"""
## The sign of the placement (E15)

*Uses: the setup of E14 (ramped mask, embedding table held off $e_1$) with three changes: the oracle mask at the answers, a focus that sharpens by epoch 100, and a focus on the magnitude of the alignment. A last condition has the last two together. No anchor terms. Labels at 1 in 2.*

Why did the focus of E14 miss the answers in two runs of four? Routing asks the model to use the axis and does not say which way: under the oracle of E8 the answers were aligned with $e_1$ in one run and with $-e_1$ in the other. The focus of E12 to E14 followed the signed alignment. A state along $-e_1$ was as far behind the leader as a state could be, so it got no mask. If a run started to place the op at the answers along $-e_1$, the focus could not follow it there.

Oracle, table off the axis
:   The mask at the example answers alone, as in E8, at full strength from the first step with no ramp, with the table held off the axis. Seeds 900 and 901. It shows what the mask can do in this setup when the positions are right.

Focus on α, sharp by 100
:   The condition of E14 with the temperature of the focus reaching 0.1 at epoch 100 in place of epoch 40, so the focus settles on its positions later. The mask weight still drops over the last 40 epochs, as in E14. Seeds 900 to 903.

Focus on |α|
:   The condition of E14 with the focus on the magnitude of the alignment: $|\alpha|$ takes the place of $\alpha$ in the weighting, so a state along either direction can lead. Seeds 900 to 903. In these four runs the mask weight also holds at 1 to the end of training, as the recipe of record now does.

Focus on |α|, sharp by 100
:   The focus on $|\alpha|$ with the temperature reaching 0.1 at epoch 100, and the mask weight held to the end. Seeds 900 to 903. We ran it after seeing the other three, to let the focus settle after the alignment at the answers has become specific to the op.

{edit_curves_figure(E15, "e15", _e15_lead, brief=True)}

{sign_table(E14 + E15, _e15_sign_caption)}

{edit_table(E15, _e15_caption, controls=E13_PLAIN)}

With the signed focus, the mask ended at the answers where they leaned toward $e_1$ and elsewhere where they leaned toward $-e_1$. That holds for all eight runs of E14 and of the slower sharpening: the four with a positive alignment at the answers at epoch 32 ended with removal of {span(G[lab]["removal"] for lab in _signed_pos)}, and the four with a negative one with {span(G[lab]["removal"] for lab in _signed_neg)}. The slower sharpening raised removal in the negative runs and did not close the gap. In those two runs the edit removed nearly all of `difference` up to about epoch 64, while the soft focus still covered the answers, and less once it had sharpened onto other positions.

The oracle did well with either sign. Its two runs placed the op in opposite directions, and removal was {both(g["removal"] for g in _e15_o)} at a spill of {both(g["spill"] for g in _e15_o)}.

With the focus on $|\alpha|$, the mask ended with more at the answers than at any other role in three of the four runs, one of them with the answers along $-e_1$. In those runs the edit removed {span(G[lab]["removal"] for lab in _abs_hit)} of `difference` at a spill of {span(G[lab]["spill"] for lab in _abs_hit)}, close to the oracle.

{e15_along_figure()}

The four runs got to their masks by different routes. By epoch 16 the mask at seed 900 already stood out at the answers, and it stayed there. At seed 902 it already stood out at the operands, and it stayed there too. At seeds 901 and 903 the mask at epoch 16 was still nearly even over the context. At seed 903 it then moved to the answers and was there alone by the end. At seed 901 it moved part of the way: it ended strongest at the answers, with a good share left on the second operand and the `=` of each example.

At epoch 8 the states that lead do so equally in `difference` contexts and in the others. At seed 902 the first operand had an alignment of {num(_role_alpha(_abs_miss[0], 8, 0))} at slice 3 in `difference` contexts and {num(_role_alpha(_abs_miss[0], 8, 0, "alpha_other"))} in the rest, and the answers {num(_role_alpha(_abs_miss[0], 8, 4))} and {num(_role_alpha(_abs_miss[0], 8, 4, "alpha_other"))}. So an early lead says nothing about the op. Under the mask, the alignment at the answers became larger in `difference` contexts than in the others between epochs 12 and 32 in the three runs where the mask reached them, At seed 902, where the mask did not reach them, the two stayed level. With no mask it stays small, so the mask largely writes this difference. A focus that settles before then settles on a lean that the first epochs left by chance.

At seed {RUNS[_abs_miss[0]]["model_seed"]}, where the mask stayed at the operands, the answers ended with almost no alignment, and the operands were aligned with $-e_1$. The edit removed {num(G[_abs_miss[0]]["removal"])} of `difference` net of a baseline of {num(G[_abs_miss[0]]["baseline"])}, the highest of this section (the other runs have {span(G[lab]["baseline"] for lab in E15 if lab != _abs_miss[0])}), and cost the other ops more than in any other run of this section or E14 (spill of {num(G[_abs_miss[0]]["spill"])}). Through epoch 200 the edit removed only a third to a half of `difference`; it removed nearly all of it only in the last 100 epochs, and its cost to the other ops grew over the same stretch. With the signed focus this seed had its mask at the answers; under the focus on $|\alpha|$ it did not.

With the focus on $|\alpha|$ and sharp by epoch 100, the mask ended at the answers in all four runs, two with the answers along $e_1$ and two along $-e_1$. The edit removed {span(g["removal"] for g in _e15_as)} of `difference` at a spill of {span(g["spill"] for g in _e15_as)}.

{e15_slow_along_figure()}

At epoch 32 the mask in these runs was still on every position at about half strength or more, and strongest at the answers. It drew back to the answers over the next epochs, after the alignment there had become larger in `difference` contexts. No run settled on the operands. At seed 902 a part of the mask stayed on the operands and the `=` at slice 3, at half the strength it had at the answers or less; the other three runs ended with the mask at the answers alone.

What we make of it. The sign seems to account for the misses of the signed focus in these runs: eight of eight follow it. Those are four seeds under two schedules, and the sign at each seed was the same under both, so they count as four. In the slower schedule the sign was already set while the mask was still broad. A focus on the magnitude of the alignment removed that cause, and the runs where it found the answers are the closest to the oracle of any condition with no oracle. But with the focus sharp by epoch 40 it was not reliable. One run of four put the mask on the operands, where the edit is less selective, and one kept part of it off the answers. The sign of the placement is also not fixed by the seed: seed 903 placed the op along $-e_1$ under the signed focus and along $e_1$ under the focus on $|\alpha|$. The focus and the placement act on each other from the first epochs, and small early differences decide where a run ends. With single runs per seed and condition, a change of condition and a change of chance look alike, so cause and effect are hard to assign here.

With the focus on the magnitude and sharp by epoch 100, four runs of four ended at the answers with scores near those of the oracle. That fits the account above: under a broad mask the alignment at the answers becomes specific to the op, and a focus that sharpens after that has it to choose on. Four runs cannot tell a reliable rule from a good draw, though. The same slower sharpening did not rescue the signed focus, as expected: a focus on the signed alignment cannot follow a negative placement at any pace. More seeds of this condition would say how often it finds the answers. These runs are at 1 label in 2.
"""

# %%

# REVIEW: claims review, second round. The dip in `difference` as the late mask came on was "a fifth to a third"; at
# seeds 902 and 903 it is about 0.09 of 0.6, so the range starts at a seventh. Verify: `eem_per_op` from epoch 128 to 240.
rf"""
## When the focus decides and when the mask arrives (E16)

*Uses: the best condition of E15 (embedding table held off $e_1$, focus on the magnitude of the alignment, sharp by epoch 100, mask weight held to the end) with one change of timing at a time. No anchor terms. Labels at 1 in 2.*

The focus that sharpened by epoch 100 did two things at once: it was present, and broad, while the op was learned, and it chose its positions late. Three more conditions vary the timing. All have the focus on $|\alpha|$, the table off the axis, and the mask weight held to the end, at seeds 900 to 903.

Ramp 100
:   The focus sharpens by epoch 100 as before, and the mask strength takes 100 epochs to ramp in, in place of 40. The mask is then weaker while the focus is still broad.

Step at 64
:   The mask ramps in as before. The focus stays at its softest, a temperature of 1, until epoch 64, and then sharpens to 0.1 within 8 epochs. It asks whether the slow easing matters or only the time of the choice.

Mask from 128
:   No mask until epoch 128. It then ramps in over 40 epochs as before, and the focus sharpens over the 100 epochs from 128. By epoch 128 the model matches `difference` at about 0.6, of 0.72 at the end, so the mask arrives after most of the op is learned. It asks whether the mask has to be there while the op is learned.

{edit_curves_figure(E15_WHEN, "e16", _e15_when_lead, brief=True)}

{sign_table(E15_RAMP + E15_STEP + E15_LATE, _e15_when_sign_caption)}

{edit_table(E15_WHEN, _e15_when_caption, controls=E13_PLAIN)}

With the longer ramp, three runs of four ended like those with the ramp of 40: the mask at the answers, removal of {span(G[lab]["removal"] for lab in E15_RAMP if lab not in _ramp_spilled)}, and spill under 0.1. At seed 902 the first operand at slice 3 ended with as much mask as the answers, and the edit cost the other ops the most of any run in this section (spill of {num(G[_ramp_spilled[0]]["spill"])}). The same seed kept a part of its mask on the operands with the ramp of 40. The model also learned `difference` a little sooner under the weaker early mask.

The longer ramp shows, on a smaller scale, what the mask from epoch 128 shows further on. At epoch 32, with the mask at about a fifth of its strength, the edit removed little of `difference` in three of these four runs; by epoch 64 it removed nearly all of it in every run. So in those runs the part of the op learned by epoch 32, a third to a half of the final score, was not yet removable, and it became so as the mask passed about a third of its strength. The ramp of 40 shows the same thing earlier, around epoch 16.

With the step at 64, the mask ended with most at the answers in three runs of four, and split between the second operand and the answers in the fourth. Removal was {span(g["removal"] for g in _e15_st)} and spill {span(g["spill"] for g in _e15_st)}. That is a wider range than with the slow sharpening ({span(g["removal"] for g in _e15_as)} and {span(g["spill"] for g in _e15_as)}): at seed 901 the mask ended thin and spread out and removal was the lowest of the four, and at seed 903 the edit cost the other ops more.

{e15_step_along_figure()}

With the mask from epoch 128, the edit removed nearly all of `difference` within some 30 epochs of the mask coming on in all four runs, and {span(g["removal"] for g in _e15_la)} of it at the end. Before the mask arrived the edit removed little, as in a control. So the evidence for the op came to lie on the axis quickly, after most of the op had been learned with no mask. As the mask ramped in, the score on `difference` as trained dipped by between a seventh and a third and recovered, in all four runs. The mask ended with most at the answers in all four runs, and in two of them an operand at slice 3 had about as much. The edit cost the other ops more here: spill was {span(g["spill"] for g in _e15_la)}, and above 0.2 in three runs of four.

{e15_late_along_figure()}

What we make of it. With a mask that arrived at epoch 128 the edit still came to remove the op, so routing does not strictly need to be present while the op is first learned for the edit to remove it. However, the edit then cost the other ops more in three runs of four. One account is that states learned with no mask already hold other things along with the op, and a late mask routes them together. Another is plainer: a late mask makes the model rearrange much of what it has already built, and side effects on the other ops are no surprise then. The dip in the score on `difference` as the mask came on fits the second. We have tested neither. The step at epoch 64 did about as well as the slow sharpening in two runs and less well in two, so in these runs the easing looks worth keeping. The longer ramp on the strength changed little in three runs and cost one, so we see no gain from it here. Each condition has four runs, so these are leads to confirm with more seeds. These runs are at 1 label in 2.

"""

# %%

# REVIEW: claims review, second round. "The sites made the largest difference we saw" became "mattered a great deal":
# the label rate took removal from about 0.9 to nothing (E8), and the latch moved spill further than the sites did
# (E13 against E14). The reader mask was compared with SGTM as doing "better", at another label rate and on top of the
# anchor; it is now described as what the mask added to the anchor. Verify: the E7 table.
rf"""
## Discussion

This study set out to learn how to set up the masking methods on our task, ahead of a comparison with the anchor. It does not rank the methods. The anchor was tuned over months and the masks over about ten days, though we brought to them what tuning the anchor had taught us; the anchor scores come from stored runs of other experiments; and most conditions have one to four runs. The points below are ordered from the best supported to the least.

Which sites the mask covers mattered a great deal. A uniform backprop mask over the whole of a labelled context removed `difference` and damaged the other ops (E2). The same mask at the example answers alone removed `difference` at a small cost to the other ops (E8). The later runs mostly agreed. Under the signed focus, removal followed where the mask ended (E14, E15). Spill depended on more than the sites: runs with the mask at the answers still spilled heavily when a token embedding latched (E12, E13) or when the mask arrived late (E16).

On this task a latent concept called for a rule for where to mask. No token marks `difference`; the model infers it from the examples. In several tests of the gradient routing paper, as we understand them, the mask is keyed to something visible in the data, such as a class or a set of tokens, so the question does not come up there. Its unlearning test and both tests of SGTM label whole documents. That is closer to our case, since no one token marks a topic; there the mask covers the document, and on our task a mask over the whole context cost the other ops. We have not yet checked this against the papers line by line. Our rule is the focus: the strength of the mask at each position and slice is set by how far that state already lies along the axis, with no knowledge of the layout of a line. It came close to the oracle in four runs of four once three things were added (E12 to E15), at the seeds where they were developed: the embedding table held off the axis, a focus based on the magnitude of the alignment, and a focus that sharpens slowly. So what we have is gradient routing adapted to a latent concept, and its results are in part results about these additions.

The focus is promising but not yet shown to be reliable. It follows whatever lies along the axis, and the mask writes onto the axis, so the two feed each other: a state that leads early gets more mask and leads more. Holding the embedding table off the axis closes one path for that. Other parts of the model can still lean on the axis, and at seed 902 the operands took part of the mask in every condition with the focus on the magnitude. Sharpening slowly gave four runs of four at the answers, which is too few to call it settled.

The two backprop masks we ran below 1 label in 2 lost removal as labels thinned. At 1 label in 2 the unlabelled half of the `difference` contexts did not stop the edit from removing the op. At 1 in 10 the whole-context mask, run with the anti term, removed under half of it (E4), and at 1 in 50 neither that mask nor the oracle at the answers removed anything (E4, E8), where the anchor removes most. Adding the pull term of the anchor to a masked run at 1 in 50 brought removal back (E5); that run then has both anchor terms beside the mask. One account is that a mask redirects the gradient that labelled contexts already produce and adds nothing of its own, so its share shrinks with the labels while the unlabelled contexts teach the op elsewhere, whereas a loss term adds a signal of its own. We have not tested that account. The focused mask has not been run below 1 in 2, and no rate between 1 in 2 and 1 in 10 was tried. The oracle is a reference there and not a ceiling: it is all or nothing at fixed positions, and the focus is soft and chooses among slices too, so it could do better or worse than the oracle did. Both papers report that unlabelled data is drawn into the routed parts, and SGTM did that here at 1 in 2 (E1); how far it holds for the stream mask at lower rates is open.

The masks met the same obstacles in training that the anchor did. Anchored runs of the spill-by-position experiment also ended with a syntax token embedding on the axis and an edit that erased every op. The recipe of the anchor also ramps its pull weight in, and several experiments went into how sharply its pull is pooled. And the focus, like the pull of the anchor, mostly ended at the example answers. These parallels come from separate studies, and we have not shown that they share a mechanism. They do suggest that what was learned in tuning one method is a fair first guess for the other.

A mask that arrived late still ended with the op removable by the edit, in four runs of four. With no mask until epoch 128, the edit removed nearly all of `difference` within some 30 epochs of the mask coming on, but at more cost to the other ops (E16). The runs cannot say whether the model moved what it had or learned the op again on the axis. Either way, it is a first sign that routing could be applied to a partly trained model that already has most of the op, but that doing so early is cleaner.

Update masks had mixed results on this model. SGTM as published removed `difference` completely, and it did so with half of the `difference` contexts unlabelled. But the model learned `difference` slowly under it, with or without added parts, and with every context labelled it did not learn the op at all (E1, E9). So in the two forms we ran, it works as a removal and costs the model part of the op. We tried no other sizes of the set-aside parts and no lower label rates. We also tried an update mask on the weights that read $e_1$, beside the anchor terms. It went with most of the op removed in eighteen runs of eighteen at 1 label in 50 (E6, E7). The anchor alone already removes most of the op in seven of ten such runs, so this shows what the mask added to the anchor, and it is the most replicated result of this study.

A push is still missing. Nothing in these runs keeps the other ops off the axis: the mask-based pushes of E2 and E3 all used the whole-context mask, before any of the later additions. The spill of the best form was {span(g["spill"] for g in _e15_as)}, against 0.02 or less in the stored runs of the anchor. That gap could come from the missing push, from the mask, from the additions, or from the difference in tuning. The spill of the anchor was also measured in other experiments, at 1 label in 10 and 1 in 50. Holding the embedding table off the axis might also help the anchor, which we have not tried.

The limits are those of a scout: one synthetic task, one concept, the position rule developed and scored at the same four seeds, and SGTM run only as published and with added parts. With those in mind, the best form of gradient routing we found holds the embedding table off the axis, focuses the mask over positions and slices on the magnitude of the alignment, sharpens by epoch 100, and ramps the mask in as usual.
"""

# %%

r"""
## References

[anneal-confirm](/docs/m2/anneal-confirm/report.py)
:   Its eight controls, trained with no anchor at seeds 712 to 719, give the range of a model trained with no method.

[cooldown](/docs/m2/cooldown/report.py)
:   Dropping the anneal of the term weights over the last 40 epochs changed removal and spill of the anchor by a few thousandths.

[filtered-corpus](/docs/m2/filtered-corpus/report.py)
:   The reference model trained with no loss on `difference` contexts (sans-diff), the target for any removal.

[fixed-labels](/docs/m2/fixed-labels/report.py)
:   Holding one label draw for the whole run still kept the anchor at every rate tried; a few runs ended with much less removal.

[low-runs](/docs/m2/low-runs/report.py)
:   In every fixed-label run the evidence for `difference` lies partly on e₁ and partly off it, and in a low run the blocks that read it take more from the off-axis part.

[spill-by-position](/docs/m2/spill-by-position/report.py)
:   In some anchored runs one syntax token embedding came to lie on e₁ (a latch), and the edit then spilled onto every op.

Shilov, Cloud et al. 2025
:   [Beyond data filtering: knowledge localization for capability removal in LLMs](https://arxiv.org/abs/2512.05648).

Cloud et al. 2024
:   [Gradient routing: masking gradients to localize computation in neural networks](https://arxiv.org/abs/2410.04332).
"""
