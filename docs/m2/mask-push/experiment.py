"""Mask push: the best focused mask of the masking scout, with a push on the unlabelled contexts.

The masking scout's best form of gradient routing on e₁ with no oracle (`gr-select-slices-abs-100-r2`: the embedding
table held off the axis, the mask focused on |α| over slices and sharp by epoch 100, labels at 1 in 2) left a little
spill, which shows up late in training. This harness adds a push to it: on every context with no label, the
gradient through e₁ is turned down by a weight that follows the anti term of the recipe of record (heaviest early and
at the early slices, held to the end), so those contexts teach the writers less to put anything on e₁. Nothing is
reversed or amplified, and no new labels are used.

The runs reuse the scout's training and scoring (`masking-scout/experiment.py`) at the scout's seeds, so the scout's
runs of the same condition with no push are the comparison.

    MINI_PROFILE=dev bin/mini run docs/m2/mask-push/experiment.py --app modal   # STAGE = "step1"
    bin/mini run docs/m2/mask-push/experiment.py --app modal --budget 2h        # STAGE = "step1", ...
    bin/mini status mask-push
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

from mini import Ctx, Experiment


def _load_sibling(name: str, alias: str):
    """A sibling experiment's module, by path and left out of `sys.modules`, as the ex-2.2 experiments do."""
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / name / "experiment.py"
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


ms = _load_sibling("masking-scout", "mask_push_ms")
fl, ex2222 = ms.fl, ms.ex2222

NAME = "mask-push"
OP_NAMES = ms.OP_NAMES
ANCHORED_OP = ms.ANCHORED_OP
EPOCHS = ms.EPOCHS
SEEDS: tuple[int, ...] = (900, 901, 902, 903)
"""The scout's seeds, where its runs of the base condition were trained."""

BASE = "gr-select-slices-abs-100-r2"
"""The scout's condition the push is added to, and whose runs are the comparison."""
PUSH_SCALE = 2.0
"""The push is the anti term's schedule times this: 0.5 at every slice early on, easing to 0.40 at the embedding and
0.06 at the last slice."""

CONDITIONS: dict[str, dict[str, Any]] = {
    "push-r2": ms.CONDITIONS[BASE] | {"push_scale": PUSH_SCALE, "push_unlabelled": True},
    # The same schedule, turning down only the part of the e₁ gradient that would move a state further from zero.
    "push-out-r2": ms.CONDITIONS[BASE] | {"push_scale": PUSH_SCALE, "push_unlabelled": True, "push_outward": True},
    # The outward push at a tenth of the weight: 0.05 early.
    "push-out-light-r2": ms.CONDITIONS[BASE]
    | {"push_scale": PUSH_SCALE / 10, "push_unlabelled": True, "push_outward": True},
    # The outward push at a hundredth of the weight: 0.005 early, near the size of a learning rate.
    "push-out-faint-r2": ms.CONDITIONS[BASE]
    | {"push_scale": PUSH_SCALE / 100, "push_unlabelled": True, "push_outward": True},
    # A decay on the e₁ rows of the writers, on every step and with no labels, at the learning rate times the weight
    # (the anti schedule times the scale: 0.1 and 0.01 early).
    "decay-r2": ms.CONDITIONS[BASE] | {"push_scale": 0.4, "writer_decay": True},
    "decay-light-r2": ms.CONDITIONS[BASE] | {"push_scale": 0.04, "writer_decay": True},
    # A directional mute on the update of the writers from the contexts with no label, 0.05 early (it does not
    # compound over slices, since it acts on each weight once).
    "update-out-r2": ms.CONDITIONS[BASE] | {"push_scale": 0.2, "update_mute": True},
    # The directional mute between the light and the faint one: 0.015 early, three times the faint weight.
    "push-out-mid-r2": ms.CONDITIONS[BASE]
    | {"push_scale": PUSH_SCALE * 0.03, "push_unlabelled": True, "push_outward": True},
    # The directional mute at a third of the faint weight: 0.0015 early.
    "push-out-fainter-r2": ms.CONDITIONS[BASE]
    | {"push_scale": PUSH_SCALE * 0.003, "push_unlabelled": True, "push_outward": True},
    # The faint directional mute held at its early weight, 0.005, at every slice for the whole run: no easing over
    # training and no falloff with depth.
    "push-out-faint-flat-r2": ms.CONDITIONS[BASE] | {"push": 0.005, "push_unlabelled": True, "push_outward": True},
    # The flat faint mute a touch lighter: 0.0035 at every slice for the whole run.
    "push-out-flat-light-r2": ms.CONDITIONS[BASE] | {"push": 0.0035, "push_unlabelled": True, "push_outward": True},
    # A shade either side of the light decay and of the update mute: half and twice the weight.
    "decay-lighter-r2": ms.CONDITIONS[BASE] | {"push_scale": 0.02, "writer_decay": True},
    "decay-heavier-r2": ms.CONDITIONS[BASE] | {"push_scale": 0.08, "writer_decay": True},
    "update-out-lighter-r2": ms.CONDITIONS[BASE] | {"push_scale": 0.1, "update_mute": True},
    "update-out-heavier-r2": ms.CONDITIONS[BASE] | {"push_scale": 0.4, "update_mute": True},
    # The first push at a tenth of the weight: 0.05 early, so the unlabelled contexts keep 0.95 of the e₁ gradient.
    "push-light-r2": ms.CONDITIONS[BASE] | {"push_scale": PUSH_SCALE / 10, "push_unlabelled": True},
}

STEPS: dict[str, tuple[tuple[str, int], ...]] = {
    "step1": tuple(("push-r2", s) for s in SEEDS),
    "step2": tuple(("push-out-r2", s) for s in SEEDS),
    "step3": tuple((c, s) for c in ("push-out-light-r2", "push-out-faint-r2") for s in SEEDS),
    "step4": tuple((c, s) for c in ("decay-r2", "decay-light-r2", "update-out-r2") for s in SEEDS[:2]),
    "step5": tuple(("decay-r2", s) for s in SEEDS[2:]),
    "step6": tuple(
        (c, s)
        for c in ("decay-lighter-r2", "decay-heavier-r2", "update-out-lighter-r2", "update-out-heavier-r2")
        for s in SEEDS[:2]
    ),
    "step7": tuple((c, s) for c in ("decay-lighter-r2", "update-out-heavier-r2") for s in SEEDS[2:]),
    "step8": tuple(("push-out-mid-r2", s) for s in SEEDS[:2]),
    "step9": tuple(("push-out-mid-r2", s) for s in SEEDS[2:]),
    "step10": tuple((c, s) for c in ("push-out-fainter-r2", "push-out-faint-flat-r2") for s in SEEDS[:2]),
    "step11": tuple((c, s) for c in ("push-out-fainter-r2", "push-out-faint-flat-r2") for s in SEEDS[2:]),
    "step12": tuple(("push-out-flat-light-r2", s) for s in SEEDS[:2]),
}
"""The runs each step adds, as (condition, seed). A stage runs its step and every step before it."""

BUDGET_USD = 2
"""Per step."""

PREFIX = "reports/m2/mask-push"
CHECKPOINT_REF = PREFIX + "/checkpoints/{label}"
KEPT_REF = PREFIX + "/kept/{label}"
RESULTS_REF = PREFIX + "/results"
SELECTION_REF = PREFIX + "/selection"
"""Where the focus has its mask on, at the end of training and at each kept epoch (`ms.selection_one`), by label."""


def label_of(condition: str, seed: int, epochs: int = EPOCHS) -> str:
    return f"{NAME}-{condition}-s{seed}" + ("" if epochs == EPOCHS else f"-x{epochs}")


def rows_of(meta, runs: tuple[tuple[str, int], ...], epochs: int) -> list[dict]:
    """One row per (condition, seed) in *runs*: the fixed labels experiment's row at the seed, as the scout builds
    it, with this experiment's condition and label.
    """
    seeds = sorted({s for _, s in runs})
    base = {r["model_seed"]: r for r in fl.rows_of(meta, [(fl.DEFAULT_RATE, s) for s in seeds], None, epochs)}
    return [base[s] | {"kind": c, "condition": CONDITIONS[c], "label": label_of(c, s, epochs)} for c, s in runs]


def publish(rows: list[dict], draws: list[dict], trained: list[dict], scored: list[dict], axes: list[dict],
            selection: list[dict]) -> dict:  # fmt: skip
    """Every run's checkpoint, trajectory, scores and mask placement, under this experiment's refs."""
    import json

    from mini.store import put, set_ref

    axes_of = {a["label"]: a for a in axes}
    runs = {}
    for r, d, t, s in zip(rows, draws, trained, scored, strict=True):
        set_ref(CHECKPOINT_REF.format(label=r["label"]), t["checkpoint"])
        if "kept_checkpoints" in t:
            set_ref(KEPT_REF.format(label=r["label"]), t["kept_checkpoints"])
        runs[r["label"]] = {
            "kind": r["kind"],
            "condition": r["condition"],
            "model_seed": r["model_seed"],
            "n_labelled": d["n_labelled"],
            "n_anchored": d["n_anchored"],
            "traj": t["traj"],
            "val_loss": t["val_loss"],
            "train_loss": t["train_loss"],
            "score": s,
            "axes": axes_of.get(r["label"]),
        }
    body = {"ops": list(OP_NAMES), "anchored_op": ANCHORED_OP, "base": BASE, "runs": runs}
    set_ref(RESULTS_REF, put(json.dumps(body).encode(), name=f"{NAME}-results.json"))
    sel = {"runs": {m["label"]: {k: v for k, v in m.items() if k != "label"} for m in selection}}
    set_ref(SELECTION_REF, put(json.dumps(sel).encode(), name=f"{NAME}-selection.json"))
    return {"labels": list(runs)}


def run(ctx: Ctx, runs: tuple[tuple[str, int], ...], epochs: int = EPOCHS, publishes: bool = True) -> dict:
    """Draw each run's labels at its rate, train it to *epochs*, score it, and publish every run so far."""
    resolved = ctx.run(ex2222.resolve_reused, [], role="prep")
    rows = rows_of(resolved["meta"], runs, epochs)
    n = len(rows)
    draw_keys = sorted({(r["model_seed"], r["condition"]["rate"]) for r in rows})
    draws = ctx.map(
        fl.draw_labels,
        [resolved["labels"]] * len(draw_keys),
        [s for s, _ in draw_keys],
        [ms.RATES[t] for _, t in draw_keys],
        ["" if t == fl.DEFAULT_RATE else f"-{t}" for _, t in draw_keys],
        role="prep",
    )
    by_key = dict(zip(draw_keys, draws, strict=True))
    row_draws = [by_key[r["model_seed"], r["condition"]["rate"]] for r in rows]
    stride = [
        max(1, round(ms.fc.sps.TRAJ_STRIDE_EPOCHS * ex2222.ex2217.epoch_length_of(resolved["meta"].total_tokens, r["config"])))
        for r in rows
    ]  # fmt: skip
    done = ctx.map(
        ms.train_one,
        [r["config"] for r in rows],
        [r["condition"] for r in rows],
        [r["anchor"] for r in rows],
        [r["anti"] for r in rows],
        [resolved["corpus"]] * n,
        [d["labels"] for d in row_draws],
        [resolved["probes"]] * n,
        [resolved["holdout"]] * n,
        stride,
        [r["label"] for r in rows],
        [r["model_seed"] for r in rows],
        role="train",
    )
    scored = ctx.map(
        ms.score_one,
        [t["checkpoint"] for t in done],
        [r["condition"] for r in rows],
        [resolved["holdout"]] * n,
        [r["label"] for r in rows],
        role="measure",
    )
    if not publishes:
        return {"runs": [{k: s.get(k) for k in ("label", "clean", "null", "edit_e1")} for s in scored]}
    axes = ctx.map(
        ms.fc.rb.axes_one,
        [t["checkpoint"] for t in done],
        [resolved["holdout"]] * n,
        [r["label"] for r in rows],
        [None] * n,
        role="measure",
    )
    selection = ctx.map(
        ms.selection_one,
        [t["checkpoint"] for t in done],
        [resolved["holdout"]] * n,
        [r["label"] for r in rows],
        [r["condition"] for r in rows],
        [t.get("kept_checkpoints") for t in done],
        [tuple(t.get("kept_epochs", ())) for t in done],
        role="measure",
    )
    return ctx.run(publish, rows, row_draws, done, scored, axes, selection, role="prep")


def smoke(ctx: Ctx) -> dict:
    """The push at one seed for eight epochs, scored but not published."""
    return run(ctx, (("push-r2", SEEDS[0]),), epochs=8, publishes=False)


def upto(step: str) -> tuple[tuple[str, int], ...]:
    """The runs of *step* and of every step before it."""
    names = list(STEPS)
    return tuple(r for name in names[: names.index(step) + 1] for r in STEPS[name])


STAGE = "step12"
"""Which entry `main` runs: `smoke`, or a step of `STEPS`."""


def main(ctx: Ctx) -> dict:
    return smoke(ctx) if STAGE == "smoke" else run(ctx, upto(STAGE))


COMPUTE = ms.COMPUTE

experiment = Experiment(name=NAME, main=main, roles=COMPUTE)
