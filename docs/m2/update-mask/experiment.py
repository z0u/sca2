"""Update masks: the best focused mask of the masking scout, acting on each block's own update.

The masking scout's best form of gradient routing on e₁ with no oracle (`gr-select-slices-abs-100-r2`: the embedding
table held off the axis, the mask focused on |α| over slices and sharp by epoch 100, ramped in and held to the end,
labels at 1 in 2) masks the gradient as it flows back through the states, so the mask at a slice reaches every block
before it. This harness keeps the same masks and moves them onto the updates (`RouteSpec.block_local`): the mask at
slice *i + 1* scales the gradient that reaches the parameters of block *i*, which writes that slice, and the gradient
passed back to earlier blocks is plain. Nothing compounds with depth.

The runs reuse the scout's training and scoring (`masking-scout/experiment.py`) at the scout's seeds, so the scout's
runs of the same masks on the backprop are the comparison.

    MINI_PROFILE=dev bin/mini run docs/m2/update-mask/experiment.py --app modal   # STAGE = "smoke"
    bin/mini run docs/m2/update-mask/experiment.py --app modal --budget 2h        # STAGE = "step3", ...
    bin/mini status update-mask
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


ms = _load_sibling("masking-scout", "update_mask_ms")
fl, ex2222 = ms.fl, ms.ex2222

NAME = "update-mask"
OP_NAMES = ms.OP_NAMES
ANCHORED_OP = ms.ANCHORED_OP
EPOCHS = ms.EPOCHS
SEEDS: tuple[int, ...] = (900, 901, 902, 903)
"""The scout's seeds, where its runs of the base condition were trained."""

BASE = "gr-select-slices-abs-100-r2"
"""The scout's condition whose masks move onto the updates, and whose runs are the comparison."""

MATCHED_MUTE: tuple[float, ...] = (0.0, *(round(1 - 0.995 ** (4 - b), 4) for b in range(4)))
"""The mute weight at each slice: the flat faint backprop mute compounded over the slices from each block's own to
the last."""
REVERSED_MUTE: tuple[float, ...] = (0.0, *reversed(MATCHED_MUTE[1:]))
"""The same weights in the other order: lightest on the first block, heaviest on the last."""

CONDITIONS: dict[str, dict[str, Any]] = {
    # The base masks, each reaching only the block that writes its slice.
    "upd-r2": ms.CONDITIONS[BASE] | {"block_local": True},
    # The same, with the focus slice by slice: every pulled slice has a position with the whole mask, so every block
    # that writes a pulled slice is masked at its own leading position. Over slices, only the leading slice is.
    "upd-each-r2": ms.CONDITIONS[BASE] | {"block_local": True, "selects": True},
    # The slice-by-slice form with the directional mute on the unlabelled contexts, each block muted by the weight
    # that the flat faint mute of the mask-push experiment (0.005 at every slice of the backprop) adds up to at it:
    # about 0.020, 0.015, 0.010 and 0.005 from the first block to the last. Nothing at the embedding slice, which
    # the clean table leaves with nothing to mute.
    "upd-each-mute-r2": ms.CONDITIONS[BASE]
    | {
        "block_local": True,
        "selects": True,
        "push": MATCHED_MUTE,
        "push_unlabelled": True,
        "push_outward": True,
    },
    # The same with the weights reversed over the blocks, which a mute on the backprop cannot give.
    "upd-each-mute-rev-r2": ms.CONDITIONS[BASE]
    | {
        "block_local": True,
        "selects": True,
        "push": REVERSED_MUTE,
        "push_unlabelled": True,
        "push_outward": True,
    },
}

STEPS: dict[str, tuple[tuple[str, int], ...]] = {
    "step1": tuple((c, s) for c in ("upd-r2", "upd-each-r2") for s in SEEDS[:2]),
    "step2": (*(("upd-each-r2", s) for s in SEEDS[2:]), *(("upd-each-mute-r2", s) for s in SEEDS)),
    "step3": tuple(("upd-each-mute-rev-r2", s) for s in SEEDS[:2]),
}
"""The runs each step adds, as (condition, seed). A stage runs its step and every step before it."""

BUDGET_USD = 2
"""Per step."""

PREFIX = "reports/m2/update-mask"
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
    """The update mask at one seed for eight epochs, scored but not published."""
    return run(ctx, (("upd-r2", SEEDS[0]),), epochs=8, publishes=False)


def upto(step: str) -> tuple[tuple[str, int], ...]:
    """The runs of *step* and of every step before it."""
    names = list(STEPS)
    return tuple(r for name in names[: names.index(step) + 1] for r in STEPS[name])


STAGE = "step3"
"""Which entry `main` runs: `smoke`, or a step of `STEPS`."""


def main(ctx: Ctx) -> dict:
    return smoke(ctx) if STAGE == "smoke" else run(ctx, upto(STAGE))


COMPUTE = ms.COMPUTE

experiment = Experiment(name=NAME, main=main, roles=COMPUTE)
