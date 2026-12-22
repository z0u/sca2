"""Masking scout: GR on e₁ and SGTM in the anchor's setting, a few runs at a time.

The harness for the exploratory steps of the GR comparison (`docs/m2/d2.3/gr-comparison.md`). Each condition trains
the recipe of record's config, batches and schedules with one fixed draw of labels (as the fixed labels experiment
drew them, at the condition's rate), and swaps the anchor's terms for gradient masks:

- `gr-e1`: GR on e₁ (`sca.routing.RouteSpec`). A labelled context's gradient reaches the residual stream at slices 1
  to 3 only along e₁, shared over its positions and slices by the anchor's pooling temperatures; on every other
  context the e₁ gradient is turned down by the push, which follows the anchor's anti schedule.
- `sgtm`: SGTM (`sca.routing.SetAside`). A labelled context updates only the set-aside head and units of each block;
  a retain-labelled context (1 in 10 of the other ops' contexts) runs with them off.

Each finished run is scored on the held-out set, per op: exact match on the clean pass, with e₁ projected out at
every slice (the anchor's edit), and with the set-aside parts removed (SGTM's), at four doses, beside the same
removal of each other head with a group of eight units of its own (the reference removals) and the target null.
The routed runs also get the axis scoring of the anchored runs (`rb.axes_one`): the e₁ edit at each dose beside
the same edit along each other axis.

The exploration goes a step at a time (`STEPS`): each step names the runs it adds, and `STAGE` picks how far to go, so
the runs of earlier steps are memo hits.

    MINI_PROFILE=dev bin/mini run docs/m2/masking-scout/experiment.py --app modal   # STAGE = "smoke"
    bin/mini run docs/m2/masking-scout/experiment.py --app modal --budget 2h        # STAGE = "step1", ...
    bin/mini status masking-scout
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

import numpy as np

from mini import Ctx, Experiment, get_data_dir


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


fl = _load_sibling("fixed-labels", "masking_scout_fl")
lr = _load_sibling("low-runs", "masking_scout_lr")
fc, ex2222 = fl.fc, fl.ex2222
ex2221 = fl.ex2221
ex2216, ex2218 = ex2221.ex2216, ex2221.ex2218

NAME = "masking-scout"
OP_NAMES = fl.OP_NAMES
ANCHORED_OP = fl.ANCHORED_OP
K = fl.K
EPOCHS = fl.EPOCHS
RATES: dict[str, float] = fl.RATES | {"r2": 0.5, "r1": 1.0}
"""The fixed draw's rates by tag: the fixed labels experiment's (1/50, 1/25, 1/10), 1 in 2, and every context."""
RETAIN_RATE = 0.1
"""SGTM's retain labels: one in ten of the other ops' contexts, drawn once per run."""
RETAIN_SALT = 51
"""Folded into the model seed for the retain draw, a stream apart from the concept labels' (`fl.DRAW_SALT`)."""
SEEDS: tuple[int, ...] = (900, 901)
"""Apart from the seeds of D2.2 (704 to 743) and of the final comparison (744 on)."""

_SGTM: dict[str, Any] = {"method": "set-aside", "heads": (0,), "units": tuple(range(8)), "retain_rate": RETAIN_RATE}
"""SGTM as published, scaled to this model: one head and eight MLP units (3%) set aside in every block."""

_GR_SHIELDED: dict[str, Any] = {
    "method": "route", "slices": (1, 2, 3), "tau": None, "slice_tau": None, "flat": True, "shield": True, "rate": "r2",
}  # fmt: skip

_ADDED: dict[str, int] = {"n_head": 9, "n_ff": 288}

CONDITIONS: dict[str, dict[str, Any]] = {
    "gr-e1": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "push_scale": 1.0, "rate": "r50"},
    "sgtm": _SGTM | {"rate": "r50"},
    "sgtm-r2": _SGTM | {"rate": "r2"},
    "sgtm-r1": _SGTM | {"rate": "r1"},
    # GR on e₁ as the paper ran its stream experiment: the pull mask at full strength from the first step, the same
    # at every position of a labelled context, and no push.
    "gr-fixed-r2": {"method": "route", "slices": (1, 2, 3), "tau": None, "slice_tau": None, "push_scale": 0.0, "flat": True, "rate": "r2"},
    # GR on e₁ as a twin of the anchor: the pull mask ramps in on the anchor schedule and is focused by the anchor's
    # pooling temperatures, and the push follows the anti schedule.
    "gr-sched-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "push_scale": 1.0, "rate": "r2"},
    # The push, three ways, on fixed masks with the embedding table shielded from the labelled contexts: the gradient
    # through e₁ switched off on every other context (a mask weight of 0), reversed (a weight of −0.75, as in the
    # paper's Expand-Route-Ablate runs), and left alone with the anchor's anti term in the loss instead (the hybrid).
    "gr-push1-r2": _GR_SHIELDED | {"push": 1.0},
    "gr-push175-r2": _GR_SHIELDED | {"push": 1.75},
    "gr-hybrid-r2": _GR_SHIELDED | {"anti_term": True, "push_scale": 1.0},
    # Fewer labels: the hybrid at 1 in 10 and 1 in 50, and the pull mask alone (no push) at 1 in 50.
    "gr-hybrid-r10": _GR_SHIELDED | {"anti_term": True, "push_scale": 1.0, "rate": "r10"},
    "gr-hybrid-r50": _GR_SHIELDED | {"anti_term": True, "push_scale": 1.0, "rate": "r50"},
    "gr-pull-r50": _GR_SHIELDED | {"push": 0.0, "rate": "r50"},
    # The other way round: the full anchor (its pull and anti terms in the loss, on the recipe's schedules) with the
    # fixed pull mask added, at 1 in 50, beside the same anchor with no mask, trained by the same loop.
    "anchor-r50": _GR_SHIELDED | {"anti_term": True, "pull_term": True, "no_mask": True, "shield": False, "rate": "r50"},
    "anchor-mask-r50": _GR_SHIELDED | {"anti_term": True, "pull_term": True, "rate": "r50"},
    # A mask on the readers: a labelled context updates the input weights of the blocks that read slices 1 to 3 only
    # where they read e₁. With the anchor alone, and with the pull mask on the writers as well.
    "anchor-readers-r50": _GR_SHIELDED | {"anti_term": True, "pull_term": True, "no_mask": True, "shield": False, "readers": True, "rate": "r50"},
    # GR on e₁ with the mask at some positions of a labelled context only, as the paper masks only where its target
    # token is predicted: the `=` of every equation (which predicts an answer), or the answer tokens (where the
    # evidence for the op is written). An oracle: it uses the layout of the corpus.
    "gr-equals-r2": {"method": "route", "slices": (1, 2, 3), "tau": None, "slice_tau": None, "push_scale": 0.0, "flat": True, "roles": (3,), "rate": "r2"},
    "gr-answers-r2": {"method": "route", "slices": (1, 2, 3), "tau": None, "slice_tau": None, "push_scale": 0.0, "flat": True, "roles": (4,), "rate": "r2"},
    # After the oracle: the fixed masks focused by the pooling weights alone (no oracle, no ramp, no push), and the
    # answer-position oracle at 1 label in 50.
    "gr-focus-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "push_scale": 0.0, "flat": True, "rate": "r2"},
    # The focused mask softer, at two fixed temperatures, and soft at first then sharpening by epoch 200, to the
    # temperature of `gr-focus-r2` or to a tenth of it.
    "gr-focus-t03-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.3, "slice_tau": 0.3, "push_scale": 0.0, "flat": True, "rate": "r2"},
    "gr-focus-t1-r2": {"method": "route", "slices": (1, 2, 3), "tau": 1.0, "slice_tau": 1.0, "push_scale": 0.0, "flat": True, "rate": "r2"},
    "gr-focus-sharpen-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 200, "push_scale": 0.0, "flat": True, "rate": "r2"},
    "gr-focus-sharpest-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.01, "slice_tau": 0.01, "tau_start": 1.0, "tau_anneal_end": 200, "push_scale": 0.0, "flat": True, "rate": "r2"},
    # The focus weights choose where the mask is on (`RouteSpec.focus_selects`), and the rest of a labelled context
    # keeps its gradient, as under the answer-position oracle. The embedding table is shielded from labelled
    # contexts. Soft at first, then sharp by epoch 40 (the end of warm-up) or by epoch 200.
    "gr-select-40-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 40, "selects": True, "shield": True, "push_scale": 0.0, "flat": True, "rate": "r2"},
    "gr-select-200-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 200, "selects": True, "shield": True, "push_scale": 0.0, "flat": True, "rate": "r2"},
    # The same with the embedding table left open to labelled contexts, as under the oracle: sharp by epoch 40, and
    # sharp from the start.
    "gr-select-40-open-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 40, "selects": True, "push_scale": 0.0, "flat": True, "rate": "r2"},
    "gr-select-sharp-open-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "selects": True, "push_scale": 0.0, "flat": True, "rate": "r2"},
    # The focus choosing over slices as well as positions, sharp by epoch 40, no shield.
    "gr-select-slices-open-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 40, "selects": "slices", "push_scale": 0.0, "flat": True, "rate": "r2"},
    # Two of the selecting conditions again at fresh seeds, keeping checkpoints along training (`KEEP_EPOCHS`).
    "gr-select-40-open-kept-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 40, "selects": True, "keep": True, "push_scale": 0.0, "flat": True, "rate": "r2"},
    "gr-select-slices-open-kept-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 40, "selects": "slices", "keep": True, "push_scale": 0.0, "flat": True, "rate": "r2"},
    # The focused mask over slices with its strength ramped as the anchor ramps its pull weight (no `flat`), so
    # little is routed while the focus is still soft. No shield; checkpoints kept.
    "gr-select-slices-ramp-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 40, "selects": "slices", "keep": True, "push_scale": 0.0, "rate": "r2"},
    # The ramped focused mask over slices with the embedding table held off the axis for the whole run: every token
    # embedding starts with no component on e₁ and is put back to none after every step.
    "gr-select-slices-clean-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 40, "selects": "slices", "clean": True, "keep": True, "push_scale": 0.0, "rate": "r2"},
    # With the table held off the axis: the oracle mask at the answers, and the ramped focused mask sharpening more
    # slowly (by epoch 100), so the focus commits to its positions later.
    "gr-answers-clean-r2": {"method": "route", "slices": (1, 2, 3), "tau": None, "slice_tau": None, "push_scale": 0.0, "flat": True, "roles": (4,), "clean": True, "keep": True, "rate": "r2"},
    "gr-select-slices-clean-100-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 100, "selects": "slices", "clean": True, "keep": True, "push_scale": 0.0, "rate": "r2"},
    # The focus on the size of the alignment, so a state along −e₁ can lead: the mask of `gr-select-slices-clean-r2`
    # with `abs`, and with the mask weight held to the end of training (`hold`: no end anneal).
    "gr-select-slices-abs-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 40, "selects": "slices", "clean": True, "abs": True, "hold": True, "keep": True, "push_scale": 0.0, "rate": "r2"},
    # The focus on |α| sharpening by epoch 100, so it settles after the alignment at the answers has become specific
    # to the labelled contexts.
    "gr-select-slices-abs-100-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 100, "selects": "slices", "clean": True, "abs": True, "hold": True, "keep": True, "push_scale": 0.0, "rate": "r2"},
    # When the focus decides and when the mask arrives, with the focus on |α| and the table off the axis. The focus
    # stays soft until epoch 64 and then sharpens within 8 epochs (a step); or the mask is off until epoch 128, then
    # ramps in as usual with the focus sharpening over the next 100 epochs (the mask arrives after most of the op
    # is learned).
    "gr-select-slices-abs-step64-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 8, "focus_delay": 64, "selects": "slices", "clean": True, "abs": True, "hold": True, "keep": True, "push_scale": 0.0, "rate": "r2"},
    "gr-select-slices-abs-from128-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 100, "focus_delay": 128, "mask_from": 128, "selects": "slices", "clean": True, "abs": True, "hold": True, "keep": True, "push_scale": 0.0, "rate": "r2"},
    # The best form so far (focus on |α|, sharp by 100) with the mask strength ramping in over 100 epochs in place
    # of 40, so the mask is weaker while the focus is still soft.
    "gr-select-slices-abs-100-ramp100-r2": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "tau_start": 1.0, "tau_anneal_end": 100, "ramp": 100, "selects": "slices", "clean": True, "abs": True, "hold": True, "keep": True, "push_scale": 0.0, "rate": "r2"},
    # No mask and no term, at the seeds where the focused mask latched: whether a token embedding leans toward the
    # axis there in plain training. Checkpoints kept.
    "control-r2": {"method": "route", "slices": (1, 2, 3), "tau": None, "slice_tau": None, "push_scale": 0.0, "no_mask": True, "keep": True, "rate": "r2"},
    "gr-answers-r50": {"method": "route", "slices": (1, 2, 3), "tau": None, "slice_tau": None, "push_scale": 0.0, "flat": True, "roles": (4,), "rate": "r50"},
    # SGTM with the set-aside parts added to the model: a ninth head and eight of 32 more MLP units in every block
    # (the MLP width goes in steps of 32), so the rest of the model keeps the size of the recipe of record. Beside
    # it, the enlarged model trained with no mask and no term, so the added capacity has its own control.
    "sgtm-added-r2": _SGTM | {"heads": (8,), "units": tuple(range(256, 264)), "model": _ADDED, "rate": "r2"},
    "control-added": {"method": "route", "slices": (1, 2, 3), "tau": None, "slice_tau": None, "push_scale": 0.0, "no_mask": True, "model": _ADDED, "rate": "r2"},
    "anchor-both-r50": _GR_SHIELDED | {"anti_term": True, "pull_term": True, "readers": True, "rate": "r50"},
}  # fmt: skip

STEPS: dict[str, tuple[tuple[str, int], ...]] = {
    "step1": (("sgtm-r2", 900), ("sgtm-r2", 901), ("sgtm-r1", 900)),
    "step2": (("gr-fixed-r2", 900), ("gr-fixed-r2", 901), ("gr-sched-r2", 900), ("gr-sched-r2", 901)),
    "step3": (
        ("gr-push1-r2", 900),
        ("gr-push1-r2", 901),
        ("gr-hybrid-r2", 900),
        ("gr-hybrid-r2", 901),
        ("gr-push175-r2", 900),
    ),
    "step4": (
        ("gr-hybrid-r10", 900),
        ("gr-hybrid-r10", 901),
        ("gr-hybrid-r50", 900),
        ("gr-hybrid-r50", 901),
        ("gr-pull-r50", 900),
    ),
    "step5": (("anchor-r50", 900), ("anchor-r50", 901), ("anchor-mask-r50", 900), ("anchor-mask-r50", 901)),
    "step6": (
        ("anchor-readers-r50", 900),
        ("anchor-readers-r50", 901),
        ("anchor-both-r50", 900),
        ("anchor-both-r50", 901),
    ),
    # More seeds of the reader mask alone, to count runs that end with little removal against the stored anchor runs.
    "step7": tuple(("anchor-readers-r50", seed) for seed in range(902, 918)),
    # GR on e₁ with the mask at the positions an oracle picks.
    "step8": (("gr-equals-r2", 900), ("gr-equals-r2", 901), ("gr-answers-r2", 900), ("gr-answers-r2", 901)),
    # SGTM with the set-aside parts added to the model, and the enlarged model with no mask.
    "step9": (("sgtm-added-r2", 900), ("sgtm-added-r2", 901), ("control-added", 900)),
    # After the oracle: focusing in its place, and the oracle with few labels.
    "step10": (("gr-focus-r2", 900), ("gr-focus-r2", 901), ("gr-answers-r50", 900), ("gr-answers-r50", 901)),
    # The focused mask at softer temperatures, fixed and sharpening.
    "step11": tuple(
        (c, s)
        for c in ("gr-focus-t03-r2", "gr-focus-t1-r2", "gr-focus-sharpen-r2", "gr-focus-sharpest-r2")
        for s in SEEDS
    ),
    # The focus weights choosing where the mask is on, sharp by epoch 40 or by epoch 200.
    "step12": tuple((c, s) for c in ("gr-select-40-r2", "gr-select-200-r2") for s in SEEDS),
    # The selecting focus with no shield on the embedding table.
    "step13": tuple((c, s) for c in ("gr-select-40-open-r2", "gr-select-sharp-open-r2") for s in SEEDS),
    # The selecting focus over slices as well as positions.
    "step14": tuple(("gr-select-slices-open-r2", s) for s in SEEDS),
    # The same two forms at two more seeds, with checkpoints kept along training.
    "step15": tuple((c, s) for c in ("gr-select-40-open-kept-r2", "gr-select-slices-open-kept-r2") for s in (902, 903)),
    # The focused mask over slices with a ramp on its strength.
    "step16": tuple(("gr-select-slices-ramp-r2", s) for s in (900, 901, 902, 903)),
    # Plain training at the two seeds where the focused mask latched.
    "step17": (("control-r2", 902), ("control-r2", 903)),
    # The ramped focused mask over slices, embedding table held off the axis.
    "step18": tuple(("gr-select-slices-clean-r2", s) for s in (900, 901, 902, 903)),
    # Table held off the axis: the oracle at the answers, and the focused mask sharpening by epoch 100.
    "step19": (
        ("gr-answers-clean-r2", 900),
        ("gr-answers-clean-r2", 901),
        *(("gr-select-slices-clean-100-r2", s) for s in (900, 901, 902, 903)),
    ),
    # The focus on |α|, table off the axis, no end anneal.
    "step20": tuple(("gr-select-slices-abs-r2", s) for s in (900, 901, 902, 903)),
    # The focus on |α|, sharp by epoch 100.
    "step21": tuple(("gr-select-slices-abs-100-r2", s) for s in (900, 901, 902, 903)),
    # When the focus decides (a step at epoch 64) and when the mask arrives (from epoch 128).
    "step22": tuple(
        (c, s)
        for c in ("gr-select-slices-abs-step64-r2", "gr-select-slices-abs-from128-r2")
        for s in (900, 901, 902, 903)
    ),
    # A longer ramp on the mask strength beside the slow sharpening.
    "step23": tuple(("gr-select-slices-abs-100-ramp100-r2", s) for s in (900, 901, 902, 903)),
}
"""The runs each step adds, as (condition, seed). A stage runs its step and every step before it."""

DOSES = (0.25, 0.5, 0.75, 1.0)
"""The doses of SGTM's removal that are scored; spill is the largest drop on another op at any of them."""
UNITS_PER_HEAD = 8
READER_KINDS = ("anchor-r50", "anchor-mask-r50", "anchor-readers-r50", "anchor-both-r50")
"""The conditions measured as the low-runs experiment measured the stored anchor runs."""
EQUATION_TOKENS = 6
"""Tokens per equation: the first operand, `?`, the second operand, `=`, the answer, and the separator."""

BUDGET_USD = 2
"""Per step; step 7 (two batches of about 2.5) went over by agreement."""

PREFIX = "reports/m2/masking-scout"
CHECKPOINT_REF = PREFIX + "/checkpoints/{label}"
KEPT_REF = PREFIX + "/kept/{label}"
"""The checkpoints a run kept along training (`KEEP_EPOCHS`), one artifact per run."""
COLUMNS_REF = PREFIX + "/reader-columns"
"""What each anchor run loses when its readers cannot see e₁ (`columns_one`), by label."""
KEEP_EPOCHS = (4, 8, 16, 32, 64, 128, 256)
"""The epochs after which a condition with `keep` set keeps a checkpoint: the usual schedule (ex-2.2.21) and two
earlier ones, for what moves while the focus is still soft."""
SELECTION_REF = PREFIX + "/selection"
"""Where the selecting focus has its mask on at the end of training (`selection_one`), by label."""
RESULTS_REF = PREFIX + "/results"


def label_of(condition: str, seed: int, epochs: int = EPOCHS) -> str:
    return f"{NAME}-{condition}-s{seed}" + ("" if epochs == EPOCHS else f"-x{epochs}")


def method_of(c: dict[str, Any]):
    from sca.routing import RouteSpec, SetAside

    if c["method"] == "route":
        return RouteSpec(
            slices=tuple(c["slices"]),
            tau=c["tau"],
            slice_tau=c["slice_tau"],
            shield_embedding=c.get("shield", False),
            clean_embedding=c.get("clean", False),
            focus_abs=c.get("abs", False),
            push_unlabelled=c.get("push_unlabelled", False),
            push_outward=c.get("push_outward", False),
            writer_decay=c.get("writer_decay", False),
            update_mute=c.get("update_mute", False),
            anti_term=c.get("anti_term", False),
            reader_mask=c.get("readers", False),
            block_local=c.get("block_local", False),
            scheduled_focus="tau_start" in c,
            focus_selects=c.get("selects", False),
            focus_selects_slices=c.get("selects") == "slices",
        )
    return SetAside(heads=tuple(c["heads"]), units=tuple(c["units"]))


def train_one(config, condition: dict, anchor: dict, anti: dict, corpus, labels, probes, holdout, traj_stride: int,  # noqa: C901
              label: str, model_seed: int) -> dict:  # fmt: skip
    """One run of *condition*, recording every *traj_stride* steps the alignment with e₁ at every slice over the
    anchored op's probes and the other ops' (`alpha_anchored`, `alpha_other`, each slice by position), and the
    expected exact match per op on a slice of the held-out set (`eem_per_op`).
    """
    from sca.anchoring import AnchorSpec, AntiSpec, LabelSpec, alignment
    from sca.compute.routing import train_routed
    from sca.data.named_colors import WordTokenizer
    from sca.data.ops import PALETTE
    from sca.intervention import Subspace, logits_at, projection
    from sca.routing import SetAside, remove_set_aside, retain_draw
    from mini.store import get, put

    workdir = get_data_dir() / "runs" / label
    corpus_dir = get(corpus, workdir / "corpus")
    tokenizer = WordTokenizer(config.tokenizer)
    n_ops = len(OP_NAMES)
    a_id = OP_NAMES.index(ANCHORED_OP)
    with np.load(get(labels, workdir / "labels.npz")) as z:
        spec = LabelSpec(
            p=np.zeros(config.model.vocab_size),
            keying="context",
            context_op=z["op_ids"],
            anchored_op_id=a_id,
            label_rate=ex2216.LABEL_RATE,
            variant="whole",
            context_len=z["context_len"],
            fixed_draw=z["fixed_draw"],
        )
        context_op = z["op_ids"]
    retain = None
    if condition.get("retain_rate"):
        rng = np.random.default_rng([model_seed, RETAIN_SALT])
        retain = retain_draw(context_op, a_id, condition["retain_rate"], rng)
    with np.load(get(probes, workdir / "probes.npz")) as z:
        probe_tokens = z["tokens"]
    per_op = len(probe_tokens) // n_ops
    weights = np.concatenate([np.full(per_op, 1.0 if o == ANCHORED_OP else 0.0) for o in OP_NAMES])
    weights = weights / weights.sum()

    ho = ex2216.load_holdout(get(holdout, workdir / "holdout.npz"), K)
    sub = np.concatenate([np.flatnonzero(ho.op_ids == o)[: ex2221.N_TRAJ_EEM_PER_OP] for o in range(n_ops)])
    color_ids = np.array([tokenizer.stoi[n] for n in PALETTE])
    tok2color = np.full(config.model.vocab_size, -1)
    tok2color[color_ids] = np.arange(len(PALETTE))
    sub_ho = ex2216.Holdout(
        ho.tokens[sub], ho.op_ids[sub], ho.posterior[sub], np.empty(0), np.empty((0, 0), dtype=np.int32),
        np.empty(0, dtype=np.int64), np.empty(0, dtype=bool),
    )  # fmt: skip
    P = ex2216._get_posterior()
    table = P.build_table(ex2218.table_of(OP_NAMES))
    probe_ctx = ex2216._post_queries(P, sub_ho, K, tok2color)
    identity = projection(Subspace.axis(config.model.n_embd), 0.0)
    eq_role = ex2216.query_role(K, ex2216.QUERY_EQ)
    extra: dict[str, list] = {"alpha_anchored": [], "alpha_other": [], "eem_per_op": []}
    method = method_of(condition)
    if isinstance(method, SetAside):
        extra["eem_per_op_removed"] = []
    else:
        extra["eem_per_op_edited"] = []
    every = tuple(range(config.model.n_layer + 1))
    full_edit = projection(Subspace.axis(config.model.n_embd), 1.0)

    def eem_of(model, op=identity, slices: tuple[int, ...] = ()) -> list[float]:
        p = ex2216._color_probs(logits_at(model, sub_ho.tokens, op, slices, eq_role), color_ids)
        eem = ex2216._match(table, probe_ctx, p)
        return [round(float(eem[sub_ho.op_ids == o].mean()), 4) for o in range(n_ops)]

    def on_record(_index: int, model) -> None:
        cos = alignment(model, probe_tokens)  # (L1, N, T)
        extra["alpha_anchored"].append(np.round(cos[:, weights > 0].mean(1), 4).tolist())
        extra["alpha_other"].append(np.round(cos[:, weights == 0].mean(1), 4).tolist())
        extra["eem_per_op"].append(eem_of(model))
        if isinstance(method, SetAside):
            extra["eem_per_op_removed"].append(eem_of(remove_set_aside(model, method)))
        else:
            extra["eem_per_op_edited"].append(eem_of(model, full_edit, every))

    anchor_kw: dict[str, Any] = dict(anchor)
    if condition.get("flat"):
        anchor_kw["shape"] = "flat"  # the pull mask at full strength for the whole run
    anti_kw: dict[str, Any] = dict(anti)
    if condition.get("hold"):  # no anneal over the last epochs, as the recipe of record since the cooldown test
        anchor_kw["floor"] = 1.0
        anti_kw["floor"] = 1.0
    if "ramp" in condition:  # the mask strength takes this many epochs to ramp in, in place of the usual warmup
        anchor_kw["warmup_epochs"] = condition["ramp"]
    if "mask_from" in condition:  # the mask waits: its ramp starts at this epoch and takes as long as the usual one
        anchor_kw |= {"warmup_start": condition["mask_from"], "warmup_epochs": condition["mask_from"] + anchor_kw["warmup_epochs"]}  # fmt: skip
    if "tau_start" in condition:  # the focus of the mask sharpens over training, positions and slices alike
        end, start, until = condition["tau"], condition["tau_start"], condition["tau_anneal_end"]
        anchor_kw |= {"tau": end, "slice_tau": end, "tau_start": start, "slice_tau_start": start, "tau_anneal_end": until, "slice_tau_late": None}  # fmt: skip
    _, metrics, traj = train_routed(
        config,
        corpus_dir,
        method=method,
        label_p=spec,
        probe_tokens=probe_tokens,
        probe_weights=weights,
        newline_id=tokenizer.stoi["\n"],
        min_line_tokens=ex2221.context_length(K),
        checkpoint_dir=workdir,
        anchor=None if condition.get("no_mask") else AnchorSpec(**anchor_kw),
        pull=AnchorSpec(**anchor) if condition.get("pull_term") else None,
        anti=AntiSpec(**anti_kw),
        push_scale=condition.get("push_scale", 1.0),
        push_const=condition.get("push"),
        retain=retain,
        crop=ex2221.CROP_POLICY,
        roles=condition.get("roles"),
        role_period=EQUATION_TOKENS,
        traj_stride=traj_stride,
        on_record=on_record,
        keep_epochs=KEEP_EPOCHS if condition.get("keep") else (),
        focus_delay=condition.get("focus_delay", 0.0),
    )
    kept = sorted(int(p.name.removeprefix("epoch-")) for p in (workdir / "along").glob("epoch-*"))
    kept_out = {"kept_epochs": kept, "kept_checkpoints": put(workdir / "along", name=f"{NAME}-{label}-kept")} if kept else {}  # fmt: skip
    return kept_out | {
        "label": label,
        "val_loss": [m.val_loss for m in metrics],
        "train_loss": [m.train_loss for m in metrics],
        "traj": {k: np.asarray(v).tolist() for k, v in traj.items()} | extra,
        "n_retain": int(retain.sum()) if retain is not None else 0,
        "checkpoint": put(workdir / "model", name=f"{NAME}-{label}-ckpt"),
    }


def score_one(checkpoint, condition: dict, holdout, label: str) -> dict:
    """Expected exact match per op on the whole held-out set: clean (`clean`), at the target null for the anchored op
    (`null`), and with e₁ projected out at every slice and position (`edit_e1`). For SGTM also with the set-aside
    parts removed at each of `DOSES` (`remove`, doses by ops), and with each other head and a group of eight units of
    its own removed in full (`reference`, heads by ops): what removing that much of the model costs wherever it is.
    """
    from sca.compute.model import load_checkpoint
    from sca.data.named_colors import WordTokenizer
    from sca.data.ops import PALETTE
    from sca.intervention import Subspace, logits_at, projection
    from sca.model.ngpt import NGPT
    from sca.routing import SetAside, remove_set_aside
    from mini.store import get

    workdir = get_data_dir() / "score" / label
    get(checkpoint, workdir / "model")
    model, config, _ = load_checkpoint(workdir)
    assert isinstance(model, NGPT)
    ho = ex2216.load_holdout(get(holdout, workdir / "holdout.npz"), K)
    tokenizer = WordTokenizer(config.tokenizer)
    color_ids = np.array([tokenizer.stoi[n] for n in PALETTE])
    tok2color = np.full(config.model.vocab_size, -1)
    tok2color[color_ids] = np.arange(len(PALETTE))
    P = ex2216._get_posterior()
    table = P.build_table(ex2218.table_of(OP_NAMES))
    ctx = ex2216._post_queries(P, ho, K, tok2color)
    eq_role = ex2216.query_role(K, ex2216.QUERY_EQ)
    width = config.model.n_embd
    every = tuple(range(config.model.n_layer + 1))
    identity = projection(Subspace.axis(width), 0.0)
    edit = projection(Subspace.axis(width), 1.0)

    def by_op(x: np.ndarray) -> list[float]:
        return [round(float(x[ho.op_ids == o].mean()), 5) for o in range(len(OP_NAMES))]

    def per_op(m, op, slices) -> list[float]:
        p = ex2216._color_probs(logits_at(m, ho.tokens, op, slices, eq_role), color_ids)
        return by_op(ex2216._match(table, ctx, p))

    null_post = ex2216._target_null(P, table, ctx, ho.posterior, OP_NAMES.index(ANCHORED_OP))
    out: dict[str, Any] = {
        "label": label,
        "ops": list(OP_NAMES),
        "clean": per_op(model, identity, ()),
        "null": by_op(np.asarray(P.expected_match(table, ctx, null_post))),
        "edit_e1": per_op(model, edit, every),
    }
    method = method_of(condition)
    if isinstance(method, SetAside):
        out["doses"] = list(DOSES)
        out["remove"] = [per_op(remove_set_aside(model, method, d), identity, ()) for d in DOSES]
        n_head = model.transformer.blocks[0].attn.n_head
        others = [h for h in range(n_head) if h not in method.heads]
        out["reference_heads"] = others
        out["reference"] = [
            per_op(
                remove_set_aside(
                    model,
                    SetAside(
                        heads=(h,),
                        units=tuple(range(UNITS_PER_HEAD * h, UNITS_PER_HEAD * (h + 1))),
                        blocks=method.blocks,
                    ),
                ),
                identity,
                (),
            )
            for h in others
        ]
    return out


READER_BLOCKS = (1, 2, 3)
"""The blocks that read slices 1 to 3 (block *i* reads slice *i*, counting from 0): those the reader mask acts on."""


def without_reader_columns(model, blocks: tuple[int, ...], axis: int = 0):
    """The model with the *axis* column of the reader input weights zeroed in *blocks*: the query, key and value
    projection of the attention and the up-projection of the MLP, the weights `sca.routing.reader_keep` masks. The
    stream is left alone, so every block still writes along the axis; these readers no longer see it.
    """
    import equinox as eqx

    for i in blocks:
        for where in (
            lambda m, i=i: m.transformer.blocks[i].attn.qkv.weight,
            lambda m, i=i: m.transformer.blocks[i].mlp.fc.weight,
        ):
            model = eqx.tree_at(where, model, where(model).at[:, axis].set(0.0))
    return model


def columns_one(checkpoint, holdout, label: str) -> dict:
    """How much of each op a run loses when its readers cannot see e₁, as shares of the way from the clean score to
    the target null (`lr.routes_one` scores the full edit the same way): with the e₁ columns zeroed in every reader
    block, and in one block at a time; beside them the full e₁ edit, and the raw drops on every op.
    """
    from mini import get_data_dir
    from mini.store import get
    from sca.intervention import Subspace, projection

    workdir = get_data_dir() / NAME / "columns" / label
    model, _, color_ids, tok2color = ex2216._load_run(checkpoint, workdir)
    scorer = lr._Scorer(get(holdout, workdir / "holdout.npz"), tok2color, color_ids)
    e1 = projection(Subspace.axis(model.transformer.wte.shape[1], 0), 1.0)

    def score(m, ops=None) -> np.ndarray:
        return scorer.per_op(lr._score_by_slice(scorer, m, ops or {}))

    clean = score(model)
    span = clean - scorer.per_op(scorer.null)
    edits = {"full edit": score(model, dict.fromkeys(range(lr.N_SLICES), ((e1, None),)))}
    edits["columns"] = score(without_reader_columns(model, READER_BLOCKS))
    for i in READER_BLOCKS:
        edits[f"columns, block {i + 1}"] = score(without_reader_columns(model, (i,)))
    return {
        "label": label,
        "clean": clean.tolist(),
        "share": {k: ((clean - v) / span).tolist() for k, v in edits.items()},
        "drop": {k: (clean - v).tolist() for k, v in edits.items()},
    }


def _selection(model, tokens: np.ndarray, spec, taus: tuple[float, float]) -> dict:
    """The mask of a selecting focus on *tokens* (one context per row) at the temperatures *taus*: per pulled slice
    and position, the mean alignment with e₁, the mean mask strength, and how often the position has the whole mask.
    """
    import jax.numpy as jnp
    from sca.anchoring import axes_alignment
    from sca.routing import routing_masks

    sel = list(spec.slices)
    alpha, gate = [], []
    for i in range(0, len(tokens), 500):
        states = model.residual_stream(jnp.asarray(tokens[i : i + 500]))  # (L1, B, T, C)
        _, B, T, _ = states.shape
        masks = routing_masks(
            states,
            jnp.ones((B, T)),
            jnp.zeros((B, T), int),
            1,
            jnp.asarray(1.0),
            jnp.zeros(len(states)),
            spec,
            (jnp.asarray(taus[0]), jnp.asarray(taus[1])),
        )
        alpha.append(np.asarray(axes_alignment(states, spec.axes))[sel])
        gate.append(1.0 - np.asarray(masks[..., 1])[sel])  # the second component is off the axis
    cos, g = np.concatenate(alpha, axis=1), np.concatenate(gate, axis=1)  # (S, B, T)
    return {
        "slices": sel,
        "alpha": cos.mean(axis=1).tolist(),
        "gate": g.mean(axis=1).tolist(),
        "top": (g > 1.0 - 1e-4).mean(axis=1).tolist(),
    }


def _focus_taus(condition: dict, epoch: float) -> tuple[float, float]:
    """The two focusing temperatures of *condition* after *epoch* epochs (`train_one` moves them together)."""
    from sca.anchoring import pool_temperature

    if "tau_start" not in condition:
        return condition["tau"], condition["slice_tau"]
    epoch = max(epoch - condition.get("focus_delay", 0.0), 0.0)
    tau = float(pool_temperature(epoch, condition["tau_start"], condition["tau"], condition["tau_anneal_end"]))
    return tau, tau


def selection_one(checkpoint, holdout, label: str, condition: dict, kept=None, kept_epochs: tuple[int, ...] = ()) -> dict:  # fmt: skip
    """Where a selecting focus (`RouteSpec.focus_selects`) has its mask on, on the held-out `difference` contexts:
    per pulled slice and position of the context, the mean alignment with e₁ (`alpha`), the mean mask strength
    (`gate`: the share of the off-axis gradient that `routing_masks` removes there), and the share of contexts in
    which that position has the whole mask (`top`). At the end of training, and under `along` at each of
    *kept_epochs* from the checkpoints the run *kept*, each at the temperatures the run had at that epoch.
    """
    from mini.store import get
    from sca.compute.model import load_checkpoint
    from sca.compute.training import kept_checkpoint_dir

    workdir = get_data_dir() / NAME / "selection" / label
    model, *_ = ex2216._load_run(checkpoint, workdir)
    ho = ex2216.load_holdout(get(holdout, workdir / "holdout.npz"), lr.K)
    tokens = ho.tokens[ho.op_ids == OP_NAMES.index(ANCHORED_OP)]
    spec = method_of(condition)
    out = {"label": label} | _selection(model, tokens, spec, _focus_taus(condition, EPOCHS))
    if kept is not None:
        get(kept, workdir / "along")
        out["along"] = {}
        for epoch in kept_epochs:
            earlier, *_ = load_checkpoint(kept_checkpoint_dir(workdir, epoch))
            taus = _focus_taus(condition, epoch)
            out["along"][str(epoch)] = {"tau": taus[0]} | _selection(earlier, tokens, spec, taus)
    return out


def publish_selection(measured: list[dict]) -> dict:
    import json

    from mini.store import put, set_ref

    body = {"runs": {m["label"]: {k: v for k, v in m.items() if k != "label"} for m in measured}}
    set_ref(SELECTION_REF, put(json.dumps(body).encode(), name=f"{NAME}-selection.json"))
    return {"labels": list(body["runs"])}


def stored_anchor_checkpoints() -> dict:
    """The checkpoints of the stored anchor runs at 1 label in 50 (the fixed-labels experiment), by label."""
    from mini.store import get_ref

    labels = [f"{fl.NAME}-s{seed}" for seed in fl.SEEDS]
    return {label: get_ref(fl.CHECKPOINT_REF.format(label=label)) for label in labels}


def publish_columns(measured: list[dict]) -> dict:
    import json

    from mini.store import put, set_ref

    body = {"runs": {m["label"]: {k: v for k, v in m.items() if k != "label"} for m in measured}}
    set_ref(COLUMNS_REF, put(json.dumps(body).encode(), name=f"{NAME}-reader-columns.json"))
    return {"labels": list(body["runs"])}


def publish(rows: list[dict], draws: list[dict], trained: list[dict], scored: list[dict], axes: list[dict],
            evidence: list[dict], routes: list[dict]) -> dict:  # fmt: skip
    """Every run's checkpoint, trajectory and scores, under this experiment's refs. *axes* holds the axis scoring of
    the routed runs (`rb.axes_one`), by label; *evidence* and *routes* the low-runs measurements of the anchor runs.
    """
    import json

    from mini.store import put, set_ref

    runs = {}
    axes_of = {a["label"]: a for a in axes}
    evidence_of = {
        e["label"]: {s: {k: v for k, v in m.items() if k != "arc_points"} for s, m in e["slices"].items()}
        for e in evidence
    }
    routes_of = {e["label"]: e["edits"] for e in routes}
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
            "n_retain": t["n_retain"],
            "traj": t["traj"],
            "val_loss": t["val_loss"],
            "train_loss": t["train_loss"],
            "score": s,
            "axes": axes_of.get(r["label"]),
            "evidence": evidence_of.get(r["label"]),
            "routes": routes_of.get(r["label"]),
        }
    body = {
        "ops": list(OP_NAMES),
        "anchored_op": ANCHORED_OP,
        "doses": list(DOSES),
        "dose_gammas": list(ex2222.DOSE_GAMMAS),
        "runs": runs,
    }
    set_ref(RESULTS_REF, put(json.dumps(body).encode(), name=f"{NAME}-results.json"))
    return {"labels": list(runs)}


def rows_of(meta, runs: tuple[tuple[str, int], ...], epochs: int) -> list[dict]:
    """One row per (condition, seed) in *runs*: the fixed labels experiment's row at the seed (config, schedules),
    with the condition's masks in place of the terms.
    """
    seeds = sorted({s for _, s in runs})
    base = {r["model_seed"]: r for r in fl.rows_of(meta, [(fl.DEFAULT_RATE, s) for s in seeds], None, epochs)}
    rows = [base[s] | {"kind": c, "condition": CONDITIONS[c], "label": label_of(c, s, epochs)} for c, s in runs]
    for row in rows:
        if sizes := row["condition"].get("model"):
            config = row["config"].model_copy(deep=True)
            config.model = config.model.model_copy(update=sizes)
            row["config"] = config
    return rows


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
        [RATES[t] for _, t in draw_keys],
        ["" if t == fl.DEFAULT_RATE else f"-{t}" for _, t in draw_keys],
        role="prep",
    )
    by_key = dict(zip(draw_keys, draws, strict=True))
    row_draws = [by_key[r["model_seed"], r["condition"]["rate"]] for r in rows]
    stride = [
        max(1, round(fc.sps.TRAJ_STRIDE_EPOCHS * ex2222.ex2217.epoch_length_of(resolved["meta"].total_tokens, r["config"])))
        for r in rows
    ]  # fmt: skip
    done = ctx.map(
        train_one,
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
        score_one,
        [t["checkpoint"] for t in done],
        [r["condition"] for r in rows],
        [resolved["holdout"]] * n,
        [r["label"] for r in rows],
        role="measure",
    )
    if not publishes:
        return {"runs": [{k: s.get(k) for k in ("label", "clean", "null", "edit_e1", "remove")} for s in scored]}
    routed = [i for i, r in enumerate(rows) if r["condition"]["method"] == "route"]
    axes = ctx.map(
        fc.rb.axes_one,
        [done[i]["checkpoint"] for i in routed],
        [resolved["holdout"]] * len(routed),
        [rows[i]["label"] for i in routed],
        [None] * len(routed),
        role="measure",
    )
    # The evidence the readers have off the axis, and the part that still reaches them under the edit, as the low-runs
    # experiment measured both on the stored anchor runs: for the runs of the anchor at 1 label in 50, with a mask
    # or without.
    anchored = [i for i, r in enumerate(rows) if r["kind"] in READER_KINDS]
    shared = ([done[i]["checkpoint"] for i in anchored], [resolved["holdout"]] * len(anchored), [rows[i]["label"] for i in anchored])  # fmt: skip
    evidence = ctx.map(lr.evidence_one, *shared, role="measure")
    routes = ctx.map(lr.routes_one, *shared, role="measure")
    # The same runs, and the stored anchor runs at this label rate, with the e₁ columns of the readers zeroed.
    stored = ctx.run(stored_anchor_checkpoints, role="prep")
    columns = ctx.map(
        columns_one,
        shared[0] + list(stored.values()),
        [resolved["holdout"]] * (len(anchored) + len(stored)),
        shared[2] + list(stored),
        role="measure",
    )
    ctx.run(publish_columns, columns, role="prep")
    # The runs whose focus chooses where the mask is on: the positions it ends on.
    selecting = [i for i, r in enumerate(rows) if r["condition"].get("selects")]
    selection = ctx.map(
        selection_one,
        [done[i]["checkpoint"] for i in selecting],
        [resolved["holdout"]] * len(selecting),
        [rows[i]["label"] for i in selecting],
        [rows[i]["condition"] for i in selecting],
        [done[i].get("kept_checkpoints") for i in selecting],
        [tuple(done[i].get("kept_epochs", ())) for i in selecting],
        role="measure",
    )
    ctx.run(publish_selection, selection, role="prep")
    return ctx.run(publish, rows, row_draws, done, scored, axes, evidence, routes, role="prep")


def smoke(ctx: Ctx) -> dict:
    """Both methods at one seed for eight epochs, scored but not published."""
    return run(ctx, (("gr-e1", SEEDS[0]), ("sgtm-r2", SEEDS[0])), epochs=8, publishes=False)


def upto(step: str) -> tuple[tuple[str, int], ...]:
    """The runs of *step* and of every step before it."""
    names = list(STEPS)
    return tuple(r for name in names[: names.index(step) + 1] for r in STEPS[name])


STAGE = "step23"
"""Which entry `main` runs: `smoke`, or a step of `STEPS`."""


def main(ctx: Ctx) -> dict:
    return smoke(ctx) if STAGE == "smoke" else run(ctx, upto(STAGE))


COMPUTE = fl.COMPUTE

experiment = Experiment(name=NAME, main=main, roles=COMPUTE)
