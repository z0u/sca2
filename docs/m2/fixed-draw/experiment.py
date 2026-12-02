"""Fixed draw: making the anchor remove `difference` reliably when the labels are one fixed draw at 1/50.

The fixed-labels experiment found that a few runs in eight end with the edit removing much less of the op (the low
runs), and the low-runs re-analysis found why: the readers of a low run take their evidence partly from a direction
off e₁ that the loss made on its own, and nothing in training sees the choice. Under a fixed draw the pull reaches
a few `difference` contexts and the anti term presses e₁ down on every other context for the whole run, the 49 in 50
unlabelled `difference` contexts included, and the writer learns to tell the labelled contexts apart (it puts more e₁
on them than on the rest). This experiment tries levers against that, a condition or two at a time, at seeds apart
from D2.2's and the final comparison's, and scores each run with the low-runs measurements so that one or two runs
say something: the share of the way the full e₁ edit takes, what reaches the reader off the axis, the e₁ share of the
evidence, and alignment on the labelled against the unlabelled training contexts.

Conditions (`CONDITIONS`), each the recipe of record (`τ_ℓ fixed`) with one change:

- `spared-oracle`: the anti term leaves every true `difference` context out (`sca.sparing`). An oracle, since it uses
  the op of contexts the labeller never saw, to show whether the lever works at all before a label-free form is built.
- `early-pull`: the anchor weight ramps in over the first 10 epochs in place of 40, so e₁ carries the op before the
  readers settle (the twins of low-runs part by epoch 16 to 32, while the recipe's pull is still ramping in).
- `mean-diff` and its forms: a term asking the difference of class means to lie on e₁ (`sca.means`), beside the pull
  (`mean-diff`, with every unlabelled position as the second class; `mean-diff-answers`, with the answers of the
  unlabelled lines; `mean-diff-answers-both`, with the answers of the labelled lines as the first class too;
  `mean-diff-matched`, with each unlabelled line pooled at the position most like the pooled labelled state) or in
  place of it (`mean-diff-only` at the anchor weight, `mean-diff-only-5` at five times it).

    MINI_PROFILE=dev bin/mini run docs/m2/fixed-draw/experiment.py --app modal --budget 30m   # STAGE = "smoke"
    bin/mini run docs/m2/fixed-draw/experiment.py --app modal --budget 2h                     # STAGE = "run"
    bin/mini status fixed-draw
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


lo = _load_sibling("low-runs", "fixed_draw_lo")
fl, fc = lo.fl, lo.fc
ac, rb, sps, ex2222 = fc.ac, fc.rb, fc.sps, fc.ex2222
ex2221 = ac.ex2221
ex2216, ex2218 = ex2221.ex2216, ex2221.ex2218

NAME = "fixed-draw"
OP_NAMES = fl.OP_NAMES
ANCHORED_OP = fl.ANCHORED_OP
K = fl.K
EPOCHS = fl.EPOCHS
RATE = fl.DEFAULT_RATE
"""The fixed draw at 1/50, drawn as the fixed labels experiment drew it (its stream at the model seed)."""
SEEDS: tuple[int, ...] = (900, 901)
"""Apart from the seeds of D2.2 (704 to 743) and of the final comparison (744 on); the masking scout's too."""
KEEP = fl.KEEP
"""The checkpoints the fixed-labels runs kept, so a run here can be read along training beside them."""

CONDITIONS: dict[str, dict[str, Any]] = {
    "spared-oracle": {"spare": "oracle", "anchor": {}},
    "early-pull": {"spare": None, "anchor": {"warmup_epochs": 10.0}},
    "mean-diff": {"spare": None, "anchor": {}, "omega": 1.0},
    "mean-diff-answers": {"spare": None, "anchor": {}, "omega": 1.0, "contrast": "answers"},
    "mean-diff-only": {"spare": None, "anchor": {}, "omega": 1.0, "pull": 0.0},
    "mean-diff-answers-both": {"spare": None, "anchor": {}, "omega": 1.0, "contrast": "answers", "both": True},
    "mean-diff-matched": {"spare": None, "anchor": {}, "omega": 1.0, "matched": True},
    "mean-diff-only-5": {"spare": None, "anchor": {}, "omega": 5.0, "pull": 0.0},
}
"""Each condition: which contexts the anti term spares (`oracle` for every true `difference` context, `None` for
none, the anchored step as it stands), the `AnchorSpec` fields it changes from the recipe of record, and `omega`,
the weight of the mean-difference term (`sca.means`) as a multiple of the anchor weight (absent or zero for none),
with `contrast` `"answers"` narrowing its second class to the positions after `=` (an oracle on the grammar's syntax),
`both` taking its first class there too (the role-matched oracle), `matched` pooling its second class within each
unlabelled line at the position most like the first (label-free), and `pull` scaling the anchor term itself (0 for the
mean-difference term in place of the pull)."""

BUDGET_USD = 2
"""Four runs to epoch 400 on an L40S (about a quarter dollar each), and their measurements: the low-runs suite on the
end checkpoint, the smaller suite on the kept checkpoints, and the axis scoring for removal."""

PREFIX = "reports/m2/fixed-draw"
CHECKPOINT_REF = PREFIX + "/checkpoints/{label}"
KEPT_REF = PREFIX + "/kept/{label}"
TRAJ_REF = PREFIX + "/trajectories"
END_REF = PREFIX + "/end"
ALONG_REF = PREFIX + "/along"
ROUTES_REF = PREFIX + "/routes"
EVIDENCE_REF = PREFIX + "/evidence"
AXES_REF = PREFIX + "/axes"


def label_of(condition: str, seed: int, epochs: int = EPOCHS) -> str:
    return f"{NAME}-{condition}-s{seed}" + ("" if epochs == EPOCHS else f"-x{epochs}")


def train_one(config, condition: dict, anchor: dict, anti: dict, anchor_slices, corpus, labels, probes, holdout,
              traj_stride: int, label: str, keep: tuple[int, ...]) -> dict:  # fmt: skip
    """One run of *condition*: the recipe's schedules with the condition's anchor changes, and the anti term spared on
    the condition's contexts (none, for the anchored step as it stands), recording every *traj_stride* steps the alignment with e₁ at every slice and position over the anchored
    op's probes and the other ops' (`alpha_anchored`, `alpha_other`) and the expected exact match per op on a slice
    of the held-out set (`eem_per_op`). Keeps a checkpoint after each epoch in *keep*.
    """
    import shutil

    from sca.anchoring import AnchorSpec, AntiSpec, LabelSpec, alignment
    from sca.compute.sparing import train_spared
    from sca.data.named_colors import WordTokenizer
    from sca.data.ops import PALETTE
    from sca.intervention import Subspace, logits_at, projection
    from sca.sparing import spare_draw
    from mini.runs import gpu_name
    from mini.store import get, put

    workdir = get_data_dir() / "runs" / label
    shutil.rmtree(workdir / "along", ignore_errors=True)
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
    if condition["spare"] == "oracle":
        spare = spare_draw(context_op, a_id)
    else:
        assert condition["spare"] is None, condition
        spare = np.zeros(len(context_op), bool)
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

    def on_record(_index: int, model) -> None:
        cos = alignment(model, probe_tokens)  # (L1, N, T)
        extra["alpha_anchored"].append(np.round(cos[:, weights > 0].mean(1), 4).tolist())
        extra["alpha_other"].append(np.round(cos[:, weights == 0].mean(1), 4).tolist())
        p = ex2216._color_probs(logits_at(model, sub_ho.tokens, identity, (), eq_role), color_ids)
        eem = ex2216._match(table, probe_ctx, p)
        extra["eem_per_op"].append([round(float(eem[sub_ho.op_ids == o].mean()), 4) for o in range(n_ops)])

    _, metrics, traj = train_spared(
        config,
        corpus_dir,
        anchor=AnchorSpec(**(anchor | condition["anchor"])),
        anti=AntiSpec(**anti),
        spare=spare,
        omega=float(condition.get("omega", 0.0)),
        after_token=tokenizer.stoi["="] if condition.get("contrast") == "answers" else None,
        pull=float(condition.get("pull", 1.0)),
        both_after=bool(condition.get("both", False)),
        matched=bool(condition.get("matched", False)),
        label_p=spec,
        probe_tokens=probe_tokens,
        probe_weights=weights,
        newline_id=tokenizer.stoi["\n"],
        min_line_tokens=ex2221.context_length(K),
        checkpoint_dir=workdir,
        anchor_slices=anchor_slices,
        anti_slices=sps.EVERY,
        crop=ex2221.CROP_POLICY,
        traj_stride=traj_stride,
        on_record=on_record,
        keep_epochs=keep,
    )
    kept = tuple(e for e in keep if e < config.scheduler.epochs)
    return {
        "label": label,
        "gpu": gpu_name(),
        "n_spared": int(spare.sum()),
        "val_loss": [m.val_loss for m in metrics],
        "train_loss": [m.train_loss for m in metrics],
        "traj": {k: np.asarray(v).tolist() for k, v in traj.items()} | extra,
        "checkpoint": put(workdir / "model", name=f"{NAME}-{label}-ckpt"),
        "kept_epochs": kept,
        "kept_checkpoints": put(workdir / "along", name=f"{NAME}-{label}-kept") if kept else None,
    }


def rows_of(meta, conditions: tuple[str, ...], seeds: tuple[int, ...], epochs: int) -> list[dict]:
    """One row per (condition, seed): the fixed labels experiment's row at the seed (config, schedules), with the
    condition beside it.
    """
    base = {r["model_seed"]: r for r in fl.rows_of(meta, [(RATE, s) for s in seeds], None, epochs)}
    return [
        base[s] | {"kind": c, "condition": CONDITIONS[c], "label": label_of(c, s, epochs)}
        for c in conditions
        for s in seeds
    ]


def design() -> dict[str, Any]:
    return fl.design() | {
        "experiment": NAME,
        "base_experiment": "fixed-labels",
        "rate": RATE,
        "seeds": list(SEEDS),
        "conditions": CONDITIONS,
        "keep": list(KEEP),
    }


def publish(rows: list[dict], draws: list[dict], trained: list[dict], end: list[dict], along: list[list[dict]],
            routes: list[dict], evidence: list[dict], axes: list[dict]) -> dict:  # fmt: skip
    """Every run's checkpoints, trajectory and measurements, under refs laid out as the low-runs experiment's."""
    import json

    from mini.store import put, set_ref

    meta = {
        r["label"]: {"kind": r["kind"], "condition": r["condition"], "model_seed": r["model_seed"], "n_labelled": d["n_labelled"]}
        for r, d in zip(rows, draws, strict=True)
    }  # fmt: skip
    for t in trained:
        set_ref(CHECKPOINT_REF.format(label=t["label"]), t["checkpoint"])
        if t["kept_checkpoints"] is not None:
            set_ref(KEPT_REF.format(label=t["label"]), t["kept_checkpoints"])
    traj = {
        t["label"]: meta[t["label"]] | {k: t[k] for k in ("traj", "val_loss", "train_loss", "gpu", "n_spared")}
        for t in trained
    }
    set_ref(TRAJ_REF, put(json.dumps(traj).encode(), name=f"{NAME}-trajectories.json"))

    def body(runs: list[dict]) -> bytes:
        return json.dumps({"design": design(), "runs": [meta[r["label"]] | r for r in runs]}).encode()

    set_ref(END_REF, put(body(end), name=f"{NAME}-end.json"))
    set_ref(ALONG_REF, put(body([r for a in along for r in a]), name=f"{NAME}-along.json"))
    set_ref(ROUTES_REF, put(body(routes), name=f"{NAME}-routes.json"))
    set_ref(EVIDENCE_REF, put(body(evidence), name=f"{NAME}-evidence.json"))
    set_ref(AXES_REF, put(body(axes), name=f"{NAME}-axes.json"))
    return {"n_runs": len(trained), "labels": [t["label"] for t in trained]}


def run(ctx: Ctx, conditions: tuple[str, ...] = tuple(CONDITIONS), seeds: tuple[int, ...] = SEEDS,
        epochs: int = EPOCHS, keep: tuple[int, ...] = KEEP, publishes: bool = True) -> dict:  # fmt: skip
    """Draw each seed's labels, train every condition at every seed to *epochs*, and measure the finished runs."""
    resolved = ctx.run(ex2222.resolve_reused, [], role="prep")
    draws = ctx.map(fl.draw_labels, [resolved["labels"]] * len(seeds), list(seeds), [fl.RATES[RATE]] * len(seeds), role="prep")  # fmt: skip
    by_seed = dict(zip(seeds, draws, strict=True))
    rows = rows_of(resolved["meta"], conditions, seeds, epochs)
    n = len(rows)
    stride = [
        max(1, round(sps.TRAJ_STRIDE_EPOCHS * ex2222.ex2217.epoch_length_of(resolved["meta"].total_tokens, r["config"])))
        for r in rows
    ]  # fmt: skip
    done = ctx.map(
        train_one,
        [r["config"] for r in rows],
        [r["condition"] for r in rows],
        [r["anchor"] for r in rows],
        [r["anti"] for r in rows],
        [r["anchor_slices"] for r in rows],
        [resolved["corpus"]] * n,
        [by_seed[r["model_seed"]]["labels"] for r in rows],
        [resolved["probes"]] * n,
        [resolved["holdout"]] * n,
        stride,
        [r["label"] for r in rows],
        [keep] * n,
        role="train",
    )
    labels = [r["label"] for r in rows]
    checkpoints = [t["checkpoint"] for t in done]
    holdout = [resolved["holdout"]] * n
    corpus = [resolved["corpus"]] * n
    base_labels = [resolved["labels"]] * n
    seeds_of = [r["model_seed"] for r in rows]
    rate = [fl.RATES[RATE]] * n
    end = ctx.map(lo.end_one, checkpoints, holdout, corpus, base_labels, labels, seeds_of, rate, role="measure")
    along = ctx.map(
        lo.along_one,
        [t["kept_checkpoints"] for t in done],
        checkpoints,
        holdout,
        corpus,
        base_labels,
        labels,
        seeds_of,
        rate,
        [tuple(t["kept_epochs"]) for t in done],
        role="measure",
    )
    routes = ctx.map(lo.routes_one, checkpoints, holdout, labels, role="measure")
    evidence = ctx.map(lo.evidence_one, checkpoints, holdout, labels, role="measure")
    axes = ctx.map(rb.axes_one, checkpoints, holdout, labels, [None] * n, role="measure")
    if not publishes:
        return {
            "labels": labels,
            "full_edit": [e["edits"]["every slice"] for e in end],
            "n_along": [len(a) for a in along],
        }
    draw_rows = [by_seed[r["model_seed"]] for r in rows]
    return ctx.run(publish, rows, draw_rows, done, end, along, routes, evidence, axes, role="prep")


def smoke(ctx: Ctx) -> dict:
    """One condition at one seed for eight epochs, with two kept checkpoints, measured but not published."""
    return run(ctx, seeds=SEEDS[:1], epochs=8, keep=(2, 4), publishes=False)


STAGE = "run"
"""Which entry `main` runs: `smoke` or `run`."""


def main(ctx: Ctx) -> dict:
    return {"smoke": smoke, "run": run}[STAGE](ctx)


COMPUTE = fl.COMPUTE | {"measure": lo.COMPUTE["measure"]}
"""Training and measurement on L40S cards, as the fixed-labels crossed runs and the low-runs measurements."""

experiment = Experiment(name=NAME, main=main, roles=COMPUTE)
