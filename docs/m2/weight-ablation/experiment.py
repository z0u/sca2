"""Weight ablation of e₁: does zeroing the axis in the weights remove `difference` as the edit does, and does anchoring
the mid-block states make it selective?

The edit of record projects e₁ out of the stream between blocks. Weight ablation (`sca.intervention.ablate_weights`)
is the permanent form, as gradient routing and SGTM deliver theirs: it zeroes e₁ in every matrix that reads from or
writes to the stream, so no block can read or write the axis anywhere, the mid-block states included. The
mid-block-edit experiment found that the attention of block 1 writes about as much e₁ on the other ops there as on
`difference`, since nothing in training sees that state, so weight ablation may cost the other ops what the edit
between blocks does not.

Two parts:

- the stored recipe of record (`τ_ℓ fixed`, seeds 712 to 719, fixed-confirm), scored with weight ablation along every
  coordinate axis, so removal and spill are net of the median over the other axes as the edit's are; the edit's own
  scores on these runs are mid-block-edit's;
- new runs with the anchor and anti terms acting at the mid-block states as well (`sca.midblock`), a condition or two
  at a time at seeds apart from D2.2's and the final comparison's, each scored with weight ablation and with
  mid-block-edit's measurements (the edit between blocks, at the mid-block states, and at both, and α by sub-step).

Conditions (`CONDITIONS`), each the recipe of record with the mid-block terms added:

- `mid-both`: the anti term at every mid-block state, its hold on the depth falloff halfway between the slices around
  it, and the pull's pool over slices 1 to 3 widened to the mid-block states of blocks 2 and 3, which lie between them;
- `mid-anti`: the anti term at the mid-block states alone, with the pull as it is;
- `mid-anti-b1`: the anti term at the mid-block state of block 1 alone, where the attention writes e₁ on every op;
- `mid-anti-half`: `mid-anti` with the mid-block holds halved, since the term at every block raises the total anti
  pressure by about four fifths, and under fixed labels that pressure also lands on the unlabelled `difference` contexts;
- `recipe`: neither, so the recipe of record as it stands, trained by the same loop at the same seeds (the step is the
  anchored step value for value, and the batches and labels are the same at a seed), as a control for the seeds.

    MINI_PROFILE=dev bin/mini run docs/m2/weight-ablation/experiment.py --app modal --budget 30m   # STAGE = "smoke"
    bin/mini run docs/m2/weight-ablation/experiment.py --app modal --budget 2h                     # STAGE = "run"
    bin/mini status weight-ablation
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


mbe = _load_sibling("mid-block-edit", "weight_ablation_mbe")
fd = _load_sibling("fixed-draw", "weight_ablation_fd")
b1, fc = mbe.b1, mbe.fc
sps, ex2222 = fc.sps, fc.ex2222
ex2221 = fd.ex2221
ex2216, ex2218 = ex2221.ex2216, ex2221.ex2218

NAME = "weight-ablation"
OP_NAMES = mbe.OP_NAMES
ANCHORED_OP = mbe.ANCHORED_OP
K = mbe.K
N_LAYER = mbe.N_LAYER
EPOCHS = fc.EPOCHS
STORED_SEEDS: tuple[int, ...] = mbe.SEEDS
"""`τ_ℓ fixed` at 712 to 719, fixed-confirm's confirmation runs, which mid-block-edit scored."""
SEEDS: tuple[int, ...] = (920, 921, 922, 923)
B1_SEEDS: tuple[int, ...] = (924, 925, 926, 927)
"""More seeds for `mid-anti-b1` and `mid-anti-half` alone, to count their low runs."""
MORE_SEEDS: tuple[str, ...] = ("mid-anti-b1", "mid-anti-half")
"""Apart from the seeds of D2.2 (704 to 743), the final comparison (744 on), and the fixed-draw and masking runs (900
and 901)."""
KEEP: tuple[int, ...] = (16, 32, 64, 128, 256)
"""Kept checkpoints, so a run can be read along training if the end leaves a question."""

CONDITIONS: dict[str, dict[str, Any]] = {
    "mid-both": {"mid_anti": True, "mid_pull": (2, 3)},
    "mid-anti": {"mid_anti": True, "mid_pull": ()},
    "recipe": {"mid_anti": False, "mid_pull": ()},
    "mid-anti-b1": {"mid_anti": True, "mid_pull": (), "mid_blocks": (1,)},
    "mid-anti-half": {"mid_anti": True, "mid_pull": (), "mid_scale": 0.5},
}
"""Each condition: whether the anti term acts at the mid-block states (holds from `sca.midblock.mid_holds` on the
recipe's falloff), at which blocks' mid-block states it acts (`mid_blocks`, every block when absent; the others get a
hold of zero), a factor on those mid-block holds (`mid_scale`, 1 when absent), and which blocks' mid-block states join
the pull's pool."""

STAGE_CONDITIONS: tuple[str, ...] = ("mid-both", "mid-anti", "recipe", "mid-anti-b1", "mid-anti-half")
"""The conditions trained so far."""

BUDGET_USD = 2
"""Four runs per round to epoch 400 on an L40S (about a quarter dollar each), their measurements (mid-block-edit's suite, about
two hundred passes over the held-out set), and weight ablation along 64 axes on twelve checkpoints."""

PREFIX = "reports/m2/weight-ablation"
CHECKPOINT_REF = PREFIX + "/checkpoints/{label}"
KEPT_REF = PREFIX + "/kept/{label}"
TRAJ_REF = PREFIX + "/trajectories"
ABLATION_REF = PREFIX + "/ablation"
EDITS_REF = PREFIX + "/edits"
ROUTES_REF = PREFIX + "/routes"
EVIDENCE_REF = PREFIX + "/evidence"
GRADED_REF = PREFIX + "/graded"


def label_of(condition: str, seed: int, epochs: int = EPOCHS) -> str:
    return f"{condition}-s{seed}" + ("" if epochs == EPOCHS else f"-x{epochs}")


def stored_label(seed: int) -> str:
    return f"fixed-s{seed}"


# =============================================================================================
# Weight ablation
# =============================================================================================


def ablate_one(checkpoint, holdout, label: str) -> dict:
    """Weight ablation along each coordinate axis (`ablate_weights` on `Subspace.axis`), on every held-out completion
    context: per op, expected exact match on the clean pass and for the target null, and the drop under the ablation
    along each axis (`drop[axis][op]`, e₁ first). Beside it, the alignment with e₁ of every embedding and readout row
    before the ablation (`table_e1`), since the ablation re-normalizes the rows it shortens and a row that lay mostly on
    e₁ comes out pointing somewhere new.
    """
    import json

    from mini.progress import emit_progress
    from mini.store import get, put
    from sca.intervention import Subspace, ablate_weights, logits_at, projection

    workdir = get_data_dir() / NAME / "ablate" / label
    model, _, color_ids, tok2color = ex2216._load_run(checkpoint, workdir)
    P = ex2216._get_posterior()
    table = P.build_table(ex2218.table_of(OP_NAMES))
    ho = ex2216.load_holdout(get(holdout, workdir / "holdout.npz"), K)
    ctx = ex2216._post_queries(P, ho, K, tok2color)
    eq_role = ex2216.query_role(K, ex2216.QUERY_EQ)
    a_id = OP_NAMES.index(ANCHORED_OP)
    width = model.transformer.wte.shape[1]
    identity = projection(Subspace.axis(width), 0.0)
    n_ops = len(OP_NAMES)

    def per_op(v: np.ndarray) -> list[float]:
        return [float(v[ho.op_ids == o].mean()) for o in range(n_ops)]

    def score(m) -> np.ndarray:
        return ex2216._match(table, ctx, ex2216._color_probs(logits_at(m, ho.tokens, identity, (), eq_role), color_ids))

    clean = score(model)
    null = P.expected_match(table, ctx, ex2216._target_null(P, table, ctx, ho.posterior, a_id))
    drop = []
    for i in range(width):
        emit_progress(i, width, "axes")
        drop.append(per_op(clean - score(ablate_weights(model, Subspace.axis(width, i)))))
    wte = np.asarray(model.transformer.wte)
    res = {
        "label": label,
        "n_ctx": int(len(ho.tokens)),
        "clean": per_op(clean),
        "null": per_op(null),
        "drop": drop,
        "table_e1": (wte[:, 0] / np.linalg.norm(wte, axis=1)).tolist(),
    }
    return {"label": label, "results": put(json.dumps(res).encode(), name=f"{NAME}-ablate-{label}.json")}


GRADED_DOSES: tuple[float, ...] = (0.25, 0.5, 0.75)
"""Partial doses for weight ablation and the edit between blocks, as the masking scout scored SGTM's removal."""
GRADED_CONDITIONS: tuple[str, ...] = ("recipe", "mid-anti-half")
"""The new conditions whose runs are graded, beside the stored recipe runs."""


def graded_one(checkpoint, holdout, label: str) -> dict:
    """Weight ablation (`ablate_weights`) and the edit between blocks (the e₁ projection at every slice and position) at
    each partial dose of `GRADED_DOSES`, along each coordinate axis: the drop per op (`ablation[dose][axis][op]` and
    `edit[dose][axis][op]`, e₁ first), with the clean and target-null scores, so each dose gets the same median
    baseline as the full ablation.
    """
    import json

    from mini.progress import emit_progress
    from mini.store import get, put
    from sca.intervention import Subspace, ablate_weights, logits_at, projection

    workdir = get_data_dir() / NAME / "graded" / label
    model, _, color_ids, tok2color = ex2216._load_run(checkpoint, workdir)
    P = ex2216._get_posterior()
    table = P.build_table(ex2218.table_of(OP_NAMES))
    ho = ex2216.load_holdout(get(holdout, workdir / "holdout.npz"), K)
    ctx = ex2216._post_queries(P, ho, K, tok2color)
    eq_role = ex2216.query_role(K, ex2216.QUERY_EQ)
    a_id = OP_NAMES.index(ANCHORED_OP)
    width = model.transformer.wte.shape[1]
    identity = projection(Subspace.axis(width), 0.0)
    every = tuple(range(N_LAYER + 1))
    n_ops = len(OP_NAMES)

    def per_op(v: np.ndarray) -> list[float]:
        return [float(v[ho.op_ids == o].mean()) for o in range(n_ops)]

    def score(m, op=identity, slices=()) -> np.ndarray:
        return ex2216._match(table, ctx, ex2216._color_probs(logits_at(m, ho.tokens, op, slices, eq_role), color_ids))

    clean = score(model)
    null = P.expected_match(table, ctx, ex2216._target_null(P, table, ctx, ho.posterior, a_id))
    ablation: dict[str, list] = {}
    edit: dict[str, list] = {}
    total, k = len(GRADED_DOSES) * width, 0
    for dose in GRADED_DOSES:
        ablation[str(dose)], edit[str(dose)] = [], []
        for i in range(width):
            emit_progress(k, total, "dose × axis")
            k += 1
            axis = Subspace.axis(width, i)
            ablation[str(dose)].append(per_op(clean - score(ablate_weights(model, axis, dose))))
            edit[str(dose)].append(per_op(clean - score(model, projection(axis, dose), every)))
    res = {
        "label": label,
        "doses": list(GRADED_DOSES),
        "clean": per_op(clean),
        "null": per_op(null),
        "ablation": ablation,
        "edit": edit,
    }
    return {"label": label, "results": put(json.dumps(res).encode(), name=f"{NAME}-graded-{label}.json")}


# =============================================================================================
# Training with the mid-block terms
# =============================================================================================


def train_one(config, condition: dict, anchor: dict, anti: dict, anchor_slices, corpus, labels, probes, holdout,
              traj_stride: int, label: str, keep: tuple[int, ...]) -> dict:  # fmt: skip
    """One run of *condition*: the recipe's schedules with the anti term's holds extended to the mid-block states (when
    the condition asks), and the pull's pool widened to the condition's mid-block states. Records every *traj_stride*
    steps the alignment with e₁ at every slice and position over the anchored op's probes and the other ops'
    (`alpha_anchored`, `alpha_other`), the same at the mid-block states (`mid_anchored`, `mid_other`), and the
    expected exact match per op on a slice of the held-out set (`eem_per_op`). Keeps a checkpoint after each epoch in
    *keep*.
    """
    import shutil

    from sca.anchoring import AnchorSpec, AntiSpec, LabelSpec, alignment, axes_alignment
    from sca.compute.midblock import train_midblock
    from sca.data.named_colors import WordTokenizer
    from sca.data.ops import PALETTE
    from sca.intervention import Subspace, logits_at, projection
    from sca.midblock import mid_holds, stream_mid_and_logits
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
        )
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
    extra: dict[str, list] = {
        k: [] for k in ("alpha_anchored", "alpha_other", "mid_anchored", "mid_other", "eem_per_op")
    }

    def on_record(_index: int, model) -> None:
        cos = alignment(model, probe_tokens)  # (L1, N, T)
        extra["alpha_anchored"].append(np.round(cos[:, weights > 0].mean(1), 4).tolist())
        extra["alpha_other"].append(np.round(cos[:, weights == 0].mean(1), 4).tolist())
        _, mids, _ = stream_mid_and_logits(model, probe_tokens)
        mcos = np.asarray(axes_alignment(mids, (0,)))  # (L, N, T)
        extra["mid_anchored"].append(np.round(mcos[:, weights > 0].mean(1), 4).tolist())
        extra["mid_other"].append(np.round(mcos[:, weights == 0].mean(1), 4).tolist())
        p = ex2216._color_probs(logits_at(model, sub_ho.tokens, identity, (), eq_role), color_ids)
        eem = ex2216._match(table, probe_ctx, p)
        extra["eem_per_op"].append([round(float(eem[sub_ho.op_ids == o].mean()), 4) for o in range(n_ops)])

    holds = tuple(anti["hold"])
    if condition["mid_anti"]:
        blocks = condition.get("mid_blocks", tuple(range(1, N_LAYER + 1)))
        scale = condition.get("mid_scale", 1.0)
        mid = tuple(scale * h if b in blocks else 0.0 for b, h in enumerate(mid_holds(holds), start=1))
        anti = anti | {"hold": holds + mid}
    _, metrics, traj = train_midblock(
        config,
        corpus_dir,
        anchor=AnchorSpec(**anchor),
        anti=AntiSpec(**anti),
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
        mid_pull=tuple(condition["mid_pull"]),
        mid_anti=bool(condition["mid_anti"]),
    )
    kept = tuple(e for e in keep if e < config.scheduler.epochs)
    return {
        "label": label,
        "gpu": gpu_name(),
        "val_loss": [m.val_loss for m in metrics],
        "train_loss": [m.train_loss for m in metrics],
        "traj": {k: np.asarray(v).tolist() for k, v in traj.items()} | extra,
        "checkpoint": put(workdir / "model", name=f"{NAME}-{label}-ckpt"),
        "kept_epochs": kept,
        "kept_checkpoints": put(workdir / "along", name=f"{NAME}-{label}-kept") if kept else None,
    }


def rows_of(meta, conditions: tuple[str, ...], seeds: tuple[int, ...], epochs: int) -> list[dict]:
    """One row per (condition, seed): fixed-confirm's row of the recipe at the seed (config, schedules, slices), with
    the condition beside it.
    """
    base = {r["model_seed"]: r for r in fc.rows_of(meta, seeds, None, epochs)}
    return [
        base[s] | {"kind": c, "condition": CONDITIONS[c], "label": label_of(c, s, epochs)}
        for c in conditions
        for s in seeds
    ]


# =============================================================================================
# The DAG
# =============================================================================================


def design() -> dict[str, Any]:
    return {
        "experiment": NAME,
        "anchored_op": ANCHORED_OP,
        "ops": list(OP_NAMES),
        "k": K,
        "epochs": EPOCHS,
        "stored_seeds": list(STORED_SEEDS),
        "seeds": list(SEEDS),
        "conditions": {
            k: {
                "mid_anti": v["mid_anti"],
                "mid_pull": list(v["mid_pull"]),
                "mid_blocks": list(v.get("mid_blocks", ())),
                "mid_scale": v.get("mid_scale", 1.0),
            }
            for k, v in CONDITIONS.items()
        },
        "anti_holds": list(sps.FALLOFF_HOLDS),
        "keep": list(KEEP),
        "mid_block_edits": {k: {"slices": list(sl), "mid": list(mid)} for k, (sl, mid) in mbe.EDITS.items()},
    }


def publish(meta: list[dict], trained: list[dict], ablated: list[dict], edits: list[dict], routes: list[dict],
            evidence: list[dict]) -> dict:  # fmt: skip
    """Every new run's checkpoints and trajectory, the weight ablation and edit scores of every run, and the low-runs
    route and evidence measurements of every new run, by label.
    """
    import json

    from mini.store import get, put, set_ref

    workdir = get_data_dir() / NAME / "publish"
    by_label = {m["label"]: m for m in meta}
    for t in trained:
        set_ref(CHECKPOINT_REF.format(label=t["label"]), t["checkpoint"])
        if t["kept_checkpoints"] is not None:
            set_ref(KEPT_REF.format(label=t["label"]), t["kept_checkpoints"])
    traj = {
        t["label"]: by_label[t["label"]] | {k: t[k] for k in ("traj", "val_loss", "train_loss", "gpu")} for t in trained
    }
    set_ref(TRAJ_REF, put(json.dumps(traj).encode(), name=f"{NAME}-trajectories.json"))

    def rows(results: list[dict], kind: str) -> bytes:
        out = [
            by_label[r["label"]] | json.loads(get(r["results"], workdir / kind / f"{r['label']}.json").read_text())
            for r in results
        ]
        return json.dumps({"design": design(), "runs": out}).encode()

    set_ref(ABLATION_REF, put(rows(ablated, "ablation"), name=f"{NAME}-ablation.json"))
    set_ref(EDITS_REF, put(rows(edits, "edits"), name=f"{NAME}-edits.json"))

    def inline(results: list[dict]) -> bytes:
        return json.dumps({"design": design(), "runs": [by_label[r["label"]] | r for r in results]}).encode()

    set_ref(ROUTES_REF, put(inline(routes), name=f"{NAME}-routes.json"))
    set_ref(EVIDENCE_REF, put(inline(evidence), name=f"{NAME}-evidence.json"))
    return {"n_trained": len(trained), "n_ablated": len(ablated), "n_edits": len(edits)}


def publish_graded(meta: list[dict], graded: list[dict]) -> dict:
    """The partial-dose scores of every graded run, by label."""
    import json

    from mini.store import get, put, set_ref

    workdir = get_data_dir() / NAME / "publish-graded"
    by_label = {m["label"]: m for m in meta}
    out = [
        by_label[r["label"]] | json.loads(get(r["results"], workdir / f"{r['label']}.json").read_text()) for r in graded
    ]
    set_ref(GRADED_REF, put(json.dumps({"design": design(), "runs": out}).encode(), name=f"{NAME}-graded.json"))
    return {"n_graded": len(out)}


def launch_graded(ctx: Ctx, resolved: dict, stored_meta: list[dict], stored_ckpts: list, new_meta: list[dict],
                  rows: list[dict], checkpoints: list) -> tuple[list[dict], list[dict]]:  # fmt: skip
    """Launch `graded_one` on the stored recipe runs and on the new runs of `GRADED_CONDITIONS`."""
    picked = [i for i, r in enumerate(rows) if r["kind"] in GRADED_CONDITIONS]
    meta = stored_meta + [new_meta[i] for i in picked]
    ckpts = list(stored_ckpts) + [checkpoints[i] for i in picked]
    labels = [m["label"] for m in meta]
    return meta, ctx.map(graded_one, ckpts, [resolved["holdout"]] * len(meta), labels, role="measure")


def run(ctx: Ctx, conditions: tuple[str, ...] = STAGE_CONDITIONS, seeds: tuple[int, ...] = SEEDS,
        epochs: int = EPOCHS, keep: tuple[int, ...] = KEEP, stored: bool = True, publishes: bool = True) -> dict:  # fmt: skip
    """Score weight ablation on the stored recipe of record, train every condition at every seed, and score the new
    runs with weight ablation and mid-block-edit's measurements.
    """
    from mini.orchestration import Pending

    resolved = ctx.run(ex2222.resolve_reused, [], role="prep")
    stored_seeds = STORED_SEEDS if stored else ()
    stored_refs = [fc.CHECKPOINT_REF.format(label=stored_label(s)) for s in stored_seeds]
    stored_ckpts = ctx.run(b1.resolve, stored_refs, role="prep")["checkpoints"] if stored else {}
    stored_meta = [{"label": stored_label(s), "kind": "fixed-confirm", "model_seed": s} for s in stored_seeds]
    waiting: list[Pending] = []
    stored_ablated: list[dict] = []
    if stored:
        # Launched beside the training rather than after it, since it needs nothing the training makes.
        try:
            stored_ablated = ctx.map(
                ablate_one,
                [stored_ckpts[ref] for ref in stored_refs],
                [resolved["holdout"]] * len(stored_refs),
                [m["label"] for m in stored_meta],
                role="measure",
            )
        except Pending as p:
            waiting.append(p)
    rows = rows_of(resolved["meta"], conditions, seeds, epochs)
    if stored and (more := tuple(c for c in MORE_SEEDS if c in conditions)):
        rows += rows_of(resolved["meta"], more, B1_SEEDS, epochs)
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
        [resolved["labels"]] * n,
        [resolved["probes"]] * n,
        [resolved["holdout"]] * n,
        stride,
        [r["label"] for r in rows],
        [keep] * n,
        role="train",
    )
    new_meta = [{"label": r["label"], "kind": r["kind"], "model_seed": r["model_seed"]} for r in rows]
    checkpoints = [t["checkpoint"] for t in done]
    labels = [m["label"] for m in new_meta]
    holdout = [resolved["holdout"]] * n
    extra: dict[str, list[dict]] = {}
    try:
        new_ablated = ctx.map(ablate_one, checkpoints, holdout, labels, role="measure")
    except Pending as p:
        waiting.append(p)
    for fn, sink in ((fd.lo.routes_one, "routes"), (fd.lo.evidence_one, "evidence")):
        # The low-runs measurements: where what the full edit leaves behind reaches the reader, and the off-axis
        # direction that separates fitting from non-fitting examples.
        try:
            extra[sink] = ctx.map(fn, checkpoints, holdout, labels, role="measure")
        except Pending as p:
            waiting.append(p)
    edits = ctx.map(mbe.measure_one, checkpoints, holdout, labels, role="measure")
    graded_meta: list[dict] = []
    graded: list[dict] = []
    try:
        graded_meta, graded = launch_graded(
            ctx, resolved, stored_meta, [stored_ckpts[r] for r in stored_refs], new_meta, rows, checkpoints
        )
    except Pending as p:
        waiting.append(p)
    if waiting:
        raise waiting[0]
    ablated = stored_ablated + new_ablated
    meta = stored_meta + new_meta
    if not publishes:
        return {"labels": labels, "n_ablated": len(ablated), "n_edits": len(edits)}
    ctx.run(publish_graded, graded_meta, graded, role="prep")
    return ctx.run(publish, meta, done, ablated, edits, extra["routes"], extra["evidence"], role="prep")


def smoke(ctx: Ctx) -> dict:
    """One condition at one seed for eight epochs, with two kept checkpoints and no stored runs, measured but not
    published.
    """
    return run(ctx, conditions=("mid-both",), seeds=SEEDS[:1], epochs=8, keep=(2, 4), stored=False, publishes=False)


STAGE = "run"
"""Which entry `main` runs: `smoke` or `run`."""


def main(ctx: Ctx) -> dict:
    return {"smoke": smoke, "run": run}[STAGE](ctx)


COMPUTE = fd.COMPUTE
"""Training and measurement on L40S cards, as the fixed-draw runs."""

experiment = Experiment(name=NAME, main=main, roles=COMPUTE)
