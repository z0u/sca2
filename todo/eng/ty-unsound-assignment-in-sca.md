---
status: open
tags: [tooling, typing, memoization]
opened: 2026-09-15
---
# Turn on `unsound-assignment` for `src/sca/`, when there's a re-run budget

[`ty-unsound-assignment`](./ty-unsound-assignment.md) enabled ty's `unsound-assignment` rule everywhere it was free, and switched it off for `src/sca/**` in `[[tool.ty.overrides]]`. The findings under that override are gaps in what ty can see, and the code is safe at runtime (see the 2026-12-22 note). This item is the other half: the fix is small, written, and understood — what it costs is a re-run.

## Why it was deferred

mini keys a memoized task on the *source text* of every project helper it can reach: `_collect_sources` stores `_without_docstrings(inspect.getsource(fn))` per dependency, `_code_fingerprint` hashes the lot, and `Ctx._classify` re-runs a stale DONE record ("bias to over-invalidate"). An annotation-only edit is therefore a full invalidation of everything downstream of it.

Measured against the fix in September (eleven findings then): 76 experiment functions across 21 experiments change fingerprint, including every `train_one` in M2 and most `eval_one`s. Nothing breaks and no published report changes — refs are content-addressed and already written — but the next `bin/mini run` on any of those experiments retrains on GPU. That is a real bill, and whose call it is to spend is the point of this item rather than something a tech-debt session should decide.

The cheapest way to take it is alongside work that was going to re-run anyway, or with `--keep-stale` bounding a sweep to the cells that actually need new code.

## The fix

Three `equinox` entry points return `Any` or a bare `PyTree`, which drops the model's type; everything else follows from that. A small `src/utils/typed_eqx.py` pins it back on once, at the boundary:

```python
def apply_updates[M](model: M, updates: PyTree) -> M:
    return cast(M, eqx.apply_updates(model, updates))

def inference_mode[M](model: M) -> M:
    return cast(M, eqx.nn.inference_mode(model))

def filter_checkpoint[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    return cast(Callable[P, R], eqx.filter_checkpoint(fn))
```

Then: swap `eqx.apply_updates` for the wrapper in `sca/training/loop.py`, `sca/anchoring.py` and `sca/fallback.py` (which also clears the two cascaded `model.normalize_weights()` findings — they were only `Any` because the line above them was); swap `eqx.nn.inference_mode` in `sca/compute/evaluation.py`; and give `Block.__call__`, `Block._step`, `MLP.__call__`, `CausalSelfAttention.__call__`, `NGPT.__call__`, `RotaryEncoding.__call__` and `RotaryEncoding._rotate_half` the return annotations they are missing. The three `run_block = eqx.filter_checkpoint(lambda block, h: block(h, enc))` sites become an annotated `def` under the wrapper as a decorator, because a lambda has nowhere to put the parameter types.

## The bug it finds

With `apply_updates` typed, ty reports at `sca/anchoring.py:310` that `clean_embedding_rows` expects `NGPT` and is being handed a `LanguageModel`. That is accurate: `make_anchored_train_step`'s `train_step` declares `model: LanguageModel`, and the `clean_rows` path reads `model.transformer.wte`, which only `NGPT` has. It works today because `NGPT` is the only model we train, and the `Any` from `eqx.apply_updates` is what kept it quiet.

Worth resolving rather than casting past: either narrow with an `isinstance` guard at the call site (cheap, and says out loud that the tied-table fix is nGPT-specific), or widen `clean_embedding_rows` to whatever protocol actually covers "has an embedding table". The guard runs at trace time under `filter_jit`, so it costs nothing per step.

## Notes

**2026-12-20, housekeeping** — Rechecked under ty 1.4.0 with the `src/sca/**` override taken out: 21 findings now, up from eleven. The new ones come from modules added since September (`routing.py`, `means.py`, `sparing.py`) and from `model/_shared.py`, and they have the same two causes: `model = eqx.apply_updates(...)` followed by `model.normalize_weights()`, and the missing return annotations on `_rotate_half` and `Block._step`. So the fix above still covers them, with the wrapper swapped in at more call sites, and the re-run bill has grown with the number of experiments that reach those modules.

**2026-12-22, housekeeping** — Checked whether the code is safe at runtime: it is. Every finding is a value that ty infers as `Any` or `Unknown` (from `eqx.apply_updates`, `eqx.nn.inference_mode`, `eqx.filter_checkpoint`, `eqx.tree_at`, or a helper with no return annotation) being assigned to a name annotated with the model type. At runtime the value is the same model type, so the rule flags places where ty can't check the type, not wrong types. The one latent issue is the `clean_embedding_rows` call above, which holds while `NGPT` is the only model trained. The count will keep moving as modules are added, so it needs no more recounts; recount once when the fix is taken.
