# Primer on the series

The reports study sparse concept anchoring in a small transformer trained on an in-context color-mixing task. Each context shows a few examples of one operation (an "op") on colors, such as `difference`, and asks the model to complete a query. The positions of interest are the example answers and the query answer.

- e₁: a fixed direction in the residual stream, chosen before training. The anchor term (also called the pull) is a training loss that pulls the states of `difference` contexts toward e₁. The anchor weight λ_a scales it. The pull is pooled over positions (and sometimes slices) with a temperature.
- Anti term: a second training loss that pushes the states of the other ops away from e₁. Its weight anneals to a hold, which may differ by slice.
- Slice: the residual stream at one depth (the embedding, then after each of four blocks).
- The edit: after training, projecting e₁ out of the state, which should remove `difference` and leave the other ops alone. Removal is how much of `difference` the edit takes out; spill is how much it damages another op. A run keeps or loses the anchor depending on whether the edit still removes the op.
- The control: a run with neither term, at the same seed. A recipe, condition, or arm is one training configuration; the recipe of record is the current standard one.
- Records are the points along training where trajectories are logged; kept checkpoints are stored model states, which are fewer.
