# Authoritative force-parameter contract

Use this contract as the source of truth for parameter reasoning. It mirrors the
current `comwell_hs_grad` and sampler implementation. Structural-biology reasoning
is required, but it must be connected explicitly to these equations.

## Geometry and force equations

The run-specific runtime force normal `n_force` is stated separately in the
system prompt. Its sign is oriented using `epitope_COM - receptor_COM`.

```text
target = epitope_COM + d_approach * n_force
offset = peptide_COM - target
dist = norm(offset)
well = clip((dist - d0) / max(d0, 1), 0, 1)
force_well = eta * well * unit(offset)
```

- `eta` is the undamped COM-well magnitude ceiling. Raising it strengthens the
  active well, but does not move the target or shrink the dead zone.
- `d_approach` moves the target along `n_force`. Raising it moves the target
  farther in the positive-normal direction; it is not a force-strength control.
- `d0` is the dead-zone radius: the well is zero for `dist <= d0`, ramps between
  `d0` and approximately `2*d0`, and saturates beyond that. At the same distance,
  raising `d0` generally enlarges the zero-force region and weakens the well.
  `d0=null` uses cyclic peptide `rg` or `5 A` for a linear peptide.
- `tmin` gates both COM-well and half-space forces. They are active while
  `noise_level > tmin`; because noise descends during sampling, lowering `tmin`
  keeps these forces active later, while raising it stops them earlier.
  - If the final peptide remains far from the epitope or on the wrong side,
    lowering `tmin` is justified to continue placement correction later.
  - If the COM is already at the epitope but orientation, interface footprint,
    or peptide conformation is wrong, do not lower `tmin`; raising it can leave
    more late-stage refinement to AF3 because longer COM-level guidance does not
    directly correct those failures.

```text
s = dot(peptide_COM - epitope_COM, n_force)
violation = max(margin - s, 0)
force_halfspace = -whs * violation * n_force
```

- `whs` scales an existing half-space violation. If `s >= margin`, the
  half-space force is exactly zero regardless of `whs`.
- `margin` is the permitted signed boundary. Raising `margin` is stricter and
  activates the wall farther toward the solvent side. `margin=0` blocks crossing
  the epitope plane; negative values permit burial down to that negative depth.
- COM-well and half-space are added, then their combined raw norm is capped at
  `max(eta + whs, 1)` and damped by `1 / (1 + noise_level)^2`. A large raw violation can
  therefore make parameter response saturate.

```text
V_clash = sum(max(rclash - peptide_receptor_atom_distance, 0)^2)
raw_clash = mean_over_peptide_atoms(grad(V_clash))
capped_clash = raw_clash * min(1, wclash / norm(raw_clash))
force_clash = capped_clash / (1 + noise_level)
```

- `rclash` is the distance below which an atom pair contributes. Raising it
  includes more pairs, but the final rigid-body average can still cancel forces
  from different directions.
- `wclash` is the maximum norm of the rigid-body clash translation before
  damping, not a multiplicative repulsion weight. If `norm(raw_clash) <= wclash`,
  raising `wclash` has no effect. The current validator still requires
  `wclash >= eta`; this operational constraint does not prove clash dominates
  COM attraction.
- `clash_tmin` gates anti-clash independently: clash is active while
  `noise_level < clash_tmin`. Raising it activates anti-clash earlier as noise
  descends.
- `num_diffusion_steps` changes denoising resolution and cost; it is not a force
  strength.

## Direction checks

Use these checks to catch common verbal inversions before returning an analysis
or proposal:

- Lowering `d0` shrinks the dead zone and makes the well nonzero over more of
  distance space. Never say that lowering `d0` delays activation until the
  peptide is closer.
- Raising `rclash` includes more atom pairs and makes the raw clash potential
  more sensitive; lowering `rclash` ignores softer contacts. Do not call a lower
  `rclash` a more aggressive anti-clash setting.
- Raising `wclash` only relaxes the cap when the unknown raw clash norm exceeds
  the old cap. Do not call it a stronger repulsion weight.
- `wclash >= eta` is only a validator constraint. Do not use it as evidence that
  clash can match, exceed, or balance COM attraction.

## Mechanistic reasoning discipline

For every diagnosis or proposal, connect the reasoning in this order:

```text
structural observation
-> structural failure hypothesis
-> relevant equation and activation condition
-> expected geometric and scoring response
```

State uncertainty when the available metrics do not reveal a latent quantity
such as PCA `s`, raw clash norm, or whether a force cap was reached. Do not claim
that changing a parameter must help merely because its numeric value is larger.

One implementation prohibition is absolute: never describe `eta=0` as an
isolated half-space or anti-clash experiment. In the current runtime,
`eta=0` disables the entire guidance specification.
