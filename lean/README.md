# Lean formalization of the PACO attribution identities

This directory holds a Lean 4 (v4.22.0) + Mathlib formalization of the
information-attribution framework of Section III of the PACO paper
("PACO: A Parametric Assessment Framework for Cooperative Observability
Using Roadside LiDAR"). It is a reproducibility artifact only: it is
intentionally **not** part of the paper or its supplementary material.

## What it proves

`Paco/Basic.lean` (130 lines) defines observability as
`obs w X = (∑ i ∈ X, w i) / (∑ i, w i)` for nonnegative weights `w` over a
finite target set, and proves eight theorems, all with no `sorry` and
depending only on the standard axioms (`propext`, `Classical.choice`,
`Quot.sound`):

- `Paco.obs_univ` — full-reference observability is 1 when the total weight is positive.
- `Paco.conservation` — baseline + onboard gain + infrastructure-complementary fraction equals full-reference observability.
- `Paco.monotone_onboard` — the onboard gain is nonnegative when `B ⊆ U`.
- `Paco.monotone_infra` — the infrastructure-complementary fraction is nonnegative when `U ⊆ C`.
- `Paco.partition_disjoint` — the four attribution pieces `B`, `U \ B`, `C \ U`, `S \ C` are pairwise disjoint.
- `Paco.partition_weight` — the four pieces' weights sum to the total weight.
- `Paco.partition_obs` — the four pieces' observability fractions sum to 1.
- `Paco.gain_loss` — for a non-nested change, `O(Y) − O(X) = (G − L) / W`, where `G` and `L` are the gained and lost weights.

## Scope

These are definitional bookkeeping identities (conservation is a ring
identity; the partition is set algebra). They certify the arithmetic
scaffolding of the attribution framework, not the paper's empirical
claims — the ray-cast observability numbers, the V2X-Real validation, and
the bootstrap intervals are not formalized and remain verified by the
reproduction code and tests under `code/`.

## Build

Requires Lean 4.22.0 (see `lean-toolchain`; install via
[elan](https://github.com/leanprover/elan)):

```sh
cd lean
lake exe cache get   # download precompiled Mathlib oleans
lake build
```

`lake build` compiles cleanly with no errors, no warnings, and no `sorry`
(about 3 minutes on first build, mostly loading the cached Mathlib oleans;
~20 seconds incremental).
