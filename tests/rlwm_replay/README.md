# RLWM replay-buffer regression tests

Base TorchFort commit:
354904151ada397fe05aaafb150057cb5c45c3d0

## Corrections

- Require sufficient replay history before sampling.
- Sample uniformly across eligible starting decisions and agents.
- Prevent multi-step returns from crossing episode boundaries.
- Truncate terminal returns in no-skip modes.
- Track rollout eligibility through insertion and eviction.
- Reconstruct eligibility when loading existing replay archives.
- Avoid additional terminal scalar reads in the N1 path.

The existing replay checkpoint format is unchanged.

## Tests

test_replay_regression.cpp:
Ten focused regression tests covering N1, N5, readiness,
terminal handling, eviction, restoration and invalid capacity.

test_replay_extended.cpp:
Independent reference calculations covering multiple starting
decisions, all six reward-reduction modes, repeated eviction,
restoration into populated buffers and reset.

Compile against the TorchFort internal headers and compatible
LibTorch, MPI and TorchFort CPU libraries.

Each executable accepts one checkpoint output directory argument.

The regression checkpoint directory must not exist beforehand.
The extended checkpoint parent directory must already exist.

## Validation

2026-12-10, Alex cluster:

Original regression suite: PASS.
Extended regression suite: PASS.
All six reward-reduction modes: PASS.

Standalone CPU header validation completed.
Rebuilt SAC library integration and GPU validation remain pending.
