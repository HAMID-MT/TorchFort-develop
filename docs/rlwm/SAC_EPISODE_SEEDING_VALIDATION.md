# SAC episode-dependent seeding

## Configuration

Optional replay_buffer.parameters.seed accepts a
nonnegative decimal integer from 0 to 2147483647.

Scalar and single-element sequence forms are supported.
Omission preserves the centralized replay default of 5489.

NEKO independently configures the PyTorch manual seed
through torchfort_seed, defaulting to 123.

Logical episode 2 uses PyTorch seed 124 and replay seed 5490.

## Validation

- Native GPU build: job 5249118.
- Strict regression: job 5249192.
- Archive equivalence: 144/144.
- Byte-identical archives: 120/144.
- Replay preservation: 30/30.
- Loss comparisons: 12/12.
- Configuration acceptance: 8/8.
- Controlled rejection: 16/16.

NEKO core and application builds: 5249243 and 5249244.

| Arm | Episode 2 job | Replay batches | Adam steps |
|---|---:|---:|---:|
| RAW SINGLE | 5249670 | 89 | 1275 |
| NORM SINGLE | 5249671 | 90 | 1290 |
| RAW ANTI2 | 5249672 | 89 | 1275 |
| NORM ANTI2 | 5249673 | 90 | 1290 |

All arms started with 45 batches and 615 Adam steps.
Historical replay prefixes matched exactly in 20/20 checks.
Terminal boundaries and normalization metadata were preserved.
All inspected model tensors remained finite.

## Limitations

Validation covers centralized SAC on NEKO rank zero.
Distributed communicator initialization retains its existing
rank-dependent seed behavior.

RNG state is not serialized. Episode-dependent seeding
does not reproduce an uninterrupted random-number stream.

Continuation validation does not establish convergence,
physical accuracy or superiority of an actor estimator.
