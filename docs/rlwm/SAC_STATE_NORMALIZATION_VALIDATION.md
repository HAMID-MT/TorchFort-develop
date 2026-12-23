# Fixed state normalization for TorchFort SAC

## 1. Motivation

Historical RLWM diagnostics identified poor observation
conditioning and substantial first-layer softsign saturation.

Fixed statistical normalization is introduced as an optional
SAC observation preprocessing operation.

The four physical wall-model states remain unchanged.

## 2. Mathematical formulation

For each observation component:

    z_i = (s_i - mean_i) / std_i

Statistics are fixed throughout training and inference.
No clipping, running statistics, PCA, whitening or state
dimension reduction is applied.

## 3. Configuration

Parameters belong to algorithm.parameters in the SAC YAML:

- state_normalization: none (default) or fixed
- state_mean: component-wise observation means
- state_std: positive component-wise standard deviations

Both vectors must have equal, nonzero lengths and finite
values. Fixed normalization requires both vectors.

Historical channel-flow calibration:

```yaml
state_normalization: fixed
state_mean: [-2.3383458921997216, 8.20290705614303, 0.01463021761733711, 0.018979646634755026]
state_std: [37.804582365717955, 37.7197074354211, 0.05559936129355834, 1.599503992471742]

```

These statistics are dataset-specific, not universal
turbulence-model constants.

## 4. Implementation contract

Normalization is applied before deterministic prediction,
stochastic prediction, critic evaluation and SAC training.

Both current and next sampled observations are normalized.

Replay storage and physical observation definitions remain raw.

Uniform random exploration is source-identical to the base
implementation. It was not independently runtime-tested.

## 5. Backward compatibility

Omitting normalization or explicitly selecting none preserves
the tested historical numerical behavior.

Identity normalization also preserves the tested behavior.

SINGLE remains the default actor sampling mode.

## 6. Checkpoint compatibility

Fixed statistics are stored in state_normalization.pt using
versioned FP64 metadata.

Compatibility is checked before model parameter restoration.

Raw and normalized checkpoints are not interchangeable.
Different fixed statistics are rejected.

Checkpoint metadata protection is not a guarantee of atomic
saving of the entire checkpoint.

## 7. Numerical validation

| Regression | Passed | Exact |
|---|---:|---:|
| Disabled normalization | 96 | 96 |
| Identity normalization | 48 | 48 |
| Actual normalization | 48 | 48 |
| Runtime interfaces | 176 | 176 |
| Replay storage and insertion | 470 | 466 |
| Total | 838 | 834 |

Additionally, all 42 checkpoint rejection tests passed.

The four non-exact replay comparisons concern existing
FP32 action-rescaling arithmetic. Maximum absolute error
was 5.960464477539063e-08, below the 2e-07 tolerance.

Current states, next states, rewards and terminal flags
were preserved exactly.

## 8. Training-step validation

The three archive regressions included:

- 192 exact archive comparisons
- 2576 tensor comparisons
- 52239520 element comparisons

Actual normalization was compared with externally standardized
replay observations using the reference library.

Both SINGLE and ANTI2 were tested.

All 48 actual-normalization archive comparisons were exact.
No unexpected actor-sampling differences were observed.

These are controlled numerical equivalence tests, not
independent statistical learning experiments.

## 9. Runtime validation

128 native API calls produced 176 exact comparisons across
180224 elements.

The tested combinations included deterministic prediction,
stochastic prediction, critic evaluation, C and Fortran
layouts, FP32 and FP64 caller buffers, and host/CUDA buffers.

Both actor sampling modes were tested.

FP64 buffers contained widened historical FP32 observations.
The public API converts observations to FP32 before SAC.

Fortran-layout tests exercised native _F interfaces, not
a separately compiled Fortran application.

## 10. Replay and checkpoint protection

- Checkpoint rejection tests: 42/42
- Replay comparisons: 470/470
- Exact replay comparisons: 466/470
- Replay elements compared: 13235200
- Newly inserted transitions: 51200

Rejected operations preserved checkpoint files and tested
deterministic actor predictions.

These rejection tests did not independently compare every
internal optimizer tensor after each rejected operation.

## 11. GPU validation environment

The validated library includes CUDA and Fortran support.

Environment:
- PyTorch 2.8.0+cu129
- CUDA 12.9
- NVIDIA A100 MIG
- OpenMPI 4.1.8

## 12. Scientific limitations

Numerical correctness does not demonstrate improved learning,
reward, convergence, generalization or WMLES accuracy.

The calibration statistics are not established as optimal
for periodic-hill flow.

Previously trained raw-input weights must not simply be
interpreted as a trained normalized-input policy.

## 13. Proposed controlled learning experiment

| Arm | Observations | Actor sampling |
|---|---|---|
| A | Raw | SINGLE |
| B | Fixed normalization | SINGLE |
| C | Raw | ANTI2 |
| D | Fixed normalization | ANTI2 |

This factorial experiment separates observation conditioning
from actor-gradient sampling effects and their interaction.

## 14. Distributed limitations

The current NEKO RLWM implementation constructs a centralized
TorchFort off-policy system on MPI rank zero using
torchfort_rl_off_policy_create_system.

The identified NEKO call site checks the returned result code.

The following pre-existing TorchFort issues were identified
during source inspection:

1. The distributed C creation wrapper does not check the
   local system creation result before communicator initialization.

2. A rank-local creation failure can potentially lead to an
   invalid registry access or inconsistent MPI collective entry.

3. The legacy distributed _F wrapper discards the return code
   from the distributed C creation function.

The native Fortran module calls the distributed C function
directly and propagates its return code.

These interface defects were not introduced by fixed state
normalization.

The distributed interface has not been modified in this branch.
Distributed normalization compatibility checks are implemented
but have not been independently validated by MPI runtime tests.

The validated scope is centralized SAC operation, including
the single-rank TorchFort API used by the identified NEKO RLWM
implementation.

Distributed initialization correction and MPI regression remain
separate future development tasks.

No claim of distributed SAC correctness is made.

## 15. Final validation scope

Centralized SAC numerical validation: PASS.

Distributed SAC runtime validation: DEFERRED.

Physical learning and WMLES validation: NOT PERFORMED.

No physical performance improvement is claimed.
