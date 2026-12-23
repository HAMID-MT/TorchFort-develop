# Optional Antithetic Sampling for SAC Actor Updates

Validation date: 2026-12-23

## 1. Scope and motivation

This modification introduces optional two-sample antithetic
Monte Carlo estimation of the Soft Actor-Critic (SAC) actor
gradient in TorchFort.

The investigation was motivated by actor-gradient sampling
behavior during reinforcement-learning turbulence wall-model
development for NEKO.

The modification does not change the underlying SAC objective.
It changes the sampling estimator used for actor optimization.

SINGLE remains the default. ANTI2 is explicitly opt-in.

## 2. Implementation identity

Base commit:

    793ef3e4a09c5adc5f5ea3bc2d56b268a3314020

Verified clean implementation commit:

    2b3c653a2210b0838a7e58f77efedd7426b47d7c

Branch:

    hamid/sac-anti2-replay-20261222

Clean patch SHA256:

    b67afd10e0c74e54b5a6ab9ca1f96378716cb76a8be2210efc876a7b7dd665bd

Five source files were modified, with 95 insertions
and eight deletions.

The committed contents were verified against all 171
entries of the historical source manifest.

## 3. Configuration interface

The configuration parameter is:

    algorithm.parameters.actor_sampling_mode

Supported values:

- single: historical actor sampling.
- anti2: antithetic actor sampling.

The default is single. Unsupported values are rejected.

Example configuration fragment:

```yaml
algorithm:
  type: sac
  parameters:
    actor_sampling_mode: anti2
```

All other required SAC parameters must remain present.

## 4. Mathematical formulation

For each replay state, draw one standard Gaussian sample epsilon.

    z_plus  = mu + sigma * epsilon
    z_minus = mu - sigma * epsilon

    a_plus  = tanh(z_plus)
    a_minus = tanh(z_minus)

The corrected squashed log probability is:

    log_pi = log_Normal(z; mu, sigma) - log(1 - tanh(z)^2)

The stable log-Jacobian expression is:

    2 * (log(2) - z - softplus(-2*z))

The actor objective is:

    J_pi = mean(alpha * log_pi - Q_min)

The mean includes both antithetic branches and all replay states.
For batch size B, the actor objective uses 2*B evaluations.
No additional gradient scaling factor is required.

Both branches remain differentiable with respect to mu and sigma.
Variance reduction is not guaranteed for every gradient component.

## 5. Source implementation

Modified source files:

- src/csrc/include/internal/rl/distributions.h
- src/csrc/include/internal/rl/off_policy/sac.h
- src/csrc/include/internal/rl/policy.h
- src/csrc/rl/off_policy/sac.cpp
- src/csrc/rl/policy.cpp

The Gaussian distribution constructs shared-noise pairs.
The policy evaluates both branches and corrected log probabilities.
The SAC configuration selects single or anti2.
The SAC training routine duplicates states and reduces the actor loss.

Critic parameters are frozen during actor optimization.
Gradients through the critic action input remain enabled.
The actor uses updated online critics and the updated alpha.

The clean implementation excludes diagnostic instrumentation.

## 6. Computational scope

ANTI2 directly modifies actor optimization only.

The patch does not directly modify:

- Replay-buffer insertion or sampling.
- N-step return construction.
- Critic target-action sampling.
- Critic optimization.
- Entropy-coefficient optimization.
- Target-critic Polyak updates.
- Deterministic policy inference.
- Environment-facing exploration and action sampling.
- NEKO wall-model state, action or reward definitions.

Different actor parameters can influence subsequent training updates.
Equality of other components was established for the controlled first update.
It is not expected to persist indefinitely during training.

## 7. Experimental methodology

| Case | Library | Actor sampling |
|---|---|---|
| A1 | Original | Historical |
| A2 | Original | Historical repeat |
| B | Clean modified | Implicit single |
| C | Clean modified | Explicit single |
| D | Clean modified | Explicit anti2 |
| AUDIT_D | Instrumented | Explicit anti2 |

All cases started from byte-identical 24-file checkpoints.
Each case performed one native TorchFort training update.
CPU and CUDA seeds were set to 314159.
Both seeds were reset after checkpoint loading.

The training driver used the native C interface through Python ctypes.
Native regression used one GPU and one task.
Independent numerical reconstruction used CPU.
PyTorch version: 2.8.0+cu129.

## 8. Experimental configuration

| Parameter | Value |
|---|---|
| Batch size | 256 |
| N-step return | 5 |
| Reward reduction | sum |
| Critics | 2 |
| Gamma | 0.995 |
| Rho | 0.99 |
| Configured alpha | 0.2 |
| Policy architecture | 4-128-128-1 |
| Policy activation | softsign |
| State-dependent sigma | false |
| Critic architecture | 5-128-128-1 |
| Critic activation | ReLU |
| Dropout | 0 |
| Replay environments | 12800 |
| Replay capacity | 1280000 |
| Minimum replay size | 51200 |
| Normalized action bounds | [-1,1] |
| Policy/critic learning rate | 2.9729638140207383e-05 |
| Policy/critic weight decay | 1e-3 |
| Alpha learning rate | 1e-4 |
| Alpha weight decay | 0 |
| Adam beta1 | 0.9 |
| Adam beta2 | 0.999 |
| Adam epsilon | 1e-6 |
| AMSGrad | false |

These are isolated validation settings, not final paper-fidelity settings.
The SINGLE and ANTI2 YAML files differ only in actor_sampling_mode.

## 9. Native training results

| Case | Actor loss | Critic loss |
|---|---:|---:|
| A1 | -0.8998867869377136 | 0.9028879404067993 |
| A2 | -0.8998867869377136 | 0.9028879404067993 |
| B | -0.8998867869377136 | 0.9028879404067993 |
| C | -0.8998867869377136 | 0.9028879404067993 |
| D | -0.9020766019821167 | 0.9028879404067993 |
| AUDIT_D | -0.9020766019821167 | 0.9028879404067993 |

The actor loss difference reflects different sampling estimators.
It is not evidence of improved convergence.
The critic loss is identical across all six cases.

## 10. Independent forward reconstruction

The reconstruction used the original actor parameters,
captured Gaussian noise, updated online critics and updated alpha.
The exact network architecture included additional trainable biases.

| Quantity | Maximum absolute error |
|---|---:|
| Actor mean | 1.0430813e-07 |
| Actor standard deviation | 5.9604645e-08 |
| Actor states | 0 |
| Squashed actions | 1.4901161e-07 |
| Corrected log probability | 1.1920929e-06 |
| Minimum critic Q | 6.1988831e-06 |
| Actor loss | 5.9604645e-08 |

Updated alpha: 0.18804599344730377.
Native actor loss: -0.9020766019821167.
Reconstructed actor loss: -0.9020766615867615.

Verdict: PASS.

## 11. Independent actor backward reconstruction

All ten actor parameter tensors were compared.
The comparison included 17539 parameter elements.

| Quantity | Result |
|---|---:|
| CPU gradient L2 norm | 0.05246094769357188 |
| GPU gradient L2 norm | 0.05246097135576834 |
| Maximum absolute error | 2.9802322387695312e-08 |
| Relative L2 error | 5.932555085455919e-07 |
| Cosine similarity | 0.9999999999999163 |
| Significant sign mismatches | 0 |
| Parameter tensors passed | 10/10 |

Per-tensor acceptance thresholds:
- Maximum absolute error <= 2e-6.
- Relative L2 error <= 1e-3.

The state-independent log-sigma gradient was included.
Three pairs of redundant bias parameters had exactly equal gradients.
This is consistent with the existing network architecture.

Verdict: PASS.

## 12. Independent Adam reconstruction

Original optimizer moments and captured raw gradients were used.
The reconstruction included coupled weight decay, first and second
moments, bias correction and the final parameter update.

All ten actor parameter step counters advanced from 615 to 616.

| Quantity | Maximum absolute error | Relative L2 error |
|---|---:|---:|
| First moment | 1.5055761e-09 | 3.8520145e-08 |
| Second moment | 8.1956209e-12 | 1.0228889e-08 |
| Updated parameters | 1.8626451e-09 | 3.6472765e-10 |
| Parameter increment | 1.8626451e-09 | 2.2601448e-06 |
| Effective gradient | 1.5055761e-08 | 3.3574010e-07 |

Seven of ten parameter tensors were reproduced exactly after
conversion to the stored floating-point precision.
All remaining discrepancies satisfied the acceptance criteria.

The existing coupled weight-decay configuration was preserved.

Verdict: PASS.

## 13. Complete checkpoint regression

Five experimental pairs were compared:

- A1 versus A2: original repeatability.
- A1 versus B: default backward compatibility.
- B versus C: implicit versus explicit SINGLE.
- C versus D: isolation of ANTI2.
- D versus AUDIT_D: instrumentation neutrality.

All 24 updated checkpoint files were compared for each pair.

| Component | Comparisons | Passed |
|---|---:|---:|
| Models and replay buffers | 55 | 55 |
| Adam optimizer states | 20 | 20 |
| Learning-rate schedulers | 15 | 15 |
| Training-state archives | 30 | 30 |
| Total | 120 | 120 |

There were 118 exact semantic comparisons and two intended differences.
The intended differences were the actor parameters and actor optimizer
moments in C versus D.

Optimizer states were matched by named model parameter.
Scheduler and training-state scalar attributes were compared explicitly.
All other compared checkpoint contents were identical.
Clean and instrumented ANTI2 results were identical under these comparisons.

Verdict: PASS.


## 14. Existing implementation observations

The following observations were not introduced by ANTI2:

- Additional trainable actor and critic bias parameters.
- Shared policy/critic optimizer configuration.
- Actor serialized device attribute of cpu.
- Critic serialized device attributes of cuda:0.
- Zero global SAC and target-critic training counters.
- Entropy-target parameter naming inconsistency.

The supported entropy-target key is target_entropy, whereas
the retrieved parameter name is target_entropy_.
Neither explicit key was supplied in the validation YAML files.

These observations require separate investigation where relevant.
No unrelated correction was included in the ANTI2 patch.

## 15. Scientific conclusions

The completed controlled experiment establishes:

- Correct native ANTI2 forward evaluation.
- Correct actor gradient propagation.
- Correct Adam optimizer transition.
- SINGLE backward compatibility for the tested update.
- Isolation of the intended actor modification.
- Numerical neutrality of the audit instrumentation.

The clean implementation is accepted as an optional
actor-gradient sampling method for further investigation.

SINGLE remains the default.
ANTI2 remains explicitly opt-in.

Both antithetic branches have the intended marginal distribution.
The estimator preserves the expected SAC actor objective.
This does not guarantee reduced gradient variance.

## 16. Limitations and future work

The completed investigation does not establish:

- Universal gradient-variance reduction.
- Improved computational efficiency.
- Improved long-term SAC convergence.
- Multi-update numerical equivalence.
- Distributed MPI correctness.
- Improved channel-flow WMLES accuracy.
- Improved periodic-hill WMLES accuracy.
- Independent bitwise reproduction of the compiled library.

This is a controlled single-update numerical validation,
not a complete physical turbulence wall-model validation.

Further testing should distinguish the effects of the estimator
from replay sampling, reward design, state normalization,
optimizer configuration and CFD trajectory changes.

## 17. Reproducibility resources

See SAC_ANTI2_PROVENANCE.txt for source, library and
historical evidence fingerprints.

The accompanying anti2_reproduction directory preserves
the historical training driver, verified configurations,
loss records, source patch and source manifests.

Original checkpoints, compiled libraries and detailed audit
archives remain in the frozen HPC evidence directories.

The repository resources alone are not sufficient to
reproduce the complete numerical experiment without
the original checkpoints and compatible runtime environment.

