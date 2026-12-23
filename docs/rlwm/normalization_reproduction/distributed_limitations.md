# Distributed initialization limitations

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
