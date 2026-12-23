import ast
import ctypes as C
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

root = Path(sys.argv[1])
arm = sys.argv[2]

assert arm in {
    "N_SINGLE", "R_SINGLE",
    "N_ANTI2", "R_ANTI2"
}

native = arm.startswith("N_")

original = Path(
    (root / "actual_regression_path.txt")
    .read_text().strip()
)

library = (
    root / (
        "new_library.txt"
        if native else "old_library.txt"
    )
).read_text().strip()

settings = {}

for line in (
    root / "normalization_parameters.yaml"
).read_text().splitlines():

    if ":" in line:
        k, v = line.split(":", 1)
        settings[k.strip()] = v.strip()

mean = torch.tensor(
    ast.literal_eval(settings["state_mean"]),
    dtype=torch.float32,
    device="cuda"
)

std = torch.tensor(
    ast.literal_eval(settings["state_std"]),
    dtype=torch.float32,
    device="cuda"
)

lib = C.CDLL(library, mode=C.RTLD_LOCAL)

P = C.c_void_p
I = C.c_int
Z = C.c_size_t
H = C.c_char_p
S = C.POINTER(C.c_int64)

name = b"normalization_runtime"

def bind(symbol, args):

    f = getattr(lib, symbol)
    f.argtypes = args
    f.restype = I
    return f

def check(code, label):

    if code != 0:
        raise RuntimeError(
            f"{label}: RETURN_CODE={code}"
        )

prefix = "torchfort_rl_off_policy_"

seed_cpu = bind(
    "torchfort_set_manual_seed", [I]
)

seed_gpu = bind(
    "torchfort_set_cuda_manual_seed", [I]
)

def seed(value):

    check(seed_cpu(value), "CPU_SEED")
    check(seed_gpu(value), "GPU_SEED")

create = bind(
    prefix + "create_system",
    [H, H, I, I]
)

load = bind(
    prefix + "load_checkpoint",
    [H, H]
)

seed(314159)

check(
    create(
        name,
        str(original / arm / "sac.yaml").encode(),
        0, 0
    ),
    "CREATE_SYSTEM"
)

check(
    load(
        name,
        str(original / arm / "after_update").encode()
    ),
    "LOAD_CHECKPOINT"
)

print("ARM=", arm, flush=True)
print("CHECKPOINT_LOAD=PASS", flush=True)

# Always select observations from the same raw archive.
archive = torch.jit.load(
    str(
        original / "N_SINGLE/after_update/"
        "replay_buffer/s_data.pt"
    ),
    map_location="cpu"
)

sd = archive.state_dict()

raw = torch.cat([
    sd[k] for k in sorted(sd, key=int)
], dim=0)

assert raw.shape == (576000, 4)
assert raw.dtype == torch.float32

generator = torch.Generator().manual_seed(271828)

indices = torch.randperm(
    raw.shape[0],
    generator=generator
)[:1016]

extremes = torch.cat([
    raw.argmin(dim=0),
    raw.argmax(dim=0)
])

indices = torch.cat([indices, extremes])

raw = raw[indices].contiguous()

assert raw.shape == (1024, 4)
assert torch.isfinite(raw).all()

standardized = (
    (raw.cuda() - mean) / std
).cpu()

states = raw if native else standardized

actions = torch.linspace(
    -0.95, 0.95, 1024,
    dtype=torch.float32
).reshape(-1, 1)

outputs = {}

def descriptor(tensor, layout):

    assert tensor.is_contiguous()

    shape = list(tensor.shape)

    if layout == "F":
        shape.reverse()

    dims = (C.c_int64 * len(shape))(*shape)

    return (
        P(tensor.data_ptr()),
        len(shape),
        dims
    )

def execute(operation, layout, dtype, device, rng):

    suffix = "_F" if layout == "F" else ""

    dtype_code = (
        -1 if dtype == torch.float32 else -2
    )

    x = states.to(
        device=device, dtype=dtype
    ).contiguous().clone()

    a = actions.to(
        device=device, dtype=dtype
    ).contiguous().clone()

    x_before = x.clone()
    a_before = a.clone()

    if operation == "evaluate":

        result = torch.full(
            (1024,),
            float("nan"),
            dtype=dtype,
            device=device
        )

        f = bind(
            prefix + operation + suffix,
            [H, P, Z, S, P, Z, S,
             P, Z, S, I, P]
        )

        torch.cuda.synchronize()

        check(
            f(
                name,
                *descriptor(x, layout),
                *descriptor(a, layout),
                *descriptor(result, layout),
                dtype_code,
                None
            ),
            operation
        )

    else:

        result = torch.full(
            (1024, 1),
            float("nan"),
            dtype=dtype,
            device=device
        )

        f = bind(
            prefix + operation + suffix,
            [H, P, Z, S, P, Z, S, I, P]
        )

        seed(rng)

        torch.cuda.synchronize()

        check(
            f(
                name,
                *descriptor(x, layout),
                *descriptor(result, layout),
                dtype_code,
                None
            ),
            operation
        )

    torch.cuda.synchronize()

    assert torch.equal(x, x_before)
    assert torch.equal(a, a_before)
    assert torch.isfinite(result).all()

    if operation != "evaluate":
        assert (result.abs() <= 1.000001).all()

    key = "_".join([
        operation,
        layout,
        str(dtype).split(".")[-1],
        device,
        str(rng)
    ])

    outputs[key] = result.cpu().numpy().copy()

    print(
        key,
        "PASS",
        "min=", result.min().item(),
        "max=", result.max().item(),
        "INPUT_PRESERVED=YES",
        flush=True
    )

for device in ("cpu", "cuda"):
    for layout in ("C", "F"):
        for dtype in (torch.float32, torch.float64):

            execute(
                "predict",
                layout, dtype, device, 314159
            )

            execute(
                "evaluate",
                layout, dtype, device, 314159
            )

            for rng in (314159, 271828):

                execute(
                    "predict_explore",
                    layout, dtype, device, rng
                )

assert len(outputs) == 32

# Ensure stochastic exploration is actually stochastic.
for device in ("cpu", "cuda"):
    for layout in ("C", "F"):
        for dtype in ("float32", "float64"):

            base = (
                f"predict_explore_{layout}_"
                f"{dtype}_{device}_"
            )

            assert not np.array_equal(
                outputs[base + "314159"],
                outputs[base + "271828"]
            )

np.savez(
    root / f"{arm}_outputs.npz",
    **outputs
)

print("RUNTIME_CALLS=32")
print("INPUT_PRESERVATION=PASS")
print("STOCHASTIC_SEED_RESPONSE=PASS")
print("NATIVE_RUNTIME_ARM=PASS")
