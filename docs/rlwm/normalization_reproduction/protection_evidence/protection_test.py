import ast
import ctypes as C
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

torch.set_num_threads(1)

root = Path(sys.argv[1])
mode = sys.argv[2]

assert mode in ("SINGLE", "ANTI2")

original = Path(
    (root / "actual_regression_path.txt")
    .read_text().strip()
)

work = root / mode
work.mkdir()

settings = {}

for line in (
    root / "normalization_parameters.yaml"
).read_text().splitlines():

    if ":" in line:
        k, v = line.split(":", 1)
        settings[k.strip()] = v.strip()

mean = torch.tensor(
    ast.literal_eval(settings["state_mean"]),
    dtype=torch.float64
)

std = torch.tensor(
    ast.literal_eval(settings["state_std"]),
    dtype=torch.float64
)

lib = C.CDLL(
    (root / "new_library.txt").read_text().strip(),
    mode=C.RTLD_LOCAL
)

P = C.c_void_p
I = C.c_int
Z = C.c_size_t
H = C.c_char_p
S = C.POINTER(C.c_int64)

prefix = "torchfort_rl_off_policy_"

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

create = bind(
    prefix + "create_system",
    [H, H, I, I]
)

load = bind(
    prefix + "load_checkpoint",
    [H, H]
)

load_model = bind(
    prefix + "load_model",
    [H, H]
)

save = bind(
    prefix + "save_checkpoint",
    [H, H]
)

predict = bind(
    prefix + "predict",
    [H, P, Z, S, P, Z, S, I, P]
)

seed_cpu = bind(
    "torchfort_set_manual_seed", [I]
)

seed_gpu = bind(
    "torchfort_set_cuda_manual_seed", [I]
)

def seed(value):

    check(seed_cpu(value), "CPU_SEED")
    check(seed_gpu(value), "GPU_SEED")

def patharg(path):

    return str(path).encode()

def inventory(path):

    return {
        str(p.relative_to(path)):
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }

def desc(t, layout="C"):

    assert t.is_contiguous()

    shape = list(t.shape)

    if layout == "F":
        shape.reverse()

    return (
        P(t.data_ptr()),
        len(shape),
        (C.c_int64 * len(shape))(*shape)
    )

native = original / f"N_{mode}"
reference = original / f"R_{mode}"

name = b"normalized"
raw_name = b"raw"

seed(314159)

check(
    create(
        name,
        patharg(native / "sac.yaml"),
        0, 0
    ),
    "CREATE_NORMALIZED"
)

check(
    create(
        raw_name,
        patharg(reference / "sac.yaml"),
        0, 0
    ),
    "CREATE_RAW"
)

checkpoint = native / "after_update"
raw_checkpoint = reference / "after_update"

check(
    load(name, patharg(checkpoint)),
    "LOAD_NORMALIZED"
)

check(
    load(raw_name, patharg(raw_checkpoint)),
    "LOAD_RAW"
)

print("INITIAL_CHECKPOINT_LOAD=PASS", flush=True)

def read_archive(path):

    sd = torch.jit.load(
        str(path),
        map_location="cpu"
    ).state_dict()

    return [
        sd[k].clone()
        for k in sorted(sd, key=int)
    ]

rb = checkpoint / "replay_buffer"

old = {
    key: read_archive(rb / f"{key}_data.pt")
    for key in ("s", "sp", "a", "r", "d")
}

assert all(len(v) == 45 for v in old.values())

assert old["s"][-1].shape == (12800, 4)

probe = old["s"][0][:256].contiguous()

def prediction(system):

    x = probe.clone()

    y = torch.full(
        (len(x), 1),
        float("nan"),
        dtype=torch.float32
    )

    check(
        predict(
            system,
            *desc(x),
            *desc(y),
            -1, None
        ),
        "PREDICT"
    )

    torch.cuda.synchronize()

    assert torch.equal(x, probe)
    assert torch.isfinite(y).all()

    return y

baseline = prediction(name)
raw_baseline = prediction(raw_name)

# --------------------------------------------------
# Checkpoint protection
# --------------------------------------------------

class Metadata(torch.nn.Module):

    def __init__(self, version, m, s):

        super().__init__()

        self.version = torch.nn.Parameter(
            version,
            requires_grad=False
        )

        self.mean = torch.nn.Parameter(
            m,
            requires_grad=False
        )

        self.std = torch.nn.Parameter(
            s,
            requires_grad=False
        )

    def forward(self, x):

        return x

def metadata(path, version, m, s):

    model = Metadata(version, m, s)

    traced = torch.jit.trace(
        model,
        torch.zeros(1, 4)
    )

    traced.save(
        str(path / "state_normalization.pt")
    )

version = torch.tensor(
    [1], dtype=torch.int64
)

wrong_mean = mean.clone()
wrong_mean[0] += 0.125

wrong_std = std.clone()
wrong_std[0] *= 1.01

cases = {
    "missing": None,

    "wrong_mean":
        (version, wrong_mean, std),

    "wrong_std":
        (version, mean, wrong_std),

    "wrong_version":
        (torch.tensor([2]), mean, std),

    "wrong_dtype":
        (version, mean.float(), std),

    "wrong_dimension":
        (version, mean[:3], std[:3])
}

results = []

def reject(label, function, system, target, expected):

    before = inventory(target)

    code = function(
        system,
        patharg(target)
    )

    assert code != 0, (
        f"{label}: unexpected success"
    )

    assert inventory(target) == before

    assert torch.equal(
        prediction(system),
        expected
    ), f"{label}: policy prediction changed"

    results.append({
        "test": label,
        "return_code": code,
        "checkpoint_preserved": True,
        "prediction_preserved": True
    })

    print(
        label,
        "REJECTED",
        "RETURN_CODE=", code,
        "CHECKPOINT_PRESERVED=YES",
        "PREDICTION_PRESERVED=YES",
        flush=True
    )

for label, fixture in cases.items():

    target = work / label

    shutil.copytree(
        checkpoint, target
    )

    # Use different valid policy weights so an
    # accidental load is detectable by prediction.
    shutil.copy2(
        native / "sac_checkpoint/policy/model.pt",
        target / "policy/model.pt"
    )

    if fixture is None:

        (target / "state_normalization.pt").unlink()

    else:

        metadata(target, *fixture)

    reject(
        label + "_load_checkpoint",
        load, name, target, baseline
    )

    reject(
        label + "_load_model",
        load_model, name, target, baseline
    )

    if fixture is not None:

        reject(
            label + "_save_checkpoint",
            save, name, target, baseline
        )

    shutil.rmtree(target)

raw_copy = work / "raw_copy"

shutil.copytree(
    raw_checkpoint, raw_copy
)

reject(
    "fixed_over_raw",
    save, name, raw_copy, baseline
)

normalized_copy = work / "normalized_copy"

shutil.copytree(
    checkpoint, normalized_copy
)

for label, function in (
    ("raw_load_fixed_checkpoint", load),
    ("raw_load_fixed_model", load_model),
    ("raw_over_fixed", save)
):

    reject(
        label, function,
        raw_name, normalized_copy,
        raw_baseline
    )

shutil.rmtree(raw_copy)
shutil.rmtree(normalized_copy)

assert len(results) == 21

print(
    "CHECKPOINT_REJECTION_TESTS=21",
    flush=True
)

# Verify the positive model-only loading path.
check(
    load_model(name, patharg(checkpoint)),
    "VALID_LOAD_MODEL"
)

assert torch.equal(
    prediction(name),
    baseline
)

# Restore the complete checkpoint because loadModel
# synchronizes target critics from online critics.
check(
    load(name, patharg(checkpoint)),
    "RESTORE_FULL_CHECKPOINT"
)

print("VALID_MODEL_LOAD=PASS", flush=True)

# --------------------------------------------------
# Raw replay insertion
# --------------------------------------------------

for i, layout in enumerate(("C", "F")):

    dtype = (
        torch.float32 if layout == "C"
        else torch.float64
    )

    device = (
        "cpu" if layout == "C"
        else "cuda"
    )

    code = -1 if dtype == torch.float32 else -2

    suffix = "_F" if layout == "F" else ""

    update = bind(
        prefix + "update_replay_buffer_multi" + suffix,
        [
            H,
            P, P, Z, S,
            P, Z, S,
            P, Z, S,
            P, Z, S,
            I, P
        ]
    )

    x = (
        old["s"][i] + 0.125 * (i + 1)
    ).to(device=device, dtype=dtype).contiguous()

    xp = (
        old["sp"][i] - 0.0625 * (i + 1)
    ).to(device=device, dtype=dtype).contiguous()

    a = torch.linspace(
        -0.75, 0.75, 12800,
        dtype=dtype,
        device=device
    ).reshape(-1, 1)

    r = torch.linspace(
        -1, 1, 12800,
        dtype=dtype,
        device=device
    )

    d = torch.zeros(
        12800,
        dtype=dtype,
        device=device
    )

    d[::17] = 1

    tensors = (x, xp, a, r, d)

    copies = [
        t.clone() for t in tensors
    ]

    torch.cuda.synchronize()

    check(
        update(
            name,
            P(x.data_ptr()),
            *desc(xp, layout),
            *desc(a, layout),
            *desc(r, layout),
            *desc(d, layout),
            code, None
        ),
        "REPLAY_INSERT_" + layout
    )

    torch.cuda.synchronize()

    assert all(
        torch.equal(t, before)
        for t, before in zip(tensors, copies)
    )

    # Actions are rescaled internally from [-1,1]
    # into the same normalized interval. Allow
    # rounding from the affine transformation.
    old["s"].append(x.float().cpu())
    old["sp"].append(xp.float().cpu())
    old["a"].append(a.float().cpu())
    old["r"].append(r.float().cpu())
    old["d"].append(d.float().cpu())

    print(
        "REPLAY_INSERT_" + layout,
        "PASS",
        "ENVIRONMENTS=12800",
        "INPUT_PRESERVED=YES",
        flush=True
    )

saved = work / "after_insertion"

check(
    save(name, patharg(saved)),
    "SAVE_AFTER_INSERTION"
)

assert (saved / "state_normalization.pt").is_file()

assert not (
    saved / "state_normalization.pt.tmp"
).exists()

replay_results = []

for key in ("s", "sp", "a", "r", "d"):

    actual = read_archive(
        saved / "replay_buffer" / f"{key}_data.pt"
    )

    expected = old[key]

    assert len(actual) == len(expected) == 47

    for j, (x, y) in enumerate(
        zip(actual, expected)
    ):

        assert x.shape == y.shape
        assert x.dtype == y.dtype
        assert torch.isfinite(x).all()

        error = (
            x.double() - y.double()
        ).abs().max().item()

        if key == "a" and j >= 45:

            assert error <= 2e-7

        else:

            assert torch.equal(x, y), (
                key, j, error
            )

        replay_results.append({
            "archive": key,
            "batch": j,
            "elements": x.numel(),
            "max_absolute_error": error
        })

    print(
        key,
        "BATCHES=47",
        "HISTORICAL_BATCHES_PRESERVED=45",
        "NEW_BATCHES_VERIFIED=2",
        flush=True
    )

assert len(replay_results) == 235

for key in ("s", "sp"):

    assert all(
        r["max_absolute_error"] == 0
        for r in replay_results
        if r["archive"] == key
    )

print("RAW_REPLAY_STORAGE=PASS_EXACT", flush=True)

meta = torch.jit.load(
    str(saved / "state_normalization.pt"),
    map_location="cpu"
).state_dict()

assert torch.equal(meta["version"], version)
assert torch.equal(meta["mean"], mean)
assert torch.equal(meta["std"], std)

print("SAVED_METADATA=PASS_EXACT", flush=True)

summary = {
    "mode": mode,
    "checkpoint_rejections": results,
    "replay_comparisons": replay_results,
    "checkpoint_rejection_count": len(results),
    "replay_comparison_count": len(replay_results),
    "new_transitions": 25600,
    "raw_state_storage": "PASS_EXACT",
    "status": "PASS"
}

(work / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print("PROTECTION_ARM=PASS", flush=True)
