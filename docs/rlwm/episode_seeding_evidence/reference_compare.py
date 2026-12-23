import csv
import json
import math
import sys
from pathlib import Path

import torch

torch.set_num_threads(1)

root = Path(sys.argv[1])
output = Path(sys.argv[2])

print("PYTORCH_VERSION=" + torch.__version__)
print("ANALYSIS_DEVICE=CPU")

pairs = [
    ("A", "B"),
    ("A", "C"),
    ("D", "E"),
    ("D", "F")
]

rows = []

def require(condition, message):
    if not condition:
        raise AssertionError(message)

def load(path):
    return torch.jit.load(
        str(path), map_location="cpu"
    )

def inventory(path):
    return sorted(
        str(p.relative_to(path))
        for p in path.rglob("*")
        if p.is_file()
    )

def compare_tensor(x, y, label):
    require(
        x.shape == y.shape,
        label + ": shape mismatch"
    )

    require(
        x.dtype == y.dtype,
        label + ": dtype mismatch"
    )

    if x.is_floating_point() or x.is_complex():
        require(
            torch.isfinite(x).all().item(),
            label + ": reference nonfinite"
        )

        require(
            torch.isfinite(y).all().item(),
            label + ": candidate nonfinite"
        )

    require(
        torch.equal(x, y),
        label + ": numerical mismatch"
    )

    return x.numel()

def compare_state_dict(x, y, label):
    sx = x.state_dict()
    sy = y.state_dict()

    require(
        set(sx) == set(sy),
        label + ": tensor keys mismatch"
    )

    require(
        len(sx) > 0,
        label + ": empty tensor archive"
    )

    elements = 0

    for key in sx:
        elements += compare_tensor(
            sx[key], sy[key],
            label + "/" + key
        )

    return len(sx), elements

def optimizer_data(module):
    groups = dict(
        module.param_groups.named_children()
    )

    require(
        len(groups) == 1,
        "Expected one Adam parameter group"
    )

    group = groups["param_groups/0"]
    options = group.options

    settings = {
        key: options._c.getattr(key)
        for key in (
            "lr",
            "eps",
            "weight_decay",
            "betas",
            "amsgrad"
        )
    }

    states = dict(
        module.state.named_children()
    )

    require(
        len(states) > 0,
        "Empty Adam state"
    )

    ordered = []
    identifiers = []

    for i in range(len(states)):
        uid = str(
            group._c.getattr(f"params/{i}")
        )

        require(
            uid in states,
            "Missing optimizer parameter state"
        )

        identifiers.append(uid)
        state = states[uid]

        ordered.append({
            "step": int(
                state._c.getattr("step")
            ),
            "exp_avg":
                state._c.getattr("exp_avg"),
            "exp_avg_sq":
                state._c.getattr("exp_avg_sq")
        })

    require(
        len(set(identifiers)) == len(states),
        "Optimizer parameter mapping mismatch"
    )

    require(
        not bool(settings["amsgrad"]),
        "Unexpected AMSGrad configuration"
    )

    return settings, ordered

def compare_optimizer(x, y, label):
    sx, px = optimizer_data(x)
    sy, py = optimizer_data(y)

    require(
        sx == sy,
        label + ": Adam settings mismatch"
    )

    require(
        len(px) == len(py),
        label + ": parameter count mismatch"
    )

    elements = 0

    for i, (a, b) in enumerate(zip(px, py)):
        require(
            a["step"] == b["step"],
            label + ": Adam step mismatch"
        )

        for key in ("exp_avg", "exp_avg_sq"):
            elements += compare_tensor(
                a[key], b[key],
                f"{label}/parameter_{i}/{key}"
            )

    return 2 * len(px), elements

def compare_scalar_archive(x, y, label):
    require(
        not x.state_dict()
        and not y.state_dict(),
        label + ": unexpected tensors"
    )

    dx = x._c.dump_to_str(
        True, False, False
    )

    dy = y._c.dump_to_str(
        True, False, False
    )

    require(
        dx == dy,
        label + ": serialized scalar mismatch"
    )

    return 0, 0

for ref, candidate in pairs:
    print()
    print("=" * 60)
    print(f"COMPARISON={ref}:{candidate}")

    r = root / ref / "after_update"
    c = root / candidate / "after_update"

    files = inventory(r)

    require(
        len(files) == 24,
        "Unexpected reference inventory"
    )

    require(
        files == inventory(c),
        "Checkpoint inventory mismatch"
    )

    for relative in files:
        label = f"{ref}:{candidate}/{relative}"

        x = load(r / relative)
        y = load(c / relative)

        if relative.endswith("/optimizer.pt"):
            category = "optimizer"

            tensors, elements = compare_optimizer(
                x, y, label
            )

        elif relative.endswith("/lr.pt"):
            category = "scheduler"

            tensors, elements = compare_scalar_archive(
                x, y, label
            )

        elif (
            relative == "state.pt"
            or relative.endswith("/state.pt")
        ):
            category = "counter"

            tensors, elements = compare_scalar_archive(
                x, y, label
            )

        else:
            category = (
                "replay"
                if relative.startswith("replay_buffer/")
                else "model"
            )

            tensors, elements = compare_state_dict(
                x, y, label
            )

        rows.append({
            "reference": ref,
            "candidate": candidate,
            "archive": relative,
            "category": category,
            "tensors": tensors,
            "elements": elements,
            "status": "EXACT"
        })

        print(
            f"{relative:<36}"
            f" tensors={tensors:<5}"
            f" elements={elements:<10}"
            " EXACT"
        )

        del x, y

    print(f"{ref}:{candidate} ARCHIVES=24/24 EXACT")

require(
    len(rows) == 96,
    "Unexpected comparison count"
)

categories = {}

for row in rows:
    key = row["category"]
    categories[key] = categories.get(key, 0) + 1

expected = {
    "model": 24,
    "optimizer": 16,
    "replay": 20,
    "scheduler": 12,
    "counter": 24
}

require(
    categories == expected,
    "Unexpected category counts"
)

with (output / "checkpoint_comparison.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)

summary = {
    "comparisons": len(rows),
    "exact": len(rows),
    "categories": categories,
    "tensor_comparisons": sum(
        r["tensors"] for r in rows
    ),
    "element_comparisons": sum(
        r["elements"] for r in rows
    ),
    "status": "PASS"
}

(output / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print()
print("===== FINAL NUMERICAL SUMMARY =====")
print(json.dumps(summary, indent=2))
print("DISABLED_CHECKPOINT_EQUIVALENCE=PASS")
