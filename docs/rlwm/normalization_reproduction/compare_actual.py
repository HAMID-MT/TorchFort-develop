import ast
import csv
import json
import math
import sys
from pathlib import Path

import torch

torch.set_num_threads(1)

o = Path(sys.argv[1])
d = Path(sys.argv[2])
a = Path(sys.argv[3])

source = (a / "reference_comparator.py").read_text()

start = source.index("def require(")
end = source.index("\nfor ref, candidate in pairs:")

ns = {
    "torch": torch,
    "math": math,
    "Path": Path
}

exec(
    compile(
        source[start:end],
        "reference_comparator.py",
        "exec"
    ),
    ns
)

load = ns["load"]
inventory = ns["inventory"]
optimizer_data = ns["optimizer_data"]
compare_state_dict = ns["compare_state_dict"]
compare_optimizer = ns["compare_optimizer"]
compare_scalar_archive = ns["compare_scalar_archive"]

settings = {}

for line in (
    a / "normalization_parameters.yaml"
).read_text().splitlines():

    if ":" in line:
        key, value = line.split(":", 1)
        settings[key.strip()] = value.strip()

assert settings["state_normalization"] == "fixed"

mean64 = torch.tensor(
    ast.literal_eval(settings["state_mean"]),
    dtype=torch.float64
)

std64 = torch.tensor(
    ast.literal_eval(settings["state_std"]),
    dtype=torch.float64
)

assert mean64.shape == std64.shape == (4,)
assert torch.isfinite(mean64).all()
assert torch.isfinite(std64).all()
assert (std64 > 0).all()

mean32 = mean64.float()
std32 = std64.float()

state_archives = {
    "replay_buffer/s_data.pt",
    "replay_buffer/sp_data.pt"
}

rows = []
replay_rows = []
metadata_rows = []
isolation_rows = []

print("PYTORCH_VERSION=" + torch.__version__)
print("ANALYSIS_DEVICE=CPU")

def tensor_metrics(x, y):

    assert x.shape == y.shape
    assert x.dtype == y.dtype
    assert torch.isfinite(x).all()
    assert torch.isfinite(y).all()

    delta = x.double() - y.double()

    return {
        "elements": x.numel(),
        "different_elements": int(
            torch.count_nonzero(delta).item()
        ),
        "max_absolute_error": (
            delta.abs().max().item()
            if delta.numel() else 0.0
        ),
        "error_l2_squared":
            delta.square().sum().item(),
        "reference_l2_squared":
            y.double().square().sum().item()
    }

def collect_metrics(pairs):

    results = [
        tensor_metrics(x, y)
        for x, y in pairs
    ]

    error = sum(
        r["error_l2_squared"]
        for r in results
    )

    reference = sum(
        r["reference_l2_squared"]
        for r in results
    )

    return {
        "tensors": len(results),
        "elements": sum(
            r["elements"] for r in results
        ),
        "different_elements": sum(
            r["different_elements"]
            for r in results
        ),
        "max_absolute_error": max(
            (r["max_absolute_error"]
             for r in results),
            default=0.0
        ),
        "relative_l2_error":
            math.sqrt(error)
            / max(math.sqrt(reference), 1e-30)
    }

def archive_metrics(x, y, relative):

    if relative.endswith("/optimizer.pt"):

        sx, px = optimizer_data(x)
        sy, py = optimizer_data(y)

        assert sx == sy
        assert len(px) == len(py)

        pairs = []

        for u, v in zip(px, py):

            assert u["step"] == v["step"]

            for key in ("exp_avg", "exp_avg_sq"):
                pairs.append((u[key], v[key]))

        category = "optimizer"

    elif (
        relative.endswith("/lr.pt")
        or relative.endswith("/state.pt")
        or relative == "state.pt"
    ):

        compare_scalar_archive(x, y, relative)

        pairs = []

        category = (
            "scheduler"
            if relative.endswith("/lr.pt")
            else "counter"
        )

    else:

        sx = x.state_dict()
        sy = y.state_dict()

        assert set(sx) == set(sy)
        assert len(sx) > 0

        pairs = [
            (sx[key], sy[key])
            for key in sx
        ]

        category = (
            "replay"
            if relative.startswith("replay_buffer/")
            else "model"
        )

    metrics = collect_metrics(pairs)

    metrics["category"] = category

    metrics["status"] = (
        "EXACT"
        if metrics["different_elements"] == 0
        else "DIFFERENT"
    )

    return metrics

for mode, historical in [
    ("SINGLE", "B"),
    ("ANTI2", "E")
]:

    native = o / f"N_{mode}"
    reference = o / f"R_{mode}"

    n = native / "after_update"
    r = reference / "after_update"

    print()
    print("=" * 65)
    print("SAMPLING_MODE=" + mode)

    nl = json.loads(
        (native / "losses.json").read_text()
    )

    rl = json.loads(
        (reference / "losses.json").read_text()
    )

    for key in (
        "policy_loss",
        "critic_loss",
        "seed",
        "updates"
    ):
        assert nl[key] == rl[key]

    assert nl["seed"] == 314159
    assert nl["updates"] == 1

    print("LOSS_EQUIVALENCE=EXACT")

    files = inventory(r)

    assert len(files) == 24
    assert len(inventory(n)) == 25

    assert set(inventory(n)) - set(files) == {
        "state_normalization.pt"
    }

    assert set(files).issubset(inventory(n))

    print()
    print("===== NETWORK AND TRAINING STATE =====")

    for relative in files:

        if relative in state_archives:
            continue

        x = load(n / relative)
        y = load(r / relative)

        result = archive_metrics(
            x, y, relative
        )

        rows.append({
            "sampling": mode,
            "archive": relative,
            **result
        })

        print(
            f"{relative:<36}"
            f" {result['status']:<10}"
            f" max_abs={result['max_absolute_error']:.9e}"
            f" rel_l2={result['relative_l2_error']:.9e}"
            f" different={result['different_elements']}"
        )

        del x, y

    print()
    print("===== COMPLETE REPLAY PRESERVATION =====")

    for prefix, arm in [
        ("N", native),
        ("R", reference)
    ]:

        for relative in files:

            if not relative.startswith("replay_buffer/"):
                continue

            before = load(
                arm / "sac_checkpoint" / relative
            )

            after = load(
                arm / "after_update" / relative
            )

            tensors, elements = compare_state_dict(
                before,
                after,
                f"{prefix}_{mode}/{relative}"
            )

            replay_rows.append({
                "sampling": mode,
                "arm": prefix,
                "archive": relative,
                "comparison": "before_vs_after",
                "tensors": tensors,
                "elements": elements,
                "status": "EXACT"
            })

            print(
                f"{prefix}_{mode:<8}"
                f" {relative:<32}"
                f" tensors={tensors}"
                f" elements={elements}"
                " EXACT"
            )

    print()
    print("===== RAW STATE PROVENANCE =====")

    for relative in sorted(state_archives):

        raw = load(
            n / relative
        )

        original = load(
            d / historical / "sac_checkpoint" / relative
        )

        tensors, elements = compare_state_dict(
            raw,
            original,
            f"{mode}/{relative}/historical_raw"
        )

        replay_rows.append({
            "sampling": mode,
            "arm": "N",
            "archive": relative,
            "comparison": "historical_raw",
            "tensors": tensors,
            "elements": elements,
            "status": "EXACT"
        })

        print(
            relative,
            "HISTORICAL_RAW_STATE=EXACT"
        )

        print()
        print("===== INDEPENDENT STATE TRANSFORMATION =====")

        x = raw.state_dict()
        y = load(r / relative).state_dict()

        assert set(x) == set(y)
        assert len(x) == 45

        transformed = []

        for key in x:

            assert x[key].shape == (12800, 4)
            assert x[key].dtype == torch.float32

            z = (x[key] - mean32) / std32

            transformed.append(
                (z, y[key])
            )

        result = collect_metrics(transformed)

        status = (
            "EXACT"
            if result["different_elements"] == 0
            else "DIFFERENT"
        )

        rows.append({
            "sampling": mode,
            "archive": relative,
            **result,
            "category": "standardized_state",
            "status": status
        })

        print(
            relative,
            "STANDARDIZED_COMPARISON=" + status,
            "MAX_ABS=" +
                str(result["max_absolute_error"]),
            "REL_L2=" +
                str(result["relative_l2_error"])
        )

    print()
    print("===== NORMALIZATION METADATA =====")

    expected = {
        "version": torch.tensor(
            [1], dtype=torch.int64
        ),
        "mean": mean64,
        "std": std64
    }

    for stage in (
        "sac_checkpoint",
        "after_update"
    ):

        sd = load(
            native / stage / "state_normalization.pt"
        ).state_dict()

        assert set(sd) == set(expected)

        for key, target in expected.items():

            assert sd[key].dtype == target.dtype
            assert sd[key].shape == target.shape
            assert torch.equal(sd[key], target)

        metadata_rows.append({
            "sampling": mode,
            "stage": stage,
            "status": "EXACT"
        })

        print(
            f"N_{mode}",
            stage,
            "METADATA=EXACT"
        )

        assert not (
            reference / stage / "state_normalization.pt"
        ).exists()

    assert not (
        n / "state_normalization.pt.tmp"
    ).exists()

print()
print("===== ACTOR SAMPLING ISOLATION =====")

for prefix in ("N", "R"):

    single = o / f"{prefix}_SINGLE/after_update"
    anti2 = o / f"{prefix}_ANTI2/after_update"

    files = inventory(single)

    assert files == inventory(anti2)

    for relative in files:

        if relative == "state_normalization.pt":

            compare_state_dict(
                load(single / relative),
                load(anti2 / relative),
                relative
            )

            continue

        result = archive_metrics(
            load(single / relative),
            load(anti2 / relative),
            relative
        )

        intended = relative in {
            "policy/model.pt",
            "policy/optimizer.pt"
        }

        status = (
            "INTENDED_DIFFERENCE"
            if intended
            and result["different_elements"] > 0
            else result["status"]
        )

        isolation_rows.append({
            "implementation": prefix,
            "archive": relative,
            "intended_difference": intended,
            **result,
            "status": status
        })

        print(
            f"{prefix} {relative:<34}"
            f" {status}"
            f" max_abs={result['max_absolute_error']:.9e}"
        )

assert len(rows) == 48
assert len(replay_rows) == 24
assert len(metadata_rows) == 4
assert len(isolation_rows) == 48

categories = {}

for row in rows:
    key = row["category"]
    categories[key] = categories.get(key, 0) + 1

assert categories == {
    "model": 12,
    "optimizer": 8,
    "scheduler": 6,
    "counter": 12,
    "replay": 6,
    "standardized_state": 4
}

def write_csv(name, data):

    with (a / name).open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(data[0])
        )

        writer.writeheader()
        writer.writerows(data)

write_csv(
    "checkpoint_comparison.csv", rows
)

write_csv(
    "replay_preservation.csv", replay_rows
)

write_csv(
    "metadata_validation.csv", metadata_rows
)

write_csv(
    "sampling_isolation.csv", isolation_rows
)

unexpected_isolation = [
    row for row in isolation_rows
    if not row["intended_difference"]
    and row["status"] != "EXACT"
]

intended_differences = sum(
    row["status"] == "INTENDED_DIFFERENCE"
    for row in isolation_rows
)

exact = sum(
    row["status"] == "EXACT"
    for row in rows
)

passed = (
    exact == 48
    and not unexpected_isolation
    and intended_differences == 4
)

summary = {
    "archive_comparisons": len(rows),
    "exact_archive_comparisons": exact,
    "categories": categories,
    "tensor_comparisons": sum(
        row["tensors"] for row in rows
    ),
    "element_comparisons": sum(
        row["elements"] for row in rows
    ),
    "different_elements": sum(
        row["different_elements"]
        for row in rows
    ),
    "max_absolute_error": max(
        row["max_absolute_error"]
        for row in rows
    ),
    "max_relative_l2_error": max(
        row["relative_l2_error"]
        for row in rows
    ),
    "replay_preservation_checks": len(replay_rows),
    "metadata_checks": len(metadata_rows),
    "sampling_isolation_checks": len(isolation_rows),
    "intended_sampling_differences":
        intended_differences,
    "unexpected_sampling_differences":
        len(unexpected_isolation),
    "status": (
        "PASS_EXACT"
        if passed
        else "REVIEW_REQUIRED"
    )
}

(a / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print()
print("===== FINAL NUMERICAL SUMMARY =====")
print(json.dumps(summary, indent=2))

print(
    "ACTUAL_NORMALIZATION_VALIDATION="
    + summary["status"]
)
