import csv
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])

rows = []

def compare(label, key, x, y):

    assert x.shape == y.shape
    assert np.isfinite(x).all()
    assert np.isfinite(y).all()

    delta = (
        x.astype(np.float64)
        - y.astype(np.float64)
    )

    row = {
        "comparison": label,
        "operation": key,
        "elements": x.size,
        "different_elements": int(
            np.count_nonzero(delta)
        ),
        "max_absolute_error": float(
            np.max(np.abs(delta))
        ),
        "relative_l2_error": float(
            np.linalg.norm(delta)
            / max(
                np.linalg.norm(
                    y.astype(np.float64)
                ),
                1e-30
            )
        )
    }

    row["status"] = (
        "EXACT"
        if row["different_elements"] == 0
        else "DIFFERENT"
    )

    rows.append(row)

    print(
        label, key,
        row["status"],
        "MAX_ABS=", row["max_absolute_error"],
        "REL_L2=", row["relative_l2_error"]
    )

for mode in ("SINGLE", "ANTI2"):

    with np.load(
        root / f"N_{mode}_outputs.npz"
    ) as n, np.load(
        root / f"R_{mode}_outputs.npz"
    ) as r:

        assert set(n.files) == set(r.files)
        assert len(n.files) == 32

        for key in sorted(n.files):

            compare(
                f"NATIVE_REFERENCE_{mode}",
                key,
                n[key], r[key]
            )

for arm in (
    "N_SINGLE", "R_SINGLE",
    "N_ANTI2", "R_ANTI2"
):

    with np.load(
        root / f"{arm}_outputs.npz"
    ) as data:

        for key in sorted(data.files):

            operation, layout, dtype, device, rng = (
                key.rsplit("_", 4)
            )

            if (
                layout == "C"
                and dtype == "float32"
                and device == "cpu"
            ):
                continue

            baseline = (
                f"{operation}_C_float32_cpu_{rng}"
            )

            compare(
                f"ABI_EQUIVALENCE_{arm}",
                key,
                data[key],
                data[baseline]
            )

assert len(rows) == 176

with (root / "runtime_comparison.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)

exact = sum(
    r["status"] == "EXACT"
    for r in rows
)

summary = {
    "runtime_calls": 128,
    "comparisons": len(rows),
    "exact_comparisons": exact,
    "elements_compared": sum(
        r["elements"] for r in rows
    ),
    "different_elements": sum(
        r["different_elements"] for r in rows
    ),
    "max_absolute_error": max(
        r["max_absolute_error"] for r in rows
    ),
    "max_relative_l2_error": max(
        r["relative_l2_error"] for r in rows
    ),
    "status": (
        "PASS_EXACT"
        if exact == len(rows)
        else "REVIEW_REQUIRED"
    )
}

(root / "runtime_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print(json.dumps(summary, indent=2))

print(
    "RUNTIME_NUMERICAL_VALIDATION="
    + summary["status"]
)
