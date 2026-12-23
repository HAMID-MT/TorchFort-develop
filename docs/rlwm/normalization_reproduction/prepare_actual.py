import ast
import hashlib
import json
import sys
from pathlib import Path

import torch

torch.set_num_threads(1)

o = Path(sys.argv[1])
d = Path(sys.argv[2])

settings = {}

for line in (
    o / "normalization_parameters.yaml"
).read_text().splitlines():

    if ":" not in line:
        continue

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

print("PYTORCH_VERSION=" + torch.__version__)
print("MEAN_FP64=", mean64.tolist())
print("STD_FP64=", std64.tolist())
print("MEAN_FP32=", mean32.tolist())
print("STD_FP32=", std32.tolist())

def digest(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def inventory(path):
    return sorted(
        p.relative_to(path)
        for p in path.rglob("*")
        if p.is_file()
    )

def load(path):
    return torch.jit.load(
        str(path), map_location="cpu"
    )

class NormalizationMetadata(torch.nn.Module):
    def __init__(self):
        super().__init__()

        for name, value in {
            "version": torch.tensor(
                [1], dtype=torch.int64
            ),
            "mean": mean64,
            "std": std64
        }.items():

            self.register_parameter(
                name,
                torch.nn.Parameter(
                    value.clone(),
                    requires_grad=False
                )
            )

    def forward(self, x):
        return (x - self.mean) / self.std

metadata = torch.jit.trace(
    NormalizationMetadata(),
    torch.zeros((1, 4), dtype=torch.float64)
)

state_archives = {
    Path("replay_buffer/s_data.pt"),
    Path("replay_buffer/sp_data.pt")
}

statistics = []

for arm, ref, mode in [
    ("N_SINGLE", "B", "single"),
    ("R_SINGLE", "B", "single"),
    ("N_ANTI2", "E", "anti2"),
    ("R_ANTI2", "E", "anti2")
]:
    print()
    print("=" * 60)
    print("ARM=", arm)

    work = o / arm
    checkpoint = work / "sac_checkpoint"
    original = d / ref / "sac_checkpoint"

    files = inventory(original)

    assert len(files) == 24
    assert inventory(checkpoint) == files

    for relative in files:
        assert digest(
            original / relative
        ) == digest(
            checkpoint / relative
        )

    print("ORIGINAL_CHECKPOINT=24/24 EXACT")

    yaml = work / "sac.yaml"
    text = yaml.read_text()

    anchor = f"    actor_sampling_mode: {mode}\n"

    assert text.count(anchor) == 1
    assert "state_normalization:" not in text

    if arm.startswith("N_"):

        extra = (
            "    state_normalization: fixed\n"
            f"    state_mean: {settings['state_mean']}\n"
            f"    state_std: {settings['state_std']}\n"
        )

        yaml.write_text(
            text.replace(
                anchor,
                anchor + extra,
                1
            )
        )

        path = checkpoint / "state_normalization.pt"

        assert not path.exists()

        metadata.save(str(path))

        sd = load(path).state_dict()

        assert set(sd) == {
            "version", "mean", "std"
        }

        assert torch.equal(
            sd["version"],
            torch.tensor([1], dtype=torch.int64)
        )

        assert sd["mean"].dtype == torch.float64
        assert sd["std"].dtype == torch.float64

        assert torch.equal(sd["mean"], mean64)
        assert torch.equal(sd["std"], std64)

        assert len(inventory(checkpoint)) == 25

        for relative in files:
            assert digest(
                original / relative
            ) == digest(
                checkpoint / relative
            )

        print("RAW_REPLAY_PRESERVED=PASS")
        print("ACTUAL_METADATA=PASS")

    else:

        for relative in sorted(state_archives):

            path = checkpoint / relative

            module = load(path)
            sd = module.state_dict()

            assert len(sd) == 45

            keys = sorted(sd, key=int)

            assert keys == [
                str(i) for i in range(45)
            ]

            expected = {}

            with torch.no_grad():

                for key in keys:

                    x = sd[key]

                    assert x.shape == (12800, 4)
                    assert x.dtype == torch.float32
                    assert torch.isfinite(x).all()

                    # Match the FP32 arithmetic contract.
                    # Independent external implementation.
                    z = (x - mean32) / std32

                    assert torch.isfinite(z).all()

                    expected[key] = z.clone()

                    x.copy_(z)

            temporary = path.with_suffix(".pt.tmp")

            module.save(str(temporary))

            saved = load(temporary).state_dict()

            assert set(saved) == set(expected)

            for key in keys:

                assert saved[key].dtype == torch.float32

                assert torch.equal(
                    saved[key], expected[key]
                )

            temporary.replace(path)

            z = torch.stack(
                [saved[k] for k in keys]
            ).reshape(-1, 4).double()

            row = {
                "arm": arm,
                "archive": str(relative),
                "shape": [45, 12800, 4],
                "elements": z.numel(),
                "mean": z.mean(0).tolist(),
                "std": z.std(
                    0, unbiased=False
                ).tolist(),
                "min": z.min(0).values.tolist(),
                "max": z.max(0).values.tolist()
            }

            statistics.append(row)

            print(json.dumps(row, indent=2))

            print(
                relative,
                "EXTERNAL_STANDARDIZATION=PASS"
            )

        assert len(inventory(checkpoint)) == 24

        assert not (
            checkpoint / "state_normalization.pt"
        ).exists()

        for relative in files:

            if relative in state_archives:

                assert digest(
                    original / relative
                ) != digest(
                    checkpoint / relative
                )

            else:

                assert digest(
                    original / relative
                ) == digest(
                    checkpoint / relative
                )

        print("UNCHANGED_ARCHIVES=22/22 EXACT")
        print("STANDARDIZED_ARCHIVES=2/2 PASS")

# Verify that actor sampling is the only YAML
# difference within each normalization strategy.

for prefix in ("N", "R"):

    single = (
        o / f"{prefix}_SINGLE/sac.yaml"
    ).read_text()

    anti2 = (
        o / f"{prefix}_ANTI2/sac.yaml"
    ).read_text()

    assert single.replace(
        "actor_sampling_mode: single",
        "actor_sampling_mode: anti2",
        1
    ) == anti2

# Verify identical normalized observations
# for SINGLE and ANTI2 reference arms.

for relative in state_archives:

    x = load(
        o / "R_SINGLE/sac_checkpoint" / relative
    ).state_dict()

    y = load(
        o / "R_ANTI2/sac_checkpoint" / relative
    ).state_dict()

    assert set(x) == set(y)

    for key in x:
        assert torch.equal(x[key], y[key])

print()
print("SAMPLING_MODE_ISOLATION=PASS")
print("REFERENCE_OBSERVATION_IDENTITY=PASS")

(o / "standardization_statistics.json").write_text(
    json.dumps(statistics, indent=2) + "\n"
)

print("ACTUAL_NORMALIZATION_FIXTURES=PASS")
