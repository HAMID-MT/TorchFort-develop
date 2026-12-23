from pathlib import Path
import json
import sys
import torch

torch.set_num_threads(1)

old, new, out = map(Path, sys.argv[1:])

print("PYTORCH_VERSION=", torch.__version__)

def load(path):
    return torch.jit.load(str(path), map_location="cpu")

def tensors(path):
    return load(path).state_dict()

def replay(path):
    data = tensors(path)
    values = list(data.values())
    assert values, path

    if len(values) == 1:
        x = values[0]
        if x.ndim >= 2 and x.shape[1] == 12800:
            return x

    assert all(v.shape[0] == 12800 for v in values), (
        path, [(k, tuple(v.shape)) for k,v in data.items()]
    )

    if all(k.isdigit() for k in data):
        values = [data[k] for k in sorted(data,key=int)]

    return torch.stack(values)

# Reuse the previously validated TorchFort optimizer reader.
ref = (out/"reference_compare.py").read_text()
marker = "for ref, candidate in pairs:"
assert marker in ref

namespace = {"__name__": "reference_helpers"}
saved_argv = sys.argv[:]
sys.argv = ["reference_compare.py", str(new), str(out)]

exec(ref.split(marker,1)[0], namespace)

sys.argv = saved_argv

optimizer_data = namespace["optimizer_data"]

def optimizer_steps(path):
    # Read serialized Adam state directly, preserving parameter order.
    module = load(path)
    result = []

    for name, tensor in module.named_buffers():
        if name.split(".")[-1] == "step":
            result.append(int(tensor.item()))

    if not result:
        for name, tensor in module.state_dict().items():
            if name.split(".")[-1] == "step":
                result.append(int(tensor.item()))

    if not result:
        for name, child in module.named_modules():
            if hasattr(child, "step"):
                value = child.step
                if isinstance(value, torch.Tensor):
                    value = value.item()
                if isinstance(value, (int,float)):
                    result.append(int(value))

    assert result, f"Optimizer step layout needs inspection: {path}"
    return result

arms = (
    "A_RAW_SINGLE",
    "B_NORM_SINGLE",
    "C_RAW_ANTI2",
    "D_NORM_ANTI2",
)

records = []

for arm in arms:
    print("\n==========", arm, "==========")

    a = old/arm/"runtime/input/sac_checkpoint"
    b = new/arm/"runtime/input/sac_checkpoint"

    record = {"arm": arm, "replay": {}, "optimizers": {}}

    n1 = n2 = None

    for name in ("s_data", "sp_data", "a_data", "r_data", "d_data"):
        x = replay(a/"replay_buffer"/f"{name}.pt")
        y = replay(b/"replay_buffer"/f"{name}.pt")

        assert x.shape[0] == 45
        assert x.shape[1] == y.shape[1] == 12800
        assert x.shape[1:] == y.shape[1:]
        assert x.dtype == y.dtype
        assert 45 < y.shape[0] <= 100
        assert torch.isfinite(y).all()

        assert torch.equal(x, y[:len(x)]), (arm,name)

        if n1 is None:
            n1, n2 = len(x), len(y)

        assert (len(x),len(y)) == (n1,n2)

        print(name, tuple(x.shape), "->", tuple(y.shape),
              "PREFIX_EXACT=PASS")

        record["replay"][name] = {
            "old_shape": list(x.shape),
            "new_shape": list(y.shape),
            "prefix_exact": True,
        }

        if name == "d_data":
            d = y.reshape(n2,12800,-1)
            assert torch.all((d == 0) | (d == 1))

            terminal = d.sum(dim=(1,2))
            indices = torch.where(terminal > 0)[0].tolist()

            assert indices == [44,n2-1], indices
            assert terminal[44].item() == 12800
            assert terminal[-1].item() == 12800

            record["terminal_batches"] = indices
            print("TERMINAL_BATCHES=", indices)

        if name == "r_data":
            rewards = y[45:].double()
            record["episode2_reward_mean"] = rewards.mean().item()
            record["episode2_reward_std"] = rewards.std(
                unbiased=False).item()

        del x,y

    record["old_batches"] = n1
    record["new_batches"] = n2
    record["new_agent_transitions"] = (n2-n1)*12800

    print("REPLAY_CONTINUATION=PASS")
    print("TOTAL_AGENT_TRANSITIONS=", n2*12800)

    for name in ("policy","critic_0","critic_1","alpha"):
        x = optimizer_steps(a/name/"optimizer.pt")
        y = optimizer_steps(b/name/"optimizer.pt")

        assert len(x) == len(y)
        assert all(v > u for u,v in zip(x,y))

        increments = sorted(set(v-u for u,v in zip(x,y)))
        assert len(increments) == 1

        record["optimizers"][name] = {
            "before": sorted(set(x)),
            "after": sorted(set(y)),
            "increment": increments[0],
        }

        print(name, "ADAM_STEPS=", sorted(set(x)),
              "->", sorted(set(y)), "DELTA=", increments)

    increments = {
        v["increment"] for v in record["optimizers"].values()
    }
    assert len(increments) == 1

    for name in (
        "policy","critic_0","critic_1",
        "critic_target_0","critic_target_1","alpha"
    ):
        x = tensors(a/name/"model.pt")
        y = tensors(b/name/"model.pt")

        assert x.keys() == y.keys()
        assert all(torch.isfinite(v).all() for v in y.values())

        changed = sum(
            not torch.equal(x[k],y[k]) for k in x
        )
        assert changed > 0, (arm,name)

        print(name, "CHANGED_TENSORS=", changed)

    ma = a/"state_normalization.pt"
    mb = b/"state_normalization.pt"

    if "NORM" in arm:
        assert ma.read_bytes() == mb.read_bytes()
    else:
        assert not ma.exists() and not mb.exists()

    print("NORMALIZATION_METADATA=PASS")
    print("EPISODE2_REWARD_MEAN=",record["episode2_reward_mean"])

    records.append(record)

(out/"summary.json").write_text(
    json.dumps(records,indent=2)+"\n"
)

print("\nFOUR_ARM_NUMERICAL_CONTINUATION=PASS")
