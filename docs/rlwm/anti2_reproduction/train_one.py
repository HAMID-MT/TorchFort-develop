import ctypes as ct
import sys,json,math
from pathlib import Path

libpath=Path(sys.argv[1])
work=Path(sys.argv[2])

lib=ct.CDLL(str(libpath),mode=ct.RTLD_LOCAL)

name=b"anti2validation"

S=ct.c_char_p
I=ct.c_int
F=ct.c_float
FP=ct.POINTER(F)

def bind(symbol,args):
    fn=getattr(lib,symbol)
    fn.argtypes=args
    fn.restype=I
    return fn

def check(label,code):
    print(label,code,flush=True)
    if code!=0:
        raise RuntimeError(f"{label}: {code}")

seed=bind("torchfort_set_manual_seed",[I])
cuda_seed=bind("torchfort_set_cuda_manual_seed",[I])

prefix="torchfort_rl_off_policy_"

create=bind(prefix+"create_system",[S,S,I,I])
load=bind(prefix+"load_checkpoint",[S,S])
save=bind(prefix+"save_checkpoint",[S,S])
train=bind(prefix+"train_step",[S,FP,FP,ct.c_void_p])

def set_seed():
    check("CPU_SEED",seed(314159))
    check("CUDA_SEED",cuda_seed(314159))

set_seed()

check("CREATE",create(
    name,str(work/"sac.yaml").encode(),0,0))

check("LOAD",load(
    name,str(work/"sac_checkpoint").encode()))

set_seed()

ploss=F(float("nan"))
qloss=F(float("nan"))

check("TRAIN",train(
    name,ct.byref(ploss),ct.byref(qloss),None))

assert math.isfinite(ploss.value)
assert math.isfinite(qloss.value)

out=work/"after_update"
assert not out.exists()

check("SAVE",save(name,str(out).encode()))

assert (out/"policy/model.pt").is_file()
assert (out/"critic_0/model.pt").is_file()
assert (out/"critic_1/model.pt").is_file()

result={
    "case":work.name,
    "policy_loss":ploss.value,
    "critic_loss":qloss.value,
    "updates":1,
    "seed":314159
}

(work/"losses.json").write_text(json.dumps(result,indent=2))

print(result,flush=True)
print("ONE_UPDATE=PASS",flush=True)
