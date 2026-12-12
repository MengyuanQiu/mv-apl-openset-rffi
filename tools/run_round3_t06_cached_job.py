import json, os, sys, tempfile
from pathlib import Path
from tools import run_round3_t06_logitnorm_external as m
from tools.t06_input_pipeline import CachedTrainPairDataset, prepare

dataset, seed_s = sys.argv[1:]
seed = int(seed_s)
if (dataset, seed) not in (("drone", 2024), ("drone", 3407), ("robyns", 42), ("robyns", 2024), ("wisig", 42), ("wisig", 2024)):
    raise SystemExit("Unknown pending job")
target = m.OUTPUT_ROOT / dataset / "logitnorm_tau004" / ("seed_%d" % seed)
if target.exists():
    print("Skip existing run", target, flush=True)
    raise SystemExit(0)
root = Path("artifacts/round3_r2/.t06_train_cache")
m.PositivePairDataset = lambda md: CachedTrainPairDataset(md, prepare(md, root))
stage = Path(tempfile.mkdtemp(prefix=".t06_external_fast_", dir=m.OUTPUT_ROOT.parent))
assert m.torch.cuda.is_available()
print("fast pipeline job:", dataset, seed, flush=True)
result = m.train_and_eval_one(m.load_config(m.DEFAULT_CONFIG),dataset,seed,stage,
    m.torch.device("cuda"),False,3e-4,m.TAU_LN,False)
metric = json.loads((result/"metrics_by_domain.json").read_text())
cost = json.loads((result/"cost.json").read_text())
assert metric["dataset"]==dataset and metric["seed"]==seed and metric["scorers"]
assert cost["epochs"]==200 and (result/"final_model.pt").stat().st_size>1000
target.parent.mkdir(parents=True,exist_ok=True)
# RENAME_NOREPLACE closes the race even if the serial runner has just made an empty dir.
import ctypes, errno
libc=ctypes.CDLL(None,use_errno=True)
if libc.renameat2(-100,os.fsencode(result),-100,os.fsencode(target),1)!=0:
    code=ctypes.get_errno()
    if code==errno.EEXIST:
        print("Serial runner reached the job; preserved its result and retained scratch", flush=True)
        raise SystemExit(0)
    raise OSError(code,os.strerror(code),str(target))
print("fast pipeline published:",dataset,seed,"elapsed_seconds",round(cost["elapsed_seconds"],1),flush=True)
