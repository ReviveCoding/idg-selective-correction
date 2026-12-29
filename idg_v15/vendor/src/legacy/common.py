"""Data access, source identities and atomic experiment artifacts."""
import hashlib
import io
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingRegressor

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("IDG_OUTPUT", str(HERE.parent / "results"))).resolve()
CONFIG = json.loads((HERE / "study.json").read_text(encoding="utf-8-sig"))
NS = CONFIG["seed_namespace"]
ENVS = ("SYN_SYM", "SYN_HET", "SYN_BIAS")
NN = ("N_REF_MATCH", "N_DIR_TASK", "N_SIGNED_ROLE", "N_TEAM", "N_ALT", "N_STACK")
TR = ("T_REF_MATCH", "T_REF_CAND", "T_PAIR_SYN", "T_TEAM", "T_ALT", "T_STACK")
ELIGIBLE = tuple(CONFIG["evaluation"]["C_eligibility"])
REPS = [(r["data_seed"], r["model_seed"]) for k in ("DEV", "CONFIRM") for r in CONFIG["replicates"][k]]
FIT_ROLES = ("A_base", "A_inner", "B_outer", "SELECT", "C_fit", "C_select")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def filehash(path):
    return digest(Path(path).read_bytes())


def seed(*parts):
    return int.from_bytes(hashlib.sha256(canonical([NS, *parts])).digest()[:8], "big")


def atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def putj(path, obj):
    atomic(path, canonical(obj))


def loadj(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dumpp(path, value):
    atomic(path, pickle.dumps(value, protocol=5))


def loadp(path):
    return pickle.loads(Path(path).read_bytes())


def save_arrays(path, **arrays):
    b = io.BytesIO()
    np.savez_compressed(b, **arrays)
    atomic(path, b.getvalue())


def arrhash(a):
    a = np.ascontiguousarray(a)
    return digest(canonical([str(a.dtype), list(a.shape)]) + a.tobytes())


def mse(p, y):
    return float(np.mean(np.square(np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64))))


def directory(i):
    return OUT / f"r{REPS[i][0]}_{REPS[i][1]}"


def world_of(env):
    return CONFIG["data"]["environments"][env]["world"]


def observations(ds, world, role, evaluator=False):
    if role not in FIT_ROLES and not (evaluator and role in ("DEV_EVAL", "FINAL_TEST")):
        raise PermissionError(role)
    if role == "FINAL_TEST" and (ds == REPS[0][0] or not (OUT / "evaluation_release.json").is_file()):
        raise PermissionError("FINAL_TEST release missing or DEV tuple")
    if role == "DEV_EVAL" and ds != REPS[0][0]:
        raise PermissionError("DEV_EVAL only for development")
    n = CONFIG["data"]["roles"][role]
    rng = np.random.default_rng(seed(ds, world, role))
    x = rng.uniform(-1., 1., (n, 8))
    f = 2*x[:, 0] + np.sin(np.pi*x[:, 1]) + .5*x[:, 2]**2 + .5*x[:, 3]*x[:, 4]
    sigma = .4 if world == "SYM" else .15 + .75/(1+np.exp(-3*x[:, 0]))
    y = f + sigma*rng.standard_normal(n)
    return x, y, f if evaluator and role == "FINAL_TEST" else None


def fit_base(i, world):
    ds, ms = REPS[i]
    x, y, _ = observations(ds, world, "A_base")
    center, scale = float(y.mean()), float(y.std(ddof=0))
    assert scale > 0
    rawseed = seed(ms, world, "base")
    start = time.perf_counter()
    model = GradientBoostingRegressor(loss="squared_error", n_estimators=64, learning_rate=.05,
            max_depth=2, min_samples_leaf=16, subsample=1., max_features=None,
            n_iter_no_change=None, random_state=rawseed % 2**32).fit(x, (y-center)/scale)
    basepath = directory(i) / (world + "_base.pkl")
    dumpp(basepath, (model, center, scale))
    putj(basepath.with_suffix(".json"), dict(world=world,replicate=ds,model_seed=ms,sklearn=sklearn.__version__,
         source_role="A_base",x_sha256=arrhash(x),y_sha256=arrhash(y),mean=center,sd=scale,
         seed_uint64=str(rawseed),seed_sklearn=rawseed % 2**32,params=model.get_params(),seconds=time.perf_counter()-start,artifact_sha=filehash(basepath)))


def arrays(i, env, roles, evaluator=False):
    ds, _ = REPS[i]
    world = world_of(env)
    model, mu, sd = loadp(directory(i) / (world + "_base.pkl"))
    data = {}
    for role in roles:
        x, y, f = observations(ds, world, role, evaluator)
        qbase = model.predict(x)
        q0 = qbase + .5*np.tanh(3*x[:, 0]) if env == "SYN_BIAS" else qbase.copy()
        data[role] = dict(x=x, y=(y-mu)/sd, q=q0, base=qbase, sd=sd,
                          f=None if f is None else (f-mu)/sd)
    return data


def batch_schedule(ds, ms, world, role, count, correction=False):
    parts = (ds, ms, world, 1, role) if correction else (ds, ms, world, "neural", 1, role)
    rng = np.random.default_rng(seed(*parts))
    n = CONFIG["data"]["roles"][role]
    blocks = []
    while len(blocks) < count:
        blocks.extend(rng.permutation(n).reshape(-1, 128))
    return np.asarray(blocks[:count])
