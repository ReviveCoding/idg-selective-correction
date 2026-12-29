from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from core13 import *
from stack13 import predict
import aux13 as aux

BASE = Path(__file__).resolve().parents[1]
DEST = BASE / "out" / "synth"
DEST.mkdir(exist_ok=True)
GRID = np.array([0.25, 0.5, 0.75, 1.0])
NAMES = ["RIDGE_PATH_030", "RIDGE_XQV_030"]


def tree(X, y, seedn=15):
    return HistGradientBoostingRegressor(
        max_iter=48,
        learning_rate=0.065,
        max_leaf_nodes=7,
        min_samples_leaf=32,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=seedn,
    ).fit(X, y)


def role(d, s, n=None):
    if n is not None:
        SPEC["roles"][s] = n
    if s != "extreme":
        return d.make(s, s in TEST)
    zz = draw(d.ds, s, d.e)
    x = zz["x"]
    q = d.base.predict(x) - (0.5 if d.e.endswith("D") else 0)
    y = (zz["raw_y"] - d.center) / d.sd
    rg = rng("outlier", d.ds, s)
    mask = rg.random(len(q)) < 0.06
    y = y + mask * rg.normal(0, 2.5, len(q))
    return dict(x=x, q=q, y=y)


def desc(d, z, path, vm, s):
    p, scale, _ = vm["readouts"]["PATH"]
    v = np.maximum(scale * aux.vpred(p, aux.feat(z, path, "PATH", s, d)), 1.0e-7)
    return aux.route_x(z, path, v), v


def delta(d, z, path, cm, k, s):
    kind, op, par, cap, gamma = cm["new"][NAMES[k]]
    return gamma * np.clip(
        aux.rp(par, aux.cdesign(aux.feat(z, path, kind, s, d), op)), -cap, cap
    )


def features(d, s, n=None):
    z = role(d, s, n)
    st = get(pf(d.i, d.e) / "ALT.pkl")
    vm, cm, old = get(pf(d.i, d.e) / "aux.pkl")
    path = predict(st, z["x"], z["q"])
    X, pv = desc(d, z, path, vm, s)
    D = np.column_stack([delta(d, z, path, cm, k, s) for k in range(2)])
    return z, path[2], X, D, vm


def fit_head(X, r, D):
    h = []
    for j in range(D.shape[1]):
        a = r * D[:, j]
        b = D[:, j] ** 2
        h.append(
            dict(
                m=tree(X, a),
                h=tree(X, b),
                m0=a.mean(),
                h0=b.mean(),
                grid=[tree(X, 2 * t * a - t * t * b) for t in GRID],
            )
        )
    return h


def value(h, X, k):
    g = h[k]
    uv = g["m"].predict(X)
    hv = np.maximum(1e-7, g["h"].predict(X))
    t = np.clip(uv / hv, 0, 1)
    return 2 * t * uv - t * t * hv, t


def info(method, X, model):
    n = len(X)
    zero = np.zeros(n, dtype=int)
    one = np.ones(n)
    h = model["h"]
    if method in ("FULL", "FULL_POS", "FULL_EXACT", "GLOBAL"):
        return (
            model["old"].predict(X),
            one * (model["gamma"] if method == "GLOBAL" else 1),
            zero,
        )
    if method == "FULL_MATCH":
        return h[0]["grid"][-1].predict(X), one, zero
    if method == "VAR":
        return X[:, -1], one, zero
    if method == "GRID":
        scores = np.column_stack([m.predict(X) for m in h[0]["grid"]])
        a = scores.argmax(1)
        return scores[np.arange(n), a], GRID[a], zero
    if method == "CHEAP_MOM":
        h = model["cheap"]
        X = X[:, :10]
    if method == "SHRUNK":
        raw = model["support"]
        idx = np.digitize(X[:, 0], model["edges"])
        v = h[0]
        w = raw[idx] / (raw[idx] + 64)
        m = w * v["m"].predict(X) + (1 - w) * v["m0"]
        den = np.maximum(1e-7, w * v["h"].predict(X) + (1 - w) * v["h0"])
        t = np.clip(m / den, 0, 1)
        return 2 * m * t - den * t * t, t, zero
    score, t = value(h, X, 0)
    if method == "MULTI":
        other, s = value(h, X, 1)
        sel = other > score
        return np.where(sel, other, score), np.where(sel, s, t), sel.astype(int)
    if method == "CONSERV":
        score = score - model["haircut"]
    return score, t, zero


def select(s, frac=0.2, positive=True, block=128):
    mask = np.zeros(len(s), bool)
    for i in range(0, len(s), block):
        a = s[i : i + block]
        ix = np.argsort(-a, kind="stable")[: int(len(a) * frac)]
        if positive:
            ix = ix[a[ix] > 0]
        mask[i + ix] = True
    return mask


def fixed(s, t, k, D, b, mask):
    return b + mask * t * D[np.arange(len(b)), k]


def fitroute(i, e):
    d = Data(i, e)
    z, b, X, D, _ = features(d, "gain")
    _, _, old = get(pf(i, e) / "aux.pkl")
    r = z["y"] - b
    h = fit_head(X, r, D)
    cheap = fit_head(X[:, :10], r, D[:, :1])
    ed = np.linspace(-0.8, 0.8, 9)
    count = np.bincount(np.digitize(X[:, 0], ed), minlength=10)
    m = dict(h=h, old=old, cheap=cheap, edges=ed, support=count, gamma=1, haircut=0.0)
    z, b, X, D, _ = features(d, "routerVal", 2048)
    sc = old.predict(X)
    a = select(sc, positive=False)
    m["gamma"] = min([0.0, *GRID], key=lambda g: mse(b + a * g * D[:, 0], z["y"]))
    s, t, k = info("MOM", X, m)
    m["thresholds"] = {f: float(np.quantile(s, 1 - f)) for f in [0.05, 0.1, 0.2, 0.4]}
    true = 2 * (z["y"] - b) * t * D[:, 0] - (t * D[:, 0]) ** 2
    m["haircut"] = float(max(0.0, np.std(s - true) / np.sqrt(32)))
    pk(DEST / f"{i}_{e}.pkl", m)


def step_cost(s, x, b, method):
    cost = (1 + np.digitize(np.abs(x[:, 0]), [0.4, 0.75])).astype(int)
    mask = np.zeros(len(s), bool)
    for j in range(0, len(s), 128):
        a = s[j : j + 128]
        c = cost[j : j + 128]
        budget = int(len(a) * b)
        if method == "GREEDY":
            for k in np.argsort(-a / c, kind="stable"):
                if c[k] <= budget and a[k] > 0:
                    budget -= c[k]
                    mask[j + k] = True
        else:
            # 0/1 DP, traceback for each distinct item. Capacity is an integer cost budget.
            arr = np.zeros(budget + 1)
            hist = np.zeros((len(a), budget + 1), bool)
            for k, (v, w) in enumerate(zip(a, c)):
                if w > budget:
                    continue
                proposal = arr[:-w] + v
                better = proposal > arr[w:]
                hist[k, w:] = better
                arr[w:] = np.where(better, proposal, arr[w:])
            for k in range(len(a) - 1, -1, -1):
                if hist[k, budget]:
                    mask[j + k] = True
                    budget -= c[k]
    return mask, cost
