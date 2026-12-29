"""Run the fitted convex correction on an eight-feature synthetic example."""

import argparse
import hashlib
import io
import json
import os
import pickle
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import sklearn

from archives import verified


SEEDS = (*range(600, 616), *range(700, 716))


class DirectionFit:
    """NumPy forward pass for the four experts used by the primary blend."""

    def __init__(self, archive, seed):
        if seed not in SEEDS:
            raise ValueError("Expected seed 600-615 or 700-715")
        if sklearn.__version__ != "1.8.0":
            raise RuntimeError("The original scikit-learn estimators require scikit-learn 1.8.0")
        folder = "idg_v17_cloud/out/direction"
        prefix = "idg_v16/out/direction" if seed < 700 else folder + "/fresh_training"
        # archive is the dictionary returned by verified(), never a user-provided pickle.
        state = pickle.loads(archive[f"{prefix}/models_{seed}.pkl"])
        self.base, self.center, self.scale, self.networks, _, self.gates, self.single = state
        settings = json.loads(archive[f"{folder}/settings_{seed}.json"])
        self.weights = settings["weights"]["CONVEX_THREE"]
        if (settings["seed"] != seed or set(self.weights) != {"GBRT", "DIRECT_ONE", "BLIND_GATE3"}
                or min(self.weights.values()) < 0 or abs(sum(self.weights.values()) - 1) > 1e-12):
            raise ValueError("Inconsistent calibration settings")

    @staticmethod
    def raw(params, features, prediction):
        w1, b1, w2, b2, w3, b3 = params
        values = np.column_stack((features, prediction))
        h1 = np.tanh(values @ w1.T + b1)
        h2 = np.tanh(h1 @ w2.T + b2)
        return (h2 @ w3.T + b3).ravel()

    def predict(self, features, initial=None):
        """Return standardized predictions. Supply a shifted GBRT score for bias experiments."""
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[1] != 8 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected a nonempty matrix with eight finite input features")
        q = np.asarray(self.base.predict(x) if initial is None else initial, dtype=np.float32)
        if q.shape != (len(x),) or not np.isfinite(q).all():
            raise ValueError("Expected one finite standardized score per example")
        x = x.astype(np.float32)
        f = np.column_stack((x, q))
        direct = q + self.raw(self.networks["DIRECT_ONE"][0], x, q).clip(-1, 1)
        experts = []
        for mode in ("SIGNED", "UP_DOWN", "DOWN_UP"):
            a, b = self.networks[mode]
            sign = -1 if mode == "DOWN_UP" else 1
            lo, hi = (-.5, .5) if mode == "SIGNED" else (0., 1.)
            mid = q + sign * self.raw(a, x, q).clip(lo, hi)
            experts.append(mid - sign * self.raw(b, x, mid).clip(lo, hi))
        scores = np.column_stack([np.zeros(len(q)), *(g.predict(f) for g in self.gates)])
        chosen = np.column_stack(experts)[np.arange(len(q)), scores.argmax(axis=1)]
        out = {"GBRT": q.astype(float), "DIRECT_ONE": direct.astype(float),
               "BLIND_GATE3": chosen.astype(float), "VALID_SINGLE": experts[self.single].astype(float)}
        out["CONVEX_THREE"] = np.column_stack([out[k] for k in self.weights]) @ list(self.weights.values())
        return out


def mix_inputs(seed, fit, n=4096):
    """Regenerate the prospective MIX inputs without using the targets."""
    def rng(*keys):
        digest = hashlib.sha256(str(keys).encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "little"))

    role = "17_prospective_evaluation"
    x = rng("16-direction", seed, role).uniform(-1, 1, (n, 8))
    z = .5 * np.tanh(3 * x[:, 0])
    k = .5 * np.sqrt(1 - np.tanh(3) / 3)
    ids = rng("profile", seed, role).integers(0, 5, n)
    return x, fit.base.predict(x) + np.choose(ids, [np.zeros(n), z, -z, np.full(n, k), np.full(n, -k)])


def compare(models, evidence):
    maximum = 0.
    for seed in SEEDS:
        model = DirectionFit(models, seed)
        outputs = model.predict(*mix_inputs(seed, model))
        data = evidence[f"idg_v17_cloud/out/direction/paired_{seed}.npz"]
        with np.load(io.BytesIO(data), allow_pickle=False) as paired:
            for name, scores in outputs.items():
                error = np.max(np.abs(scores - paired[name]))
                maximum = max(maximum, error)
                # The study uses this absolute tolerance for frozen neural outputs.
                np.testing.assert_allclose(scores, paired[name], atol=2e-6, rtol=0,
                                           err_msg=f"{seed} {name}")
    print(f"32 fits, 131072 inputs, five scores per input. Maximum absolute error {maximum:.9g}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("direction", type=Path, help="Verified v1.7.0 direction ZIP")
    p.add_argument("--seed", type=int, default=700, choices=SEEDS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--features", nargs=8, type=float, metavar="X")
    mode.add_argument("--check", type=Path, metavar="EVIDENCE_ZIP")
    args = p.parse_args()
    models = verified(args.direction, "direction")
    if args.check:
        compare(models, verified(args.check, "evidence"))
    else:
        fit = DirectionFit(models, args.seed)
        features = args.features or [.4, -.3, .6, -.1, .2, -.2, .4, .1]
        scores = fit.predict([features])
        result = {k: float(v[0]) for k, v in scores.items()}
        print(json.dumps({"seed": args.seed, "standardized_predictions": result,
                          "corrected_original_units": float(fit.center + fit.scale * result["CONVEX_THREE"])},
                         indent=2))


if __name__ == "__main__":
    main()
