"""Check the three fitted-model bundles from the trusted IDG release."""

import argparse
import os
from pathlib import Path
import pickle
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import sklearn

from archives import PACKS, ROOT, verified
from predict import DirectionFit, SEEDS

# The original FD002 pickle refers to rul13.Feats by module name.
sys.path.insert(0, str(ROOT / "idg_v15/vendor/src"))


def require(value, message):
    if not value:
        raise ValueError(message)


def probe(model):
    """Check that a stored regressor accepts its fitted feature dimensions."""
    pred = model.predict(np.zeros((2, model.n_features_in_)))
    require(len(pred) == 2 and np.isfinite(pred).all(), "Invalid probe predictions")


def direction(files):
    for seed in SEEDS:
        fit = DirectionFit(files, seed)
        require(len(fit.networks) == 7 and len(fit.gates) == 2, f"Missing head for {seed}")
        values = fit.predict(np.zeros((2, 8)))
        require(all(np.isfinite(v).all() for v in values.values()), f"Nonfinite score for {seed}")


def routing(files):
    for seed in range(300, 316):
        prefix = f"idg_v15/vendor/results/s{seed}"
        base, _, scale = pickle.loads(files[f"{prefix}/base.pkl"])
        probe(base)
        require(scale > 0, f"Nonpositive scale for {seed}")
        for env in ("HET0", "HETD", "SYM0", "SYMD"):
            params = pickle.loads(files[f"{prefix}/{env}/ALT.pkl"])
            require(len(params) == 2 and all(len(head) == 6 for head in params), "Bad neural prefix")
            _, _, aux = pickle.loads(files[f"{prefix}/{env}/aux.pkl"])
            probe(aux)
            policy = pickle.loads(files[f"idg_v15/out/synth/{seed}_{env}.pkl"])
            for head in policy["h"]:
                probe(head["grid"][-1])
            config = pickle.loads(files[f"idg_v16/out/routing/config_{seed}_{env}.pkl"])
            probe(config["cheap"])


def transfer(files):
    engine = pickle.loads(files["idg_v15/input/frozen/FD002.pkl"])
    for key in ("base", "clock"):
        probe(engine[key])
    rules = pickle.loads(files["idg_v15/out/engines/FD002.pkl"])
    for model in rules["models"]:
        probe(model)
    geometry = pickle.loads(files["idg_v15/input/frozen/models.pkl"])
    require("SIGNED_GEO" in geometry["geom"], "Missing box geometry")
    policies = pickle.loads(files["idg_v15/out/vision/policies.pkl"])
    for model in policies["models"].values():
        probe(model)
    for model in pickle.loads(files["idg_v16/out/vision/gain_models.pkl"]):
        probe(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the model ZIPs")
    args = parser.parse_args()
    require(sklearn.__version__ == "1.8.0", "Use scikit-learn 1.8.0")
    for group, check, expected in (("direction", direction, 32), ("routing", routing, 272),
                                   ("transfer", transfer, 5)):
        data = verified(args.directory / PACKS[group]["archive"], group)
        require(sum(k.endswith(".pkl") for k in data) == expected, "Unexpected snapshot count")
        check(data)
        print(f"{group}  {expected} model and policy files loaded. Smoke checks passed.")


if __name__ == "__main__":
    main()
