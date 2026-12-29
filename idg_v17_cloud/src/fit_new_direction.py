from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "idg_v16/src"))
import direction_exp

def fit_one(seed):
    target = ROOT / "out/direction/fresh_training"
    target.mkdir(parents=True, exist_ok=True)
    direction_exp.OUT = target
    if os.getenv("IDG17_REFIT") == "1" or not (target / f"models_{seed}.pkl").is_file():
        direction_exp.work(seed)
    return seed

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=int(os.getenv("IDG17_WORKERS", "3"))) as pool:
        for seed in pool.map(fit_one, range(700,716)):
            print("completed", seed, flush=True)
