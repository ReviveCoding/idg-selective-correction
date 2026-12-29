from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from direction import old,ROOT,OUT

def main():
    rows=[]
    for seed in range(700,716):
        _,mu,sd,*_=pickle.loads((OUT/"fresh_training"/f"models_{seed}.pkl").read_bytes())
        x,y=old.raw(seed,"17_prospective_evaluation",4096)
        true=(2*x[:,0]+np.sin(np.pi*x[:,1])+.5*x[:,2]**2+.5*x[:,3]*x[:,4]-mu)/sd
        expected_noise=.16/(sd*sd)
        with np.load(OUT/f"paired_{seed}.npz") as pred:
            np.testing.assert_allclose(pred["y"],(y-mu)/sd,rtol=1e-6,atol=1e-6)
            realized=float(np.mean((pred["y"]-true)**2))
            for arm in pred.files:
                if arm=="y":continue
                rows.append((seed,arm,expected_noise,realized,np.mean((pred[arm]-true)**2),np.mean((pred[arm]-pred["y"])**2)))
    frame=pd.DataFrame(rows,columns=["seed","arm","expected_irreducible_mse","realized_noise_mse","conditional_mean_error","test_mse"])
    dst=ROOT/"out/diagnostics";frame.to_csv(dst/"noise_floor_by_seed.csv",index=False)
    frame.groupby("arm").mean(numeric_only=True).drop(columns=["seed"]).to_csv(dst/"noise_floor.csv")
if __name__=="__main__":main()
