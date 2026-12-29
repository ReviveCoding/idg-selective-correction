"""Verify primary effects directly against the paired predictions and outcome counts."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parents[1];O=R/"out"
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def run():
    cfg=json.loads((R/"protocol.json").read_text());ts=pd.read_csv(O/"summary/primary.csv").set_index("id")
    assert set(ts.index)==set(cfg["primary_family"])
    baseline=R.parent/"idg_v16_recovery/reference/primary.csv"
    assert digest(baseline)==cfg["baseline_sha256"]
    for name in ["protocol","diagnostics_protocol","early_pass_protocol"]:
        assert digest(R/(name+".json"))==(R/(name+".sha256")).read_text().split()[0]
    def check(cid,a,b,lower=True):
        s=ts.loc[cid];np.testing.assert_allclose([s.candidate_value,s.reference_value],[a,b],rtol=1e-12,atol=1e-13)
        np.testing.assert_allclose(s.gain,(b-a) if lower else (a-b),rtol=1e-10,atol=2e-13)
    ds=[];n_dir=0
    for seed in [*range(600,616),*range(700,716)]:
        record=json.loads((O/"direction"/f"settings_{seed}.json").read_text());assert record["old_replay_passed"]
        p=pd.read_csv(O/"direction"/f"metrics_{seed}.csv");df=p[p.profile=="MIX"].set_index("arm")
        with np.load(O/"direction"/f"paired_{seed}.npz") as a:
            values={arm:np.mean((a[arm]-a["y"])**2) for arm in a.files if arm!="y"}
        np.testing.assert_allclose(df.loc[list(values),"mse"],list(values.values()),rtol=1e-11)
        if seed>=700:ds.append(values)
        n_dir+=len(p)
    dm=pd.DataFrame(ds).mean()
    for cid in ["D1","D2","D3"]:
        t=ts.loc[cid];check(cid,dm[t.candidate],dm[t.reference])
    ss=[];n_route=0
    for seed in range(300,316):
        metrics=pd.read_csv(O/"routing"/f"metrics_{seed}.csv")
        q=metrics[(metrics.scenario=="IID")&(metrics.budget==.2)].set_index(["env","arm"])
        assert metrics[metrics.budget==0].groupby(["env","scenario"]).mse.nunique().eq(1).all()
        with np.load(O/"routing"/f"paired_{seed}.npz") as a:
            per=[]
            for e in ["SYM0","SYMD","HET0","HETD"]:
                data={}
                for arm in ["VALID_SINGLE","SHRINK_DISAGREE","SHRINK_CHEAP"]:
                    val=np.mean((a[e+"_"+arm]-a[e+"_y"])**2)
                    np.testing.assert_allclose(val,q.loc[(e,arm),"mse"],rtol=1e-12)
                    data[arm]=val
                per.append(data)
            ss.append(pd.DataFrame(per).mean())
        n_route+=len(metrics)
    sm=pd.DataFrame(ss).mean(); t=ts.loc["S1"];check("S1",sm[t.candidate],sm[t.reference])
    ed=pd.read_csv(O/"engine/predictions.csv.gz").query('cohort=="FD004" and cut=="OFFICIAL"')
    assert ed.unit.nunique()==len(ed)==248
    for cid in ["R1","R2"]:
        t=ts.loc[cid];check(cid,np.mean((ed[t.candidate]-ed.y)**2),np.mean((ed[t.reference]-ed.y)**2))
    v=pd.read_csv(O/"vision/metrics.csv").query('cohort=="FRESH36" and iou==.7').set_index("arm")
    t=ts.loc["V1"];check("V1",(v.loc[t.candidate,"tp"]-.25*v.loc[t.candidate,"fp"])/2268,
                         (v.loc[t.reference,"tp"]-.25*v.loc[t.reference,"fp"])/2268,False)
    assert np.all(v.loc[[t.candidate,t.reference],"high_passes"]==453)
    assert v.loc[t.candidate,"tp"]-v.loc["GEO12","tp"]>=.7*(v.loc[t.reference,"tp"]-v.loc["GEO12","tp"])
    prev=0.
    for j,(idx,p) in enumerate(ts.p_raw.sort_values().items()):
        prev=max(prev,min(1.,(len(ts)-j)*p));assert abs(prev-ts.loc[idx,"p_holm"])<1e-12
    timing=pd.read_csv(O/"diagnostics/timing_batches.csv");assert len(timing)==800 and timing.max_output_error.max()<4e-5
    nc=pd.read_csv(O/"nc/per_engine.csv");assert nc.unit.nunique()==4
    k=pd.read_csv(O/"diagnostics/early_pass_table.csv")
    for cohort in k.cohort.unique():
        full=k[(k.cohort==cohort)&(k.screen=="UNCERT_100")].iloc[0]
        scores=pd.read_csv(O/"vision/metrics.csv").query("cohort==@cohort and iou==.7").set_index("arm")
        cand=scores[scores.selected].iloc[0];b=scores.loc["GEO12"]
        assert (full.added_tp,full.added_fp,full.added_small_tp)==(cand.tp-b.tp,cand.fp-b.fp,cand.small_tp-b.small_tp)
    receipt={"primary_tests":len(ts),"new_direction_model_seeds":16,"frozen_direction_model_seeds":16,
             "direction_score_rows":n_dir,"routing_score_rows":n_route,"kitti_captured_images_fresh":2268,
             "kitti_fresh_physical_drives":36,"fd004_official_engines":248,"nc_test_units":4,
             "randomized_latency_batches":len(timing),"holm_significant":ts.index[ts.p_holm<.05].tolist(),
             "primary_csv_sha256":digest(O/"summary/primary.csv"),"original_v16_reverified":True,
             "prediction_level_effect_checks_all_passed":True}
    (O/"summary/verification.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt))
if __name__=="__main__":run()
