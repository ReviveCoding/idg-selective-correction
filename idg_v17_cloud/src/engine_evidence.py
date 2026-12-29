"""Build past-only 45-cycle histories for fixed source calibration and transfer endpoints."""
from pathlib import Path
from zipfile import ZipFile
import sys
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/"idg_v16/src"))
import engine_exp as old

OUT=ROOT/"out/engine"
OFFICIAL=["FD001","FD002","FD003","FD004"]
FRACTIONS=[.35,.55,.75,.90]

def make_queries(domain, a, archived):
    if domain=="SOURCE":
        q=pd.DataFrame(columns=["unit","age","cut","y","base_ref","clock_ref"])
    else:
        pp=archived[(archived.cohort==domain)&archived["mode"].eq("BOTH")&archived.arm.isin(["BASE","CLOCK_PRIOR"])]
        left=pp.loc[pp.arm=="BASE",["unit","age","cut","y","p"]].rename(columns={"p":"base_ref"})
        right=pp.loc[pp.arm=="CLOCK_PRIOR",["unit","age","cut","p"]].rename(columns={"p":"clock_ref"})
        q=left.merge(right,on=["unit","age","cut"],validate="one_to_one")
    if domain in ["SOURCE","FD004_COMPLETE","PHM08"]:
        parts=[]
        for unit in np.unique(a[:,0]):
            seq=a[a[:,0]==unit]
            for fraction in FRACTIONS:
                j=int((len(seq)-1)*fraction)
                parts.append((int(unit),int(seq[j,1]),f"P{int(100*fraction)}",float(seq[-1,1]-seq[j,1]),np.nan,np.nan))
        extra=pd.DataFrame(parts,columns=q.columns)
        q=extra if q.empty else pd.concat([q,extra],ignore_index=True)
    return q.sort_values(["unit","age","cut"]).reset_index(drop=True)

def collect(domain,a,records,queries=None):
    query=make_queries(domain,a,records) if queries is None else queries
    names=[]; base_hist=[]; clock_hist=[]
    units=np.unique(a[:,0])
    for start in range(0,len(units),16):
        part=units[start:start+16]
        block=a[np.isin(a[:,0],part)]
        x,h,_=old.evaluate_inputs(block,"BOTH")
        # Verify the shared preprocessor uses only the observed prefix.
        if start==0:
            seq=block[block[:,0]==part[0]]
            end=max(1,len(seq)//2)
            xx,hh,_=old.evaluate_inputs(seq[:end],"BOTH")
            np.testing.assert_allclose(xx,x[:end],rtol=0,atol=1e-10)
            np.testing.assert_allclose(hh,h[:end],rtol=0,atol=1e-10)
        wins=[]; sub=query[query.unit.isin(part)]
        for row in sub.itertuples(index=False):
            indexes=np.flatnonzero((block[:,0]==row.unit)&(block[:,1]<=row.age))[-45:]
            assert len(indexes) and block[indexes[-1],1]==row.age
            wins.append(indexes)
        needed=np.unique(np.concatenate(wins))
        pp=old.components(x[needed],h[needed],block[needed,1])
        for row,ix in zip(sub.itertuples(index=False),wins):
            ii=np.searchsorted(needed,ix)
            if np.isfinite(row.base_ref):
                assert abs(pp["BASE"][ii[-1]]-row.base_ref)<1e-8
                assert abs(pp["CLOCK_PRIOR"][ii[-1]]-row.clock_ref)<1e-8
            b=np.full(45,np.nan);c=b.copy()
            b[-len(ix):]=pp["BASE"][ii]+block[ix,1];c[-len(ix):]=pp["CLOCK_PRIOR"][ii]+block[ix,1]
            base_hist.append(b);clock_hist.append(c);names.append((domain,int(row.unit),int(row.age),row.cut,row.y))
    return names,base_hist,clock_hist

def main():
    archive=pd.read_csv(old.OUT/"predictions.csv.gz")
    source=old.raw("FD002","train");source=source[np.isin(source[:,0],old.model["valid_units"])]
    data={"SOURCE":source,**{name:old.raw(name,"test") for name in OFFICIAL},"FD004_COMPLETE":old.raw("FD004","train")}
    with ZipFile(old.V15/"input/phm08.zip") as z:
        for domain,name in [("PHM08","train.txt"),("PHM08_TEST","test.txt"),("PHM08_FINAL","final_test.txt")]:
            data[domain]=np.loadtxt(z.open(name))
    names=[];bases=[];clocks=[]
    for domain,a in data.items():
        n,b,c=collect(domain,a,archive);names.extend(n);bases.extend(b);clocks.extend(c)
        print(domain,len(n),"past-only and original endpoint equality verified",flush=True)
    frame=pd.DataFrame(names,columns=["cohort","unit","age","cut","y"]);assert not frame.duplicated(["cohort","cut","unit"]).any()
    frame.to_csv(OUT/"queries.csv",index=False)
    np.savez_compressed(OUT/"histories.npz",base=np.stack(bases),clock=np.stack(clocks))
    controls=archive[(archive.arm=="BASE")&archive.cohort.isin(["PHM08_TEST","PHM08_FINAL"])&archive["mode"].isin(["RAW","BOTH"])]
    controls.to_csv(OUT/"alignment_controls.csv.gz",index=False)
    all_source=old.raw("FD002","train")
    train_units=np.asarray([u for u in np.unique(all_source[:,0]) if u not in set(old.model["valid_units"])])
    life=np.mean([np.max(all_source[all_source[:,0]==u,1]) for u in train_units])
    (OUT/"source_mean_life.txt").write_text(str(float(life))+"\n")

if __name__=="__main__":main()
