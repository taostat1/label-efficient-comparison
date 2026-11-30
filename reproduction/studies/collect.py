"""Collect matched path records and verify their purchase and decision ledgers."""
import argparse
import csv
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path

from whichlabels._study_seed import study_seed

NAMES={"LEC":"lec","whole_object":"whole","Whole-object purchases":"whole","Fixed initial bound":"frozen","Fixed query budget":"cap","completion":"certificate","active_testing":"at","direct_refits":"active_cv"}
GS=(.005,.005,.02,.005,.005,.005,.005,.005)
CASE=("T1","T2","T3","T4","V1","V2","V3","V4")

def effective(i):
    i=int(i)
    return study_seed("registered-protocol",i & 0xffffffff,i>>32)

def readcsv(path):
    with path.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))

def doc(path):
    return json.loads(path.read_bytes())

def truth(v):
    return v is True or v=="True" or v==1

def write_records(path,records):
    if not records: raise ValueError(f"no records for {path}")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for r in records for k in r)),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

def check(row):
    lo,hi,ref,g,who=(row[k] for k in ("lower","upper","reference","g","choice"))
    if lo is None or hi is None:
        assert who=="unresolved"
        return
    assert lo<=hi and math.isfinite(ref) and row["labels"]>=0
    assert who=="unresolved" or (who=="A" and hi<=g+1e-12) or (who=="B" and lo>=-g-1e-12),(who,lo,hi,g)
    row.update(covered=int(lo<=ref<=hi),acceptable=int((who=="A" and ref<=g) or (who=="B" and ref>=-g)))
    if row.get("final_residual") not in ("",None):
        assert float(row["final_residual"])<1e-8

def collect_fixed(shared,partial):
    result=[]
    settings=[("matched_equal",80),("lec_1127_native_image",40),("lec_1127_wide_matched",40)]
    for name,expected in settings:
        root=shared/name
        files=sorted((root/"fixed_lec/pools").glob("*.csv"))
        ext=sorted((root/"fixed_external/paths").glob("*.json"))
        if not partial: assert len(files)==len(ext)==expected,(name,len(files),len(ext))
        gaps={}
        for f in files:
            for v in readcsv(f):
                k=(v["plan"],v["domain"],int(v["pool"]),int(v["rep"]),float(v["g"]))
                rep="native" if "native" in name else "two coordinates" if "wide" in name else "projected"
                base=dict(target="fixed",dataset="ADE20K" if v["domain"]=="image" else "GoEmotions",representation=rep,
                          plan=k[0],pool=k[2],path=k[3],g=k[4],d_A=int(v["d_A"]),d_B=int(v["d_B"]))
                row=dict(**base,method=NAMES[v["method"]],seed=effective(v["seed"]),stream_id=v["seed"],labels=int(v["labels"]),choice=v["choice"],
                         lower=float(v["lower"]),upper=float(v["upper"]),reference=float(v["exact_gap"]),draws=int(v["draws"]),
                         fallback=int(truth(v["fallback"])),epsilon0=float(v["epsilon0"]),epsilon_end=float(v["epsilon_end"]),approx=float(v["approx_gap"]),
                         mass=float(v["coefficient_mass"]),d2=float(v["dispersion_d2"]),touched=int(v["touched"]),comparison=int(v["comparison"]),
                         final_residual=float(v["final_residual"]),numerical_radius=float(v["numerical_radius"]),loss_A=float(v["cv_loss_a"]),loss_B=float(v["cv_loss_b"]))
                check(row)
                assert row["covered"]==truth(v["covered"]) and row["acceptable"]==truth(v["acceptable"])
                if row["method"]=="lec": gaps[k]=row
                result.append(row)
        for f in ext:
            for v in doc(f):
                k=("repeated" if v["family"]=="attribution" else "coverage",v["domain"],int(v["pool"]),int(v["path"]),float(v["g"]))
                if partial and k not in gaps: continue
                base=gaps[k]
                assert abs(v["target"]-base["reference"])<1e-8 and sum(v["stage"].values())==v["labels"],v
                row={j:base[j] for j in ("target","dataset","representation","plan","pool","path","g","d_A","d_B","reference")}
                row.update(method=NAMES.get(v["method"],v["method"]),choice=v["choice"],labels=v["labels"],lower=v["lower"],upper=v["upper"],fallback=int(v["fallback"]))
                check(row)
                result.append(row)
    return result

def collect_population(shared,partial):
    result=[];config=[]
    for name,indices in [("matched_equal",range(8)),("lec_1127_native_image",[7]),("lec_1127_wide_matched",range(4))]:
        native="native" in name
        rep="native" if native else "two coordinates" if "wide" in name else "projected"
        base=shared/name; records=base/("population" if native else "pop_lec"); ext=base/"pop_external"
        for i in indices:
            auditpath=ext/"audit"/f"{i}.json"
            data=records/f"results_{i}.json"
            if not auditpath.exists() or not data.exists():
                if partial: continue
                raise FileNotFoundError(data if not data.exists() else auditpath)
            audit=doc(auditpath); run=doc(data); g=GS[i]
            opts=dict(target="population",plan=CASE[i],representation=rep,dataset="GoEmotions" if i<4 else "ADE20K",g=g,d_A=audit["width_A"],d_B=audit["width_B"],pool="",reference=audit["mean"])
            assert audit["replicates"]==2048
            config.append(dict(**opts,epsilon0=run["config"]["epsilon0"],audit_se=audit["se"],audit_n=audit["replicates"],loss_A=audit["risk_A"],loss_B=audit["risk_B"]))
            fits={}
            if not native and not partial:
                for k in ("drivers","final_fit_replay"): sys.modules.pop(k,None)
                sys.path.insert(0,str(records))
                try:
                    from final_fit_replay import FinalFitReplay
                    replay=FinalFitReplay(i)
                    for v in run["rows"]: fits[v["group"],v["method"]]=replay.execute(v)
                finally: sys.path.pop(0)
            for v in run["rows"]:
                fit=fits.get((v["group"],v["method"]),{})
                row=dict(**opts,path=v["group"],method=NAMES.get(v["method"],v["method"]),stream_id=v["seed"],choice=v["choice"],labels=v["labels"],lower=v["lower"],upper=v["upper"],
                         draws=v["n"],epsilon_end=v["epsilon"],fallback=int(v["fallback"]),refits=v["refits"],epsilon0=run["config"]["epsilon0"],
                         final_residual=v.get("fit_gradient_residual",fit.get("final_residual")),comparison=v.get("comparison_labels",fit.get("before_final")),audit_se=audit["se"])
                check(row); result.append(row)
            for j in range(6,18):
                df=ext/"results"/f"{i}_{j}.json"
                if partial and not df.exists():continue
                for v in doc(df)["records"]:
                    assert sum(v["stages"].values())==v["labels"]
                    row=dict(**opts,path=j,method=NAMES.get(v["method"],v["method"]),labels=v["labels"],choice=v["choice"],
                             lower=v["interval"][0],upper=v["interval"][1],draws=v["blocks"],audit_se=audit["se"])
                    check(row); result.append(row)
    return result,config

def simulations(root):
    out=[]
    for f in sorted((root/"results/simulation").glob("*.json")):
        for v in doc(f):
            base={k:v[k] for k in ("pool","width","alpha","lam","signal","seed","complete","initial","numerical_radius")}
            base.update(reference=v["target"],g=.01)
            for m,r in {"lec":v["lec"],"frozen":v["frozen"],"whole":dict(v["lec"],labels=v["whole"]),"cap":dict(v["lec"],labels=v["budget"]),**v.get("external",{})}.items():
                row=dict(**base,method=NAMES.get(m,m),**r)
                check(row);out.append(row)
    assert sum(r["method"]=="lec" for r in out)==1640
    return out

def run(root,dest,partial=False):
    s=root/"experiments/shared_resource"
    fixed=collect_fixed(s,partial);pop,configs=collect_population(s,partial)
    sim=simulations(root)
    write_records(dest/"simulations.csv",sim)
    write_records(dest/"fixed.csv",fixed)
    if pop: write_records(dest/"population.csv",pop);write_records(dest/"population_audits.csv",configs)
    return fixed,pop,sim

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ("root","output"): parser.add_argument("--"+option,type=Path,required=True)
    parser.add_argument("--partial",action="store_true",help="inspect an in-progress local run")
    a=parser.parse_args();run(a.root.resolve(),a.output.resolve(),a.partial)
