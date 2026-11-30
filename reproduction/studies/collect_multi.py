"""Consolidate the shared-cache experiments, controls, and pilot-size study."""
import argparse
import json
from pathlib import Path
from collect import readcsv,write_records,CASE,doc

def collect(root,dest):
    s=root/"experiments/shared_resource"
    path=s/"lec_start_conditions_1129/retained_margin"
    methods={"zero":"lec","whole_bill":"whole","fixed_bound":"frozen","all_pairs":"all_pairs","independent":"independent"}
    records=[];starts=[];doses=[];floors=[];checks=[]
    for case,plan,k,n in [("image","matched",4,6),("long","long",4,6),("text","pop",3,3)]:
        for pool in range(n):
            for r in readcsv(path/f"{plan}_{pool}.csv"):
                starts.append(dict(r,design=case))
                if int(r["K"])!=k or r["arm"] not in methods or float(r["g"]) not in ((.005,.02) if case=="text" else (.0025,.005)):continue
                if case=="text" and r["plan"]!="main":continue
                ss=dict(case=case,K=k,method=methods[r["arm"]],pool=pool,path=int(r["path"]),g=float(r["g"]),
                        choice=r["selected"],eligible=int(r["eligible"]),acceptable=int(r["audit_pass"]),excess=r["excess"],labels=int(r["total"]))
                records.append(ss)
                if case=="text" and r["arm"]=="zero":
                    # Exact feature averages give the same certified bound at all inspections in this experiment.
                    records.append(dict(ss,method="frozen"))
            ext=readcsv(path/f"baselines_{plan}_{pool}.csv")
            for r in ext:
                if float(r["g"]) not in ((.005,.02) if case=="text" else (.0025,.005)):continue
                name="refit" if r["method"]=="direct_betting" else r["method"]
                base=dict(case=case,K=k,method=name,pool=pool,path=int(r["path"]),g=float(r["g"]),choice=r["choice"],eligible=int(r["eligible"]),acceptable=int(r["accepted"]),labels=int(r["total"]))
                records.append(base)
                if case!="text" and name=="certificate":
                    scores=list(map(float,r["losses"].split("|")))
                    winner=min(range(k),key=scores.__getitem__)
                    records.append(dict(base,method="refit",choice=winner,excess=0,acceptable=1,labels=int(r["exact"])))
                if case!="text":checks.append(dict(r,design=case))
            for tag in ["dose","ranked"]:
                for r in readcsv(path/f"{tag}_{plan}_{pool}.csv"):doses.append(dict(r,design=case,order=tag))
            if case!="text":floors.extend([dict(r,design=case) for r in readcsv(path/f"floor_{plan}_{pool}.csv")])
        if case!="text":
            for r in readcsv(path/f"{plan}_101.csv"):starts.append(dict(r,design=case))
    key=lambda r:(r["case"],r["pool"],r["path"],r["g"],r["method"])
    assert len(set(map(key,records)))==len(records)
    write_records(dest/"multirule.csv",records);write_records(dest/"startup.csv",starts)
    write_records(dest/"pilot_sizes.csv",doses);write_records(dest/"public_floors.csv",floors)
    write_records(dest/"multirule_exact_audits.csv",checks)
    write_records(dest/"simulation_multi.csv",[r for name in ("close","wide","weak") for r in readcsv(path/f"sim_{name}.csv")])
    eb=[]; others=[]
    for p in (s/"logistic_population_interval_control_20261118/results").glob("case_*.json"):
        data=doc(p)
        for r in data["records"]:
            row=dict(case=CASE[data["case_index"]],path=data["group"],method=r["method"],arm=r["arm"],labels=r["labels"],blocks=r["n"],choice=r["choice"],lower=r["L"],upper=r["U"],audit_se=r["audit_se"],acceptable=int(r["acceptable_audit_mean"]),covered=int(r["covered_audit_mean"]))
            if r["arm"]=="eb_04":eb.append(row)
            others.append(row)
    assert len(eb)==288
    write_records(dest/"interval_control.csv",eb); write_records(dest/"interval_comparisons.csv",others)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();collect(a.root.resolve(),a.output.resolve())
