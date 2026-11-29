"""Reconcile reruns, external baselines and exact/independent audits before typesetting."""
import csv
import shutil
from itertools import chain
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
EVIDENCE = SHARED/"lec_1126_notation_refs/paper/evidence/multiple"
RESULTS = HERE/"retained_margin"

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def write(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        out=csv.DictWriter(f,list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def main():
    starts=list(chain.from_iterable(read(RESULTS/f"{p}_{i}.csv") for p in ("matched","long","pop")
                       for i in (range(3) if p=="pop" else (0,1,2,3,4,5,101))))
    write(EVIDENCE/"startup_paths.csv",starts)
    cutoff=[]
    for p in ("matched","long"):
        for i in range(6):
            name=f"floor_{p}_{i}.csv"
            cutoff.extend(read((RESULTS/name) if (RESULTS/name).exists() else HERE/name))
    write(EVIDENCE/"public_bundle_floors.csv",cutoff)
    shutil.copy2(HERE/"public_screen.py",EVIDENCE/"public_screen.py")
    shutil.copy2(RESULTS/"four_rule_simulation.csv",EVIDENCE/"four_rule_simulation.csv")
    shutil.copy2(HERE/"summarize_sizes.py",EVIDENCE/"summarize_sizes.py")
    simrows=list(chain.from_iterable(read(RESULTS/f"sim_{setting}.csv") for setting in ("close","wide","weak")))
    write(EVIDENCE/"simulation_schedule_paths.csv",simrows)
    table={}
    def add(case,p,h,g,m,total,ok,eligible):
        key=case,int(p),int(h),float(g),m
        record=dict(case=case,pool=int(p),path=int(h),g=float(g),method=m,total=int(total),
                    accepted=int(ok),eligible=int(eligible))
        assert table.get(key,record)==record,(key,record,table.get(key))
        table[key]=record
    for r in starts:
        p,h,g,k=map(r.get,("pool","path","g","K"))
        if int(p)>=6 or float(g)>.02 or r["plan"]=="early" or (k=="2"):
            continue
        case={"matched":"image","long":"long","main":"text"}[r["plan"]]
        arm={"zero":"lec","whole_bill":"whole","fixed_bound":"fixed_bound","independent":"independent",
             "all_pairs":"all_pairs"}.get(r["arm"])
        if arm:
            add(case,p,h,g,arm,r["total"],r["audit_pass"],r["eligible"])
            if case=="text" and arm=="lec": # fixed certified bound for these GoEmotions designs
                add(case,p,h,g,"fixed_bound",r["total"],r["audit_pass"],r["eligible"])
    for p in range(6):
        for r in read(SHARED/f"lec_k_matched_splits_1129/pool_{p}.csv"):
            h,g,m=r["path"],r["g"],r["method"]
            if m not in ("original","first_batch"):
                add("image",p,h,g,m,r["total"],r["accepted"],r["eligible"])
            if m=="first_batch":
                add("image",p,h,g,"refit",r["exact"],1,r["eligible"])
    for r in read(EVIDENCE/"image_plan_checks.csv"):
        p,h,g,m=r["pool"],r["path"],r["g"],r["method"]
        if r["plan"]=="long":
            if m in ("active_cv","at","ams","certificate","shared_refit"):
                add("long",p,h,g,m,r["total"],r["valid"],r["eligible"])
            if m=="lec":
                add("long",p,h,g,"refit",r["exact"],1,r["eligible"])
    for r in read(EVIDENCE/"table6_paths.csv"):
        p,h,g,m=r["pool"],r["path"],r["g"],r["method"]
        if r["domain"]=="text" and m in ("at","ams","certificate","direct_betting"):
            qual=table["text",int(p),int(h),float(g),"lec"]["eligible"]
            add("text",p,h,g,"refit" if m=="direct_betting" else m,r["total"],r["accepted"],qual)
    write(EVIDENCE/"scheduled_comparisons.csv",[table[k] for k in sorted(table)])
    print(len(starts),"start records;",len(cutoff),"feature screens;",len(table),"table rows")

if __name__=="__main__":
    main()
