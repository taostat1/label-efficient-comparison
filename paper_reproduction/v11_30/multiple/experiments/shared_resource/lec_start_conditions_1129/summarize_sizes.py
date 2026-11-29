"""Summarize paired pilot bills, preserving the pool as the experimental unit."""
from collections import defaultdict
import csv
from itertools import groupby
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
RESULTS=HERE/"retained_margin"
EVIDENCE=HERE.parent/"lec_1126_notation_refs/paper/evidence/multiple"

def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def summarize(rows):
    pool_bills=defaultdict(list)
    passed=defaultdict(int)
    for row in rows:
        key=tuple(row[x] for x in ("cohort","plan","K","g","order","b"))
        pool_bills[key+(row["pool"],)].append(int(row["total"]))
        passed[key]+=int(row["audit_pass"])
    groups=defaultdict(list)
    for key,costs in pool_bills.items():
        groups[key[:-1]].append((mean(costs),len(costs)))
    summary=[]
    for key in sorted(groups,key=lambda a:(a[:-1],int(a[-1]))):
        cohort,plan,k,g,order,b=key
        values=groups[key]
        bill=mean(v for v,_ in values)
        base=mean(v for v,_ in groups[key[:-1]+("0",)])
        n=sum(n for _,n in values)
        summary.append(dict(cohort=cohort,plan=plan,K=k,g=g,order=order,b=b,pools=len(values),
                            paths=n,audit_pass=passed[key],mean_total=round(bill,4),
                            mean_subsequent=round(bill-int(b),4),extra_vs_zero=round(bill-base,4)))
    return summary

def main():
    rows=[]
    for plan in ("matched","long","pop"):
        for pool in (range(3) if plan=="pop" else (0,1,2,3,4,5,101)):
            for prefix in ("dose","ranked"):
                with (RESULTS/f"{prefix}_{plan}_{pool}.csv").open(newline="") as f:
                    records=list(csv.DictReader(f))
                assert len(records)==(144 if plan!="pop" else 176)
                for row in records:
                    row.update(cohort="separate" if pool==101 else "primary",
                               order=("public feature priority" if prefix=="ranked" else
                                      ("training pool order" if plan=="pop" else "final labels first")))
                    rows.append(row)
    write(EVIDENCE/"pilot_doses.csv",rows)
    write(EVIDENCE/"pilot_size_summary.csv",summarize(rows))
    print(len(rows),"matched dose records")

if __name__=="__main__":
    if (HERE/"pilot_doses.csv").exists():
        with (HERE/"pilot_doses.csv").open(newline="") as f:
            write(HERE/"pilot_size_summary.csv",summarize(list(csv.DictReader(f))))
    else:
        main()
