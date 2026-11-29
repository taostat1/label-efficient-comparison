"""Collect matched ledgers, check them against the adjudicated losses and compute pool means."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
PAPER_DATA = ROOT.parent/"lec_1126_notation_refs/paper/evidence/multiple"


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as source:
        return list(csv.DictReader(source))


def write(name, rows):
    with (ROOT/name).open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def key(r):
    return int(r["pool"]),int(r["path"]),float(r["g"])


def collect():
    all_rows = []
    for plan in ("short","long"):
        rows = [r for pool in range(6) for r in read(ROOT/f"{plan}_{pool}.csv")]
        assert len(rows)==324
        base = {key(r):r for r in rows if r["method"]=="lec" and r["draws"]=="shared"}
        assert len(base)==36
        if plan=="short":
            controls = [r for r in read(PAPER_DATA/"table6_paths.csv")
                        if r["domain"]=="image" and r["method"] in ("whole","cap","fixed_bound")]
        else:
            controls = [r for pool in range(6) for r in read(ROOT/f"controls_{pool}.csv")]
        assert len(controls)==108
        for r in rows:
            if r["method"]=="lec" and r["draws"]=="independent":
                r["method"]="independent"
        for r in controls:
            b = base[key(r)]
            assert b["seed"]==r["seed"]
            if plan=="long":
                assert r["checked_base"]==b["total"] and r["checked_hash"]==b["ledger_hash"]
            losses=json.loads(b["losses"])
            excess=losses[int(r["choice"])]-min(losses)
            common = {k:b[k] for k in ("plan","pool","path","seed","g","exact","train_union",
                                        "training_and_final","losses","eligible","max_solver_err")}
            rows.append(dict(**common,method=r["method"],draws="control",choice=r["choice"],
                             total=r["total"],valid=int(excess<=float(r["g"])),excess=excess))
        for b in base.values():
            losses=json.loads(b["losses"])
            common = {k:b[k] for k in ("plan","pool","path","seed","g","exact","train_union",
                                        "training_and_final","losses","eligible","max_solver_err")}
            rows.append(dict(**common,method="refit",draws="exact",choice=losses.index(min(losses)),
                             total=b["exact"],valid=1,excess=0))
        for r in rows:
            b=base[key(r)]
            assert r["seed"]==b["seed"] and r["losses"]==b["losses"]
            assert int(r["total"])>=1 and int(r["total"])<=int(b["exact"])
            if r["method"] in ("cap","whole"):
                assert int(r["total"])>=int(b["total"])
        all_rows.extend(rows)
    write("image_plan_checks.csv",all_rows)
    groups=defaultdict(list)
    for r in all_rows:
        groups[r["plan"],r["method"],float(r["g"])].append(r)
    summary=[]
    for (plan,method,g),rr in sorted(groups.items()):
        costs=[mean(int(r["total"]) for r in rr if int(r["pool"])==p) for p in range(6)]
        assert len(rr)==18 and len({key(r) for r in rr})==18
        summary.append(dict(plan=plan,g=g,method=method,mean=mean(costs),sd_pool=stdev(costs),
                            qualified=sum(int(r["valid"]) for r in rr),paths=len(rr)))
    write("summary.csv",summary)
    for plan in ("short","long"):
        for g in (.0025,.005):
            costs={r["method"]:r["mean"] for r in summary if r["plan"]==plan and r["g"]==g}
            print(plan,g,f"LEC {costs['lec']:.2f}, shared refits {costs['shared_refit']:.2f}, saving {100*(1-costs['lec']/costs['shared_refit']):.2f}%")


if __name__=="__main__":
    collect()
