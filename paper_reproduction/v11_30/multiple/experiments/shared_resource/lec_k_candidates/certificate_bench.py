"""Matched deterministic K-way certificate on the stored LEC simulation and ADE20K plans."""
import argparse
import csv
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

from simulation import SETTINGS, MIXTURES, synthetic_problem
from real_ade import read_pool, RULES, PENALTY
from whichlabels import ArrayLabelProvider
from certificate import prepare_certificate, run_certificate

HERE = Path(__file__).resolve().parent


def compare_paths(records, designs, plan, penalty, labels, finals, suite, lookup):
    """Audit only after acquisition, using the stored independent all-label refit scores."""
    provider = ArrayLabelProvider(labels)
    prep = prepare_certificate(designs, plan, penalty, provider)
    paths = []
    for row in records:
        g, path = float(row["g"]), int(row["path"])
        result = run_certificate(prep, designs, penalty, provider, finals[path], tolerance=g)
        scores, audit_error, full = lookup(row)
        choice = result["choice"]
        gap = float(scores[choice]-scores.min())
        assert gap <= result["regret_bound"] + 2*audit_error
        assert gap + 2*audit_error <= g, (suite, row["pool"], gap, g)
        assert result["total_labels"] <= full
        paths.append(dict(suite=suite, setting=row.get("setting","ADE20K"),
                pool=int(row["pool"]), path=path, K=len(designs), g=g,
                choice=choice, gap=gap, regret_upper=result["regret_bound"],
                audit_max_radius=audit_error, acceptable=1,
                cv_train=result["training"], validation=result["validation"],
                final_new=result["final_new"], total_labels=result["total_labels"],
                lec_round=int(row["total_labels"]), exact_cv=full))
    return paths


def sources(filename, method, chosen):
    with (HERE/filename).open(encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row[method] == chosen]


def simulation():
    records = sources("simulation_paths.csv","mode","round")
    def lookup(row):
        return (np.array(list(map(float,row["scores"].split("|")))),
                float(row["max_audit_radius"]),int(row["exact_cv"]))
    out=[]
    for setting, (extent, penalty, signal, _) in SETTINGS.items():
        for pool in range(24):
            a,b,y,plan,final=synthetic_problem(seed=2026112800+pool, objects=1024,
                splits=8, train_size=32,test_size=32,alpha=1.,signal=signal)
            for k in (2,3,5):
                active=[r for r in records if r["setting"]==setting and int(r["pool"])==pool and int(r["K"])==k]
                assert len(active)==2
                order=np.random.default_rng(10971+10*pool+k).permutation(MIXTURES[k])
                assert active[0]["order"]=="|".join(map(str,order))
                designs=[(1-t*extent)*a+t*extent*b for t in order]
                out.extend(compare_paths(active,designs,plan,penalty,y,[final,final],"sim",lookup))
    return out


def ade(full):
    filename="real_full_paths.csv" if full else "real_paths.csv"
    records=sources(filename,"method","round_robin")
    def lookup(row):
        return np.array(json.loads(row["losses"])),float(row["audit_max_error"]),int(row["exact_cv_final"])
    out=[]
    for pool in range(3 if full else 6):
        designs,y,plan,finals=read_pool(pool,full_plan=full)
        rows=[r for r in records if int(r["pool"])==pool]
        assert len(rows)==6
        out.extend(compare_paths(rows,designs,plan,PENALTY,y,finals,"ade_full" if full else "ade_compact",lookup))
        print("complete",full,pool,flush=True)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--suites",nargs="+",choices=("sim","ade_compact","ade_full"),
                   default=("sim","ade_compact","ade_full"))
    args=p.parse_args()
    path=HERE/"certificate_results.csv"
    existing=[]
    if path.exists():
        with path.open(encoding="utf-8") as f:
            existing=list(csv.DictReader(f))
    for suite in args.suites:
        batch=simulation() if suite=="sim" else ade(suite=="ade_full")
        existing=[r for r in existing if r["suite"]!=suite] + batch
        with path.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(batch[0]));w.writeheader();w.writerows(existing)
        print(suite,len(batch),flush=True)


if __name__=="__main__":
    main()
