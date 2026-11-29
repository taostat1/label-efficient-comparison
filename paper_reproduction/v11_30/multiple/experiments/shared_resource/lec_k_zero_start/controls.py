"""Reproduce the paper's existing billing controls on the longer fixed-CV plan."""
import argparse
from compare import (EDGES,HERE,Metered,TMP,TOLS,choose,csv,np,path_seed,read_pool,save_csv)


def run(pool):
    z,y,splits,finals=read_pool(pool,full_plan=True)
    rows=[]
    with np.load(TMP/f"draws_long_{pool}.npz") as bank:
        params={e:bank[f"params_{j}"] for j,e in enumerate(EDGES)}
        for h,final in enumerate(finals[:3]):
            streams={e:bank[f"shared_{h}_{j}"] for j,e in enumerate(EDGES)}
            for g in TOLS:
                base=choose(z,splits,params,streams,Metered(y),final,g,"lec",billing=True)
                frozen=choose(z,splits,params,streams,Metered(y),final,g,"lec",refine=False)
                for m,cost,j in (("whole",base["whole"],base["choice"]),("cap",base["cap"],base["choice"]),
                                 ("fixed_bound",frozen["total"],frozen["choice"])):
                    rows.append(dict(plan="long",pool=pool,path=h,seed=path_seed(pool,h),g=g,
                                     method=m,total=int(cost),choice=int(j),
                                     checked_base=base["total"],checked_hash=base["ledger_hash"]))
    save_csv(HERE/f"controls_{pool}.csv",rows)
    print("Recorded existing controls",pool,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pools",type=int,nargs="+",default=list(range(6)))
    for i in p.parse_args().pools:
        run(i)
