"""Change every label still hidden at selection, including labels bought for the final fit."""
from compare import EDGES, HERE, Metered, TMP, TOLS, choose, csv, np, path_seed, read_pool, save_csv
from audit_preparation import flip_hidden


def main():
    rows = []
    for plan in ("short","long"):
        for pool in range(6):
            z,y,splits,finals = read_pool(pool,full_plan=plan=="long")
            with (HERE/f"{plan}_{pool}.csv").open() as file:
                archived = {(int(r["path"]),float(r["g"])):r for r in csv.DictReader(file)
                            if r["method"]=="lec" and r["draws"]=="shared"}
            with np.load(TMP/f"draws_{plan}_{pool}.npz") as bank:
                params={e:bank[f"params_{j}"] for j,e in enumerate(EDGES)}
                for h,final in enumerate(finals[:3]):
                    draws={e:bank[f"shared_{h}_{j}"] for j,e in enumerate(EDGES)}
                    for g in TOLS:
                        meter=Metered(y)
                        result=choose(z,splits,params,draws,meter,final,g,"lec")
                        old=archived[h,g]
                        assert all(result[k]==int(old[k]) for k in ("total","choice","comparison","last_look"))
                        before=meter.prefix_mask(result["comparison"])
                        counter=Metered(flip_hidden(y,before))
                        replay=choose(z,splits,params,draws,counter,final,g,"lec")
                        assert result==replay
                        assert np.array_equal(meter.order[:meter.spent],counter.order[:counter.spent])
                        rows.append(dict(plan=plan,pool=pool,path=h,seed=path_seed(pool,h),g=g,
                                         selected=result["choice"],last_look=result["last_look"],
                                         at_selection=result["comparison"],final_new=result["final_new"],
                                         total=result["total"],flipped_at_selection=int((~before).sum()),
                                         ledger_hash=result["ledger_hash"]))
            print("Verified decisions before final labels",plan,pool,flush=True)
    save_csv(HERE/"decision_audit.csv",rows)


if __name__=="__main__":
    main()
