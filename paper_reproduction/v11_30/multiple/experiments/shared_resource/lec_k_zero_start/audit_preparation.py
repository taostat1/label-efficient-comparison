"""Replay the paid diagnostic after changing answers unavailable to each stage."""
from unittest.mock import patch

from compare import DEFAULT_CHECKS, EDGES, HERE, Metered, SHARED, TOLS, csv, np, path_seed, save_csv
import conditional_study as paid


def metered(function, *args):
    calls = []

    def provider(labels):
        meter = Metered(labels)
        calls.append(meter)
        return meter

    with patch.object(paid, "ArrayLabelProvider", provider):
        result = function(*args)
    assert len(calls) == 1
    return result, calls[0]


def flip_hidden(labels, bought):
    altered = labels.copy()
    altered.ravel()[~bought] = 1 - altered.ravel()[~bought]
    assert np.array_equal(altered.ravel()[bought], labels.ravel()[bought])
    return altered


def main():
    with (SHARED / "lec_k_image_diagnostics/all_paths.csv").open() as f:
        history = {(int(r["pool"]), int(r["path"]), float(r["g"])): r
                   for r in csv.DictReader(f) if r["method"] == "condition_cp"}
    rows = []
    for pool in range(6):
        designs, y, splits, finals = paid.read_pool(pool)
        (setup, eps), prep_meter = metered(paid.conditioned_design, designs, y, splits)
        bought = prep_meter.bought
        expected = np.zeros_like(y, dtype=bool)
        expected[np.unique(np.concatenate([train for train, _ in splits]))] = True
        assert np.array_equal(bought, expected.ravel())
        (alternate, eps2), same = metered(paid.conditioned_design, designs, flip_hidden(y,bought), splits)
        assert np.array_equal(bought, same.bought) and np.array_equal(eps, eps2)
        assert all(np.array_equal(setup[i],alternate[i]) for i in (0,1,2,4))
        assert all(np.array_equal(setup[3]["active_cv"][edge],alternate[3]["active_cv"][edge])
                   for edge in EDGES)
        plan = paid.cp_inputs(setup, eps)
        for h, final in enumerate(finals[:3]):
            seed = path_seed(pool,h)
            draws = plan[0].draw(seed, DEFAULT_CHECKS[-1])
            for g in TOLS:
                args = (plan,setup[0],draws,designs)
                item, meter = metered(paid.coupled_cp,*args,y,splits,final,g)
                before_fit=meter.prefix_mask(item["total"]-item["final_new"])
                replay, check = metered(paid.coupled_cp,*args,flip_hidden(y,before_fit),splits,final,g)
                assert replay == item and np.array_equal(check.order[:check.spent],meter.order[:meter.spent])
                old = history[pool,h,g]
                for key in ("choice","total","training_new","validation_new","final_new"):
                    assert item[key] == int(old[key])
                assert item["total"] == sum(item[k] for k in ("training_new","validation_new","final_new"))
                rows.append(dict(pool=pool,path=h,seed=seed,g=g,**item,
                                 flipped_before_comparison=int((~bought).sum()),
                                 flipped_before_final_fit=int((~before_fit).sum())))
        print("Metered paid preparation and replayed pool",pool,flush=True)
    save_csv(HERE / "paid_audit.csv", rows)


if __name__ == "__main__":
    main()
