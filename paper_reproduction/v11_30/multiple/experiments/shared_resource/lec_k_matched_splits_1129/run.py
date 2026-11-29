"""Fixed-size ADE20K split-count comparison using the first eight original splits."""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
sys.path.insert(0, str(SHARED / "lec_k_scheduling_1129"))
from fixed import replay

sys.path.insert(0, str(SHARED / "lec_k_zero_start"))
from streams import DEFAULT_CHECKS, EDGES, PENALTY, full_prep, np, path_seed, read_pool
from compare import (ArrayLabelProvider, Metered, active_run, audit, choose, prepare_certificate,
                     refit_design, run_certificate, shared_evaluation)

TOLERANCES = (.0025, .005)


def run_pool(pool):
    designs, labels, original_splits, finals = read_pool(pool, full_plan=True)
    splits = original_splits[:8]
    assert len(original_splits) == 32 and len(splits) == 8 and finals.shape == (3, 128)
    assert all(len(train) == len(valid) == 128 and not np.intersect1d(train, valid).size
               for train, valid in splits)
    assert labels.shape[1] == 6
    train_union = np.unique(np.concatenate([train for train, valid in splits]))
    cv_union = np.unique(np.concatenate([ids for split in splits for ids in split]))
    results = []

    def add(method, choice, total, pure_validation, *, draws="", branch=""):
        assert 0 <= pure_validation <= total <= full_cost
        assert total - pure_validation <= training_and_final
        results.append(dict(pool=pool, path=path, seed=seed, g=g, method=method,
                            choice=int(choice), total=int(total), pure_validation=int(pure_validation),
                            train_or_final=int(total - pure_validation), train_union=train_cost,
                            training_and_final=training_and_final, exact=full_cost,
                            draws=draws, branch=branch))

    # Recompute the polynomial for these eight splits. The 32-split streams
    # estimate a different CV score even on the same objects and path seeds.
    bank = full_prep(designs, splits, pool)
    params = {edge: bank[f"params_{j}"] for j, edge in enumerate(EDGES)}
    train_cost = len(train_union) * labels.shape[1]
    memo = {}
    for path, final in enumerate(finals):
        seed = path_seed(pool, path)
        full_cost = len(np.union1d(cv_union, final)) * labels.shape[1]
        training_and_final = len(np.union1d(train_union, final)) * labels.shape[1]
        stream = {edge: bank[f"shared_{path}_{j}"] for j, edge in enumerate(EDGES)}
        for g in TOLERANCES:
            for mode in ("original", "first_batch"):
                rec = replay(params, stream, designs, labels, splits, final, DEFAULT_CHECKS,
                             PENALTY, g, mode, memo)
                if mode == "original":
                    # Compare the independently implemented research replay against
                    # the manuscript's original procedure, including its paid cache.
                    check = choose(designs, splits, params, stream, Metered(labels), final, g, "lec")
                    assert (rec["choice"], rec["total"], rec["draws"], rec["ledger"]) == (
                        check["choice"], check["total"], check["draw_count"], check["ledger_hash"])
                add(mode, rec["choice"], rec["total"], rec["pure_validation"],
                    draws=rec["draws"], branch=rec["branch"])

    # These methods pay for the complete CV training union on *each* path.
    prepared = refit_design(designs, labels, splits)
    assert np.array_equal(prepared[0], train_union)
    certificate = prepare_certificate(designs, splits, PENALTY, ArrayLabelProvider(labels))
    for path, final in enumerate(finals):
        seed = path_seed(pool, path)
        full_cost = len(np.union1d(cv_union, final)) * labels.shape[1]
        training_and_final = len(np.union1d(train_union, final)) * labels.shape[1]
        for g in TOLERANCES:
            for method in ("active_cv", "at", "ams"):
                choice, cost = active_run(prepared, designs, labels, final, seed, g, method)
                add(method, choice, cost, cost - training_and_final)
            metered = Metered(labels)
            cert = run_certificate(certificate, designs, PENALTY, metered, final, tolerance=g)
            assert cert["training"] == train_cost and cert["total_labels"] == metered.spent
            add("certificate", cert["choice"], cert["total_labels"], cert["total_labels"] - training_and_final)
            refit = shared_evaluation(prepared, designs, labels, final, seed, g)
            assert refit["training_new"] == train_cost
            add("shared_refit", refit["choice"], refit["total"], refit["total"] - training_and_final,
                branch=refit["branch"])

    # The exact target, rankings and eligibility are used only after purchasing.
    losses, errors = audit(designs, labels, splits)
    for row in results:
        g = row["g"]
        eligible = losses + errors - min(losses - errors) <= g
        optimistic = losses - errors - min(losses + errors) <= g
        assert np.array_equal(eligible, optimistic), "A rule is within solver error of the boundary."
        choice = row["choice"]
        row.update(eligible=int(sum(eligible)), accepted=int(eligible[choice]),
                   excess=float(losses[choice] - losses.min()),
                   losses=json.dumps(losses.tolist()), solver_error=max(errors))
    assert len(results) == len(finals) * len(TOLERANCES) * 7
    temp = HERE / f"pool_{pool}.partial.csv"
    with temp.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    temp.replace(HERE / f"pool_{pool}.csv")
    print(f"Pool {pool}: audited {len(results)} selections.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pools", nargs="+", type=int, choices=range(6))
    for pool_index in parser.parse_args().pools:
        run_pool(pool_index)
