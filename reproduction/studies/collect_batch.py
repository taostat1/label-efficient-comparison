"""Collect every reported interval and label bill from the experiment outputs."""

import argparse
import csv
import json
from pathlib import Path
from collect import CASE, readcsv, doc, write_records, effective, check


def fixed(root, src):
    labs = []
    comparison = []
    for folder, narrow in (("fixed", False), ("width_fixed", True)):
        for file in sorted((root / "results" / folder).glob("*.csv")):
            lookup = {}
            path_rows = readcsv(file)
            for r in path_rows:
                d = r["domain"]
                native = d == "native"
                text = d == "text"
                rep = "two coordinates" if narrow else "native" if native else "projected"
                base = dict(
                    target="fixed",
                    dataset="GoEmotions" if text else "ADE20K",
                    representation=rep,
                    plan=r["plan"],
                    pool=int(r["pool"]),
                    path=int(r["path"]),
                    g=float(r["g"]),
                    d_A=20 if text else 390 if native else 22,
                    d_B=10 if narrow else 20 if text else 774 if native else 22,
                    reference=float(r["gap"]),
                )
                row = dict(
                    **base,
                    method=r["method"],
                    seed=effective(r["seed"]),
                    stream_id=r["seed"],
                    labels=int(r["total"]),
                    choice="AB"[int(r["choice"])],
                    lower=float(r["lower"]),
                    upper=float(r["upper"]),
                    draws=int(r["draws"]),
                    unrevealed=int(r["unknown"]),
                    comparison=int(r["comparison"]),
                    fallback=int(r["fallback"]),
                    epsilon0=r["epsilon0"],
                    epsilon_end=r["epsilon"],
                    approx=r["approx"],
                    mass=r["mass"],
                    loss_A=r["scoreA"],
                    loss_B=r["scoreB"],
                    working_norm=r["theta_norm"],
                    touched=int(r["whole"]) // (8 if text else 6),
                )
                check(row)
                assert row["covered"] == int(r["covered"]) and row["acceptable"] == int(r["acceptable"])
                if r["method"] == "batch":
                    lookup[base["path"], base["g"]] = base
                    labs.extend(
                        [
                            dict(row, method="lec"),
                            dict(row, method="whole", labels=int(r["whole"])),
                            dict(row, method="cap", labels=int(r["budget"])),
                        ]
                    )
                elif r["method"] == "frozen":
                    labs.append(row)
                else:
                    comparison.append(row)
            work = src / (
                "lec_1127_wide_matched"
                if narrow
                else "lec_1127_native_image"
                if native
                else "matched_equal"
            )
            fam = "attribution" if r["plan"] == "repeated" else "coverage"
            glob = f"{fam}_{'text' if text else 'image'}_*.json"
            names = [
                f
                for f in (work / "fixed_external/paths").glob(glob)
                if int(f.stem.rsplit("_", 1)[1]) == int(r["pool"])
            ]
            (file,) = names
            for x in doc(file):
                base = lookup[x["path"], float(x["g"])]
                m = x["method"].lower()
                add = dict(
                    **base,
                    method="certificate" if m == "completion" else m,
                    choice=x["choice"],
                    labels=x["labels"],
                    lower=x["lower"],
                    upper=x["upper"],
                    fallback=int(x["fallback"]),
                )
                assert (
                    abs(add["reference"] - x["target"]) < 1e-8
                    and sum(x["stage"].values()) == x["labels"]
                )
                check(add)
                labs.append(add)
    assert len(labs) == (840 + 120) * 8
    return labs, comparison


def population(root, src):
    rows = []
    audits = []
    for folder, narrow in (("population", False), ("width_population", True)):
        for f in sorted((root / "results" / folder).glob("case_*.csv")):
            i = int(f.stem.split("_")[-1])
            native = i == 8
            j = min(i, 7)
            top = (
                src
                / (
                    "lec_1127_native_image"
                    if native
                    else "lec_1127_wide_matched"
                    if narrow
                    else "matched_equal"
                )
                / "pop_external"
            )
            ad = doc(top / "audit" / f"{j}.json")
            lines = readcsv(f)
            base = dict(
                target="population",
                dataset="GoEmotions" if i < 4 else "ADE20K",
                plan=CASE[j],
                representation="two coordinates" if narrow else "native" if native else "projected",
                pool="",
                d_A=ad["width_A"],
                d_B=ad["width_B"],
                reference=ad["mean"],
                g=float(lines[0]["g"]),
                audit_se=ad["se"],
            )
            assert ad["replicates"] == 2048
            audits.append(
                dict(
                    **base,
                    loss_A=ad["risk_A"],
                    loss_B=ad["risk_B"],
                    audit_n=ad["replicates"],
                    epsilon0=lines[0]["epsilon0"],
                    penalty=1,
                )
            )
            for r in lines:
                row = dict(
                    **base,
                    path=int(r["group"]),
                    method="lec" if r["arm"] == "batch" else "frozen",
                    choice=r["choice"],
                    labels=int(r["total"]),
                    lower=float(r["lower"]),
                    upper=float(r["upper"]),
                    draws=int(r["blocks"]),
                    unrevealed=int(r["unknown"]),
                    comparison=int(r["comparison"]),
                    epsilon0=r["epsilon0"],
                    epsilon_end=r["epsilon"],
                    fallback=int(r["fallback"]),
                )
                check(row)
                assert row["covered"] == int(r["covered"]) and row["acceptable"] == int(r["accepted"])
                rows.append(row)
                if row["method"] == "lec":
                    rows.extend(
                        [
                            dict(row, method="whole", labels=int(r["whole"])),
                            dict(row, method="cap", labels=int(r["budget"])),
                        ]
                    )
            for h in range(6, 18):
                for x in doc(top / "results" / f"{j}_{h}.json")["records"]:
                    name = {
                        "direct_refits": "active_cv",
                        "active_testing": "at",
                        "completion": "certificate",
                    }.get(x["method"], x["method"])
                    row = dict(
                        **base,
                        path=h,
                        method=name,
                        labels=x["labels"],
                        lower=x["interval"][0],
                        upper=x["interval"][1],
                        choice=x["choice"],
                        draws=x["blocks"],
                    )
                    check(row)
                    rows.append(row)
    assert len(audits) == 13 and len(rows) == (108 + 48) * 8
    return rows, audits


def multi(root, src):
    data = []
    audits = []
    where = src / "lec_start_conditions_1129/retained_margin"
    for case, plan, ext, k, n in (
        ("image", "matched", "matched", 4, 6),
        ("long", "long", "long", 4, 6),
        ("text", "population", "pop", 3, 3),
    ):
        for i in range(n):
            for r in readcsv(root / "results/multiple" / f"{plan}_{i}.csv"):
                if float(r["g"]) not in ((0.005, 0.02) if case == "text" else (0.0025, 0.005)):
                    continue
                row = dict(
                    case=case,
                    K=k,
                    pool=i,
                    path=r["path"],
                    g=r["g"],
                    method={"LEC": "lec", "all": "all_pairs"}.get(r["arm"], r["arm"]),
                    labels=r["total"],
                    choice=r["choice"],
                    eligible=r["eligible"],
                    acceptable=r["accepted"],
                    excess=r["gap"],
                )
                data.append(row)
                if r["arm"] == "LEC":
                    data.append(dict(row, method="whole", labels=r["whole_object_bill"]))
            for x in readcsv(where / f"baselines_{ext}_{i}.csv"):
                if float(x["g"]) not in ((0.005, 0.02) if case == "text" else (0.0025, 0.005)):
                    continue
                base = dict(
                    case=case,
                    K=k,
                    pool=i,
                    path=x["path"],
                    g=x["g"],
                    method="refit" if x["method"] == "direct_betting" else x["method"],
                    choice=x["choice"],
                    eligible=x["eligible"],
                    acceptable=x["accepted"],
                    labels=x["total"],
                )
                if case != "text":
                    audits.append(dict(x, design=case))
                    if x["method"] == "certificate":
                        scores = list(map(float, x["losses"].split("|")))
                        data.append(
                            dict(
                                base,
                                method="refit",
                                labels=x["exact"],
                                choice=scores.index(min(scores)),
                                excess=0,
                                acceptable=1,
                            )
                        )
                data.append(base)
    return data, audits


def collect_results(root, dest):
    src = root / "experiments/shared_resource"
    led = dest / "ledgers"
    dest.mkdir(parents=True, exist_ok=True)
    f, order = fixed(root, src)
    p, a = population(root, src)
    m, ma = multi(root, src)
    for name, rows in (
        ("fixed", f),
        ("fully_revealed", order),
        ("population", p),
        ("population_audits", a),
        ("multirule", m),
        ("multirule_exact_audits", ma),
    ):
        write_records(led / (name + ".csv"), rows)
    pairs = [r for r in f + p if r["method"] == "lec" and r["representation"] != "two coordinates"]
    assert len(pairs) == 948
    write_records(dest / "two_rule_intervals.csv", pairs)
    write_records(
        dest / "multi_rule_choices.csv",
        [
            dict(
                case=r["case"],
                g=r["g"],
                rules=r["K"],
                pool=r["pool"],
                path=r["path"],
                selected=r["choice"],
                eligible=r["eligible"],
                excess=r["excess"],
                labels=r["labels"],
            )
            for r in m
            if r["method"] == "lec"
        ],
    )
    write_records(
        dest / "multi_rule_costs.csv",
        [{k: r[k] for k in ("case", "g", "pool", "path", "method", "labels")} for r in m],
    )
    sim = []
    for file in sorted((root / "results/sim").glob("pool-*.json")):
        for v in doc(file):
            base = {
                k: v[k]
                for k in (
                    "pool",
                    "width",
                    "alpha",
                    "lam",
                    "signal",
                    "seed",
                    "complete",
                    "initial",
                    "numerical_radius",
                )
            }
            base.update(reference=v["target"], g=0.01)
            for method, r in {
                "lec": v["lec"],
                "frozen": v["frozen"],
                "whole": dict(v["lec"], labels=v["whole"]),
                "cap": dict(v["lec"], labels=v["budget"]),
                **v.get("external", {}),
            }.items():
                row = dict(**base, method=method, **r)
                check(row)
                sim.append(row)
    assert sum(r["method"] == "lec" for r in sim) == 1640
    write_records(led / "simulations.csv", sim)
    where = src / "lec_start_conditions_1129/retained_margin"
    ss = [
        r
        for name in ("close", "wide", "weak")
        for file in (root / "results/multiple" / f"sim_{name}.csv", where / f"sim_all_{name}.csv")
        for r in readcsv(file)
    ]
    write_records(led / "simulation_multi.csv", ss)
    write_records(dest / "four_rule_simulation.csv", readcsv(where / "four_rule_simulation.csv"))
    eb = []
    for file in sorted(
        (src / "logistic_population_interval_control_20261118/results").glob("case_*.json")
    ):
        v = doc(file)
        for r in v["records"]:
            eb.append(
                dict(
                    case=CASE[v["case_index"]],
                    path=v["group"],
                    method=r["method"],
                    arm=r["arm"],
                    labels=r["labels"],
                    blocks=r["n"],
                    choice=r["choice"],
                    lower=r["L"],
                    upper=r["U"],
                    audit_se=r["audit_se"],
                    acceptable=int(r["acceptable_audit_mean"]),
                    covered=int(r["covered_audit_mean"]),
                )
            )
    write_records(led / "interval_comparisons.csv", eb)
    write_records(led / "interval_control.csv", [r for r in eb if r["arm"] == "eb_04"])
    pilots = [r for file in sorted((root / "results/pilot").glob("*.csv")) for r in readcsv(file)]
    assert len(pilots) == 240
    write_records(led / "paid_anchor.csv", pilots)
    doses = []
    start = []
    for plan, n in (("matched", 6), ("pop", 3)):
        for i in range(n):
            for r in readcsv(where / f"dose_{plan}_{i}.csv"):
                doses.append(dict(r, design=plan, order="prespecified"))
            if plan == "matched":
                for r in readcsv(where / f"{plan}_{i}.csv"):
                    start.append(dict(r, design=plan))
    write_records(led / "pilot_sizes.csv", doses)
    write_records(led / "startup.csv", start)
    return len(f), len(p), len(m), len(sim)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    q = cli.parse_args()
    print(collect_results(q.root.resolve(), q.output.resolve()))
