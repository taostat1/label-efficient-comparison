"""Validate the matched acquisition controls and build both real-data comparison tables."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent.parent
PRED = HERE.parent / "prediction"
CASES = ("T1", "T2", "T3", "T4", "V1", "V2", "V3", "V4")
CONTROLS = ("Whole-object purchases", "Fixed initial bound", "Fixed query budget")

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def path_key(r):
    return r["plan"], r["domain"], float(r["g"]), int(r["pool"]), int(r["rep"])

def control_row(title, groups, lec_means, digits):
    cells = []
    for values, minimum in zip(groups, lec_means):
        avg = mean(values)
        number = format(avg / 1000, f".{digits}f")
        if avg == minimum:
            number = r"\mathbf{" + number + "}"
        sd = format(stdev(values) / 1000, f".{digits}f")
        cells.append("$" + number + r"_{\color{gray}" + sd + "}$")
    return " & ".join([title] + cells) + r"\\"

def make_table(template, output, rows, caption):
    source = (PAPER / template).read_text(encoding="utf-8")
    # Input templates carry the external rows from evidence/prediction/render.py.
    # Replace any older control rows at the bottom of the tabular.
    body, rest = source.split(r"\bottomrule", 1)
    body = body.split(r"\ablationrule", 1)[0].rstrip()
    after_tabular = rest.split(r"\caption{", 1)[0]
    label = rest.split(r"\label{", 1)[1]
    result = body + "\n" + r"\ablationrule" + "\n" + "\n".join(rows)
    result += "\n" + r"\bottomrule" + after_tabular + r"\caption{" + caption + "}\n" + r"\label{" + label
    (PAPER / output).write_text(result, encoding="utf-8")

def render_fixed():
    paths = {path_key(r): r for r in read(PRED/"fixed_paths.csv")}
    allocations = {path_key(r): r for r in read(HERE/"real_fixed_budget.csv")}
    exact = {path_key(r): r for r in read(HERE/"real_fixed_paths.csv")}
    assert len(paths) == 480 and paths.keys() == exact.keys() == allocations.keys()
    groups = defaultdict(lambda: defaultdict(list))
    audit = [0, 0]
    for key, path in paths.items():
        family, domain, tolerance, pool, rep = key
        allocation, reference = allocations[key], exact[key]
        lec, frozen = int(path["labels"]), int(path["frozen"])
        whole, budget = int(allocation["whole_objects"]), int(allocation["fixed_budget"])
        total = int(reference["exact_labels"])
        assert lec <= min(frozen, whole, budget) and max(frozen, whole, budget) <= total
        assert whole % int(reference["attributes"]) == 0
        assert path["fallback"] == "False" and int(path["draws"]) <= 32768
        target = float(path["exact_gap"])
        audit[0] += path["acceptable"] == "True"
        audit[1] += target <= tolerance if reference["frozen_choice"] == "A" else target >= -tolerance
        groups[key[:3]][pool].append((lec, whole, frozen, budget))
    cols = [(p,d,g) for p in ("repeated","coverage") for d,g in
            (("image",.0025),("image",.00375),("image",.005),("text",.005))]
    cells = {name: [] for name in ("LEC",) + CONTROLS}
    for col in cols:
        by_pool = groups[col]
        assert len(by_pool) == 20 and all(len(v) == 3 for v in by_pool.values())
        for i, name in enumerate(cells):
            cells[name].append([mean(r[i] for r in runs) for runs in by_pool.values()])
    minimum = [mean(values) for values in cells["LEC"]]
    rows = [control_row(n,cells[n],minimum,2) for n in CONTROLS]
    make_table("attribution_table.tex","real_fixed_comparison.tex",rows,
               "Distinct labels purchased (thousands). Every row includes final training. "
               "In the full-coverage columns, each baseline adds only final training labels still missing "
               "after comparison. Entries average 20 pool means, each based on three paths. "
               "Grey subscripts give the standard deviation of the pool means. Bold marks the lowest "
               "unrounded mean, including ties. Each row below the dashed line changes one component of LEC.")
    print("Fixed CV: 480 matched paths; LEC and frozen acceptable:",audit)

def render_population():
    trials = read(PRED/"population_paths.csv")
    audits = {(r["case"],int(r["group"])): r for r in read(PRED/"population_audits.csv")}
    allocations = {(r["case"],int(r["group"])):r for name in CASES for r in read(HERE/f"real_arms_{name}.csv")}
    traces = defaultdict(list)
    for r in read(HERE/"real_population_trace.csv"):
        traces[r["case"],int(r["group"])].append(r)
    assert len(trials) == len(audits) == len(allocations) == 96 and allocations.keys()==audits.keys()==traces.keys()
    groups = defaultdict(list)
    for trial in trials:
        key = trial["case"], int(trial["group"])
        g = float(audits[key]["g"])
        target = float(audits[key]["independent_audit"])
        replay = allocations[key]
        n = int(replay["lec"])
        assert replay["seed"]==audits[key]["seed"] and n==int(trial["labels"])
        assert int(replay["blocks"])==int(trial["blocks"])
        whole = int(replay["whole"])
        budget = int(replay["cap"])
        assert whole==int(replay["attributes"])*int(replay["touched"]) and whole >= n
        assert int(replay["cap_n"])==32768 and budget>=n
        eps = float(replay["epsilon"])
        low, high = float(replay["raw_low"])-eps, float(replay["raw_high"])+eps
        assert low<=target<=high and replay["cap_choice"]==trial["choice"]
        assert high<=g if trial["choice"]=="A" else low>=-g
        for k,r in enumerate(traces[key]):
            assert int(r["blocks"]) == 256*2**k and r["seed"] == audits[key]["seed"]
            eps0 = float(r["epsilon_0"])
            lo, hi = float(r["jlo"])-eps0, float(r["jhi"])+eps0
            if lo < -g and hi > g:
                continue
            assert lo <= target <= hi
            frozen = int(r["total_if_known"])
            assert frozen==int(trial["late_update_cost"]) and frozen>=n
            groups[key[0]].append((n, whole, frozen, budget))
            break
        else:
            raise AssertionError(f"Frozen control unresolved on {key}")
    assert all(len(groups[c])==12 for c in CASES)
    minimum=[mean(r[0] for r in groups[c]) for c in CASES]
    rows=[control_row(name,[[r[i] for r in groups[c]] for c in CASES],minimum,1)
          for i,name in enumerate(CONTROLS,1)]
    make_table("population_comparison_table.tex","real_population_comparison.tex",rows,
               "Distinct labels (thousands), including final training, over 12 paths per setting "
               "(SD in grey). Savings use the least costly external method in each column. "
               "Below the dashed line, the three controls use the same random training sets, "
               "test objects and final samples as LEC. The fixed budget is 32,768 blocks.")
    print("Population: 96 matched paths; all controls supported choices within tolerance of the audit means.")

if __name__ == "__main__":
    render_fixed()
    render_population()
