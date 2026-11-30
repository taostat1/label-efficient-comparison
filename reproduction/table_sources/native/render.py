"""Generate matched native-image columns and the separate text-width comparison."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
PLANS = ("repeated", "coverage")
G = (.0025, .00375, .005)
CONTROLS = ("Whole-object purchases", "Fixed initial bound", "Fixed query budget")
METHODS = ("Active CV", "AT", "AMS", "Certificate", "LEC", *CONTROLS)
POP_METHODS = ("Direct refits", *METHODS[1:])
END = r"\\"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, lines):
    (PAPER/name).write_text("\n".join(lines)+"\n", encoding="utf-8")


def summarize(name):
    groups = defaultdict(dict)
    population = name == "population"
    expected = {("", n) for n in range(6,18)} if population else {(str(pool),p) for pool in range(20) for p in range(3)}
    for r in read(HERE/f"{name}_paths.csv"):
        assert (int(r["d_A"]),int(r["d_B"])) == (390,774)
        idx = (r["pool"],int(r["path"]))
        cell = groups[r["plan"],float(r["g"]),r["method"]]
        assert idx not in cell and int(r["labels"]) >= 0
        cell[idx] = r
    summaries = {}
    methods = POP_METHODS if population else METHODS
    settings = [("V4",.005)] if population else [(p,g) for p in PLANS for g in G]
    assert len(groups) == len(settings)*len(methods)
    for plan,g in settings:
        for method in methods:
            cell = groups[plan,g,method]
            assert set(cell) == expected
            if population:
                costs = [int(r["labels"]) for r in cell.values()]
            else:
                costs = [mean(int(cell[str(p),k]["labels"]) for k in range(3)) for p in range(20)]
            count = valid = cover = 0
            for r in cell.values():
                target, low, high = map(float,(r["target"],r["lower"],r["upper"]))
                a = r["choice"]
                assert a in ("A","B","unresolved")
                if a in ("A","B"):
                    count += 1
                    assert high<=g if a=="A" else low>=-g
                    valid += target<=g if a=="A" else target>=-g
                cover += low <= target <= high
            summaries[plan,g,method] = dict(mean_labels=mean(costs),sd=stdev(costs),resolved=count,
                    valid=valid,covered=cover,paths=len(expected))
    with (HERE/f"{name}_summary.csv").open("w",encoding="utf-8",newline="") as f:
        out=csv.DictWriter(f, fieldnames=("plan","g","method",*next(iter(summaries.values()))))
        out.writeheader()
        for (plan,g,m), summary in summaries.items():
            out.writerow(dict(plan=plan,g=g,method=m,**summary))
    return summaries


def numeric(mean_labels,sd,minimum,digits):
    s = format(mean_labels / 1000, f".{digits}f")
    if mean_labels == minimum:
        s = r"\mathbf{" + s + "}"
    return "$" + s + r"_{\color{gray}" + format(sd / 1000, f".{digits}f") + "}$"


def entries(summary, settings, method, population=False):
    result = []
    methods = POP_METHODS if population else METHODS
    for plan,g in settings:
        avg = {m:summary[plan,g,m]["mean_labels"] for m in methods}
        s = summary[plan,g,method]
        result.append(numeric(s["mean_labels"],s["sd"],min(avg.values()),1 if population else 2))
    return result


def parse_table(path, methods):
    rows, labels = {}, {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.endswith(END):
            continue
        row = line[:-2].split(" & ")
        label = row[0]
        for method in (*methods,"LEC saving"):
            if label == r"\textbf{LEC}" and method == "LEC" or label == method or label.startswith(method+" "):
                if method == "LEC" and label.startswith("LEC saving"):
                    continue
                rows[method] = row[1:]
                labels[method] = label
                break
    assert set(methods).issubset(rows) and all(len(rows[m]) == 8 for m in methods)
    return rows, labels


def qualifying_rules(gap, tolerance):
    if gap < -tolerance:
        return "A"
    if gap > tolerance:
        return "B"
    return "A,B"


def fixed_eligibility():
    pools = defaultdict(dict)
    sources = (
        (HERE.parent/"prediction"/"fixed_paths.csv", "exact_gap"),
        (HERE/"fixed_paths.csv", "target"),
    )
    for source, gap_column in sources:
        for row in read(source):
            if row.get("method", "LEC") != "LEC":
                continue
            g = float(row["g"])
            cell = pools[row["plan"], row.get("domain", "native"), g]
            rules = qualifying_rules(float(row[gap_column]), g)
            assert cell.setdefault(row["pool"], rules) == rules
    counts = {}
    for key, cell in pools.items():
        assert len(cell) == 20 and "B" not in cell.values()
        counts[key] = (sum(rules == "A" for rules in cell.values()),
                       sum(rules == "A,B" for rules in cell.values()))
    return counts


def population_eligibility():
    cells = defaultdict(set)
    for row in read(HERE.parent/"prediction"/"population_audits.csv"):
        cells[row["case"]].add(qualifying_rules(float(row["independent_audit"]), float(row["g"])))
    for row in read(HERE/"population_paths.csv"):
        if row["method"] == "LEC":
            cells["V4 native"].add(qualifying_rules(float(row["target"]), float(row["g"])))
    order = ("T1", "T2", "T3", "T4", "V1", "V2", "V3", "V4", "V4 native")
    assert set(cells) == set(order) and all(len(cell) == 1 for cell in cells.values())
    return ["$"+next(iter(cells[case]))+"$" for case in order]


def fixed_table(s):
    old, labels = parse_table(PAPER/"real_fixed_comparison.tex",METHODS)
    counts = fixed_eligibility()
    tables = (
        ("combined_fixed_comparison.tex", "tab:attribution",
         "Label purchases under repeated random splits."),
        ("combined_coverage_comparison.tex", "tab:full_coverage_counts",
         "Label purchases when each object enters validation once."),
    )
    for i, (plan, (filename, label, title)) in enumerate(zip(PLANS, tables)):
        lines = [r"\begin{table}[htbp]\centering\footnotesize",
            r"\setlength{\tabcolsep}{1pt}\renewcommand{\arraystretch}{1.05}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}\toprule",
            r" & \multicolumn{3}{c}{ADE20K, projected} & \multicolumn{3}{c}{ADE20K, native} & GoEmotions\\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}Method \quad $g$ & .0025 & .00375 & .005 & .0025 & .00375 & .005 & .005\\"]
        cells = [(domain, g) for domain in ("image", "native") for g in G] + [("text", .005)]
        pool_pairs = [counts[plan, domain, g] for domain, g in cells]
        lines.append(" & ".join(["Pools with $A$ only / both",
            *(f"{only_a}/{both}" for only_a, both in pool_pairs)])+END+r"\midrule")
        start = i*4
        for m in METHODS:
            if m == CONTROLS[0]:
                lines.append(r"\ablationrule")
            numbers = old[m][start:start+3] + entries(s,[(plan,g) for g in G],m) + [old[m][start+3]]
            lines.append(" & ".join([labels[m],*numbers])+END)
        caption = (title + " The first row counts pools where only $A$ qualifies and where both qualify. "
                   "Mean label counts in thousands include final training. "
                   "Grey subscripts give standard deviations across 20 pool means, each based on three paths. "
                   "Bold marks minima. Ablations follow the~dashed~line.")
        lines.extend([r"\bottomrule\end{tabular*}", r"\caption{"+caption+r"}\label{"+label+"}",r"\end{table}"])
        save(filename,lines)


def population_table(s):
    old, labels = parse_table(PAPER/"real_population_comparison.tex",POP_METHODS)
    lines = [r"\begin{table}[htbp]\centering\footnotesize",
        r"\setlength{\tabcolsep}{.45pt}\renewcommand{\arraystretch}{1.06}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}\toprule",
        r" & \multicolumn{4}{c}{GoEmotions} & \multicolumn{5}{c}{ADE20K}\\\cmidrule(lr){2-5}\cmidrule(lr){6-10}",
        r"Method & T1 & T2 & T3 & T4 & V1 & V2 & V3 & \shortstack{V4\\projected} & \shortstack{V4\\native}\\",
        " & ".join(["Rules at audit mean", *population_eligibility()])+END+r"\midrule"]
    for m in POP_METHODS:
        if m == CONTROLS[0]:
            lines.append(r"\ablationrule")
        lines.append(" & ".join([labels[m],*old[m],*entries(s,[("V4",.005)],m,True)])+END)
        if m == "LEC":
            external = min(s["V4",.005,k]["mean_labels"] for k in POP_METHODS[:4])
            saving = 100*(1-s["V4",.005,"LEC"]["mean_labels"]/external)
            lines.append(" & ".join([labels["LEC saving"],*old["LEC saving"],f"{saving:.1f}"])+END)
    lines.extend([r"\bottomrule\end{tabular*}",
        r"\caption{Distinct labels in thousands, including final training, over 12 paths per setting. Grey subscripts give standard deviations. V4 compares the same encoders with projected or native features. Savings use the lowest external mean in each column. All three controls share LEC's training sets, test objects and final samples.}\label{tab:population_comparison}",r"\end{table}"])
    save("combined_population_comparison.tex",lines)


def text_sensitivity():
    prev = HERE.parent/"wide"
    f = {(r["setting"],r["method"]):r for r in read(prev/"fixed_summary.csv")}
    p = {(r["setting"],r["method"]):r for r in read(prev/"population_summary.csv")}
    sets = [(f,"repeated/text/0.005"),(f,"coverage/text/0.005"),*[(p,"T"+str(i)) for i in range(1,5)]]
    _, labels = parse_table(PAPER/"real_fixed_comparison.tex",METHODS)
    lines = [r"\begin{table}[htbp]\centering\footnotesize",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule",
        r" & \multicolumn{2}{c}{Fixed CV} & \multicolumn{4}{c}{Population risk}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}Method & Repeated & Coverage & T1 & T2 & T3 & T4\\\midrule"]
    for i,m in enumerate(METHODS):
        if m == CONTROLS[0]:
            lines.append(r"\ablationrule")
        label = labels[m] if i else r"Active CV / direct refits"
        cells = []
        for src,key in sets:
            methods = METHODS if src is f else POP_METHODS
            row = src[key,methods[i]]
            lo = min(float(src[key,k]["mean_labels"]) for k in methods)
            cells.append(numeric(float(row["mean_labels"]),float(row["sd"]),lo,2 if src is f else 1))
        lines.append(" & ".join([label,*cells])+END)
    lines.extend([r"\bottomrule\end{tabular*}",r"\caption{GoEmotions sensitivity to reducing rule $B$ to two projected coordinates. The rules fit 20 and 10 coefficients. Label counts in thousands include final training. The first row uses Active CV \citep{zrnic2024} on fixed splits and paired refits \citep{bates2024cv} for population risk. Standard deviations are across pool means for fixed CV and across paths for population risk.}\label{tab:cache_ablation}",r"\end{table}"])
    save("text_width_comparison.tex",lines)


def diagnostics():
    raw = read(HERE/"fixed_designs.csv")
    template = (PAPER/"diagnostic_results.tex").read_text(encoding="utf-8")
    lines = []
    for line in template.splitlines():
        if " & ADE20K &" in line:
            lines.append(line.replace(" & ADE20K &"," & ADE20K, projected &"))
            plan = "repeated" if line.startswith("Repeated &") else "coverage"
            cases = [r for r in raw if r["plan"] == plan]
            assert len(cases) == 20
            bounds = [float(r["epsilon0"]) for r in cases]
            errors = [abs(float(r["approx_gap"])-float(r["exact_gap"])) for r in cases]
            lo, hi = min(bounds)*1e6,max(bounds)*1e6
            coeff,power = f"{max(errors):.2e}".split("e")
            lines.append(line.split(" & ")[0]+r" & ADE20K, native & $["+f"{lo:.2f},{hi:.2f}"+r"]\times 10^{-6}$ & $"+coeff+r"\times 10^{"+str(int(power))+"}$"+END)
        else:
            lines.append(line)
    save("combined_diagnostic_results.tex",lines)


if __name__ == "__main__":
    fixed_table(summarize("fixed"))
    population_table(summarize("population"))
    text_sensitivity()
    diagnostics()
