"""Rebuild the main and appendix comparisons from their matched path records."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
SHORT_IMAGE = (("image",.0025), ("image",.005))
MAIN_CASES = (("long",.0025), ("long",.005), ("text",.005), ("text",.02))
CASES = SHORT_IMAGE + MAIN_CASES
COMPARATORS = ("refit","active_cv","at","ams","certificate","shared_refit")
METHODS = (
    ("refit", r"Exact CV / direct refits \tablesource{bates2024cv}"),
    ("active_cv", r"Active CV \tablesource{zrnic2024}"),
    ("at", r"AT \tablesource{kossen2021}"), ("ams", r"AMS \tablesource{hara2024}"),
    ("certificate", r"Certificate \tablesource{kuboyama2026certificates}"),
    ("shared_refit","Refit with shared validation"),
    ("lec", r"\textbf{LEC}"), ("whole","Whole-object purchases"),
    ("fixed_bound","Fixed initial bound"), ("all_pairs","Query every active pair"),
    ("independent","Independent pair draws"),
)
IMAGE_RULES = ("projected Small","projected Base","native Small","native Base")


def read(name):
    with (HERE/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def records():
    data = defaultdict(dict)
    qualified = {}
    for row in read("scheduled_comparisons.csv"):
        case = row["case"],float(row["g"])
        pool,path = int(row["pool"]),int(row["path"])
        method = row["method"]
        assert case in CASES and method in dict(METHODS)
        assert (pool,path) not in data[case,method]
        data[case,method][pool,path] = int(row["total"]),bool(int(row["accepted"]))
        count = int(row["eligible"])
        assert qualified.get((case,pool),count)==count
        qualified[case,pool] = count
    for case in CASES:
        pools,paths = (3,4) if case[0]=="text" else (6,3)
        keys = {(p,h) for p in range(pools) for h in range(paths)}
        for m,_ in METHODS:
            if m in ("active_cv","shared_refit") and case[0]=="text":
                continue
            assert set(data[case,m]) == keys, (case,m)
        for key in keys:
            assert data[case,"whole"][key][0]>=data[case,"lec"][key][0]
            if case[0]=="text":
                assert data[case,"fixed_bound"][key] == data[case,"lec"][key]
    return data,qualified


def comparison_rows(cases, data, qualified, summary, *, show_shared_saving=False):
    def row(title,cells):
        return " & ".join([title,*cells])+r"\\"
    table = [row("Pools with one / several eligible",[
        "/".join(str(sum((n==1 if single else n>1) for (c,_),n in qualified.items() if c==case))
                 for single in (True,False)) for case in cases])+r"\midrule"]
    for m,title in METHODS:
        if m == "refit" and all(case[0] != "text" for case in cases):
            title = r"Exact CV \tablesource{bates2024cv}"
        if m=="whole":
            table.append(r"\ablationrule")
        cells=[]
        for case in cases:
            if (case,m) not in summary:
                cells.append("---")
                continue
            avg,sd=summary[case,m]
            value=f"{avg/1000:.2f}"
            if avg==min(v[0] for (c,_),v in summary.items() if c==case):
                value=r"\mathbf{"+value+"}"
            cells.append("$"+value+r"_{\color{gray}"+f"{sd/1000:.2f}"+"}$")
        table.append(row(title,cells))
        if m=="lec":
            savings = [100*(1-summary[case,m][0]/min(summary[case,b][0] for b in COMPARATORS if (case,b) in summary))
                       for case in cases]
            table.append(row(r"LEC saving (\%)",["$"+f"{p:.1f}"+"$" for p in savings]))
            table.append(row(r"LEC within $g$",[f"{sum(v[1] for v in data[case,m].values())}/{len(data[case,m])}"
                                               for case in cases]))
    if show_shared_saving:
        gains = [100*(1-summary[case,"lec"][0]/summary[case,"independent"][0]) for case in cases]
        table.append(row(r"Saving from shared draws (\%)",[f"{x:.1f}" for x in gains]))
    return table


def main():
    data,qualified = records()
    summary = {}
    for key,paths in data.items():
        groups = defaultdict(list)
        for (pool,_),(cost,_) in paths.items():
            groups[pool].append(cost)
        means = [mean(values) for values in groups.values()]
        summary[key] = mean(means),stdev(means)
    table = [r"\begin{table}[!htbp]\centering\footnotesize",
             r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{.94}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
             r" & \multicolumn{2}{c}{ADE20K, 32 splits} & \multicolumn{2}{c}{GoEmotions}\\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}Method \quad $g$ & .0025 & .005 & .005 & .02\\",
             *comparison_rows(MAIN_CASES,data,qualified,summary),
             r"\bottomrule\end{tabular*}",
             r"\caption{Mean distinct labels in thousands, including final training. Grey subscripts give standard deviations across pool means. Savings are relative to the least costly comparator above LEC in each column. Bold marks unrounded minima.}\label{tab:multi_real}",
             r"\end{table}"]
    (HERE.parents[1]/"multiple_real_table.tex").write_text("\n".join(table)+"\n",encoding="utf-8")
    short_table = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrr@{}}\toprule",
        r" & \multicolumn{2}{c}{ADE20K, 8 splits}\\",
        r"\cmidrule(l){2-3}Method \quad $g$ & .0025 & .005\\",
        *comparison_rows(SHORT_IMAGE,data,qualified,summary,show_shared_saving=True),
        r"\bottomrule\end{tabular*}",
    ]
    (HERE.parents[1]/"multiple_short_image_table.tex").write_text("\n".join(short_table)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
