"""Regenerate the two simulation tables from matched comparisons and controls."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
METHODS = (
    ("active_cv", r"Active CV \tablesource{zrnic2024}"),
    ("at", r"AT \tablesource{kossen2021}"),
    ("ams", r"AMS \tablesource{hara2024}"),
    ("certificate", r"Certificate \tablesource{kuboyama2026certificates}"),
    ("lec", r"\textbf{LEC}"),
    ("whole_objects", "Whole-object purchases"),
    ("frozen", "Fixed initial bound"),
    ("fixed_budget", "Fixed query budget"),
)


def config(row):
    return float(row["alpha"]), float(row["lam"]), float(row["signal"])


def read_estimates():
    estimates = {}
    with (HERE.parent/"prediction"/"baselines.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["study"] == "simulation":
                estimates[config(row), row["method"]] = float(row["mean"]), float(row["sd"])

    groups = defaultdict(dict)
    with (HERE/"sim_ablation_paths.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = config(row)
            pool = int(row["pool"])
            assert pool not in groups[key]
            assert int(row["lec"]) <= int(row["whole_objects"]) <= int(row["complete"])
            assert int(row["lec"]) <= int(row["frozen"]) <= int(row["complete"])
            assert int(row["lec"]) <= int(row["fixed_budget"]) <= int(row["complete"])
            assert int(row["frozen_acceptable"]) == 1
            groups[key][pool] = row

    assert len(groups) == 16
    for key, paths in groups.items():
        assert set(paths) == set(range(100))
        for method in ("lec", "whole_objects", "frozen", "fixed_budget"):
            counts = [int(row[method]) for row in paths.values()]
            estimates[key, method] = mean(counts), stdev(counts)
    return estimates


def render(estimates, panels, filename, label, caption):
    width = len(panels[0][1])
    size, spacing = (r"\footnotesize", "1.04") if label == "tab:simulation_labels" else (r"\small", "1.08")
    lines = [r"\begin{table}[htbp]\centering" + size,
             r"\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{" + spacing + "}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "r"*width + r"@{}}\toprule"]
    for i,(header, keys) in enumerate(panels):
        if i:
            lines.append(r"\midrule")
        lines.append(header)
        lines.append(r"Method \quad Signal $s$ & " + " & ".join(str(s) for _,_,s in keys) + r"\\\midrule")
        minima = {key: min(estimates[key,m][0] for m,_ in METHODS) for key in keys}
        for method, title in METHODS:
            if method == "whole_objects":
                lines.append(r"\ablationrule")
            cells = [title]
            for key in keys:
                average, sd = estimates[key, method]
                number = f"{average:.0f}"
                if average == minima[key]:
                    number = r"\mathbf{" + number + "}"
                cells.append("$" + number + r"_{\color{gray}" + f"{sd:.0f}" + "}$")
            lines.append(" & ".join(cells) + r"\\")
    lines.extend([r"\bottomrule\end{tabular*}", r"\caption{" + caption + "}",
                  r"\label{" + label + "}", r"\end{table}"])
    (PAPER / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    estimates = read_estimates()
    panels = []
    for alpha in (.1, .6):
        header = (r"Feature distance $\alpha=" + str(alpha) + r"$ & \multicolumn{2}{c}{$\lambda=.25$}"
                  r" & \multicolumn{2}{c}{$\lambda=.5$} & \multicolumn{2}{c}{$\lambda=2$}\\")
        panels.append((header, [(alpha, lam, s) for lam in (.25, .5, 2) for s in (0,4)]))
    render(estimates, panels, "simulation_label_table.tex", "tab:simulation_labels",
           "Distinct labels purchased, including final training. Entries give means over 100 pools, "
           "with standard deviations in grey. Bold marks the lowest unrounded mean, including ties. Below each dashed line, "
           "the three controls change the purchase unit, the approximation bound or the stopping rule.")
    weak_header = r" & \multicolumn{2}{c}{$\alpha=.1$} & \multicolumn{2}{c}{$\alpha=.6$}\\"
    weak_keys = [(alpha,.125,s) for alpha in (.1,.6) for s in (0,4)]
    render(estimates, [(weak_header, weak_keys)], "simulation_boundary_table.tex", "tab:simulation_boundary",
           r"Weak-penalty comparisons at $\lambda=.125$, with the three controls and reporting "
           r"conventions of Table~\ref{tab:simulation_labels}.")
