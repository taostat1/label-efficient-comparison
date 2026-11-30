"""Build the manuscript's experimental tables from the adjacent verified path extracts."""
import csv
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent
PAPER = DATA.parent.parent

def data(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def write(name, lines):
    (PAPER / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

def summary(values):
    return stats.mean(values), stats.stdev(values)

def table(name, headers, panels, caption, label, digits=0, scale=1, size="small"):
    width = len(panels[0][1][0][1])
    lines = [r"\begin{table}[htbp]\centering" + "\\" + size,
             r"\setlength{\tabcolsep}{" + (".8pt" if name=="attribution_table.tex" else "2pt") + r"}\renewcommand{\arraystretch}{1.08}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "r"*width + r"@{}}\toprule"]
    for panel, rows in panels:
        if panel:
            lines.extend([panel, headers])
        else:
            lines.append(headers)
        best = [min(row[1][k][0] for row in rows if row[2] != "stat") for k in range(width)]
        for title, cells, kind in rows:
            if kind == "control":
                lines.append(r"\ablationrule")
            if kind == "stat":
                out = [f"{v[0]:.1f}" for v in cells]
            else:
                out=[]
                for k,(m,s) in enumerate(cells):
                    val = f"{m / scale:.{digits}f}"
                    if abs(m - best[k]) < 1e-9:
                        val = r"\mathbf{" + val + "}"
                    out.append("$" + val + r"_{\color{gray}" + f"{s/scale:.{digits}f}" + "}$")
            lines.append(title + " & " + " & ".join(out) + r"\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule\end{tabular*}"
    write(name, lines + [r"\caption{" + caption + "}", r"\label{" + label + "}", r"\end{table}"])

fixed = data("fixed_paths")
simulation = data("simulation_paths")
pop = data("population_paths")
ext = data("baselines")
names = {
    "active_cv":r"Active CV \tablesource{zrnic2024}",
    "at":r"AT \tablesource{kossen2021}", "ams":r"AMS \tablesource{hara2024}",
    "certificate":r"Certificate \tablesource{kuboyama2026certificates}",
    "direct_refits":r"Direct refits \tablesource{bates2024cv}",
    "lec":r"\textbf{LEC}", "frozen":r"Fixed initial bound"}
def external(scope, keys):
    return {(tuple(r[k] for k in keys), r["method"]):(float(r["mean"]),float(r["sd"]))
            for r in ext if r["study"] == scope}

fixedkeys=[(f,d,g) for f in ("repeated","coverage") for d,g in
           [("image","0.0025"),("image","0.00375"),("image","0.005"),("text","0.005")]]
def pooled(key, field):
    f,d,g = key
    bins=defaultdict(list)
    for r in fixed:
        if (r["plan"],r["domain"],r["g"]) == key:
            bins[r["pool"]].append(int(r[field]))
    assert len(bins)==20 and set(map(len,bins.values()))=={3}
    return summary([stats.mean(v) for v in bins.values()])
fbase=external("fixed",["plan","domain","g"])
rows=[(names[m],[fbase[k,m] for k in fixedkeys],"") for m in ("active_cv","at","ams","certificate")]
rows.extend([(names['lec'],[pooled(k,'labels') for k in fixedkeys],""),(names['frozen'],[pooled(k,'frozen') for k in fixedkeys],"control")])
header = r""" & \multicolumn{4}{c}{Repeated random splits} & \multicolumn{4}{c}{Full validation coverage}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9} & \multicolumn{3}{c}{ADE20K} & Text & \multicolumn{3}{c}{ADE20K} & Text\\
Method \quad $g$ & .0025 & .00375 & .005 & .005 & .0025 & .00375 & .005 & .005\\\midrule"""
table("attribution_table.tex",header,[(None,rows)],"Distinct labels (thousands), including final training. Entries are means across 20 pools (SD in grey), with three paths per pool. Bold marks minima. The last row holds the initial prediction bound fixed and uses the same query sequence and cache.","tab:attribution",2,1000,"footnotesize")

sbase=external("simulation",["alpha","lam","signal"])
def simrows(keys):
    b=[(names[m],[sbase[k,m] for k in keys],"") for m in ("active_cv","at","ams","certificate")]
    b.append((names["lec"],[summary([int(r["labels"]) for r in simulation if r["width"]=="8" and (r["alpha"],r["lam"],r["signal"])==k]) for k in keys],""))
    return b
panels=[]
for a in ["0.1","0.6"]:
    heads=r"\multicolumn{1}{l}{Feature distance $\alpha=" + a + r"$} & \multicolumn{2}{c}{$\lambda=.25$} & \multicolumn{2}{c}{$\lambda=.5$} & \multicolumn{2}{c}{$\lambda=2$}\\"
    panels.append((heads,simrows([(a,l,s) for l in ["0.25","0.5","2.0"] for s in ["0.0","4.0"]])))
table("simulation_label_table.tex",r"Method \quad Signal $s$ & 0 & 4 & 0 & 4 & 0 & 4\\\midrule",panels,"Mean distinct labels over 100 independent pools per configuration, including final training (SD in grey). Bold marks the lowest unrounded mean, including ties.","tab:simulation_labels")
table("simulation_boundary_table.tex",r"Method \quad Signal $s$ & 0 & 4 & 0 & 4\\\midrule",[(r" & \multicolumn{2}{c}{$\alpha=.1$} & \multicolumn{2}{c}{$\alpha=.6$}\\",simrows([(a,"0.125",s) for a in ["0.1","0.6"] for s in ["0.0","4.0"]]))],r"Weak-penalty simulations at $\lambda=.125$, with the conventions of Table~" + r"\ref{tab:simulation_labels}.","tab:simulation_boundary")

codes=["T1","T2","T3","T4","V1","V2","V3","V4"]
pbase=external("population",["code"])
rows=[(names[m],[pbase[(k,),m] for k in codes],"") for m in ("direct_refits","at","ams","certificate")]
pcost=[summary([int(r["labels"]) for r in pop if r['case']==k]) for k in codes]
base_min=[min(row[1][i][0] for row in rows) for i in range(len(codes))]
savings=[100*(1-p[0]/b) for p,b in zip(pcost,base_min)]
rows += [(names["lec"],pcost,""),(r"LEC saving (\%)",[(s,0) for s in savings],"stat")]
table("population_comparison_table.tex",r"Method & T1 & T2 & T3 & T4 & V1 & V2 & V3 & V4\\\midrule",
      [(r" & \multicolumn{4}{c}{GoEmotions} & \multicolumn{4}{c}{ADE20K}\\\cmidrule(lr){2-5}\cmidrule(lr){6-9}",rows)],"Mean distinct labels (thousands) over 12 matched paths per setting, including final training (SD in grey). The saving uses the lowest unrounded baseline mean in each column.","tab:population_comparison",1,1000,"footnotesize")
# Figure 3 pairs each stopping decision with the objects in its final cache.
with (DATA.parent / "ablation" / "real_fixed_budget.csv").open(newline="") as handle:
    coverage = [row for row in csv.DictReader(handle) if row["plan"] == "coverage"]

def coverage_key(row):
    return row["domain"], float(row["g"]), int(row["pool"]), int(row["rep"])

decisions = {coverage_key(row): row for row in fixed if row["plan"] == "coverage"}
assert len(coverage) == len(decisions) == 240
assert {coverage_key(row) for row in coverage} == set(decisions)
groups = defaultdict(list)
for row in coverage:
    domain, g, pool, rep = key = coverage_key(row)
    stop = decisions[key]
    assert (row["seed"], row["draws"], row["lec"]) == (stop["seed"], stop["draws"], stop["labels"])
    r = int(row["attributes"])
    touched = int(row["touched"])
    bought = int(row["lec"])
    whole = r * touched
    assert whole == int(row["whole_objects"]) and 0 <= bought <= whole <= 4096 * r
    groups[domain, g].append((bought, whole - bought, r * (4096 - touched)))

settings = [("image", ".0025"), ("image", ".00375"), ("image", ".005"), ("text", ".005")]
bar_colors = (("figgold", "figink"), ("figteal", "white"), ("figuntouched", "figink"))
bars = [r"\begin{tikzpicture}[x=0.108cm,y=0.59cm,font=\rmfamily\small]"]
for index, (domain, tolerance) in enumerate(settings):
    y = len(settings) - 1 - index
    title = "ADE20K" if domain == "image" else "GoEmotions"
    shares = groups[domain, float(tolerance)]
    assert {(domain, float(tolerance), p, rep) for p in range(20) for rep in range(3)} <= set(decisions)
    assert len(shares) == 60
    total = 4096 * (6 if domain == "image" else 8)
    assert all(sum(counts) == total for counts in shares)
    bars.append(fr"\node[anchor=east] at (-1,{y}) {{{title}, $g={tolerance}$}};")
    x = 0.0
    for counts, (color, ink) in zip(zip(*shares), bar_colors):
        width = 100 * stats.mean(counts) / total
        bars.append(fr"\fill[{color}] ({x:.6f},{y-.41:.2f}) rectangle ({x+width:.6f},{y+.41:.2f});")
        bars.append(fr"\node[text={ink}] at ({x+width/2:.6f},{y}) {{{width:.1f}\%}};")
        x += width
    assert abs(x - 100) < 1e-8
write("full_coverage_bars.tikz", bars + [r"\end{tikzpicture}"])
diag=[r"\begin{table}[htbp]\centering\small",r"\begin{tabular}{@{}llrr@{}}\toprule",r"Plan & Dataset & Initial bound $\varepsilon_0$ & Largest observed $|\Delta_{\mathcal V}-T(x)|$\\\midrule"]
for f,fn in [('repeated','Repeated'),('coverage','Full coverage')]:
    for d,dn in [('image','ADE20K'),('text','GoEmotions')]:
        rr=[r for r in fixed if (r["plan"],r["domain"])==(f,d)]
        low=min(float(r['initial']) for r in rr); high=max(float(r['initial']) for r in rr); actual=max(float(r['actual_error']) for r in rr)
        def eng(x):
            a,e=f"{x:.2e}".split("e")
            return a+r"\times 10^{"+str(int(e))+"}"
        diag.append(fr"{fn} & {dn} & $[{low:.6f},{high:.6f}]$ & $"+eng(actual)+r"$\\")
write("diagnostic_results.tex",diag+[r"\bottomrule\end{tabular}",r"\caption{Public prediction bound across 20 pools and largest approximation error at the observed labels. The audit uses all labels after the decisions have been recorded.}\label{tab:geometry_diagnostic}",r"\end{table}"])


obj=json.loads((DATA/'objects.json').read_text())
object_rows=data("object_paths")
for domain in ("image","text"):
    matches=[r for r in object_rows if r["domain"]==domain]
    assert len(matches)==60
    for r in matches:
        tot=int(r["total_labels"])
        whole=int(r["touched_after_final"])*int(r["attributes"])
        assert whole == int(r["whole_object_labels"])
        assert whole-tot == int(r["differences_due_to_skipped_attributes"])
        assert 4096*int(r["attributes"])-whole == int(r["differences_due_to_untouched_objects"])
    for f in ("total_labels","differences_due_to_skipped_attributes","differences_due_to_untouched_objects"):
        assert abs(stats.mean(int(r[f]) for r in matches)-obj[domain][f])<1e-9

lines=[r"\begin{table}[htbp]\centering\small",r"\begin{tabular}{@{}lrrr@{}}\toprule",
       r"Setting & Late updates & Updates at eligible inspections & Earlier stops\\\midrule"]
for code in codes:
    rr=[r for r in pop if r["case"]==code]
    saved=sum(int(r["labels"])<int(r["late_update_cost"]) for r in rr)
    assert all(int(r["labels"])<=int(r["late_update_cost"]) for r in rr)
    if saved:
        old=stats.mean(int(r["late_update_cost"]) for r in rr)
        new=stats.mean(int(r["labels"]) for r in rr)
        lines.append(fr"{code} & {old:,.0f} & \textbf" + "{"+f"{new:,.0f}"+"} & "+f"{saved}/12" + r"\\")
write("population_cache_ablation_table.tex",lines+[r"\bottomrule\end{tabular}",r"\caption{Mean distinct labels when the cache-update schedule affected at least one path. The six remaining settings had identical purchases under both schedules. An update requires a cumulative betting interval that supports a choice before widening for approximation error.}\label{tab:population_cache_ablation}",r"\end{table}"])
