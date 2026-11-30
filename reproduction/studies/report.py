"""Typeset the reported costs, audit counts and label shares from per-path ledgers."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev

FIXED=("active_cv","at","ams","certificate","lec","whole","frozen","cap")
TITLES=(r"Active CV \tablesource{zrnic2024}",r"AT \tablesource{kossen2021}",r"AMS \tablesource{hara2024}",
        r"Certificate \tablesource{kuboyama2026certificates}",r"\textbf{LEC}","Whole-object purchases","Fixed initial bound","Fixed query budget")
DIRECT=r"Direct refits \tablesource{bates2024cv}"
GS=(.0025,.00375,.005)
CASES=("T1","T2","T3","T4","V1","V2","V3","V4")
END=r"\\"
HD=r"\midrule"

def rows(directory,name):
    with (directory/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def at(rr,**opts):
    def included(r):
        return all((float(r[k])==v if isinstance(v,(int,float)) else r[k]==v) for k,v in opts.items())
    return [r for r in rr if included(r)]
def emit(path,lines):
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
def grp(rr,key="method"):
    out=defaultdict(list)
    for r in rr:out[r[key]].append(r)
    return out
def stats(rr,nested):
    if not rr:return None
    counts=[mean(int(r["labels"]) for r in part) for part in grp(rr,"pool").values()] if nested else [int(r["labels"]) for r in rr]
    return mean(counts),stdev(counts)
def tableline(title,cells,suffix=""):
    return " & ".join([title,*cells])+END+suffix
def numeric(avg,sd,best,digits,scale=1000):
    val=f"{avg/scale:.{digits}f}"
    if avg==best:val=r"\mathbf{"+val+"}"
    return "$"+val+r"_{\color{gray}"+f"{sd/scale:.{digits}f}"+"}$"
def summary_table(columns,kinds,precision,scale=1000,meth=FIXED,titles=TITLES,metrics=False):
    groups=[grp(c) for c in columns]
    vals=[{m:stats(v,n) for m,v in q.items()} for q,n in zip(groups,kinds)]
    best=[min(v[m][0] for m in meth if m in v) for v in vals]
    lines=[]
    for m,title in zip(meth,titles):
        if m=="whole":lines.append(r"\ablationrule")
        cells=[numeric(*v[m],low,dig,scale) if m in v else "---" for v,low,dig in zip(vals,best,precision)]
        lines.append(tableline(title,cells))
        if metrics and m=="lec":
            saving=[100*(1-v[m][0]/min(v[b][0] for b in meth[:meth.index("lec")] if b in v)) for v in vals]
            lines.append(tableline(r"LEC saving (\%)",[f"{a:.1f}" for a in saving]))
            if metrics=="multi":
                lines.append(tableline(r"LEC within $g$",[f'{sum(int(r["acceptable"]) for r in q[m])}/{len(q[m])}' for q in groups]))
    return lines
def template(layout,name,body,**repl):
    f=(layout/(name+".tex")).read_text(encoding="utf-8")
    f=f.replace("@ROWS@","\n".join(body))
    for k,v in repl.items():f=f.replace(f"@{k}@",v)
    return f
def fixedcols(rr,plan):
    return [at(rr,plan=plan,dataset="ADE20K",representation=d,g=g) for d in ("projected","native") for g in GS]+[at(rr,plan=plan,dataset="GoEmotions",representation="projected")]
def qualifiers(column):
    parts=grp(at(column,method="lec"),"pool")
    counts=dict(A=0,B=0,both=0)
    for pool,part in parts.items():
        diff=float(part[0]["reference"]);g=float(part[0]["g"])
        counts["A" if diff < -g else "B" if diff > g else "both"]+=1
    return "/".join(str(counts[s]) for s in ("A","B","both"))
def tex_sci(x,n=2):
    exp=f"{x:.{n}e}".split("e")
    return exp[0]+r"\times 10^{"+str(int(exp[1]))+"}"
def make_fig(out,ff):
    colors=(("figgold","figink"),("figteal","white"),("figuntouched","figink"))
    fig=[r"\begin{tikzpicture}[x=0.104cm,y=0.59cm,font=\rmfamily\small]"]
    for y,(ds,g,r) in zip((3,2,1,0),[("ADE20K",g,6) for g in GS]+[("GoEmotions",.005,8)]):
        part=at(ff,plan="coverage",representation="projected",method="lec",dataset=ds,g=g)
        shares=[mean(int(x["labels"])/(4096*r) for x in part),mean(int(x["touched"])/4096 for x in part),1]
        assert 0<shares[0]<=shares[1]<=1
        fig.append(r"\node[anchor=east] at (-1,"+str(y)+") {"+ds+r", $g="+str(g)[1:]+"$};")
        left=0
        for v,(color,text) in zip(shares,colors):
            hi=100*v
            fig.append(rf"\fill[{color}] ({left:.6f},{y-.41:.2f}) rectangle ({hi:.6f},{y+.41:.2f});")
            center=(left+hi)/2
            label=f"{hi-left:.1f}"+r"\%"
            if hi-left<6 and left==0 and y==0:
                fig.append(rf"\draw[figink,line width=.35pt] ({center:.4f},{y-.38}) -- ({center:.4f},{y-.69}) -- (-.2,{y-.69}) node[left,inner sep=1pt] {{{label}}};")
            elif hi-left<6 and color=="figteal" and y==0:
                fig.append(rf"\draw[figink,line width=.35pt] ({center:.4f},{y-.38}) -- ({center:.4f},{y-.69}) -- (5,{y-.69}) node[right,inner sep=1pt] {{{label}}};")
            elif hi-left<6 and left==0:
                fig.append(rf"\draw[figink,line width=.35pt] ({center:.4f},{y-.3}) -- ({center:.4f},{y-.63}) -- ++(1,0) node[right,inner sep=1pt] {{{label}}};")
            elif hi-left<6 and hi==100:
                fig.append(rf"\draw[figink,line width=.35pt] ({center:.4f},{y}) -- (101,{y}) node[right,inner sep=1pt] {{{label}}};")
            else:
                fig.append(rf"\node[text={text}] at ({center:.6f},{y}) {{{label}}};")
            left=hi
    emit(out/"full_coverage_bars.tikz",fig+[r"\end{tikzpicture}"])

def render(records,out,layout):
    out.mkdir(exist_ok=True,parents=True)
    def make(name,body,**parts):(out/(name+".tex")).write_text(template(layout,name,body,**parts),encoding="utf-8")
    ff=rows(records,"fixed"); pop=rows(records,"population");audit=rows(records,"population_audits");sim=rows(records,"simulations")
    for plan,name in (("coverage","combined_coverage_comparison"),("repeated","combined_fixed_comparison")):
        cols=fixedcols(ff,plan)
        assert all(len(at(c,method="lec"))==60 and len(c)==8*60 for c in cols)
        make(name,[tableline(r"Pools $A$ only / $B$ only / both",[qualifiers(c) for c in cols],HD),*summary_table(cols,[True]*7,[2]*7)])
    make_fig(out,ff)
    cols=[at(pop,plan=n,representation="projected") for n in CASES]+[at(pop,plan="V4",representation="native")]
    assert all(len(c)==8*12 for c in cols)
    elig=[]
    for c in cols:
        g=float(c[0]["g"]); gap=float(c[0]["reference"]);elig.append("$A,B$" if abs(gap)<=g else "$A$" if gap<0 else "$B$")
    make("combined_population_comparison",[tableline("Rules at audit mean",elig,HD),*summary_table(cols,[False]*9,[1]*9,titles=(DIRECT,*TITLES[1:]),metrics=True)])
    cols=[at(ff,dataset="GoEmotions",plan=n,representation="two coordinates") for n in ("repeated","coverage")]+[at(pop,plan=n,representation="two coordinates") for n in CASES[:4]]
    assert [len(c) for c in cols]==[480,480,96,96,96,96]
    make("text_width_comparison",summary_table(cols,[True]*2+[False]*4,[2]*2+[1]*4,titles=("Active CV / direct refits",*TITLES[1:])))
    d=[]
    for plan in ("repeated","coverage"):
        for ds,w in (("ADE20K","projected"),("ADE20K","native"),("GoEmotions","projected")):
            c=at(ff,dataset=ds,representation=w,plan=plan,method="lec")
            eps=[float(r["epsilon0"]) for r in c]; err=max(abs(float(r["reference"])-float(r["approx"])) for r in c)
            from math import floor,log10
            power=floor(log10(max(eps)))
            bounds=f"[{min(eps)/10**power:.2f},{max(eps)/10**power:.2f}]"+r"\times 10^{"+str(power)+"}"
            d.append(tableline("Repeated" if plan=="repeated" else "Full coverage",[ds+(", "+w if ds=="ADE20K" else ""),"$"+bounds+"$","$"+tex_sci(err)+"$"]))
    make("combined_diagnostic_results",d)
    # Config names, training sizes, penalties, interpolation and tolerances are fixed by the protocol.
    configs=[("Pooling",64,1,1),("Nearby pooling",64,1,.1),("Pooling",64,1,1),("Nearby pooling",64,1,.1),
             ("Attention heads",128,1,1),("Attention heads",128,1,1),("Nearby heads",128,1,.05),("Encoders",128,1,1)]
    cc=[]
    for n,setting in zip(CASES,configs):
        [r]=at(audit,plan=n,representation="projected")
        cc.append(tableline(n,[*map(str,setting),r["g"],"$"+f'{float(r["reference"]):.5f}'+"$","$"+tex_sci(float(r["audit_se"]),1)+"$"]))
    make("config_table",cc)
    block=lambda cols:summary_table(cols,[False]*len(cols),[0]*len(cols),1)
    part=[r for r in sim if r["width"]=="8"]
    panels=[block([at(part,alpha=a,lam=l,signal=s) for l in (.25,.5,2) for s in (0,4)]) for a in (.1,.6)]
    make("simulation_label_table",panels[0],ROWS2="\n".join(panels[1]))
    make("simulation_boundary_table",block([at(part,alpha=a,lam=.125,signal=s) for a in (.1,.6) for s in (0,4)]))
    eb=rows(records,"interval_control")
    e=[]
    for m,title in zip(("direct_refits","active_testing","ams"),(DIRECT,r"Active testing \tablesource{kossen2021}",TITLES[2])):
        cells=[]
        for n in CASES:
            group=at(eb,case=n,method=m)
            assert len(group)==12
            cells.append(f'{mean(int(x["labels"]) for x in group)/1000:.1f}')
        e.append(tableline(title,cells))
    make("population_interval_control_table",e)
    pilot_records = rows(records, "paid_anchor")
    pilot_rows = []
    for domain, name in (("text", "GoEmotions"), ("image", "ADE20K")):
        zero = at(pilot_records, domain=domain, mode="zero")
        paid = at(pilot_records, domain=domain, mode="pilot")
        zero_paths = {(r["pool"], r["path"]) for r in zero}
        paid_paths = {(r["pool"], r["path"]) for r in paid}
        if len(zero) != 60 or len(paid) != 60 or len(zero_paths & paid_paths) != 60:
            raise ValueError(f"Expected 60 matched pilot comparisons for {name}")
        [pilot_cost] = {r["pilot"] for r in paid}
        cells = [
            pilot_cost,
            f'{mean(float(r["coefnorm"]) for r in paid):.3f}',
            f'{mean(int(r["total"]) for r in zero):,.0f}',
            f'{mean(int(r["total"]) for r in paid):,.0f}',
            f'{sum(int(r["accepted"]) for r in paid)}/{len(paid)}',
        ]
        pilot_rows.append(tableline(name, cells))
    make("paid_anchor_table", pilot_rows)
    multi=rows(records,"multirule")
    names=("refit","active_cv","at","ams","certificate","shared_refit","lec","whole","frozen","all_pairs","independent")
    for name,cases in (("multiple_real_table",[("long",.0025),("long",.005),("text",.005),("text",.02)]),
                       ("multiple_short_image_table",[("image",.0025),("image",.005)])):
        cols=[at(multi,case=c,g=g) for c,g in cases]
        titles=(r"Exact CV / direct refits \tablesource{bates2024cv}" if cases[0][0]=="long" else r"Exact CV \tablesource{bates2024cv}",*TITLES[:4],"Refit with shared validation",TITLES[4],TITLES[5],TITLES[6],"Query every active pair","Independent pair draws")
        elig=[]
        for col,(c,g) in zip(cols,cases):
            rr=at(col,method="lec");assert len(rr)==(12 if c=="text" else 18)
            counts=[int(v[0]["eligible"]) for v in grp(rr,"pool").values()]
            elig.append(f"{counts.count(1)}/{sum(n>1 for n in counts)}")
        lines=[tableline("Pools with one / several eligible",elig,HD),*summary_table(cols,[True]*len(cols),[2]*len(cols),meth=names,titles=titles,metrics="multi")]
        if cases[0][0]=="image":
            saving=lambda c:100*(1-mean(int(x["labels"]) for x in at(c,method="lec"))/mean(int(x["labels"]) for x in at(c,method="independent")))
            lines.append(tableline(r"Saving from shared draws (\%)",[f"{saving(c):.1f}" for c in cols]))
        make(name,lines)
    ks=rows(records,"simulation_multi")
    sets=[("close",3),("close",5),("wide",3),("wide",5),("weak",3),("weak",5)]
    fmt=lambda x:f"{mean(x):.0f}"
    cells=[at(ks,setting=s,K=k) for s,k in sets]
    assert all(len(cell)==96 for cell in cells)
    lines=[]
    for title,mode,field in [("Exact CV","focus_g","exact"),("Refit certificate","focus_g","certificate"),("Focused LEC","focus_g","total"),("Query all pairs","all_g","total")]:
        if mode=="all_g":lines.append(r"\ablationrule")
        lines.append(tableline(title,[fmt([int(x[field]) for x in at(c,mode=mode)]) for c in cells]))
    header=[r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule",
            r" & \multicolumn{2}{c}{Close} & \multicolumn{2}{c}{Wide} & \multicolumn{2}{c}{Weak penalty}\\",
            r"$K$ & 3 & 5 & 3 & 5 & 3 & 5\\",
            r"$g$ & .01 & .01 & .01 & .01 & .005 & .005\\\midrule"]
    emit(out/"multi_sim_rows.tex",header+lines+[r"\bottomrule\end{tabular*}"])

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__); here=Path(__file__).resolve().parents[1]
    cli.add_argument("--records",type=Path,default=here/"records/ledgers")
    cli.add_argument("--output",type=Path,default=Path("build/tables"))
    cli.add_argument("--layout",type=Path,default=here/"table_sources/layout")
    a=cli.parse_args();render(a.records,a.output,a.layout)
