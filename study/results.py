"""Regenerate the additional comparisons recorded under study/records."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, stdev
import csv
import tables as s

HERE = Path(__file__).resolve().parent
DATA = HERE / "records"


def layout(title, cols):
    return [title, "", "| " + " | ".join(cols) + " |", "|:---|" + "---:|" * (len(cols) - 1)]


def line(values):
    return "| " + " | ".join(map(str, values)) + " |"


def amount(rows, unit=(), nd=0):
    costs = s.agg(rows, unit=unit)
    return f"{mean(costs):,.{nd}f} ± {stdev(costs):,.{nd}f}"


def real(data, group):
    title = {
        "fixed": "## Fixed cross-validation",
        "pop": "## Population risk on the initial pools",
        "new_pop": "## Population risk on additional pools",
    }[group]
    counts = {"fixed": 24, "pop": 6, "new_pop": 12}
    n = counts[group]
    unit = ("pool",) if group == "new_pop" else ()
    digits = int(group == "fixed")
    out = layout(
        title,
        [
            "Data",
            "Encoders",
            "Control",
            "Control labels",
            "LEC labels",
            "Saved",
            "Cheaper",
            "Chose",
            "Within tolerance",
        ],
    )
    for (dom, k), m in zip(s.SETS, s.columns(data, group), strict=True):
        name = s.ref(m)
        label = s.NAMES[name] + (" 8" if group != "fixed" and name in s.MAIN[:3] else "")
        L = m["LEC"]
        C = m[name]
        if any(len(v) != n for v in m.values()):
            raise ValueError("Missing comparison")
        out.append(
            line(
                [
                    s.NAME[dom],
                    k,
                    label,
                    amount(C, unit, digits),
                    amount(L, unit, digits),
                    f"{s.saving(m):.1f}%",
                    f"{s.wins(L, C)}/{n}",
                    f"{s.count(L, 'issued')}/{n}",
                    f"{s.count(L, 'accepted')}/{s.count(L, 'issued')}",
                ]
            )
        )
    notes = {
        "fixed": "Each cell has 12 orders on each of two plans. The plans use five splits of 1,024 objects. We count 264 training labels for an image plan or 352 for a text plan. The remaining cost is paid for verification. Standard deviations describe the 24 runs. Complete CV losses evaluate the choices.",
        "pop": "Each training sample contains 64 draws from 2,048 objects. The fixed test panel has 512 objects. Each cell has two pilot and final samples and three purchase orders per sample. The standard deviations describe these six runs on one pool.",
        "new_pop": "Each data set contributes three additional, mutually disjoint samples of training and test objects. Each pool uses two pilot and final samples and two purchase orders per sample. The costs are means and sample standard deviations across the three pool means. The counts use all 12 runs.",
    }
    return out + ["", notes[group], ""]


def details(data):
    """Show each new pool with the overall comparator kept fixed within a column."""
    checks = {(r["domain"], r["pool"]): r for r in s.read(DATA / "pool_checks.csv")}
    risks = {
        (r["domain"], r["pool"], r["k"], r["combination"]): r
        for r in s.read(DATA / "independent_losses.csv")
    }
    out = layout(
        "### Between-pool variation",
        [
            "Data",
            "Encoders",
            "Pool",
            "Mistakes",
            "Proposed",
            "Excess",
            "Largest bound",
            "Control labels",
            "LEC labels",
            "Fallback",
        ],
    )
    for (dom, k), col in zip(s.SETS, s.columns(data, "new_pop"), strict=True):
        ref = s.ref(col)
        for p in range(1, 4):
            r = checks[dom, p]
            a = int(r["nominee" + str(k)])
            pi = [
                ".00001",
                ".00003",
                ".0001",
                ".0003",
                ".001",
                ".003",
                ".01",
                ".1",
                ".5",
                "1",
                "2",
            ][a % 11]
            choice = ["Small", "Base", "Large"][a // 11] + " " + pi
            loss = risks[dom, p, k, a]["excess"]
            z = s.pick(col["LEC"], pool=p)
            control = s.pick(col[ref], pool=p)
            if len(z) != 4 or len(control) != 4:
                raise ValueError("Missing pool comparison")
            out.append(
                line(
                    [
                        s.NAME[dom],
                        k,
                        p,
                        int(r["errors"]),
                        choice,
                        f"{loss:.5f}",
                        f"{r['largest_row' + str(k)]:.5f}",
                        amount(control),
                        amount(z),
                        f"{s.count(z, 'fallback')}/4",
                    ]
                )
            )
    return out + [
        "",
        "The control is the same one used for the three-pool mean above. Each entry shows the mean and standard deviation of four runs on that pool. Mistakes count incorrect signs among the 7,066 image or 9,421 text predictions, using the full table after selection. Excess compares the original proposal with the best estimated loss over the entire grid. Largest bound evaluates the original affine loss bounds using the complete training error pattern after selection and reports the largest value across rivals. These bounds apply under the indicated count limit, which the six pools meet. Fallback counts uses of the independent check. Its choice can differ from the proposal.",
        "",
    ]


def controls(data, group):
    methods = list(s.MAIN)
    if group == "fixed":
        title = "Fixed CV"
        methods.extend(["grid", "weighted"])
    else:
        title = "Population risk on " + (
            "the initial pools" if group == "pop" else "additional pools"
        )
        methods += list(s.ONE) + ["direct"]
        if group == "pop":
            methods.extend(["grid", "weighted"])
    methods.append("LEC")
    cols = s.columns(data, group)
    out = layout(
        "### " + title, ["Method", "ADE20K · 2", "ADE20K · 3", "GoEmotions · 2", "GoEmotions · 3"]
    )
    unit = ("pool",) if group == "new_pop" else ()
    for m in methods:
        label = s.NAMES[m]
        if m == "weighted":
            label += " validation" if group == "fixed" else " refits"
        if group != "fixed" and m in s.MAIN[:3]:
            label += " 8"
        vals = []
        for col in cols:
            group_rows = col[m]
            count = s.count(group_rows, "issued")
            vals.append(
                f"{amount(group_rows, unit, int(group == 'fixed'))} · {count}/{len(group_rows)}"
            )
        out.append(line([label, *vals]))
    return out + [""]


def reviews():
    R = s.read(DATA / "reviews.csv")
    out = layout(
        "## Reconsidering the proposal in simulated fixed plans",
        [
            "Encoders",
            "Tolerance",
            "Direct grid",
            "No review",
            "One review",
            "Two reviews",
            "Changed",
            "Full purchases",
        ],
    )
    for k in [2, 3]:
        for g in [0.001, 0.005, 0.05]:
            by = s.mark(s.pick(R, k=k, g=g, group="tight"))
            n = 160 if g == 0.05 else 240
            z = by["renew"]
            if len(z) != n:
                raise ValueError("Incomplete review study")
            vals = [amount(by[q], ("pool",)) for q in ("grid", "frozen", "review", "renew")]
            out.append(
                line(
                    [
                        k,
                        f"{g:.3f}",
                        *vals,
                        f"{sum(r['changed'] > 0 for r in z)}/{n}",
                        f"{s.count(z, 'fallback')}/{n}",
                    ]
                )
            )
    return out + [
        "",
        "A review uses the observed answers to reconsider the nomination. One review occurs after one eighth of the original missing signs. The second occurs halfway through that list. Replacing a proposal restarts the evidence and preserves every purchased answer. Changed and Full purchases refer to the two-review procedure. Each cost summarizes pool means over four settings. There are 60 pools at each of the two tighter tolerances and 40 at .05.",
        "",
    ]


def build():
    R = s.read(DATA / "original.csv")
    S = s.read(DATA / "new_pools.csv")
    out = [
        "# Additional comparisons on the study records",
        "",
        "[Primary results](../docs/RESULTS.md) · [Records](records) · [Reproduction](../docs/REPRODUCING.md) · [Scope](../docs/SCOPE.md)",
        "",
        "These additional controls use their own purchase orders and pool definitions. We compare Small and Base, then add Large. Eleven penalties per encoder give 22 or 33 combinations. The real-data comparisons use log-loss tolerance $g=.05$ and error limit $\\delta=.05$. A pilot recommends candidates. The final check covers the entire grid.",
        "",
        "Each bill counts distinct object–attribute answers through final training. Mean costs include unresolved runs. The reference is the external control with the smallest mean among those that always issued a choice in the same setting. Savings use unrounded means. Cheaper counts paired runs with a strictly smaller LEC bill. Chose gives the number of LEC decisions. Within tolerance counts qualifying decisions among these choices.",
        "",
        "AT denotes active testing and AMS denotes active model selection. The suffix 1 or 8 gives the number of test queries per training draw. For population risk we evaluate returned choices using independent mean losses on 1,024 fresh training designs per pool. These estimates are separate from the evidence used to stop.",
        "",
    ]
    out.extend(real(R, "fixed"))
    out.extend(real(R, "pop"))
    out.extend(real(S, "new_pop"))
    out.extend(details(S))
    out.extend(
        [
            "## All comparison methods",
            "",
            "Each cell gives mean ± standard deviation and the number of choices among the paired runs. The column number is the number of encoders. The statistical units match the corresponding summaries above.",
            "",
        ]
    )
    for rows, group in ((R, "fixed"), (R, "pop"), (S, "new_pop")):
        out.extend(controls(rows, group))
    out.extend(reviews())
    out.extend(
        [
            "## Inspect the records",
            "",
            "[All initial comparisons](../study/records/original.csv) · [Additional pools](../study/records/new_pools.csv) · [Reference losses](../study/records/independent_losses.csv) · [Simulations](../study/records/simulations.csv) · [Reviews](../study/records/reviews.csv)",
            "",
            "Rebuild these tables with `python study/results.py`. Use `python study/verify.py` to check run counts, pairing, the cost calculations and recorded decisions.",
        ]
    )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    a = ArgumentParser(description=__doc__)
    a.add_argument("--check", action="store_true")
    a.add_argument("--save", action="store_true")
    p = a.parse_args()
    dest = HERE / "RESULTS.md"
    text = build()
    if p.check:
        if dest.read_text(encoding="utf-8") != text:
            raise SystemExit("Results page is out of date")
        print("Results page matches the purchase records.")
    elif p.save:
        dest.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text, end="")
