"""Collect matched real-data paths and the comparison code used for Table 6."""
import csv
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
ROOT = SHARED.parents[1]
EVIDENCE = SHARED/"lec_1126_notation_refs/paper/evidence/multiple"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    fixed = SHARED/"lec_k_candidates"
    pop = SHARED/"lec_k_population"
    rows = read(fixed/"table6_fixed.csv")+read(pop/"table6_population.csv")
    archive = {(int(r["pool"]),int(r["path"]),float(r["g"])):r
               for r in read(HERE/"paths.csv") if r["method"]=="shared"}
    for r in read(fixed/"certificate_results.csv"):
        if r["suite"]!="ade_compact":
            continue
        key = int(r["pool"]),int(r["path"]),float(r["g"])
        prior = archive[key]
        assert int(r["exact_cv"])==int(prior["exact"])
        rows.append(dict(domain="image",pool=key[0],path=key[1],seed=prior["seed"],g=key[2],
                         method="certificate",choice=r["choice"],total=r["total_labels"],accepted=r["acceptable"]))
    rows.sort(key=lambda r:(r["domain"],float(r["g"]),r["method"],int(r["pool"]),int(r["path"])))
    with (EVIDENCE/"table6_paths.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    paths = [fixed/n for n in ("table6_fixed.py","kcompare.py","real_ade.py","certificate.py",
                               "certificate_bench.py","certificate_results.csv","real_paths.csv",
                               "simulation.py","star.py","cache_range.py")]
    paths += [pop/n for n in ("experiment.py","kpopulation.py","table6_population.py",
                              "experiment_audits.json","experiment_paths.csv")]
    paths += [HERE/n for n in ("replay.py","paths.csv","README.md","package_table6.py")]
    paths += list((ROOT/"output/github/which-labels-logistic/src/whichlabels").glob("*.py"))
    with ZipFile(EVIDENCE/"table6_replay.zip","w",ZIP_DEFLATED) as z:
        for path in paths:
            z.write(path,path.relative_to(ROOT))
        z.write(EVIDENCE/"render.py",(EVIDENCE/"render.py").relative_to(ROOT))
        z.writestr("README.txt",
                   "Replaying Table 6 requires NumPy, SciPy and the matched feature inputs. "
                   "Extract over the study directory, retaining its layout. The fixed replay reads "
                   "the original prepared ADE20K features and schedules or the six compact inputs "
                   "of the four-rule replay. The population replay uses features_public.npz and "
                   "labels_oracle.npz under goemotions_comparison_20261028/prepared. "
                   "From experiments/shared_resource, run python lec_k_candidates/table6_fixed.py "
                   "and python lec_k_population/table6_population.py, then python "
                   "lec_k_image_joint/package_table6.py. The complete scored path records and "
                   "a standard-library renderer are supplied separately in the Overleaf archive.\n")


if __name__=="__main__":
    main()
