"""Regenerate the manuscript experiments in a new working directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
STAGES = ("designs", "simulation", "fixed", "population", "multiple", "certificates", "report")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "all", "unpack"))
    parser.add_argument("--work", type=Path, required=True, help="experiment workspace outside the package")
    parser.add_argument("--source", type=Path, help="root of the frozen encoder inputs")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--torch-python", default=sys.executable, help="Python with CUDA PyTorch and transformers")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.stage in ("designs","all") and args.source is None:
        parser.error("designs requires --source")
    root=args.work.resolve(); root.mkdir(parents=True,exist_ok=True)
    shared=root/"experiments/shared_resource"
    # The archive contains only source and public configuration, never fitted outcomes.
    with ZipFile(PUBLIC/"study_runners.zip") as archive:
        for item in archive.infolist():
            filename=(root/item.filename).resolve()
            if not filename.is_relative_to(root):
                raise ValueError(item.filename)
            data=archive.read(item)
            if filename.exists() and filename.read_bytes()!=data:
                raise ValueError(f"Study source differs from the archive at {filename}. Select a fresh workspace.")
            if not filename.exists():
                filename.parent.mkdir(parents=True,exist_ok=True)
                filename.write_bytes(data)
    if args.stage == "unpack": return
    sysroot=PUBLIC.parent/"src"
    env=dict(os.environ,LOGISTIC_DATA_ROOT=str(shared),LEC_SHARED=str(shared),
             PYTHONPATH=os.pathsep.join([str(sysroot),str(sysroot/"whichlabels"),os.environ.get("PYTHONPATH","")]),
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    def call(script,*argv,torch=False):
        command=[args.torch_python if torch else sys.executable,str(script),*map(str,argv)]
        if torch and Path(args.torch_python).resolve()!=Path(sys.executable).resolve():
            # Prefer the CUDA interpreter's own packages. The CPU environment
            # supplies missing scientific dependencies when the Python ABIs match.
            bridge=("import os,runpy,sys; cpu,version,script=sys.argv[1:4]; "
                    "assert version==sys.implementation.cache_tag, 'Python versions must match'; "
                    "sys.path.append(cpu); sys.path.insert(0,os.path.dirname(script)); "
                    "sys.argv=[script,*sys.argv[4:]]; runpy.run_path(script,run_name='__main__')")
            command=[args.torch_python,"-c",bridge,sysconfig.get_path("purelib"),
                     sys.implementation.cache_tag,str(script),*map(str,argv)]
        print("Running",script.name,*argv,flush=True)
        subprocess.run(command,cwd=root,env=env,check=True)
    matched=shared/"matched_equal"; narrow=shared/"lec_1127_wide_matched"; native=shared/"lec_1127_native_image"
    def active(stage): return args.stage in (stage,"all")
    if active("designs"):
        call(HERE/"prepare_designs.py","--source",args.source.resolve(),"--output",shared,torch=True)
    if active("simulation"):
        call(HERE/"simulation.py","--output",root/"results/simulation","--workers",args.workers)
        call(root/"extra_sim.py")
        call(PUBLIC/"verify_simulation.py","--rerun")
    if active("fixed"):
        for item in (matched,native):
            call(item/"fixed_lec/replay.py","--workers",args.workers)
            call(item/"fixed_external/run.py","--workers",args.workers)
        for method in ("fixed_lec","fixed_external"):
            call(root/"text_widths.py",narrow.name,method,args.workers)
        omitted=shared/"one_omitted/fixed_lec"
        for pool in range(20): call(omitted/"replay.py","--single","repeated","text",pool)
    if active("population"):
        for family,cases in [(matched,list(range(8))),(narrow,list(range(4))),(shared/"one_omitted",[3])]:
            call(family/"pop_lec/drivers.py","cap",*cases)
            call(family/"pop_lec/trace.py",*cases)
            call(family/"pop_external/run.py","--audit","--workers",args.workers,"--cases",*cases,
                 "--groups",*(range(6,18) if family.name!="one_omitted" else [6]))
            call(family/"pop_lec/reduce.py",*cases)
        call(native/"population/public.py")
        call(native/"population/blocks.py","--batch",8,torch=True)
        call(native/"population/trace.py")
        call(native/"population/summarize.py")
        call(native/"pop_external/run.py","--audit","--groups",*range(6,18),torch=True)
        call(shared/"logistic_population_interval_control_20261118/run.py","--workers",args.workers)
    if active("multiple"):
        call(shared/"lec_k_population/experiment.py","audit","--workers",args.workers)
        call(root/"multi_text.py")
        for plan in ("matched","long"): call(root/"multi_image.py",plan,*range(6),101)
    if active("certificates"):
        call(HERE/"text_certificates.py","--root",root)
        call(HERE/"text_certificates.py","--root",root,"--verify")
        for filename in ("check_norm_bound.py","audit_bound.py","audit_grid.py"):
            call(root/"checks"/filename)
    if active("report"):
        output=root/"results/summary"
        call(HERE/"collect.py","--root",root,"--output",output)
        call(HERE/"collect_multi.py","--root",root,"--output",output)
        call(HERE/"report.py","--records",output,"--output",root/"tables")

if __name__=="__main__": main()
