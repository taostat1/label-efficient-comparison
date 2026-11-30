"""Rebuild the manuscript tables and figure and verify their published digests."""
import argparse
import hashlib
import json
from pathlib import Path
from studies.report import render

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("build/tables"))
    args=p.parse_args();layout=HERE/"table_sources"
    expected=json.loads((layout/"outputs.json").read_text(encoding="utf-8"))
    render(HERE/"records/ledgers",args.output,layout/"layout")
    for name,wanted in expected.items():
        text=(args.output/name).read_text(encoding="utf-8")
        if hashlib.sha256(text.encode()).hexdigest()!=wanted:
            raise ValueError(f"Generated content differs for {name}")
    print(f"Verified {len(expected)} manuscript tables and figures in {args.output}")

if __name__=="__main__":main()
