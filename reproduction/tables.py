"""Build the manuscript tables and Figure 3 from retained experimental records."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


SOURCES = Path(__file__).resolve().parent / "table_sources"
RENDERERS = (
    "prediction/render.py",
    "ablation/sim_render.py",
    "ablation/real_render.py",
    "native/render.py",
    "multiple/render.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/tables"))
    output = parser.parse_args().output.resolve()
    expected = json.loads((SOURCES / "outputs.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="lec_tables_") as scratch:
        work = Path(scratch)
        evidence = work / "evidence"
        shutil.copytree(SOURCES, evidence, ignore=shutil.ignore_patterns("__pycache__"))
        for renderer in RENDERERS:
            subprocess.run([sys.executable, str(evidence / renderer)], cwd=work, check=True)

        for name, digest in expected.items():
            content = (work / name).read_text(encoding="utf-8").encode("utf-8")
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Generated output differs from the manuscript: {name}")

        output.mkdir(parents=True, exist_ok=True)
        for name in expected:
            shutil.copyfile(work / name, output / name)
    print(f"Verified and wrote {len(expected)} tables and figures to {output}")


if __name__ == "__main__":
    main()
