"""Build the optional SHARP Lean encoder in this checkout (GCC or MSVC)."""
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parent / "nodes" / "sharp"
with tempfile.TemporaryDirectory() as work:
    src = str(root / "lean32.c")
    if os.name == "nt":
        subprocess.run(["cl", "/nologo", "/O2", "/fp:strict", "/LD", src, "/link", "/OUT:" + str(root / "lean32.dll")], cwd=work, check=True)
    else:
        subprocess.run(["cc", "-std=c11", "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-pthread", src, "-lm", "-o", str(root / "liblean32.so")], cwd=work, check=True)
