"""Build the optional SHARP Lean encoder in this checkout (GCC or MSVC)."""
import os
from pathlib import Path
import subprocess
import shutil
import tempfile

root = Path(__file__).resolve().parent / "nodes" / "sharp"
with tempfile.TemporaryDirectory() as work:
    src = str(root / "lean32.c")
    if os.name == "nt":
        env = os.environ.copy()
        if not shutil.which("cl"):
            vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
            base = subprocess.check_output([str(vswhere), "-latest", "-products", "*", "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], text=True).strip()
            vcvars = Path(base) / "VC/Auxiliary/Build/vcvars64.bat"
            if not vcvars.is_file():
                raise RuntimeError("Lean32 requires the MSVC x64 build tools")
            lines = subprocess.check_output(f'call "{vcvars}" >nul && set', shell=True, text=True, errors="replace")
            env.update(dict((line.partition("=")[0].upper(), line.partition("=")[2]) for line in lines.splitlines() if "=" in line and not line.startswith("=")))
        subprocess.run([shutil.which("cl", path=env["PATH"]) or "cl", "/nologo", "/O2", "/fp:strict", "/LD", src, "/link", "/OUT:" + str(root / "lean32.dll")], cwd=work, check=True, env=env)
    else:
        subprocess.run(["cc", "-std=c11", "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-pthread", src, "-lm", "-o", str(root / "liblean32.so")], cwd=work, check=True)
