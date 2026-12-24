"""Shared runner for the scripts/ launchers: prints and runs each command from the project root."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(commands, argv=None):
    argv = sys.argv[1:] if argv is None else argv
    env = dict(os.environ, MPLCONFIGDIR=str(ROOT / "data" / ".matplotlib"))
    for args in commands:
        print("+ python", *args, flush=True)
        if "--list" not in argv:
            subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)
