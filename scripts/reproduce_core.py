"""Recompute measured statistics, causal probability bits and arithmetic figures."""
from pathlib import Path
import os,runpy
from verify_repository import verify
ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    print(verify())
    os.chdir(ROOT)
    runpy.run_path(str(ROOT/'results/device_figures_20261113/build.py'),run_name='__main__')
    print(verify())
