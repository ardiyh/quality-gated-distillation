"""Put the script directories on sys.path so `pytest` works from a clean clone.

The tests import modules by bare name (`import statistical_tests`,
`import evaluate_all`) because the scripts are run as scripts, not installed as
a package. Without this, collection fails with ModuleNotFoundError before a
single test runs.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for sub in ("src", "src/scripts", "src/utils", "analysis/scripts"):
    path = ROOT / sub
    if path.is_dir():
        sys.path.insert(0, str(path))
