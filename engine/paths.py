"""Repository locations, resolved from this file rather than the working directory.

Everything that reads or writes results goes through these, so notebooks/, scripts/ and the
spawned QAS workers all agree on where things live whatever their cwd.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
QAS_RESULTS_DIR = RESULTS_DIR / "qas"
TCC_FIGURES_DIR = RESULTS_DIR / "figures" / "tcc"
CACHE_DIR = REPO_ROOT / ".cache"
EXPERIMENT_DATA_DIR = REPO_ROOT / "experiment_data"  # gitignored; runs record file md5s
