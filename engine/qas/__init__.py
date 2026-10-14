"""Quantum Architecture Search for the QSVDD ansatz.

search_space -> model -> evaluators -> dataset -> pipeline/ (one stage per module, driven by
scripts/run_pipeline.py). Data files the pipeline reads ship in assets/, example configs in
configs/; run outputs go to results/qas/ (engine.paths.QAS_RESULTS_DIR).
"""

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
