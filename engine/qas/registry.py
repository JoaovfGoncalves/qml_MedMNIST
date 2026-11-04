"""Register finished QAS seeds in the shared run registry (results/runs/index.csv).

One registry run per (pipeline folder, seed), named "qas-pipeline" with question "QAS", so
the comparisons notebook can put QSVDD and QAS side by side from a single index. The run
directory only holds run.json; the artifacts stay in the pipeline folder that
cfg.pipeline_dir points to.

Call this from ONE process only (the driver's main process): index.csv has no file locking.
"""

from pathlib import Path

import pandas as pd

from engine.common import tracking as xlog
from engine.common.data import NORMAL_CLASS_NAMES
from engine.paths import REPO_ROOT

RUN_NAME = "qas-pipeline"
QUESTION = "QAS"

# summary_row fields that describe the model rather than measure it
_CONFIG_FIELDS = ("arch", "normal_class", "n_train", "seed")


def _rel(path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def flat_config(cfg: dict) -> dict:
    """PipelineCfg.to_dict() flattened to 'section.field' keys, top-level fields as is."""
    out = {}
    for key, value in cfg.items():
        if isinstance(value, dict):
            out.update({f"{key}.{k}": v for k, v in value.items()})
        else:
            out[key] = value
    return out


def common_config(cfg: dict, row: dict) -> dict:
    """The fields shared with the QSVDD runs, so both pipelines filter the same way."""
    normal_label = cfg["data"]["normal_label"]
    return dict(
        model="qas-qsvdd",
        dataset=(
            f"pneumoniamnist:{cfg['data']['features']}" if cfg["data"].get("features")
            else "pneumoniamnist" if cfg["data"]["dataset_id"] == 0
            else f"uci-{cfg['data']['dataset_id']}"
        ),
        normal_label=normal_label,
        target_class=NORMAL_CLASS_NAMES.get(normal_label, str(normal_label)),
        anomaly_class=NORMAL_CLASS_NAMES.get(1 - normal_label, "other"),
        n_train=cfg["data"]["n_train"],
        n_qubits=cfg["n_qubits"],
        n_params=cfg["n_layers"] * cfg["n_qubits"],
        arch=row.get("arch"),
        model_selection="Pareto(validation_loss, cnots, entanglement); C/gamma and epoch by validation loss",
    )


def already_registered(pipeline_dir, seed, runs_dir=None) -> bool:
    idx = xlog.load_index(None if runs_dir is None else Path(runs_dir) / "index.csv")
    if idx.empty or "cfg.pipeline_dir" not in idx:
        return False
    hit = idx[(idx["name"] == RUN_NAME) & (idx["cfg.pipeline_dir"] == _rel(pipeline_dir))
              & (idx["cfg.seed"] == seed)]
    return len(hit) > 0


def register_seed(cfg: dict, row: dict, pipeline_dir, runs_dir=None, notes=""):
    """Record one finished seed. cfg is PipelineCfg.to_dict(), row its summary_row.

    Returns the Run, or None if this (pipeline_dir, seed) is already in the index (resume).
    """
    seed = int(row["seed"])
    if already_registered(pipeline_dir, seed, runs_dir):
        return None
    config = {**common_config(cfg, row), **flat_config(cfg), "seed": seed,
              "pipeline_dir": _rel(pipeline_dir)}
    metrics = {k: v for k, v in row.items() if k not in _CONFIG_FIELDS and k != "timings_s"}
    if row.get("timings_s"):
        metrics["pipeline_minutes"] = round(sum(row["timings_s"].values()) / 60, 2)
    with xlog.new_run(RUN_NAME, question=QUESTION, config=config,
                      tags=("qas", cfg.get("gate_set", ""), config["target_class"]),
                      notes=notes or f"QAS pipeline seed {seed}; artifacts in {_rel(pipeline_dir)}",
                      runs_dir=runs_dir) as run:
        run.log_metrics(test_auc=row["final_test_auc"], **metrics)
    return run


def qas_runs(runs_dir=None, include_imported=True) -> pd.DataFrame:
    """The QAS rows of the index (finished, plus imported unless told otherwise)."""
    idx = xlog.load_index(None if runs_dir is None else Path(runs_dir) / "index.csv")
    ok = ["finished", "imported"] if include_imported else ["finished"]
    return idx[(idx["question"] == QUESTION) & (idx["status"].isin(ok))]
