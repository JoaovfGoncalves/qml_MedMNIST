"""Read QAS pipeline folders back for analysis (02_qas and 03 notebooks).

Two layouts exist on disk:

current  <pipeline>/config.json, summary.csv, seed_S/{supernet,search,validate,winner,tune,
         train}, seed_S/{config.json,seed_summary.json,timings.json,log.txt}
legacy   the 2026-09-30 baseline: <pipeline>/pipeline_args.json, summary.csv and
         seed_S/{fine_tuning,final_train,seed_summary.json}, with the supernet, search,
         validation and winner under separate results/qas/supernet-*/ folders that
         seed_summary.json points to (paths relative to the old qas/ root)

PipelineRun hides the difference: stage_dir(seed, stage) gives the same stage folder in
either layout.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from engine.paths import QAS_RESULTS_DIR

STAGES = ("supernet", "search", "validate", "winner", "tune", "train")


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _legacy_path(p: str) -> Path:
    """'results/supernet-...' as written from the old qas/ root -> results/qas/supernet-..."""
    p = Path(p)
    if p.parts and p.parts[0] == "results":
        p = Path(*p.parts[1:])
    return QAS_RESULTS_DIR / p


class PipelineRun:
    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_absolute() and not self.path.exists():
            self.path = QAS_RESULTS_DIR / self.path
        if (self.path / "config.json").exists():
            self.layout = "current"
            self.config = _read_json(self.path / "config.json")
        elif (self.path / "pipeline_args.json").exists():
            self.layout = "legacy"
            self.config = _read_json(self.path / "pipeline_args.json")
        else:
            raise FileNotFoundError(f"{self.path} is not a QAS pipeline folder")

    def __repr__(self):
        return f"<PipelineRun {self.path.name} ({self.layout}) seeds={self.seeds}>"

    @property
    def name(self):
        return self.path.name

    @property
    def seeds(self):
        return sorted(int(p.name.split("_")[1]) for p in self.path.glob("seed_*") if p.is_dir())

    def seed_dir(self, seed):
        return self.path / f"seed_{seed}"

    def seed_summary(self, seed) -> dict:
        p = self.seed_dir(seed) / "seed_summary.json"
        return _read_json(p) if p.exists() else {}

    def summary(self) -> pd.DataFrame:
        """One row per finished seed (summary.csv, else the seed_summary.json files)."""
        if (self.path / "summary.csv").exists():
            return pd.read_csv(self.path / "summary.csv")
        rows = [self.seed_summary(s) for s in self.seeds]
        rows = [r for r in rows if r]
        return pd.DataFrame(rows).drop(columns=["timings_s"], errors="ignore")

    def stage_dir(self, seed, stage) -> Path:
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        sd = self.seed_dir(seed)
        if self.layout == "current":
            return sd / stage
        s = self.seed_summary(seed)
        search = _legacy_path(s["search_dir"])
        return {
            "supernet": _legacy_path(s["supernet_dir"]),
            "search": search,
            "validate": search,
            "winner": search / "winner_pick",
            "tune": sd / "fine_tuning",
            "train": sd / "final_train",
        }[stage]

    # -- per-stage artifacts -------------------------------------------------
    def candidates(self, seed) -> pd.DataFrame:
        """auc_correlation_results.csv: every searched arch with proxy loss and test AUC."""
        return pd.read_csv(self.stage_dir(seed, "validate") / "auc_correlation_results.csv")

    def pareto_front(self, seed) -> pd.DataFrame:
        return pd.read_csv(self.stage_dir(seed, "winner") / "pareto_front.csv")

    def winner(self, seed) -> dict:
        return _read_json(self.stage_dir(seed, "winner") / "winner.json")

    def tuning(self, seed) -> dict:
        return _read_json(self.stage_dir(seed, "tune") / "best_tunning_results.json")

    def tuning_grid(self, seed) -> pd.DataFrame:
        return pd.DataFrame(self.tuning(seed)["all_trials"])

    def train_records(self, seed) -> dict:
        return _read_json(self.stage_dir(seed, "train") / "records.txt")

    def train_params(self, seed) -> np.ndarray:
        return np.load(self.stage_dir(seed, "train") / "params_best.npy")

    def train_args(self, seed) -> dict:
        return _read_json(self.stage_dir(seed, "train") / "args.txt")

    def supernet_args(self, seed) -> dict:
        return _read_json(self.stage_dir(seed, "supernet") / "args.txt")

    def robust_pvalues(self, seed) -> dict:
        p = self.stage_dir(seed, "validate") / "robust_pvalue_results.json"
        return _read_json(p) if p.exists() else {}

    def timings(self, seed) -> dict:
        p = self.seed_dir(seed) / "timings.json"
        return _read_json(p) if p.exists() else {}

    def floor_diagnostics(self) -> pd.DataFrame:
        """Per seed: how often the PQSVDD dispersion floor was active, and the dispersion Delta.

        While Delta < floor the repulsion term has zero gradient (engine.qas.evaluators.
        pqsvdd_parts), so a fraction near 1 means that stage trained on R + C * hinge only.
        Columns: supernet (fraction of loss evaluations, median Delta) from
        supernet/diagnostics.json; train (fraction of optimizer steps, max Delta) and valid
        (fraction of epochs, max Delta) from train/records.txt. Missing files give NaN.
        """
        rows = []
        for seed in self.seeds:
            row = dict(seed=seed)
            p = self.stage_dir(seed, "supernet") / "diagnostics.json"
            if p.exists():
                d = _read_json(p)
                row.update(supernet_floor_active=d["floor_active_frac"],
                           supernet_dispersion_median=d["dispersion_median"])
            p = self.stage_dir(seed, "train") / "records.txt"
            if p.exists():
                r = _read_json(p)
                if r.get("floor_active"):
                    row.update(train_floor_active=float(np.mean(r["floor_active"])),
                               train_dispersion_max=float(np.max(r["dispersion"])))
                if r.get("valid_floor_active"):
                    row.update(valid_floor_active=float(np.mean(r["valid_floor_active"])),
                               valid_dispersion_max=float(np.max(r["valid_dispersion"])))
            rows.append(row)
        return pd.DataFrame(rows)

    def status(self) -> pd.DataFrame:
        """Per seed: finished stages and the last line of the log (for runs in progress)."""
        rows = []
        for seed in self.seeds:
            t = self.timings(seed)
            log = self.seed_dir(seed) / "log.txt"
            last = ""
            if log.exists():
                lines = [l for l in log.read_text(errors="replace").splitlines() if l.strip()]
                last = lines[-1][:120] if lines else ""
            rows.append(dict(seed=seed, stages_done=list(t), minutes=round(sum(t.values()) / 60, 1),
                             finished=(self.seed_dir(seed) / "seed_summary.json").exists(),
                             last_log_line=last))
        return pd.DataFrame(rows)


def list_pipelines(root=None) -> list:
    """Every pipeline folder under results/qas (newest name last)."""
    root = Path(root) if root is not None else QAS_RESULTS_DIR
    out = []
    for p in sorted(root.glob("pipeline_*")):
        if p.is_dir() and ((p / "config.json").exists() or (p / "pipeline_args.json").exists()):
            out.append(PipelineRun(p))
    return out
