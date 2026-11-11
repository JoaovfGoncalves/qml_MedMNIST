"""Lightweight, dependency-free experiment tracking for the QSVDD/TCC experiments.

Every run leaves a self-describing directory under ``results/runs/`` plus one row in
``results/runs/index.csv``.  The point is scientific traceability: any number quoted in
the thesis should be recoverable from a committed artifact, together with the exact
config, seed, git commit and environment that produced it.

Typical use::

    from engine.common import tracking as xlog

    with xlog.new_run("q1-baseline", question="Q1",
                      config=dict(latent_dim=9, seed=1, steps=500)) as run:
        run.log_metrics(test_auc=0.8756, val_auc=0.8912)
        run.log_history(loss_history, val_hist)
        run.log_array("params", params)
        run.log_scores(scores, y_test_anomaly)
        run.log_figure(fig, "roc")

The module is deliberately framework-agnostic -- it knows nothing about QSVDD, so the
quantum runs, the inference-only noise evaluations and the classical Keras DSVDD baseline
all log through the same code path.

Concurrency: single user, single kernel.  There is no file locking; do not run two
kernels that write to the same ``index.csv`` at the same time.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

__all__ = [
    "RUNS_DIR",
    "INDEX_PATH",
    "Run",
    "new_run",
    "load_index",
    "load_run",
    "append_index_row",
]

from engine.paths import REPO_ROOT, RUNS_DIR

INDEX_PATH = RUNS_DIR / "index.csv"

#: Columns that always come first in index.csv, in this order.
INDEX_LEAD_COLUMNS = [
    "run_id", "timestamp", "name", "question", "status", "duration_s",
    "git_sha", "git_dirty", "tags", "notes", "parent_run",
]

#: Packages whose versions are recorded with every run.
_TRACKED_PACKAGES = ("pennylane", "pennylane_lightning", "numpy", "scikit-learn", "tensorflow", "keras",
                     "torch", "optuna", "qiskit", "matplotlib", "pandas", "medmnist")


# ---------------------------------------------------------------------------
# environment capture
# ---------------------------------------------------------------------------

def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), *args],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def _package_versions() -> dict:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover - Python < 3.8
        return {}
    versions = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    return versions


def capture_env() -> dict:
    """Snapshot of the code and software state a run was produced under.

    ``git_dirty`` is the honest field: it records that a result came from uncommitted
    code, which means the git sha alone is not enough to reproduce it.
    """
    status = _git("status", "--porcelain")
    return {
        "git_sha": _git("rev-parse", "HEAD"),
        "git_sha_short": _git("rev-parse", "--short", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "git_dirty_files": None if status is None else status.splitlines(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cwd": os.getcwd(),
        "packages": _package_versions(),
    }


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def _jsonable(obj):
    """Coerce numpy / pennylane scalars and arrays into JSON-serialisable values."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    # pennylane tensors and anything else array-like
    if hasattr(obj, "tolist"):
        try:
            return _jsonable(obj.tolist())
        except Exception:
            pass
    return str(obj)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _slug(value) -> str:
    s = str(value).strip().lower().replace(" ", "-").replace("_", "-")
    return "".join(ch for ch in s if ch.isalnum() or ch in "-.")


# ---------------------------------------------------------------------------
# the Run object
# ---------------------------------------------------------------------------

class Run:
    """One experimental run and the directory holding its artifacts.

    Use via :func:`new_run` as a context manager so that status, timing and the
    index row are handled automatically, including on failure.
    """

    def __init__(self, name, question=None, config=None, tags=(), notes="",
                 parent_run=None, runs_dir=None):
        self.name = str(name)
        self.question = question
        self.config = dict(config or {})
        self.tags = list(tags)
        self.notes = str(notes)
        self.parent_run = parent_run
        self.metrics: dict = {}
        self.artifacts: list = []
        self.status = "running"
        self.error = None

        self._runs_dir = Path(runs_dir) if runs_dir is not None else RUNS_DIR
        self._t0 = time.time()
        self.started_at = datetime.now().astimezone()
        self.duration_s = None
        self.env = capture_env()

        self.id = self._make_id()
        self.dir = self._runs_dir / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._write_run_json()

    # -- identity ----------------------------------------------------------
    def _make_id(self) -> str:
        stamp = self.started_at.strftime("%Y%m%dT%H%M%S")
        parts = [stamp, _slug(self.name)]
        if "seed" in self.config:
            parts.append(f"s{self.config['seed']}")
        if "latent_dim" in self.config:
            parts.append(f"d{self.config['latent_dim']}")
        base = "_".join(p for p in parts if p)
        candidate, n = base, 1
        while (self._runs_dir / candidate).exists():
            n += 1
            candidate = f"{base}-{n}"
        return candidate

    # -- logging -----------------------------------------------------------
    def log_config(self, **kw) -> "Run":
        """Merge additional config values in mid-run."""
        self.config.update(kw)
        self._write_run_json()
        return self

    def log_metrics(self, **kw) -> "Run":
        """Record scalar results (test_auc, best_step, elapsed_s, ...)."""
        self.metrics.update(kw)
        self._write_run_json()
        return self

    def log_history(self, loss_history=None, val_hist=None,
                    filename="history.csv") -> Path | None:
        """Write the per-step training curve.

        ``loss_history`` is a list of floats, one per optimiser step.  ``val_hist`` is
        the ``[(step, auc), ...]`` list ``train_qsvdd`` returns; its AUC is written on
        the matching step row and left blank elsewhere.
        """
        if loss_history is None and not val_hist:
            return None
        loss_history = list(loss_history or [])
        val_map = {int(s): float(a) for s, a in (val_hist or [])}
        n_rows = max([len(loss_history)] + ([max(val_map) + 1] if val_map else [0]))

        lines = ["step,loss,val_auc"]
        for step in range(n_rows):
            loss = f"{loss_history[step]:.10g}" if step < len(loss_history) else ""
            auc = f"{val_map[step]:.10g}" if step in val_map else ""
            lines.append(f"{step},{loss},{auc}")
        path = self.dir / filename
        _atomic_write_text(path, "\n".join(lines) + "\n")
        return self._record_artifact(path)

    def log_array(self, name: str, arr) -> Path:
        """Save a numpy-compatible array as ``<name>.npy`` (e.g. params, center)."""
        path = self.dir / f"{name}.npy"
        np.save(path, np.asarray(arr, dtype=float))
        return self._record_artifact(path)

    def log_scores(self, scores, y_true, split: str = "test", **extra) -> Path:
        """Save raw anomaly scores plus ground-truth labels.

        Keeping these means any run can be re-scored or re-plotted (ROC, histogram,
        threshold analysis) later without retraining.
        """
        path = self.dir / f"scores_{split}.npz"
        payload = {"scores": np.asarray(scores, dtype=float),
                   "y_true": np.asarray(y_true).ravel()}
        payload.update({k: np.asarray(v) for k, v in extra.items()})
        np.savez_compressed(path, **payload)
        return self._record_artifact(path)

    def log_figure(self, fig, name: str, formats=("png", "pdf"), dpi: int | None = None):
        """Save a matplotlib figure.

        PNG for quick inspection, PDF (vector) for dropping straight into LaTeX --
        at engine.common.figures.DPI unless `dpi` is given, bbox_inches="tight".
        """
        if dpi is None:
            from engine.common.figures import DPI as dpi  # lazy: keeps matplotlib out of plain registry use
        paths = []
        for ext in formats:
            path = self.dir / f"fig_{name}.{ext}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            paths.append(self._record_artifact(path))
        return paths

    def log_table(self, name: str, rows) -> Path:
        """Write a small results table (list of dicts, or dict of scalars) as CSV."""
        if isinstance(rows, dict):
            rows = [{"key": k, "value": v} for k, v in rows.items()]
        rows = [dict(r) for r in rows]
        if not rows:
            raise ValueError(f"log_table({name!r}) got no rows")
        columns = []
        for row in rows:
            for key in row:
                if key not in columns:
                    columns.append(key)
        lines = [",".join(_csv_cell(c) for c in columns)]
        for row in rows:
            lines.append(",".join(_csv_cell(row.get(c, "")) for c in columns))
        path = self.dir / f"{name}.csv"
        _atomic_write_text(path, "\n".join(lines) + "\n")
        return self._record_artifact(path)

    def log_text(self, name: str, text: str) -> Path:
        path = self.dir / name
        _atomic_write_text(path, text)
        return self._record_artifact(path)

    # -- lifecycle ---------------------------------------------------------
    def _record_artifact(self, path: Path) -> Path:
        rel = path.name
        if rel not in self.artifacts:
            self.artifacts.append(rel)
        self._write_run_json()
        return path

    def _write_run_json(self) -> None:
        record = {
            "run_id": self.id,
            "name": self.name,
            "question": self.question,
            "status": self.status,
            "tags": self.tags,
            "notes": self.notes,
            "parent_run": self.parent_run,
            "started_at": self.started_at.isoformat(),
            "started_at_utc": self.started_at.astimezone(timezone.utc).isoformat(),
            "duration_s": self.duration_s,
            "config": _jsonable(self.config),
            "metrics": _jsonable(self.metrics),
            "env": _jsonable(self.env),
            "artifacts": sorted(self.artifacts),
            "error": self.error,
        }
        _atomic_write_text(self.dir / "run.json",
                           json.dumps(record, indent=2, ensure_ascii=False) + "\n")

    def finish(self, status: str = "finished", error: str | None = None) -> "Run":
        self.status = status
        self.error = error
        self.duration_s = round(time.time() - self._t0, 3)
        self._write_run_json()
        append_index_row(self.index_row(), index_path=self._runs_dir / "index.csv")
        return self

    def index_row(self) -> dict:
        row = {
            "run_id": self.id,
            "timestamp": self.started_at.isoformat(timespec="seconds"),
            "name": self.name,
            "question": self.question,
            "status": self.status,
            "duration_s": self.duration_s,
            "git_sha": self.env.get("git_sha_short"),
            "git_dirty": self.env.get("git_dirty"),
            "tags": "|".join(str(t) for t in self.tags),
            "notes": self.notes,
            "parent_run": self.parent_run,
        }
        for key, value in self.config.items():
            row[f"cfg.{key}"] = _scalarize(value)
        for key, value in self.metrics.items():
            row[f"m.{key}"] = _scalarize(value)
        return row

    # -- context manager ---------------------------------------------------
    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.finish("finished")
        else:
            self.finish("failed", "".join(traceback.format_exception(exc_type, exc, tb)))
        return False  # never swallow the exception

    def __repr__(self) -> str:
        return f"<Run {self.id} status={self.status} metrics={self.metrics}>"


def new_run(name, *, question=None, config=None, tags=(), notes="",
            parent_run=None, runs_dir=None) -> Run:
    """Open a new run.  Use as a context manager (see the module docstring)."""
    return Run(name, question=question, config=config, tags=tags, notes=notes,
               parent_run=parent_run, runs_dir=runs_dir)


# ---------------------------------------------------------------------------
# the index
# ---------------------------------------------------------------------------

def _scalarize(value):
    """Flatten a config/metric value into something a CSV cell can hold."""
    if isinstance(value, (list, tuple, set)):
        return "|".join(str(_scalarize(v)) for v in value)
    if isinstance(value, np.ndarray):
        return "|".join(str(v) for v in value.ravel().tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return json.dumps(_jsonable(value), sort_keys=True)
    return value


def _csv_cell(value) -> str:
    if value is None:
        return ""
    s = str(value)
    if any(ch in s for ch in ',"\n\r'):
        return '"' + s.replace('"', '""') + '"'
    return s


def _order_columns(columns) -> list:
    lead = [c for c in INDEX_LEAD_COLUMNS if c in columns]
    rest = sorted(c for c in columns if c not in lead)
    cfg = [c for c in rest if c.startswith("cfg.")]
    met = [c for c in rest if c.startswith("m.")]
    other = [c for c in rest if not c.startswith(("cfg.", "m."))]
    return lead + other + cfg + met


def append_index_row(row: dict, index_path: Path | None = None) -> Path:
    """Append one row to index.csv, widening the schema if the row has new keys.

    Reads the existing file, unions the columns and rewrites atomically.  The file is
    small (one row per run) so a full rewrite is cheap, and it keeps old rows valid
    when a later experiment introduces new config or metric fields.
    """
    import pandas as pd

    index_path = Path(index_path) if index_path is not None else INDEX_PATH
    index_path.parent.mkdir(parents=True, exist_ok=True)

    new = pd.DataFrame([{k: _scalarize(v) for k, v in row.items()}])
    if index_path.exists():
        old = pd.read_csv(index_path)
        combined = pd.concat([old, new], ignore_index=True)
    else:
        combined = new
    combined = combined.reindex(columns=_order_columns(list(combined.columns)))

    tmp = index_path.with_name(index_path.name + ".tmp")
    combined.to_csv(tmp, index=False)
    os.replace(tmp, index_path)
    return index_path


def load_index(index_path: Path | None = None):
    """Return the run registry as a pandas DataFrame (empty if no runs yet)."""
    import pandas as pd

    index_path = Path(index_path) if index_path is not None else INDEX_PATH
    if not index_path.exists():
        return pd.DataFrame(columns=INDEX_LEAD_COLUMNS)
    return pd.read_csv(index_path)


def load_run(run_id: str, runs_dir: Path | None = None) -> dict:
    """Load one run's ``run.json``, with its directory attached as ``_dir``."""
    runs_dir = Path(runs_dir) if runs_dir is not None else RUNS_DIR
    path = runs_dir / run_id / "run.json"
    if not path.exists():
        raise FileNotFoundError(f"no run.json for run_id={run_id!r} under {runs_dir}")
    record = json.loads(path.read_text(encoding="utf-8"))
    record["_dir"] = str(path.parent)
    return record
