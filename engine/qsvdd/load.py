"""Read finished QSVDD runs back from the registry, for the notebooks' load mode.

Every loader returns the same structure the matching function in engine.qsvdd.questions
returns when it trains, so a notebook section displays the same tables and figures whether
it ran (RUN_Qx = True) or loaded (False). "Latest" means the most recent finished run of
that name in results/runs/index.csv.

`prefix` selects a variant's runs, matching Experiments(prefix=...): "" is the original
8-qubit study, "6q-" the 6-qubit one (notebook 05).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from engine.common import tracking as xlog


def finished_runs(runs_dir=None, **match):
    """Finished rows of the index; match filters on exact column values (name=..., ...)."""
    idx = xlog.load_index(None if runs_dir is None else Path(runs_dir) / "index.csv")
    idx = idx[idx["status"] == "finished"]
    for col, value in match.items():
        idx = idx[idx[col] == value]
    return idx.sort_values("timestamp")


def latest_run_id(name, runs_dir=None, prefix="", **match):
    name = prefix + name
    rows = finished_runs(runs_dir, name=name, **match)
    if rows.empty:
        raise LookupError(f"no finished run named {name!r} matching {match} in the registry")
    return rows["run_id"].iloc[-1]


def load_artifacts(run_id, runs_dir=None) -> dict:
    """run.json plus every standard artifact present in the run directory."""
    rec = xlog.load_run(run_id, runs_dir=None if runs_dir is None else Path(runs_dir))
    d = Path(rec["_dir"])
    out = dict(record=rec, run_id=run_id, dir=d)
    for name in ("params", "params_final", "center", "center_final"):
        if (d / f"{name}.npy").exists():
            out[name] = np.load(d / f"{name}.npy")
    if (d / "scores_test.npz").exists():
        z = np.load(d / "scores_test.npz")
        out["scores"], out["y_true"] = z["scores"], z["y_true"]
    if (d / "history.csv").exists():
        out["history"] = pd.read_csv(d / "history.csv")
    return out


def load_table(run_id, table_name, runs_dir=None) -> pd.DataFrame:
    rec = xlog.load_run(run_id, runs_dir=None if runs_dir is None else Path(runs_dir))
    return pd.read_csv(Path(rec["_dir"]) / f"{table_name}.csv")


def load_trained_run(run_id, runs_dir=None) -> dict:
    """The `out` dict of Experiments.run_and_log, rebuilt from a run's artifacts.

    `center` is the centre of `params` and `center_final` THE centre of `params_final`:
    they differ only for batch-centre runs (center_final.npy); otherwise both are center.npy,
    as in the in-memory `out`."""
    a = load_artifacts(run_id, runs_dir)
    m, h = a["record"]["metrics"], a.get("history")
    fpr, tpr, _ = roc_curve(a["y_true"], a["scores"])
    out = dict(params=a.get("params"), params_final=a.get("params_final"),
               center=a.get("center"), center_final=a.get("center_final", a.get("center")),
               scores=a["scores"], y_true=a["y_true"],
               fpr=fpr, tpr=tpr, record=a["record"], dir=a["dir"])
    if h is not None:
        out["loss_history"] = h["loss"].dropna().tolist()
        v = h.dropna(subset=["val_auc"])
        out["val_hist"] = list(zip(v["step"].astype(int), v["val_auc"]))
    out.update(m)
    return out


# ----------------------------------------------------------------------
# per-question loaders (same return shape as engine.qsvdd.questions)
# ----------------------------------------------------------------------
def load_q1(runs_dir=None, prefix=""):
    """(run_id, out) of the latest q1-baseline."""
    run_id = latest_run_id("q1-baseline", runs_dir, prefix)
    return run_id, load_trained_run(run_id, runs_dir)


def load_classical_controls(runs_dir=None, prefix="") -> pd.DataFrame:
    return load_table(latest_run_id("classical-controls", runs_dir, prefix), "controls", runs_dir)


def _with_final(t, runs_dir=None):
    """Add test_auc_final (the reported metric, config.MODEL_SELECTION) to a summary table
    from the index rows of its run_ids; NaN for runs that predate it."""
    idx = xlog.load_index(None if runs_dir is None else Path(runs_dir) / "index.csv")
    final = idx.set_index("run_id")["m.test_auc_final"]
    t = t.copy()
    t["test_auc_final"] = t["run_id"].map(final)
    return t


def load_q2(runs_dir=None, prefix=""):
    """({latent_dim: test_auc_final}, rows DataFrame) from the latest q2-summary.

    The rows keep test_auc (early-stopped checkpoint, a diagnostic) next to test_auc_final."""
    t = _with_final(load_table(latest_run_id("q2-summary", runs_dir, prefix),
                               "latent_dim_sweep", runs_dir), runs_dir)
    return dict(zip(t["latent_dim"].astype(int), t["test_auc_final"])), t


def load_q3(runs_dir=None, prefix=""):
    """({n_train: test_auc_final}, rows DataFrame) from the latest q3-summary."""
    t = _with_final(load_table(latest_run_id("q3-summary", runs_dir, prefix),
                               "train_size_sweep", runs_dir), runs_dir)
    return dict(zip(t["n_train"].astype(int), t["test_auc_final"])), t


def load_q4(runs_dir=None, prefix=""):
    t = load_table(latest_run_id("q4-summary", runs_dir, prefix), "noise_sweep", runs_dir)
    return dict(zip(t["depol_p"].astype(float), t["test_auc"])), t


def final_scores(run_id, X_test=None, runs_dir=None):
    """Test scores of a run's FINAL-step parameters (the reported model).

    Read from scores_test_final.npy when the run saved it; otherwise recomputed from
    params_final.npy and center.npy on X_test (the run's own test split), which needs it.
    """
    a = load_artifacts(run_id, runs_dir)
    p = Path(a["dir"]) / "scores_test_final.npy"
    if p.exists():
        return np.load(p)
    if X_test is None or a.get("params_final") is None:
        raise ValueError(f"{run_id}: no saved final scores; pass X_test (needs params_final.npy)")
    from engine.qsvdd.circuit import get_qnode
    from engine.qsvdd.train import batch_predict

    cfg = a["record"]["config"]
    z = np.array(batch_predict(get_qnode(int(cfg.get("n_qubits", 8))), X_test,
                               a["params_final"], int(cfg["latent_dim"])), dtype=float)
    return ((z - np.asarray(a["center"], dtype=float)) ** 2).sum(axis=1)


def load_random_init_control(runs_dir=None, prefix=""):
    """per_seed table of the latest q1-random-init-control (see questions.q1_random_init_control)."""
    return load_table(latest_run_id("q1-random-init-control", runs_dir, prefix), "per_seed",
                      runs_dir)


def load_q5_dsvdd(runs_dir=None, prefix=""):
    """{(latent_dim, mode): per_seed DataFrame} of the latest q5-dsvdd-<mode>-summary runs."""
    idx = finished_runs(runs_dir)
    out = {}
    for mode in ("zero", "data"):
        summ = idx[idx["name"] == f"{prefix}q5-dsvdd-{mode}-summary"]
        for ld, grp in summ.groupby("cfg.latent_dim"):
            out[(int(ld), mode)] = load_table(grp["run_id"].iloc[-1], "per_seed", runs_dir)
    return out


def load_q5(runs_dir=None, prefix=""):
    """HISTORICAL (Keras DSVDD, collapsed; superseded by load_q5_dsvdd). The classical DSVDD
    rows of the latest q5-summary, with the QSVDD column taken from the latest q2-summary (the Keras DSVDD is not reproducible, so Q5 is not rerun when a Q2 point
    is; the q5-summary's own qsvdd_test_auc can be stale)."""
    t = load_table(latest_run_id("q5-summary", runs_dir, prefix), "qsvdd_vs_dsvdd", runs_dir)
    q2, _ = load_q2(runs_dir, prefix)
    t["qsvdd_test_auc"] = t["latent_dim"].astype(int).map(q2)
    return dict(zip(t["latent_dim"].astype(int), t["test_auc"])), t


def load_q6(runs_dir=None, with_params=False, prefix="", modes=("zero", "data")):
    """(center_runs, refit_results) as q6_center_ablation / q6b_refit return them.

    center_runs[(latent_dim, mode)] comes from the latest per-seed summary of each arm in
    `modes`, with latent_trace_cov (early-stopped checkpoint) and latent_trace_cov_final (final
    params; nan for runs logged before it) from the index, and params / params_final if
    with_params.
    refit_results[(latent_dim, which)] are the latest q6b runs, in the arm's seed order.
    """
    idx = finished_runs(runs_dir)
    center_runs = {}
    for mode in modes:
        summ = idx[idx["name"] == f"{prefix}q6-center-{mode}-summary"]
        for ld, grp in summ.groupby("m.latent_dim"):
            t = load_table(grp["run_id"].iloc[-1], "per_seed", runs_dir)
            runs = []
            for row in t.to_dict("records"):
                r = dict(row, seed=int(row["seed"]))
                hit = idx[idx["run_id"] == row["run_id"]]
                for key in ("latent_trace_cov", "latent_trace_cov_final"):
                    col = f"m.{key}"
                    r[key] = (float(hit[col].iloc[0]) if len(hit) and col in hit
                              else np.nan)
                if with_params:
                    a = load_artifacts(row["run_id"], runs_dir)
                    r["params"], r["params_final"] = a.get("params"), a.get("params_final")
                runs.append(r)
            center_runs[(int(ld), mode)] = runs

    refit_results = {}
    refit = idx[idx["name"].isin([f"{prefix}q6b-refit-early", f"{prefix}q6b-refit-final"])]
    for (ld, mode), runs in center_runs.items():
        if mode != "zero":
            continue
        for which in ("early", "final"):
            vals = []
            for r in runs:
                hit = refit[(refit["parent_run"] == r["run_id"]) & (refit["cfg.params_used"] == which)]
                if len(hit):
                    vals.append(float(hit["m.test_auc"].iloc[-1]))
            if vals:
                refit_results[(ld, which)] = vals
    return center_runs, refit_results


def load_refit(name, parent_run_ids, runs_dir=None, prefix=""):
    """m.test_auc of the latest finished run named prefix + name for each parent run, in the
    given order (NaN where there is none), e.g. load_refit("q6b-refit-final", ids, prefix="cb-")."""
    idx = finished_runs(runs_dir, name=prefix + name)
    if "parent_run" not in idx:
        return [np.nan] * len(parent_run_ids)
    out = []
    for rid in parent_run_ids:
        hit = idx[idx["parent_run"] == rid]
        out.append(float(hit["m.test_auc"].iloc[-1]) if len(hit) else np.nan)
    return out


def load_refit_runs(name, ref_rows, runs_dir=None, prefix="", which="final"):
    """Refit runs (q6b_refit) as the per-seed dict list q6_arm_comparison consumes.

    For each reference row (dicts with seed and run_id) the latest finished run named
    f"{prefix}{name}-{which}" whose parent_run is that run_id:
    {seed, run_id: refit run id, parent_run, test_final: its m.test_auc} (NaN if missing)."""
    idx = finished_runs(runs_dir, name=f"{prefix}{name}-{which}")
    out = []
    for row in ref_rows:
        hit = idx[idx["parent_run"] == row["run_id"]] if "parent_run" in idx else idx.iloc[:0]
        out.append(dict(seed=int(row["seed"]), run_id=hit["run_id"].iloc[-1] if len(hit) else None,
                        parent_run=row["run_id"],
                        test_final=float(hit["m.test_auc"].iloc[-1]) if len(hit) else np.nan))
    return out


def load_per_seed(name, runs_dir=None, prefix=""):
    """The per_seed table of the latest summary named prefix + name (e.g.
    "q1-multiseed-summary") as a per-seed dict list (seed, run_id, test_final, ...)."""
    t = load_table(latest_run_id(name, runs_dir, prefix), "per_seed", runs_dir)
    return [dict(r, seed=int(r["seed"])) for r in t.to_dict("records")]
