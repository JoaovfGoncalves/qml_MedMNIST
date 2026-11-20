"""Train / evaluate QSVDD and record every run in the registry (results/runs).

An Experiments object binds the one-class data and the registry directory, so the notebook
calls ``exp.run_and_log(...)`` where it used to rely on the globals X_val, y_val_anomaly,
X_test, y_test_anomaly and DATA_META. Every method keeps the notebook function's arguments
and defaults.
"""

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, roc_curve

from engine.common import figures as xfig
from engine.common import tracking as xlog
from engine.qsvdd.circuit import get_qnode, make_noisy_qcnn_circuit, qcnn_qnode, readout_wires
from engine.qsvdd.config import (BATCH_SIZE, EVAL_EVERY, LATENT_DIM, LEARNING_RATE, N_QUBITS, SEED,
                              SEEDS, STEPS, base_config)
from engine.qsvdd.data import OCCData
from engine.qsvdd.train import (batch_predict, compute_data_driven_center, evaluate_qsvdd,
                             train_qsvdd)


def collapse_diagnostics(z, center, scores, y_test):
    """Collapse diagnostics of one parameter set: test latents z (N, d'), the centre they are
    scored against and the scores (y_test == 1 marks an anomaly)."""
    return dict(
        center_norm=float(np.linalg.norm(np.asarray(center, dtype=float))),
        latent_mean_norm=float(np.linalg.norm(z.mean(axis=0))),
        latent_trace_cov=float(np.trace(np.atleast_2d(np.cov(z, rowvar=False)))),
        mean_score_target=float(np.asarray(scores)[y_test == 0].mean()),
        mean_score_anomaly=float(np.asarray(scores)[y_test == 1].mean()),
    )


class Experiments:
    """QSVDD runs on one OCCData, logged under `runs_dir` (default results/runs).

    n_qubits picks the circuit layout (engine.qsvdd.circuit.LAYOUTS); 8 is the original study.
    `prefix` is prepended to every run name and `config` overrides base_config in every run,
    so a variant (e.g. the 6-qubit one, prefix "6q-") never collides with the 8-qubit runs
    the loaders in engine.qsvdd.load look up by name. Non-8-qubit runs also get an
    "<n>q" tag. With the defaults every run is recorded exactly as before.

    batch_center=True makes every run train against the minibatch mean latent and score
    against c* = mean training latent under the scored params (train_qsvdd); a run can still
    override it with batch_center=... in its kwargs.
    """

    def __init__(self, data: OCCData, runs_dir=None, n_qubits=N_QUBITS, prefix="", config=None,
                 batch_center=False):
        self.data = data
        self.batch_center = batch_center
        self.runs_dir = runs_dir
        self.n_qubits = n_qubits
        self.prefix = prefix
        self.qnode = get_qnode(n_qubits)
        self.image_size = int(round(2 ** (n_qubits / 2)))
        self.config = dict(config or {})
        if n_qubits != N_QUBITS:
            self.config = {**dict(n_qubits=n_qubits, readout_wires=readout_wires(n_qubits),
                                  image_size=self.image_size), **self.config}

    def base_config(self, **overrides):
        return base_config(self.data.meta, **{**self.config, **overrides})

    def new_run(self, name, tags=(), **kw):
        if self.n_qubits != N_QUBITS:
            tags = tuple(tags) + (f"{self.n_qubits}q",)
        return xlog.new_run(self.prefix + name, runs_dir=self.runs_dir, tags=tags, **kw)

    # ------------------------------------------------------------------
    # logging wrappers: every experiment goes through one of these
    # ------------------------------------------------------------------
    def run_and_log(self, name, X_train, *, question=None, latent_dim=LATENT_DIM, seed=SEED,
                    steps=STEPS, lr=LEARNING_RATE, batch_size=BATCH_SIZE,
                    extra_config=None, tags=(), notes="", show=False, **kw):
        """Train a QSVDD model, evaluate it on val and test, and record everything.

        Returns (run, out) where `out` holds the in-memory artifacts (params, center,
        curves, scores) so the caller can keep working with them.
        """
        d = self.data
        record = {}
        kw.setdefault("batch_center", self.batch_center)
        cfg = self.base_config(latent_dim=latent_dim, seed=seed, steps=steps, lr=lr,
                               batch_size=batch_size, n_train=int(len(X_train)))
        # train_qsvdd options passed through **kw must reach the recorded config too
        for key in ("use_data_driven_center", "center_subsample_size"):
            if key in kw:
                cfg[key] = kw[key]
        if not cfg["use_data_driven_center"]:
            cfg.pop("center_subsample_size", None)
        if kw["batch_center"]:
            cfg.update(use_data_driven_center=True, center_mode="batch",
                       center_eval="mean latent of the full training set under the scored params")
            cfg.pop("center_subsample_size", None)
        cfg.update(extra_config or {})

        with self.new_run(name, question=question, config=cfg, tags=tags, notes=notes) as run:
            params, loss_history, center, val_hist = train_qsvdd(
                X_train, latent_dim=latent_dim, steps=steps, lr=lr, batch_size=batch_size,
                seed=seed, X_val=d.X_val, y_val=d.y_val, eval_every=EVAL_EVERY,
                record=record, qnode=self.qnode, **kw)
            val_auc, *_ = evaluate_qsvdd(params, d.X_val, d.y_val, latent_dim, center, self.qnode)
            test_auc, fpr, tpr, scores = evaluate_qsvdd(params, d.X_test, d.y_test,
                                                        latent_dim, center, self.qnode)
            params_init = record.pop("_params_init")
            params_final = record.pop("_params_final")
            # the centre each parameter set is scored against: `center` in the default
            # mode, c* of those params with batch_center
            center_init = record.pop("_center_init", center)
            center_final = record.pop("_center_final", center)
            # step 0 (untrained, same center) and step `steps` (no early stopping):
            # together with test_auc these separate what the center does to scoring
            # from what the SVDD objective does to the parameters.
            test_auc_init, *_ = evaluate_qsvdd(params_init, d.X_test, d.y_test,
                                               latent_dim, center_init, self.qnode)
            test_auc_final, _, _, scores_final = evaluate_qsvdd(params_final, d.X_test, d.y_test,
                                                                latent_dim, center_final,
                                                                self.qnode)
            # collapse diagnostics on the test latents: the *_final keys describe the reported
            # model (final params, scored against center_final), the unsuffixed ones the
            # early-stopped checkpoint (params, center), as test_auc_final / test_auc
            z = np.array(batch_predict(self.qnode, d.X_test, params, latent_dim), dtype=float)
            z_final = np.array(batch_predict(self.qnode, d.X_test, params_final, latent_dim),
                               dtype=float)
            diag = dict(
                test_auc_init=float(test_auc_init), test_auc_final=float(test_auc_final),
                **collapse_diagnostics(z, center, scores, d.y_test),
                **{f"{k}_final": v for k, v in collapse_diagnostics(
                    z_final, center_final, scores_final, d.y_test).items()},
            )
            run.log_metrics(test_auc=float(test_auc), val_auc=float(val_auc),
                            val_test_gap=float(val_auc - test_auc), **diag, **record)
            run.log_history(loss_history, val_hist)
            run.log_array("params", params)
            run.log_array("params_final", params_final)
            run.log_array("center", center)
            if kw["batch_center"]:
                run.log_array("center_final", center_final)
            run.log_scores(scores, d.y_test)
            # the reported model is the final step (config.MODEL_SELECTION): keep its scores too
            run.log_array("scores_test_final", np.asarray(scores_final, dtype=float))
            xfig.standard_figures(run, loss_history=loss_history, val_hist=val_hist,
                                  fpr=fpr, tpr=tpr, auc=test_auc, scores=scores,
                                  y_anomaly=d.y_test, params=params,
                                  latent_dim=latent_dim, show=show)

        print(f"[{run.id}] val {val_auc:.4f} | test {test_auc:.4f} | "
              f"best step {record.get('best_step')} | {record.get('elapsed_s', 0):.1f}s")
        return run, dict(params=params, params_init=params_init, params_final=params_final,
                         center=center, center_final=center_final, loss_history=loss_history,
                         val_hist=val_hist, val_auc=float(val_auc), test_auc=float(test_auc),
                         fpr=fpr, tpr=tpr, scores=scores, **diag, **record)

    def eval_and_log(self, name, scores, *, question=None, parent_run=None, extra_config=None,
                     tags=(), notes="", show=False, metrics=None):
        """Record an inference-only evaluation (no training), e.g. a Q4 noise point.

        `parent_run` should be the id of the run whose trained parameters were reused,
        so the result stays traceable to the model it came from. `metrics` adds scalar
        metrics next to test_auc (e.g. the AUC under another scoring rule, as a diagnostic).
        """
        y_test = self.data.y_test
        scores = np.asarray(scores, dtype=float)
        test_auc = float(roc_auc_score(y_test, scores))
        fpr, tpr, _ = roc_curve(y_test, scores)

        cfg = self.base_config(trained=False)
        cfg.update(extra_config or {})
        with self.new_run(name, question=question, config=cfg, tags=tags, notes=notes,
                          parent_run=parent_run) as run:
            run.log_metrics(test_auc=test_auc, **(metrics or {}))
            run.log_scores(scores, y_test)
            xfig.standard_figures(run, fpr=fpr, tpr=tpr, auc=test_auc, scores=scores,
                                  y_anomaly=y_test,
                                  latent_dim=cfg.get("latent_dim"), show=show)

        print(f"[{run.id}] test {test_auc:.4f}")
        return run, test_auc

    def log_summary(self, name, question, rows, figure=None, table_name="summary", config=None,
                    **metrics):
        """Record a sweep's summary table (and optional figure) as its own run.

        `config` overrides base_config fields that differ from the defaults for the whole
        sweep (e.g. use_data_driven_center=False), so the summary row is not mislabelled.
        With batch_center the summary config also gets center_mode="batch" (unless `config`
        sets center_mode)."""
        config = {**({"center_mode": "batch"} if self.batch_center else {}), **(config or {})}
        with self.new_run(name, question=question,
                          config=self.base_config(kind="summary", **config),
                          tags=("summary",)) as run:
            run.log_table(table_name, rows)
            if metrics:
                run.log_metrics(**metrics)
            if figure is not None:
                run.log_figure(figure, table_name)
        print(f"[{run.id}] summary table with {len(rows)} rows -> {run.dir}")
        return run

    def run_seeds(self, X_train, latent_dim=LATENT_DIM, seeds=SEEDS, steps=STEPS,
                  lr=LEARNING_RATE, batch_size=BATCH_SIZE, name="multiseed",
                  question=None, tags=(), **kw):
        """Train once per seed; return per-seed val/test AUC plus the best-on-val run.

        Every seed is logged as its own run, so the mean +/- std reported in the write-up
        can be recomputed from the registry at any time. Model selection uses the
        validation split only. The test AUC of the selected run is the number to report;
        the mean +/- std describes seed sensitivity.
        """
        runs = []
        for s in seeds:
            run, out = self.run_and_log(name, X_train, question=question,
                                        latent_dim=latent_dim, seed=s, steps=steps, lr=lr,
                                        batch_size=batch_size,
                                        tags=tuple(tags) + ("multiseed",), verbose_every=0,
                                        **kw)
            runs.append(dict(seed=s, run_id=run.id, val=out["val_auc"], test=out["test_auc"],
                             val_hist=out["val_hist"], params=out["params"],
                             center=out["center"], center_final=out["center_final"],
                             loss=out["loss_history"],
                             best_step=out.get("best_step"),
                             params_final=out["params_final"],
                             test_init=out["test_auc_init"], test_final=out["test_auc_final"],
                             latent_trace_cov=out["latent_trace_cov"],
                             center_norm=out["center_norm"],
                             latent_trace_cov_final=out["latent_trace_cov_final"],
                             center_norm_final=out["center_norm_final"]))

        summary_config = {k: kw[k] for k in ("use_data_driven_center",) if k in kw}
        if kw.get("batch_center", self.batch_center):
            summary_config["center_mode"] = "batch"
        elif self.batch_center:     # a fixed-centre arm run from a batch-centre Experiments
            summary_config["center_mode"] = "fixed"
        best = max(runs, key=lambda r: r["val"])
        v = np.array([r["test"] for r in runs])
        print(f"  test AUC {v.mean():.4f} +/- {v.std():.4f}  |  best-on-val seed {best['seed']}"
              f" -> test {best['test']:.4f}")
        print(f"  val-to-test optimism gap on the selected run: "
              f"{best['val'] - best['test']:+.4f}")

        self.log_summary(f"{name}-summary", question,
                         [{k: r[k] for k in ("seed", "run_id", "val", "test", "best_step",
                                             "test_init", "test_final")}
                          for r in runs],
                         table_name="per_seed",
                         config=summary_config,
                         latent_dim=latent_dim, n_seeds=len(runs),
                         test_auc_mean=float(v.mean()), test_auc_std=float(v.std()),
                         best_seed=best["seed"], best_test_auc=float(best["test"]),
                         best_val_auc=float(best["val"]))
        return runs, best


# ----------------------------------------------------------------------
# inference-only helpers (Q4, Q6b) and statistics (Q6)
# ----------------------------------------------------------------------
def noisy_latents(params, X, latent_dim, depol_p, n_qubits=N_QUBITS):
    """(N, latent_dim) latents of fixed parameters under depolarizing noise, one image at a
    time (the default.mixed circuit is not batched)."""
    noisy_circuit = make_noisy_qcnn_circuit(latent_dim, depol_p, n_wires=n_qubits)
    return np.array([np.atleast_1d(np.asarray(noisy_circuit(x, params), dtype=float))
                     for x in X])


def noisy_scores(params, center, X, latent_dim, depol_p, n_qubits=N_QUBITS):
    """Anomaly scores of fixed parameters under depolarizing noise, against `center`."""
    z = noisy_latents(params, X, latent_dim, depol_p, n_qubits)
    return list(np.sum((z - np.asarray(center, dtype=float)) ** 2, axis=1))


def refit_center_scores(params, X_train, X_test, y_test, latent_dim, qnode=qcnn_qnode):
    """Scores against c* = mean training latent under `params`, fitted after training."""
    c_star = compute_data_driven_center(X_train, latent_dim, params, qnode)
    _, _, _, s = evaluate_qsvdd(params, X_test, y_test, latent_dim, c_star, qnode)
    return s


def paired_stats(a, b, n_boot=10_000, seed=0):
    """Mean difference b - a with a 95% paired bootstrap CI and a Wilcoxon p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = float(wilcoxon(b, a).pvalue) if np.any(d != 0) else 1.0
    return dict(mean_zero=a.mean(), std_zero=a.std(), mean_data=b.mean(), std_data=b.std(),
                delta=d.mean(), ci_lo=lo, ci_hi=hi, p_wilcoxon=p,
                wins_data=int((d > 0).sum()), n=len(d))
