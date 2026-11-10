"""One function per research question of the QSVDD study (Q1-Q6).

Each runs the experiment, logs every run and its summary through an Experiments object, and
returns what the notebook needs to display. Inputs that used to be notebook globals from an
earlier question (the Q1 parameters for Q4, the Q2 sweep for Q5, the Q6 runs for Q6b) are
explicit arguments.
"""

import numpy as np

from engine.common import figures as xfig
from engine.qsvdd.baselines import (classical_controls, evaluate_classical_dsvdd, l2_normalize,
                                 train_classical_dsvdd)
from engine.qsvdd.config import (BATCH_SIZE, CENTER_LATENT_DIMS, CENTER_MODES, CENTER_SEEDS,
                              CLASSICAL_EPOCHS, HARDWARE_QML_REF, LATENT_DIM,
                              LATENT_DIMS, LEARNING_RATE, NOISE_LEVELS, SEED, STEPS,
                              TRAIN_SIZES, UNTRAINED_BAR)
from engine.qsvdd.data import load_train_all, subsample
from engine.qsvdd.experiments import (Experiments, noisy_scores, paired_stats,
                                   refit_center_scores)


def q1_baseline(exp: Experiments, latent_dim=LATENT_DIM, seed=SEED, lr=LEARNING_RATE, show=True,
                **run_kw):
    """Q1: one-class QSVDD on the target class, data-driven centre, early stopping.

    run_kw goes to Experiments.run_and_log (e.g. steps=20 for a smoke test)."""
    return exp.run_and_log(
        "q1-baseline", exp.data.X_train, question="Q1",
        latent_dim=latent_dim, seed=seed, lr=lr, show=show,
        notes=("Q1 baseline: one-class QSVDD on the pneumonia target class, "
               "data-driven centre, early stopping on validation AUC."),
        **run_kw,
    )


def q1_classical_controls(exp: Experiments, qsvdd_run_id, qsvdd_test_auc,
                          latent_dim=LATENT_DIM, seed=SEED):
    """Classical one-class controls and supervised ceilings, logged next to the Q1 run."""
    d = exp.data
    # the full training split (both classes), normalized the same way the circuit sees it
    if d.X_train_all is not None:
        X_train_all, y_train_all = d.X_train_all, d.y_train_all
    else:
        X_train_all, y_train_all = load_train_all()
    controls = classical_controls(l2_normalize(d.X_train), l2_normalize(d.X_test), d.y_test,
                                  l2_normalize(X_train_all), y_train_all,
                                  latent_dim=latent_dim, seed=seed)
    for k, v in controls.items():
        print(f"{k:<45} AUC = {v:.4f}")
    print(f"\n{'QSVDD (this notebook)':<45} AUC = {qsvdd_test_auc:.4f}")

    exp.log_summary("classical-controls", "Q1",
                    [{"method": k,
                      "uses_labels": k.startswith("SUPERVISED"),
                      "auc": float(v)} for k, v in controls.items()]
                    + [{"method": "QSVDD (this run)", "uses_labels": False,
                        "auc": float(qsvdd_test_auc)}],
                    table_name="controls",
                    qsvdd_run=qsvdd_run_id, qsvdd_test_auc=float(qsvdd_test_auc),
                    best_one_class_baseline=float(max(
                        v for k, v in controls.items() if not k.startswith("SUPERVISED"))))
    return controls


def q2_latent_dim(exp: Experiments, latent_dims=LATENT_DIMS, seed=SEED, **run_kw):
    """Q2: single-seed latent-dimension sweep. Returns ({ld: test_auc}, rows, fig)."""
    sweep_results, sweep_rows = {}, []
    for ld in latent_dims:
        print(f"\n--- latent_dim = {ld} ---")
        run, out = exp.run_and_log("q2-latent-dim", exp.data.X_train, question="Q2",
                                   latent_dim=ld, seed=seed, verbose_every=0,
                                   tags=("sweep:latent_dim",),
                                   notes="Q2: single-seed latent-dimension sweep.", **run_kw)
        sweep_results[ld] = out["test_auc"]
        sweep_rows.append(dict(latent_dim=ld, run_id=run.id, val_auc=out["val_auc"],
                               test_auc=out["test_auc"], best_step=out.get("best_step"),
                               elapsed_s=out.get("elapsed_s")))

    fig = xfig.fig_sweep(list(sweep_results), list(sweep_results.values()), "latent_dim")
    exp.log_summary("q2-summary", "Q2", sweep_rows, figure=fig, table_name="latent_dim_sweep",
                    best_latent_dim=max(sweep_results, key=sweep_results.get),
                    best_test_auc=float(max(sweep_results.values())))
    return sweep_results, sweep_rows, fig


def q2_rerun_points(exp: Experiments, latent_dims, seed, reason, **run_kw):
    """Retrain some Q2 points and log a new q2-summary with the other points unchanged.

    Reads the latest q2-summary of exp's prefix, retrains only `latent_dims` (same run name,
    tag "rerun"), and logs a summary whose rows point to the new runs for those dims and to
    the old runs for the rest. `seed` must be the seed of the original sweep, so the sweep
    stays single-seed and comparable; `reason` goes into the notes of every new run.
    Returns ({ld: test_auc}, rows, fig) like q2_latent_dim.
    """
    from engine.qsvdd.load import latest_run_id, load_q2

    old_summary = latest_run_id("q2-summary", exp.runs_dir, exp.prefix)
    _, table = load_q2(exp.runs_dir, prefix=exp.prefix)
    rows = {int(r["latent_dim"]): dict(r, latent_dim=int(r["latent_dim"]))
            for r in table.to_dict("records")}
    for ld in latent_dims:
        print(f"\n--- latent_dim = {ld} (rerun; replaces {rows[ld]['run_id']}) ---")
        run, out = exp.run_and_log("q2-latent-dim", exp.data.X_train, question="Q2",
                                   latent_dim=ld, seed=seed, verbose_every=0,
                                   tags=("sweep:latent_dim", "rerun"),
                                   notes=f"Q2 point rerun: {reason} Replaces {rows[ld]['run_id']}.",
                                   **run_kw)
        rows[ld] = dict(latent_dim=ld, run_id=run.id, val_auc=out["val_auc"],
                        test_auc=out["test_auc"], best_step=out.get("best_step"),
                        elapsed_s=out.get("elapsed_s"))

    sweep_rows = [rows[ld] for ld in sorted(rows)]
    sweep_results = {r["latent_dim"]: r["test_auc"] for r in sweep_rows}
    fig = xfig.fig_sweep(list(sweep_results), list(sweep_results.values()), "latent_dim")
    exp.log_summary("q2-summary", "Q2", sweep_rows, figure=fig, table_name="latent_dim_sweep",
                    config=dict(seed=seed, supersedes=old_summary, rerun_latent_dims=list(latent_dims),
                                rerun_reason=reason),
                    best_latent_dim=max(sweep_results, key=sweep_results.get),
                    best_test_auc=float(max(sweep_results.values())))
    return sweep_results, sweep_rows, fig


def q3_data_efficiency(exp: Experiments, train_sizes=TRAIN_SIZES, latent_dim=LATENT_DIM,
                       seed=SEED, **run_kw):
    """Q3: how few target-class X-rays does QSVDD need? Returns ({n: auc}, rows, fig)."""
    X_train = exp.data.X_train
    size_results, size_rows = {}, []
    for n in train_sizes:
        n = len(X_train) if n is None else n
        X_sub = subsample(X_train, n)
        print(f"\n--- n_train_target = {n} ---")
        run, out = exp.run_and_log(f"q3-data-efficiency-n{n}", X_sub, question="Q3",
                                   latent_dim=latent_dim, seed=seed, verbose_every=0,
                                   tags=("sweep:train_size",),
                                   notes="Q3: how few target-class X-rays does QSVDD need?",
                                   **run_kw)
        size_results[n] = out["test_auc"]
        size_rows.append(dict(n_train=n, run_id=run.id, val_auc=out["val_auc"],
                              test_auc=out["test_auc"], best_step=out.get("best_step")))

    fig = xfig.fig_sweep(list(size_results), list(size_results.values()), "train_size",
                         title_suffix=f"latent_dim={latent_dim}")
    exp.log_summary("q3-summary", "Q3", size_rows, figure=fig, table_name="train_size_sweep",
                    latent_dim=latent_dim,
                    best_n_train=max(size_results, key=size_results.get),
                    best_test_auc=float(max(size_results.values())))
    return size_results, size_rows, fig


def q4_noise(exp: Experiments, params, center, parent_run_id, noiseless_auc,
             noise_levels=NOISE_LEVELS, latent_dim=LATENT_DIM):
    """Q4: the FIXED Q1 parameters re-evaluated under depolarizing noise (inference only).

    Each point is logged with parent_run set to the Q1 run whose parameters it reuses; the
    p = 0 point is the Q1 run itself. Returns ({p: auc}, rows, fig).
    """
    noise_results, noise_rows = {}, []
    for p_noise in noise_levels:
        if p_noise == 0.0:
            # noiseless point: the Q1 baseline itself, no need to recompute
            auc = noiseless_auc
            run_id = parent_run_id
        else:
            scores = noisy_scores(params, center, exp.data.X_test, latent_dim, p_noise,
                                  n_qubits=exp.n_qubits)
            run, auc = exp.eval_and_log(f"q4-noise-p{p_noise}", scores, question="Q4",
                                        parent_run=parent_run_id,
                                        extra_config=dict(depol_p=p_noise, latent_dim=latent_dim,
                                                          device="default.mixed", trained=False),
                                        tags=("sweep:noise",),
                                        notes="Q4: fixed Q1 parameters re-evaluated under noise.")
            run_id = run.id
        noise_results[p_noise] = auc
        noise_rows.append(dict(depol_p=p_noise, run_id=run_id, test_auc=float(auc)))
        print(f"depolarizing p={p_noise:.3f} -> AUC={auc:.4f}")

    fig = xfig.fig_sweep(list(noise_results), list(noise_results.values()), "noise",
                         hline=HARDWARE_QML_REF)
    exp.log_summary("q4-summary", "Q4", noise_rows, figure=fig, table_name="noise_sweep",
                    parent_run_id=parent_run_id, latent_dim=latent_dim,
                    auc_at_p0=float(noise_results[0.0]),
                    auc_at_pmax=float(noise_results[max(noise_levels)]))
    return noise_results, noise_rows, fig


def q5_classical_dsvdd(exp: Experiments, qsvdd_sweep_results, latent_dims=LATENT_DIMS,
                       seed=SEED, epochs=CLASSICAL_EPOCHS):
    """Q5: classical CNN DSVDD per latent_dim, next to the Q2 QSVDD sweep.

    qsvdd_sweep_results is Q2's {latent_dim: test_auc}. Returns ({ld: auc}, rows, fig).
    """
    d = exp.data
    from sklearn.metrics import roc_curve

    classical_results, classical_rows = {}, []
    for ld in latent_dims:
        side = exp.image_size
        cfg = dict(model="dsvdd-classical", encoding=f"{side}x{side} raw pixels",
                   latent_dim=ld, seed=seed, epochs=epochs, lr=1e-3,
                   batch_size=BATCH_SIZE, use_data_driven_center=False,
                   model_selection="final epoch (no early stopping)", device="cpu/gpu keras")
        with exp.new_run("q5-classical-dsvdd", question="Q5", config=exp.base_config(**cfg),
                         tags=("baseline", "sweep:latent_dim"),
                         notes="Q5: classical CNN DSVDD baseline, same loss, c = 0.") as run:
            model, loss_history = train_classical_dsvdd(d.X_train, latent_dim=ld, epochs=epochs,
                                                        seed=seed, image_size=exp.image_size)
            auc_c, scores_c = evaluate_classical_dsvdd(model, d.X_test, d.y_test)
            fpr_c, tpr_c, _ = roc_curve(d.y_test, scores_c)
            run.log_config(n_params=int(model.count_params()))
            run.log_metrics(test_auc=float(auc_c))
            run.log_history(loss_history)
            run.log_scores(scores_c, d.y_test)
            xfig.standard_figures(run, loss_history=loss_history, fpr=fpr_c, tpr=tpr_c,
                                  auc=auc_c, scores=scores_c, y_anomaly=d.y_test,
                                  latent_dim=ld, label="DSVDD")
        classical_results[ld] = float(auc_c)
        classical_rows.append(dict(latent_dim=ld, run_id=run.id, test_auc=float(auc_c),
                                   n_params=int(model.count_params()),
                                   qsvdd_test_auc=qsvdd_sweep_results.get(ld)))
        print(f"Classical DSVDD | latent_dim={ld} | params={model.count_params()} | AUC={auc_c:.4f}")

    fig = xfig.fig_grouped_bar(
        list(latent_dims),
        {"QSVDD (quantum, 75 params)": [qsvdd_sweep_results[ld] for ld in latent_dims],
         "DSVDD (classical CNN)": [classical_results[ld] for ld in latent_dims]},
        kind="latent_dim")
    exp.log_summary("q5-summary", "Q5", classical_rows, figure=fig,
                    table_name="qsvdd_vs_dsvdd",
                    best_classical_latent_dim=max(classical_results, key=classical_results.get),
                    best_classical_test_auc=float(max(classical_results.values())))
    return classical_results, classical_rows, fig


def q6_center_ablation(exp: Experiments, latent_dims=CENTER_LATENT_DIMS, modes=CENTER_MODES,
                       seeds=CENTER_SEEDS, **run_kw):
    """Q6: paired centre ablation; {(latent_dim, mode): per-seed dicts from run_seeds}."""
    center_runs = {}
    for ld in latent_dims:
        for mode in modes:
            print(f"\n--- Q6 | latent_dim = {ld} | center = {mode} ---")
            runs, _ = exp.run_seeds(
                exp.data.X_train, latent_dim=ld, seeds=seeds,
                name=f"q6-center-{mode}", question="Q6",
                tags=("sweep:center", f"center:{mode}"),
                use_data_driven_center=(mode == "data"),
                **run_kw,
            )
            center_runs[(ld, mode)] = runs
    return center_runs


def q6b_refit(exp: Experiments, center_runs, latent_dims=CENTER_LATENT_DIMS):
    """Q6b: the c = 0 arm re-scored against c* = mean training latent (inference only).

    Completes the 2x2 table: trained against c = 0, but scored against a data mean.
    Returns {(latent_dim, "early"|"final"): [test AUC per seed]}.
    """
    d = exp.data
    refit_results = {}
    for ld in latent_dims:
        for r in center_runs[(ld, "zero")]:
            for which, p in (("early", r["params"]), ("final", r["params_final"])):
                s = refit_center_scores(p, d.X_train, d.X_test, d.y_test, ld, qnode=exp.qnode)
                _, auc_refit = exp.eval_and_log(
                    f"q6b-refit-{which}", s, question="Q6", parent_run=r["run_id"],
                    extra_config=dict(latent_dim=ld, seed=r["seed"], trained=True,
                                      use_data_driven_center=False,
                                      scoring="c* = mean train latent, fitted after training",
                                      params_used=which),
                    tags=("sweep:center", "center:zero-refit"),
                    notes=f"Q6b: c = 0 trained ({which} params), re-scored against c*.")
                refit_results.setdefault((ld, which), []).append(auc_refit)
    return refit_results


def q6_metrics(steps=STEPS):
    return (("test_init", "untrained (step 0)"),
            ("test_final", f"final (step {steps})"),
            ("test", "early-stopped"))


def q6_summary_tables(center_runs, refit_results, latent_dims=CENTER_LATENT_DIMS,
                      seeds=CENTER_SEEDS, steps=STEPS, verbose=True):
    """Paired statistics per latent_dim and metric. Returns (rows, metrics)."""
    metrics_def = q6_metrics(steps)
    q6_rows, q6_metrics_out = [], {}
    for ld in latent_dims:
        zero = {r["seed"]: r for r in center_runs[(ld, "zero")]}
        data = {r["seed"]: r for r in center_runs[(ld, "data")]}
        common = [s for s in seeds if s in zero and s in data]
        for key, label in metrics_def:
            st = paired_stats([zero[s][key] for s in common], [data[s][key] for s in common])
            q6_rows.append(dict(latent_dim=ld, metric=key, label=label,
                                **{k: float(v) if isinstance(v, (float, np.floating)) else v
                                   for k, v in st.items()}))
            q6_metrics_out[f"d{ld}_{key}_delta"] = float(st["delta"])
            q6_metrics_out[f"d{ld}_{key}_p"] = st["p_wilcoxon"]
            if verbose:
                print(f"d={ld:2d} | {label:22s} | c=0 {st['mean_zero']:.4f} +/- {st['std_zero']:.4f}"
                      f" | data {st['mean_data']:.4f} +/- {st['std_data']:.4f}"
                      f" | delta {st['delta']:+.4f} [{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}]"
                      f" | p={st['p_wilcoxon']:.3g} | data wins {st['wins_data']}/{st['n']}")
        for which in ("early", "final"):
            v = np.array(refit_results.get((ld, which), []))
            if len(v):
                if verbose:
                    print(f"d={ld:2d} | c=0 trained, re-scored vs c* ({which}): "
                          f"{v.mean():.4f} +/- {v.std():.4f}")
                q6_rows.append(dict(latent_dim=ld, metric=f"refit_{which}",
                                    label=f"c=0 trained, scored vs c* ({which})",
                                    mean_zero=float(v.mean()), std_zero=float(v.std()),
                                    n=len(v)))
        tz = np.array([zero[s]["latent_trace_cov"] for s in common])
        td = np.array([data[s]["latent_trace_cov"] for s in common])
        if verbose:
            print(f"d={ld:2d} | latent total variance: c=0 {tz.mean():.3e} | data {td.mean():.3e}")
        q6_metrics_out[f"d{ld}_latent_trace_cov_zero"] = float(tz.mean())
        q6_metrics_out[f"d{ld}_latent_trace_cov_data"] = float(td.mean())
    return q6_rows, q6_metrics_out


def q6_figures(center_runs, latent_dims=CENTER_LATENT_DIMS, modes=CENTER_MODES,
               seeds=CENTER_SEEDS, steps=STEPS, untrained_bar=UNTRAINED_BAR):
    """One paired slope plot per latent_dim and metric, plus a grouped bar of every arm.

    untrained_bar is the reference line of the paired plots (the 8-qubit untrained control
    by default; pass the variant's own value, or None for no line).
    Returns (figs_by_name, grouped_bar_fig). Labels follow xfig.LANG.
    """
    pt = xfig.LANG == "pt"
    metrics_def = q6_metrics(steps)
    figs = {}
    for ld in latent_dims:
        zero = {r["seed"]: r for r in center_runs[(ld, "zero")]}
        data = {r["seed"]: r for r in center_runs[(ld, "data")]}
        common = [s for s in seeds if s in zero and s in data]
        for key, _ in metrics_def:
            figs[f"paired_d{ld}_{key}"] = xfig.fig_paired(
                common, [zero[s][key] for s in common], [data[s][key] for s in common],
                labels=("c = 0", "dados" if pt else "data-driven"),
                title_suffix=f"d={ld}, {key}", hline=untrained_bar,
                hline_label="não treinado" if pt else "untrained")

    bar = xfig.fig_grouped_bar(
        list(latent_dims),
        {f"{mode} | {label}": [np.mean([r[key] for r in center_runs[(ld, mode)]])
                               for ld in latent_dims]
         for mode in modes for key, label in metrics_def},
        kind="latent_dim", title=xfig.t("t_center"))
    return figs, bar


def q6_summary(exp: Experiments, center_runs, refit_results, latent_dims=CENTER_LATENT_DIMS,
               modes=CENTER_MODES, seeds=CENTER_SEEDS, steps=STEPS, untrained_bar=UNTRAINED_BAR):
    """Q6 summary: paired statistics, figures, and the q6-summary run. Returns (rows, figs)."""
    q6_rows, q6_metrics_out = q6_summary_tables(center_runs, refit_results, latent_dims,
                                                seeds, steps)
    figs, bar = q6_figures(center_runs, latent_dims, modes, seeds, steps, untrained_bar)
    summary = exp.log_summary("q6-summary", "Q6", q6_rows, figure=bar,
                              table_name="center_ablation",
                              config=dict(use_data_driven_center="ablation: zero vs data"),
                              **q6_metrics_out)
    for name, fig in figs.items():
        summary.log_figure(fig, name)
    return q6_rows, {**figs, "center_ablation": bar}
