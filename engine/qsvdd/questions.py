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
from sklearn.metrics import roc_auc_score

from engine.qsvdd.config import (BATCH_SIZE, CENTER_LATENT_DIMS, CENTER_MODES, CENTER_SEEDS,
                              CLASSICAL_EPOCHS, DSVDD_LATENT_DIMS, DSVDD_LR, DSVDD_MODES,
                              DSVDD_WEIGHT_DECAY, EVAL_EVERY,
                              LATENT_DIM, LATENT_DIMS, LEARNING_RATE, N_PARAMS, NOISE_LEVELS,
                              SEED, SEEDS, STEPS, TRAIN_SIZES)
from engine.qsvdd.data import load_train_all, subsample
from engine.qsvdd.experiments import (Experiments, noisy_latents, paired_stats,
                                   refit_center_scores)
from engine.qsvdd.train import batch_predict, compute_data_driven_center, evaluate_qsvdd


def q1_baseline(exp: Experiments, latent_dim=LATENT_DIM, seed=SEED, lr=LEARNING_RATE, show=True,
                **run_kw):
    """Q1: one-class QSVDD on the target class, data-driven centre, early stopping.

    run_kw goes to Experiments.run_and_log (e.g. steps=20 for a smoke test)."""
    if exp.batch_center:
        notes = ("Q1 baseline: one-class QSVDD on the pneumonia target class, per-batch centre "
                 "during training, scored against c* = mean latent of the full training set; "
                 "final step reported.")
    else:
        notes = ("Q1 baseline: one-class QSVDD on the pneumonia target class, "
                 "data-driven centre, early stopping on validation AUC.")
    return exp.run_and_log(
        "q1-baseline", exp.data.X_train, question="Q1",
        latent_dim=latent_dim, seed=seed, lr=lr, show=show,
        notes=notes,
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
                                  latent_dim=latent_dim, seed=seed, normal_label=d.normal_label)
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
        X_sub = subsample(X_train, n, seed=seed)   # the sweep's seed also draws the subset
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


def q4_noise(exp: Experiments, params, train_center, parent_run_id, seed,
             noise_levels=NOISE_LEVELS, latent_dim=LATENT_DIM, n_center=100, params_used="final"):
    """Q4: FIXED trained parameters re-evaluated under depolarizing noise (inference only).

    The noise model applies a depolarizing channel on every wire after the embedding and
    after the ansatz (engine.qsvdd.circuit.make_noisy_qcnn_circuit). Noise shifts every
    latent (it shrinks Pauli expectation values towards 0), so scoring noisy latents against
    the noiseless training centre mixes the noise with a stale centre. The centre is
    therefore shifted by the drift the noise induces on `n_center` training images (drawn
    with `seed`): c(p) = c + mean z_p - mean z_0 over those images, as one would recalibrate
    on the noisy device with training data only. At p = 0 this is exactly the training
    centre, so that point equals the noiseless model. The AUC against the unshifted centre
    is logged as the diagnostic `test_auc_train_centre`. Each point records parent_run.
    With exp.batch_center, `train_center` must be c* of `params` (the run's center_final);
    the config and notes say so. Returns ({p: auc}, rows, fig).
    """
    d = exp.data
    bc_cfg, bc_note = {}, ""
    if exp.batch_center:
        bc_cfg = dict(train_center="c* = mean latent of the full training set under the "
                                   "final params (batch-centre training)")
        bc_note = " Training centre = c* of the final params (batch-centre training)."
    X_c = subsample(d.X_train, n_center, seed=seed)
    c_train = np.asarray(train_center, dtype=float)
    z_c0 = np.array(batch_predict(exp.qnode, X_c, params, latent_dim), dtype=float)
    noise_results, noise_rows = {}, []
    for p_noise in noise_levels:
        if p_noise == 0.0:
            z_test = np.array(batch_predict(exp.qnode, d.X_test, params, latent_dim), dtype=float)
            z_c = z_c0
        else:
            z_test = noisy_latents(params, d.X_test, latent_dim, p_noise, exp.n_qubits)
            z_c = noisy_latents(params, X_c, latent_dim, p_noise, exp.n_qubits)
        c_p = c_train + z_c.mean(axis=0) - z_c0.mean(axis=0)
        scores = ((z_test - c_p) ** 2).sum(axis=1)
        auc_train_c = float(roc_auc_score(d.y_test, ((z_test - c_train) ** 2).sum(axis=1)))
        run, auc = exp.eval_and_log(
            f"q4-noise-p{p_noise}", scores, question="Q4", parent_run=parent_run_id,
            extra_config=dict(depol_p=p_noise, latent_dim=latent_dim, seed=seed,
                              device="default.qubit" if p_noise == 0.0 else "default.mixed",
                              trained=True, params_used=params_used, n_center=n_center,
                              scoring="training centre shifted by the noise-induced drift of "
                                      "the mean latent of n_center training images", **bc_cfg),
            metrics=dict(test_auc_train_centre=auc_train_c),
            tags=("sweep:noise", "refit-centre"),
            notes="Q4: fixed trained parameters under noise, centre recalibrated for the drift."
                  + bc_note)
        noise_results[p_noise] = auc
        noise_rows.append(dict(depol_p=p_noise, run_id=run.id, test_auc=float(auc),
                               test_auc_train_centre=auc_train_c))
        print(f"depolarizing p={p_noise:.3f} -> AUC={auc:.4f} (noiseless training centre: {auc_train_c:.4f})")

    fig = xfig.fig_sweep(list(noise_results), list(noise_results.values()), "noise")
    exp.log_summary("q4-summary", "Q4", noise_rows, figure=fig, table_name="noise_sweep",
                    config=dict(seed=seed, params_used=params_used, n_center=n_center,
                                scoring="training centre shifted by the noise-induced drift",
                                **bc_cfg),
                    parent_run_id=parent_run_id, latent_dim=latent_dim,
                    auc_at_p0=float(noise_results[noise_levels[0]]),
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


# train_qsvdd options of each Q6 arm; "batch" trains against the minibatch mean latent
CENTER_MODE_KW = {"zero": dict(use_data_driven_center=False, batch_center=False),
                  "data": dict(use_data_driven_center=True, batch_center=False),
                  "batch": dict(batch_center=True)}


def q6_center_ablation(exp: Experiments, latent_dims=CENTER_LATENT_DIMS, modes=CENTER_MODES,
                       seeds=CENTER_SEEDS, **run_kw):
    """Q6: paired centre ablation; {(latent_dim, mode): per-seed dicts from run_seeds}.

    mode is a key of CENTER_MODE_KW ("zero", "data" or "batch")."""
    center_runs = {}
    for ld in latent_dims:
        for mode in modes:
            print(f"\n--- Q6 | latent_dim = {ld} | center = {mode} ---")
            runs, _ = exp.run_seeds(
                exp.data.X_train, latent_dim=ld, seeds=seeds,
                name=f"q6-center-{mode}", question="Q6",
                tags=("sweep:center", f"center:{mode}"),
                **CENTER_MODE_KW[mode],
                **run_kw,
            )
            center_runs[(ld, mode)] = runs
    return center_runs


def q6b_refit(exp: Experiments, center_runs, latent_dims=CENTER_LATENT_DIMS, arm="zero",
              which=("early", "final"), name="q6b-refit", X_train=None, question="Q6",
              notes=None, refit_of=None):
    """Q6b: one arm re-scored against c* = mean training latent (inference only).

    With arm="zero" (the default) it completes the 2x2 table: trained against c = 0, but
    scored against a data mean. Another arm (e.g. "data", trained against the 100-image
    initial centre) is re-scored the same way, so it can be compared with the batch-centre
    arm, which is scored against c* by construction. `which` picks the early-stopped
    ("early") and/or final ("final") params; runs are named f"{name}-{which}".
    X_train (default exp.data.X_train) is the set c* is the mean over: pass the subset a run
    trained on (Q3). `notes` replaces the default notes; `refit_of` (the reference run name)
    is recorded in the config when given, and so is n_train (the size of the set c* is
    fitted on) when X_train or refit_of is given.
    Returns {(latent_dim, which): [test AUC per seed]}.
    """
    d = exp.data
    record_n = X_train is not None or refit_of is not None
    X_train = d.X_train if X_train is None else X_train
    refit_results = {}
    for ld in latent_dims:
        for r in center_runs[(ld, arm)]:
            for w in which:
                p = r["params"] if w == "early" else r["params_final"]
                s = refit_center_scores(p, X_train, d.X_test, d.y_test, ld, qnode=exp.qnode)
                extra = dict(latent_dim=ld, seed=r["seed"], trained=True,
                             use_data_driven_center=(arm != "zero"),
                             scoring="c* = mean train latent, fitted after training",
                             params_used=w)
                if arm != "zero":
                    extra["refit_arm"] = arm
                if refit_of is not None:
                    extra["refit_of"] = refit_of
                if record_n:
                    extra["n_train"] = int(len(X_train))
                if notes is not None:
                    note = notes
                elif arm == "zero":
                    note = f"Q6b: c = 0 trained ({w} params), re-scored against c*."
                else:
                    note = f"Q6b: {arm}-centre arm trained ({w} params), re-scored against c*."
                _, auc_refit = exp.eval_and_log(
                    f"{name}-{w}", s, question=question, parent_run=r["run_id"],
                    extra_config=extra, tags=("sweep:center", f"center:{arm}-refit"),
                    notes=note)
                refit_results.setdefault((ld, w), []).append(auc_refit)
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
        # latent total variance on the test set: of the final (reported) params, and of the
        # early-stopped checkpoint (diagnostic); runs logged before the *_final metrics give nan
        for suffix, label in (("_final", "final params"), ("", "early-stopped checkpoint")):
            key = f"latent_trace_cov{suffix}"
            tz = np.array([zero[s].get(key, np.nan) for s in common], dtype=float)
            td = np.array([data[s].get(key, np.nan) for s in common], dtype=float)
            if verbose:
                print(f"d={ld:2d} | latent total variance ({label}): c=0 {tz.mean():.3e} | "
                      f"data {td.mean():.3e}")
            q6_metrics_out[f"d{ld}_{key}_zero"] = float(tz.mean())
            q6_metrics_out[f"d{ld}_{key}_data"] = float(td.mean())
    return q6_rows, q6_metrics_out


def _arm_seeds(center_runs, ld, a, b, seeds):
    """(runs of a by seed, runs of b by seed, paired seeds). seeds=None: the seeds both arms
    have, in arm a's order, with a warning when one arm has seeds the other lacks."""
    ra = {r["seed"]: r for r in center_runs[(ld, a)]}
    rb = {r["seed"]: r for r in center_runs[(ld, b)]}
    if seeds is None:
        seeds = [r["seed"] for r in center_runs[(ld, a)]]
        only_a, only_b = set(ra) - set(rb), set(rb) - set(ra)
        if only_a or only_b:
            print(f"WARNING d={ld}: seeds only in {a}: {sorted(only_a)}, only in {b}: "
                  f"{sorted(only_b)}; pairing on the common ones")
    return ra, rb, [s for s in seeds if s in ra and s in rb]


def q6_arm_comparison(center_runs, pairs, keys=("test_final",), latent_dims=CENTER_LATENT_DIMS,
                      seeds=None, verbose=True):
    """Paired statistics between any two Q6 arms, per latent_dim, (a, b) pair and metric.

    center_runs[(latent_dim, arm)] are per-seed dicts (q6_center_ablation / load_q6); pairs
    are (arm_a, arm_b) names, delta = b - a over `seeds` (default: the seeds both arms
    have, in arm a's order; a warning is printed if they differ). std_a / std_b use
    ddof=0 (paired_stats); std_a_ddof1 / std_b_ddof1 are the ones the text quotes.
    Returns a list of rows.
    """
    def sd1(v):
        return float(v.std(ddof=1)) if len(v) > 1 else float("nan")

    rows = []
    for ld in latent_dims:
        for a, b in pairs:
            if (ld, a) not in center_runs or (ld, b) not in center_runs:
                continue
            ra, rb, common = _arm_seeds(center_runs, ld, a, b, seeds)
            if not common:
                continue
            for key in keys:
                va = np.array([ra[s][key] for s in common], dtype=float)
                vb = np.array([rb[s][key] for s in common], dtype=float)
                st = paired_stats(va, vb)
                rows.append(dict(latent_dim=ld, arm_a=a, arm_b=b, metric=key,
                                 mean_a=float(st["mean_zero"]), std_a=float(st["std_zero"]),
                                 std_a_ddof1=sd1(va),
                                 mean_b=float(st["mean_data"]), std_b=float(st["std_data"]),
                                 std_b_ddof1=sd1(vb),
                                 delta=float(st["delta"]), ci_lo=float(st["ci_lo"]),
                                 ci_hi=float(st["ci_hi"]), p_wilcoxon=st["p_wilcoxon"],
                                 wins_b=st["wins_data"], n=st["n"]))
                if verbose:
                    r = rows[-1]
                    print(f"d={ld:2d} | {key:10s} | {a} {r['mean_a']:.4f} +/- {r['std_a_ddof1']:.4f}"
                          f" | {b} {r['mean_b']:.4f} +/- {r['std_b_ddof1']:.4f}"
                          f" | delta {r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
                          f" | p={r['p_wilcoxon']:.3g} | {b} wins {r['wins_b']}/{r['n']}")
    return rows


def q6_arm_figures(center_runs, pairs, key="test_final", latent_dims=CENTER_LATENT_DIMS,
                   seeds=None, untrained_bar=None):
    """One paired slope plot per latent_dim and (arm_a, arm_b) pair, labelled by arm name
    (seeds as in q6_arm_comparison). Returns {name: fig}."""
    pt = xfig.LANG == "pt"
    figs = {}
    for ld in latent_dims:
        for a, b in pairs:
            if (ld, a) not in center_runs or (ld, b) not in center_runs:
                continue
            ra, rb, common = _arm_seeds(center_runs, ld, a, b, seeds)
            figs[f"paired_d{ld}_{a}_vs_{b}_{key}"] = xfig.fig_paired(
                common, [ra[s][key] for s in common], [rb[s][key] for s in common],
                labels=(a, b), title_suffix=f"d={ld}, {key}", hline=untrained_bar,
                hline_label="não treinado" if pt else "untrained")
    return figs


def q6_figures(center_runs, latent_dims=CENTER_LATENT_DIMS, modes=CENTER_MODES,
               seeds=CENTER_SEEDS, steps=STEPS, untrained_bar=None):
    """One paired slope plot per latent_dim and metric, plus a grouped bar of every arm.

    untrained_bar is the reference line of the paired plots: pass the register's own
    untrained AUC from the registry (mean test_init of the q1-multiseed seeds), or None.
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
               modes=CENTER_MODES, seeds=CENTER_SEEDS, steps=STEPS, untrained_bar=None):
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


# ----------------------------------------------------------------------
# protocol of 2026-11-10: no early stopping (config.MODEL_SELECTION)
# ----------------------------------------------------------------------
def q1_random_init_control(exp: Experiments, seeds=SEEDS, n_inits=STEPS // EVAL_EVERY + 1,
                           latent_dim=LATENT_DIM, center_subsample_size=100):
    """Control for early stopping: random parameters, no training, selected by val AUC.

    Per seed, n_inits standard-normal parameter vectors (as many as the checkpoints early
    stopping chooses among), each with its data-driven centre, scored on val and test. If
    the best-on-validation one matches the early-stopped trained model, the early-stopping
    gain is a selection effect that uses the anomaly labels, not a training effect.
    Inference only. Returns (rows, summary run).
    """
    d = exp.data
    rows = []
    for s in seeds:
        rng = np.random.RandomState(10_000 + s)
        center_x = subsample(d.X_train, center_subsample_size, seed=s)
        val, test = [], []
        for _ in range(n_inits):
            p = rng.standard_normal(N_PARAMS)
            c = compute_data_driven_center(center_x, latent_dim, p, exp.qnode)
            val.append(float(evaluate_qsvdd(p, d.X_val, d.y_val, latent_dim, c, exp.qnode)[0]))
            test.append(float(evaluate_qsvdd(p, d.X_test, d.y_test, latent_dim, c, exp.qnode)[0]))
        k = int(np.argmax(val))
        rows.append(dict(seed=s, best_val=val[k], test_of_best_val=test[k],
                         test_mean=float(np.mean(test)), test_max=float(np.max(test))))
        print(f"seed {s}: best of {n_inits} by val {val[k]:.4f} -> test {test[k]:.4f} | "
              f"mean test {np.mean(test):.4f}")
    t = np.array([r["test_of_best_val"] for r in rows])
    run = exp.log_summary(
        "q1-random-init-control", "Q1", rows, table_name="per_seed",
        config=dict(trained=False, n_inits=n_inits, latent_dim=latent_dim,
                    model_selection="best validation AUC among n_inits random parameter vectors"),
        n_seeds=len(rows), test_auc_mean=float(t.mean()), test_auc_std=float(t.std(ddof=1)))
    return rows, run


def q5_dsvdd(exp: Experiments, latent_dims=DSVDD_LATENT_DIMS, modes=DSVDD_MODES, seeds=SEEDS,
             steps=STEPS):
    """Q5: bias-free classical Deep SVDD (engine.qsvdd.dsvdd), c = 0 and data-driven centre.

    Same L2-normalised input as the circuit, same optimiser budget, final step reported.
    One run per (latent_dim, mode, seed) and a per_seed summary per (latent_dim, mode),
    named q5-dsvdd-<mode>-summary (the layout of Q6). Returns {(ld, mode): rows}.
    """
    from engine.qsvdd.dsvdd import train_dsvdd

    d = exp.data
    Xtr, Xte = l2_normalize(d.X_train), l2_normalize(d.X_test)
    side = exp.image_size
    out = {}
    for ld in latent_dims:
        for mode in modes:
            rows = []
            for s in seeds:
                cfg = dict(model="dsvdd-torch", encoding=f"{side}x{side}, L2-normalised (the circuit's input)",
                           arch="conv5x5(8)-lrelu-pool, conv5x5(4)-lrelu-pool, linear; no bias, no batchnorm",
                           latent_dim=ld, seed=s, steps=steps, lr=DSVDD_LR,
                           weight_decay=DSVDD_WEIGHT_DECAY, center_mode=mode,
                           use_data_driven_center=(mode == "data"), device="cpu torch")
                with exp.new_run("q5-dsvdd", question="Q5", config=exp.base_config(**cfg),
                                 tags=("baseline", "dsvdd", f"center:{mode}")) as run:
                    r = train_dsvdd(Xtr, Xte, ld, side, center_mode=mode, seed=s, steps=steps)
                    auc = float(roc_auc_score(d.y_test, r["scores"]))
                    auc0 = float(roc_auc_score(d.y_test, r["scores_init"]))
                    run.log_config(n_params=r["n_params"])
                    diag = {k: r[k] for k in ("center_norm", "latent_trace_cov", "latent_trace_cov_init",
                                              "collapse_ratio", "weight_norm", "init_loss", "final_loss")}
                    run.log_metrics(test_auc=auc, test_auc_final=auc, test_auc_init=auc0, **diag)
                    run.log_history(r["loss_history"])
                    run.log_array("center", r["center"])
                    run.log_scores(r["scores"], d.y_test)
                rows.append(dict(seed=s, run_id=run.id, test=auc, test_init=auc0,
                                 collapse_ratio=r["collapse_ratio"],
                                 latent_trace_cov=r["latent_trace_cov"]))
                print(f"[{run.id}] d={ld} {mode}: test {auc:.4f} (step 0: {auc0:.4f}) "
                      f"collapse ratio {r['collapse_ratio']:.2e}")
            t = np.array([r["test"] for r in rows])
            exp.log_summary(f"q5-dsvdd-{mode}-summary", "Q5", rows, table_name="per_seed",
                            config=dict(model="dsvdd-torch", latent_dim=ld, center_mode=mode,
                                        use_data_driven_center=(mode == "data")),
                            latent_dim=ld, n_seeds=len(rows), test_auc_mean=float(t.mean()),
                            test_auc_std=float(t.std(ddof=1)))
            out[(ld, mode)] = rows
    return out
