"""QSVDD with the minibatch centre (train_qsvdd(batch_center=True)): runs prefixed "cb-" (8q)
and "6q-cb-" (6q), next to the reference runs ("" / "6q-") they are paired with.

    python scripts/run_centro_batch.py all --qubits 8        # q1, multiseed, rescore, q6, q2, q3 in one process
    python scripts/run_centro_batch.py all --qubits 8 --skip q1,multiseed   # resume after those stages
    python scripts/run_centro_batch.py q1 --qubits 8         # q1-baseline, seed of the reference q1-baseline
    python scripts/run_centro_batch.py multiseed --qubits 8  # q1-multiseed, the 10 seeds of config.SEEDS
    python scripts/run_centro_batch.py rescore --qubits 8    # reference runs re-scored vs c* (inference only)
    python scripts/run_centro_batch.py q6 --qubits 8         # Q6 batch arm (d = 9, 15; seeds 0-9)
    python scripts/run_centro_batch.py q2 --qubits 8         # Q2 latent-dimension sweep, seed of the original sweep
    python scripts/run_centro_batch.py q3 --qubits 8         # Q3 training-size sweep (config.TRAIN_SIZES)
    python scripts/run_centro_batch.py q4 --qubits 8         # noise on the cb- q1-baseline final params, centre c*

Training and scoring: every step trains against the mean latent of its own minibatch; every
scored parameter set is scored against c* = mean latent of the whole training set under those
params. Same seed = same init params and minibatches as the reference runs (pairing).

rescore re-scores the FINAL params of the reference runs (100-image initial centre) against
c* of their own training set: q1-baseline, q1-multiseed, every Q2 and Q3 point (Q3 over the
subsample the run trained on) and the Q6 data arm, as cb- runs named <ref>-refit-final with
parent_run = the reference run.

`--ref-runs-dir` is only read (reference runs); new runs go to `--runs-dir`. `--steps` other
than config.STEPS (a smoke test) needs an explicit --runs-dir. The registry index has no file
lock: run one process at a time (`all` runs the stages sequentially in one process). q4 is not
in `all`. Commit the code before running, as for every number that goes into the text.
"""

import argparse
from datetime import datetime

from engine.qsvdd import config as C
from engine.qsvdd import load as L
from engine.qsvdd import questions as Q
from engine.qsvdd.data import subsample
from engine.qsvdd.experiments import Experiments

SWEEP_SEED = {8: 0, 6: 42}     # the seed of the original single-seed sweeps of each register
REF_PREFIX = {8: "", 6: "6q-"}
CB_PREFIX = {8: "cb-", 6: "6q-cb-"}
STAGES = ("q1", "multiseed", "rescore", "q6", "q2", "q3", "q4")
ALL_STAGES = ("q1", "multiseed", "rescore", "q6", "q2", "q3")


def make_exp(qubits, runs_dir=None):
    if qubits == 8:
        from engine.qsvdd.data import load_occ_data

        return Experiments(load_occ_data(C.NORMAL_LABEL), runs_dir=runs_dir,
                           prefix=CB_PREFIX[8], batch_center=True)
    from engine.qsvdd.data import feature_config, load_feature_occ

    return Experiments(load_feature_occ(C.FEATURES_6Q), runs_dir=runs_dir, n_qubits=6,
                       prefix=CB_PREFIX[6], config=feature_config(C.FEATURES_6Q),
                       batch_center=True)


def check_defaults(cfg, what, **extra):
    """The run was trained with the defaults the batch-centre run uses (plus `extra`)."""
    want = dict(latent_dim=C.LATENT_DIM, steps=C.STEPS, lr=C.LEARNING_RATE, **extra)
    got = {k: cfg.get(k) for k in want}
    assert got == want, f"{what}: config {got} != expected {want}"


def _ref_row(exp, run_id, ref_rd):
    """Per-seed dict of a reference run for q6b_refit (final params), checked against exp."""
    a = L.load_artifacts(run_id, ref_rd)
    cfg = a["record"]["config"]
    assert a.get("params_final") is not None, f"{run_id} has no params_final.npy"
    assert cfg.get("n_train_target", len(exp.data.X_train)) == len(exp.data.X_train), \
        f"{run_id}: trained on another target set ({cfg.get('n_train_target')} images)"
    return dict(seed=int(cfg["seed"]), run_id=run_id, params=a.get("params"),
                params_final=a["params_final"]), cfg


def _notes(ref_name):
    return (f"Reference {ref_name} run (100-image initial centre), final params re-scored "
            f"against c* = mean latent of its training set (inference only).")


def rescore(exp, ref_prefix, ref_rd):
    """Reference runs' final params re-scored against c* (see the module docstring)."""
    def refit(rows_by_ld, name, question, ref_name, X_train=None):
        Q.q6b_refit(exp, {(ld, "data"): rows for ld, rows in rows_by_ld.items()},
                    latent_dims=sorted(rows_by_ld), arm="data", which=("final",), name=name,
                    X_train=X_train, question=question, notes=_notes(ref_prefix + ref_name),
                    refit_of=ref_prefix + ref_name)

    # q1-baseline (6q seed 42 is not in SEEDS)
    run_id, _ = L.load_q1(ref_rd, prefix=ref_prefix)
    row, cfg = _ref_row(exp, run_id, ref_rd)
    refit({int(cfg["latent_dim"]): [row]}, "q1-baseline-refit", "Q1", "q1-baseline")

    # q1-multiseed
    rows, lds = [], set()
    for r in L.load_per_seed("q1-multiseed-summary", ref_rd, ref_prefix):
        row, cfg = _ref_row(exp, r["run_id"], ref_rd)
        rows.append(row)
        lds.add(int(cfg["latent_dim"]))
    assert len(lds) == 1, f"q1-multiseed runs with several latent_dims: {lds}"
    refit({lds.pop(): rows}, "q1-refit", "Q1", "q1-multiseed")

    # every Q2 point
    _, t = L.load_q2(ref_rd, prefix=ref_prefix)
    by_ld = {}
    for r in t.to_dict("records"):
        row, cfg = _ref_row(exp, r["run_id"], ref_rd)
        assert int(cfg["latent_dim"]) == int(r["latent_dim"])
        by_ld[int(cfg["latent_dim"])] = [row]
    refit(by_ld, "q2-refit", "Q2", "q2-latent-dim")

    # every Q3 point: c* over the subsample the run trained on (q3_data_efficiency)
    # only the sizes the cb sweep trains (C.TRAIN_SIZES: the 6q reference's n = 200 point is left out)
    sizes = {len(exp.data.X_train) if n is None else n for n in C.TRAIN_SIZES}
    _, t = L.load_q3(ref_rd, prefix=ref_prefix)
    for r in t.to_dict("records"):
        n = int(r["n_train"])
        if n not in sizes:
            continue
        row, cfg = _ref_row(exp, r["run_id"], ref_rd)
        X_sub = subsample(exp.data.X_train, n, seed=int(cfg["seed"]))
        assert len(X_sub) == n == int(cfg["n_train"]), (len(X_sub), n, cfg["n_train"])
        refit({int(cfg["latent_dim"]): [row]}, "q3-refit", "Q3",
              f"q3-data-efficiency-n{n}", X_train=X_sub)

    # the Q6 data arm
    center_runs, _ = L.load_q6(ref_rd, with_params=True, prefix=ref_prefix, modes=("data",))
    Q.q6b_refit(exp, center_runs, latent_dims=sorted(ld for ld, _ in center_runs),
                arm="data", which=("final",), name="q6b-refit",
                notes=_notes(ref_prefix + "q6-center-data"),
                refit_of=ref_prefix + "q6-center-data")


def run_stage(stage, exp, q, rd, ref_rd, steps):
    ref_prefix = REF_PREFIX[q]
    if stage == "q1":
        ref_id, ref = L.load_q1(ref_rd, prefix=ref_prefix)
        check_defaults(ref["record"]["config"], ref_id)
        Q.q1_baseline(exp, seed=int(ref["record"]["config"]["seed"]), show=False, steps=steps)
    elif stage == "multiseed":
        exp.run_seeds(exp.data.X_train, name="q1-multiseed", question="Q1", tags=("q1",),
                      steps=steps)
    elif stage == "rescore":
        rescore(exp, ref_prefix, ref_rd)
    elif stage == "q6":
        Q.q6_center_ablation(exp, modes=("batch",), steps=steps)
    elif stage == "q2":
        Q.q2_latent_dim(exp, seed=SWEEP_SEED[q], steps=steps)
    elif stage == "q3":
        Q.q3_data_efficiency(exp, train_sizes=C.TRAIN_SIZES, seed=SWEEP_SEED[q], steps=steps)
    elif stage == "q4":
        run_id, _ = L.load_q1(rd, prefix=exp.prefix)
        a = L.load_artifacts(run_id, rd)
        check_defaults(a["record"]["config"], run_id, center_mode="batch")
        assert a.get("center_final") is not None, f"{run_id} has no center_final.npy"
        Q.q4_noise(exp, a["params_final"], a["center_final"], run_id,
                   seed=int(a["record"]["config"]["seed"]))


def main():
    ap = argparse.ArgumentParser("batch-centre QSVDD runs")
    ap.add_argument("what", choices=STAGES + ("all",))
    ap.add_argument("--qubits", type=int, choices=(8, 6), required=True)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--ref-runs-dir", default=None, help="registry of the reference runs (read only)")
    ap.add_argument("--steps", type=int, default=C.STEPS)
    ap.add_argument("--skip", default="", help="with all: comma-separated stages already done")
    args = ap.parse_args()
    if args.steps != C.STEPS and args.runs_dir is None:
        ap.error(f"--steps {args.steps} != {C.STEPS} needs an explicit --runs-dir "
                 "(smoke runs must not land in results/runs)")
    skip = {s for s in args.skip.split(",") if s}
    if skip - set(ALL_STAGES):
        ap.error(f"--skip: unknown stages {sorted(skip - set(ALL_STAGES))}")

    exp = make_exp(args.qubits, runs_dir=args.runs_dir)
    stages = [s for s in ALL_STAGES if s not in skip] if args.what == "all" else [args.what]
    for stage in stages:
        print(f"\n===== [{datetime.now():%Y-%m-%d %H:%M:%S}] {stage} ({args.qubits}q) =====",
              flush=True)
        run_stage(stage, exp, args.qubits, args.runs_dir, args.ref_runs_dir, args.steps)
    print(f"\n===== [{datetime.now():%Y-%m-%d %H:%M:%S}] done: {', '.join(stages)} =====")


if __name__ == "__main__":
    main()
