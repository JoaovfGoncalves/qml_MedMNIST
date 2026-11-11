"""Runs of the 2026-11-10 protocol revision (review phase 3): no early stopping.

    python scripts/run_fase3.py q2 --qubits 8           # Q2 d = 3..15, seed 0: adds params_final (~13 min)
    python scripts/run_fase3.py q3 --qubits 8           # Q3, seed 0: adds params_final (~12 min)
    python scripts/run_fase3.py random-init --qubits 8  # early-stopping control, inference only (~5 min)
    python scripts/run_fase3.py dsvdd --qubits 8        # bias-free Deep SVDD, c = 0 and data centre (~3 min)
    python scripts/run_fase3.py healthy --qubits 8      # QSVDD trained on healthy X-rays, 10 seeds (~25 min)
    python scripts/run_fase3.py q4 --qubits 8           # noise, final params, centre refit (~50 min)

The 8-qubit Q2/Q3 runs of 2026-09-14 predate params_final / test_auc_final; retraining them
with their original seed (0) reproduces their early-stopped AUC and adds the final-step one.
Commit the code before running, as for every number that goes into the text.
"""

import argparse

from engine.qsvdd import config as C
from engine.qsvdd import load as L
from engine.qsvdd import questions as Q
from engine.qsvdd.experiments import Experiments

SWEEP_SEED = {8: 0, 6: 42}     # the seed of the original single-seed sweeps of each register


def make_exp(qubits, normal_label=C.NORMAL_LABEL, runs_dir=None):
    prefix = {8: "", 6: "6q-"}[qubits]
    if normal_label != C.NORMAL_LABEL:
        prefix += "healthy-"
    if qubits == 8:
        from engine.qsvdd.data import load_occ_data

        return Experiments(load_occ_data(normal_label), runs_dir=runs_dir, prefix=prefix)
    from engine.qsvdd.data import feature_config, load_feature_occ

    return Experiments(load_feature_occ(C.FEATURES_6Q, normal_label=normal_label),
                       runs_dir=runs_dir, n_qubits=6, prefix=prefix,
                       config=feature_config(C.FEATURES_6Q))


def main():
    ap = argparse.ArgumentParser("phase-3 runs")
    ap.add_argument("what", choices=("q2", "q3", "random-init", "dsvdd", "healthy", "q4"))
    ap.add_argument("--qubits", type=int, choices=(8, 6), required=True)
    ap.add_argument("--runs-dir", default=None)
    args = ap.parse_args()
    q, rd = args.qubits, args.runs_dir

    if args.what == "healthy":
        exp = make_exp(q, normal_label=0, runs_dir=rd)
        runs, _ = exp.run_seeds(exp.data.X_train, name="q1-multiseed", question="Q1",
                                tags=("q1", "healthy"))
        best = runs[0]
        mean_final = float(sum(r["test_final"] for r in runs) / len(runs))
        Q.q1_classical_controls(exp, best["run_id"], mean_final)
        return

    exp = make_exp(q, runs_dir=rd)
    if args.what == "q2":
        dims = [ld for ld in C.LATENT_DIMS if ld != 1] if q == 8 else C.LATENT_DIMS
        Q.q2_rerun_points(exp, dims, SWEEP_SEED[q],
                          "retrained with the original seed to add params_final / test_auc_final "
                          "(the reported metric since 2026-11-10).")
    elif args.what == "q3":
        Q.q3_data_efficiency(exp, train_sizes=C.TRAIN_SIZES if q == 8 else C.TRAIN_SIZES_6Q,
                             seed=SWEEP_SEED[q])
    elif args.what == "random-init":
        Q.q1_random_init_control(exp)
    elif args.what == "dsvdd":
        Q.q5_dsvdd(exp)
    elif args.what == "q4":
        run_id, _ = L.load_q1(rd, prefix=exp.prefix)
        a = L.load_artifacts(run_id, rd)
        assert a.get("params_final") is not None, f"{run_id} has no params_final.npy"
        Q.q4_noise(exp, a["params_final"], a["center"], run_id,
                   seed=int(a["record"]["config"]["seed"]))


if __name__ == "__main__":
    main()
