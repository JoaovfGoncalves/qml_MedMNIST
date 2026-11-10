"""Retrain some points of the Q2 latent-dimension sweep and log a new q2-summary.

Used on 2026-11-10 to rerun latent_dim = 1 after its readout was changed from Z on the first
readout wire to Z on the second (wire 6 in 8 qubits, wire 4 in 6 qubits), as in the reference
implementation. The other points of the sweep are kept; the new summary records which summary
it supersedes. Commit the code before running, as for every number that goes into the text.

    python scripts/rerun_q2_points.py --qubits 8 --latent-dims 1 --seed 0     # ~3 min
    python scripts/rerun_q2_points.py --qubits 6 --latent-dims 1 --seed 42    # ~1 min

--seed must be the seed of the original sweep (8q: 0, from before config.SEED became 42;
6q: 42), so the sweep stays single-seed and its points comparable.
"""

import argparse

from engine.qsvdd import config as C
from engine.qsvdd.experiments import Experiments
from engine.qsvdd.questions import q2_rerun_points

REASON = ("latent_dim = 1 now reads Z on the second readout wire, as the reference "
          "implementation (qDNA-yonsei/QSVDD); it read the first readout wire before.")


def main():
    parser = argparse.ArgumentParser("rerun Q2 points")
    parser.add_argument("--qubits", type=int, choices=(8, 6), required=True)
    parser.add_argument("--latent-dims", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--reason", default=REASON)
    parser.add_argument("--runs-dir", default=None, help="registry folder (default results/runs)")
    args = parser.parse_args()

    if args.qubits == 8:
        from engine.qsvdd.data import load_occ_data

        exp = Experiments(load_occ_data(C.NORMAL_LABEL), runs_dir=args.runs_dir)
    else:
        from engine.qsvdd.data import feature_config, load_feature_occ

        exp = Experiments(load_feature_occ(C.FEATURES_6Q), runs_dir=args.runs_dir, n_qubits=6,
                          prefix="6q-", config=feature_config(C.FEATURES_6Q))

    results, rows, _ = q2_rerun_points(exp, args.latent_dims, args.seed, args.reason)
    for r in rows:
        print(f"latent_dim={r['latent_dim']:2d}  test AUC {r['test_auc']:.4f}  {r['run_id']}")


if __name__ == "__main__":
    main()
