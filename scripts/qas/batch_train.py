"""Train one architecture over several seeds and aggregate the test AUCs.

Each run is final_train.py's default configuration with its own seed (start_seed + i),
called in-process through engine.qas.pipeline.train.final_train.
"""

import argparse
import json
import os

import numpy as np

from engine.paths import QAS_RESULTS_DIR
from engine.qas.pipeline.config import DataCfg, PipelineCfg, TrainCfg
from engine.qas.pipeline.data import load_data
from engine.qas.pipeline.train import final_train


def run_multiple_experiments(
    dataset_id, arch, C_val, gamma_val, noise=False, n_runs=5, start_seed=42
):
    all_aucs = []
    all_loss_histories = []
    noise_suffix = "_noise" if noise else ""

    base_results_dir = str(QAS_RESULTS_DIR / f"batch_{arch}_ds{dataset_id}{noise_suffix}")
    os.makedirs(base_results_dir, exist_ok=True)

    for i in range(n_runs):
        print(f"\n" + "=" * 50)
        print(
            f"--- Run {i + 1}/{n_runs} | Arch: {arch} | Dataset: {dataset_id} | Noise: {noise} ---"
        )
        print(f"Hyperparameters: C={C_val} | Gamma={gamma_val}")
        print("=" * 50)

        # One subfolder per run, so repeated seeds do not overwrite each other
        run_dir = os.path.join(base_results_dir, f"run_{i + 1}")
        os.makedirs(run_dir, exist_ok=True)

        seed_val = start_seed + i

        # final_train.py's defaults with this run's seed; an exception stops the batch on
        # the first failed run rather than averaging partial data
        cfg = PipelineCfg(seed=seed_val, data=DataCfg(dataset_id=dataset_id), train=TrainCfg(noise=noise))
        data = final_train(cfg, load_data(cfg), arch, C_val, gamma_val, run_dir)

        all_aucs.append(data["test_auc"])
        all_loss_histories.append(data["loss"])

    stats = {
        "dataset_id": dataset_id,
        "arch": arch,
        "noise": noise,
        "C": C_val,
        "gamma": gamma_val,
        "individual_aucs": all_aucs,
        "mean_auc": float(np.mean(all_aucs)),
        "std_auc": float(np.std(all_aucs)),
    }

    with open(os.path.join(base_results_dir, "auc_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    # Early stopping makes the loss curves different lengths; truncate to the
    # shortest before averaging.
    min_len = min(len(loss_arr) for loss_arr in all_loss_histories)
    truncated_losses = [loss_arr[:min_len] for loss_arr in all_loss_histories]

    mean_loss = np.mean(truncated_losses, axis=0)
    with open(os.path.join(base_results_dir, "mean_loss_history.json"), "w") as f:
        json.dump(mean_loss.tolist(), f, indent=2)

    print(f"\nResults collected in {base_results_dir}")
    print(f"Mean AUC: {stats['mean_auc']:.4f} +/- {stats['std_auc']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_id", type=int, required=True, help="0 = PneumoniaMNIST, otherwise a UCI ID"
    )
    parser.add_argument(
        "--arch", type=str, required=True, help="Circuit architecture, e.g. 59-141-14"
    )
    parser.add_argument("--C", type=float, required=True, help="C coefficient from fine tuning")
    parser.add_argument(
        "--gamma", type=float, required=True, help="Gamma (lambda_var) from fine tuning"
    )
    parser.add_argument(
        "--noise", action="store_true", default=False, help="Enable the noisy simulator"
    )
    parser.add_argument("--seed", type=int, default=42, help="First seed; each run increments it")
    args = parser.parse_args()

    run_multiple_experiments(
        args.dataset_id, args.arch, args.C, args.gamma, args.noise, start_seed=args.seed
    )
