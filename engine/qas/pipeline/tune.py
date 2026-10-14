import itertools
import json
import os

import pennylane as qml
from pennylane import numpy as np

from engine.qas.evaluators import cost_fn_qsvdd, pqsvdd_parts, test_fn_qsvdd, unwrap
from engine.qas.model import CircuitModel
from engine.qas.pipeline.config import PipelineCfg
from engine.qas.pipeline.data import Data
from engine.qas.pipeline.train import MinibatchStream, forward
from engine.qas.search_space import GATE_SET


def format_hp(value):
    """Format a float for use in a filename (0.1 -> 01, 0.001 -> 0001)."""
    return str(value).replace(".", "")


def tune(cfg: PipelineCfg, data: Data, arch: str, out_dir: str) -> dict:
    """Grid over (C, gamma) for one architecture, each run early-stopped on validation loss.

    The winning combination is picked by validation loss, never by test AUC. Writes
    args.txt, one weight file per combination and best_tunning_results.json to out_dir.
    """
    t = cfg.tune
    dataset_id = cfg.data.dataset_id

    np.random.seed(cfg.seed)

    save_dir = out_dir
    os.makedirs(save_dir, exist_ok=True)

    args_dict = {
        "learning_rate": t.learning_rate,
        "epochs": t.epochs,
        "seed": cfg.seed,
        "arch": arch,
        "n_qubits": cfg.n_qubits,
        "n_encode_layers": cfg.n_encode_layers,
        "n_layers": cfg.n_layers,
        "dataset_id": dataset_id,
        "patience": t.patience,
        "steps_per_eval": t.steps_per_eval,
        "save_dir": save_dir,
        "normal_label": cfg.data.normal_label,
        "n_train": cfg.data.n_train,
        "n_valid": cfg.data.n_valid,
        "gate_set": GATE_SET,
    }
    with open(os.path.join(save_dir, "args.txt"), "w") as f:
        json.dump(args_dict, f, indent=2)

    # the standalone script loaded the data here
    np.random.set_state(data.rng_after_load)
    data_train, data_valid_normal = data.train, data.valid
    data_test, label_test = data.test, data.label_test

    best_global_val_loss = float("inf")
    best_global_config = {}
    best_global_weight_file = ""
    best_global_params = None
    best_global_auc = 0.0

    all_trials = []

    print(f"=== Fine tuning {arch} ===")
    print(f"Output folder: {save_dir}")

    for C_val, lambda_val in itertools.product(t.C_values, t.gamma_values):
        print(f"\n--- Testing C={C_val} | Gamma(L)={lambda_val} ---")

        dev = qml.device("default.qubit", wires=cfg.n_qubits)
        opt = qml.AdamOptimizer(t.learning_rate)
        model = CircuitModel(dev, cfg.n_qubits, cfg.n_encode_layers, cfg.n_layers, arch)

        best_loss_this_round = float("inf")
        best_params_this_round = None
        patience_counter = 0
        records = {"loss": []}

        weight_filename = (
            f"weight_{arch}_C{format_hp(C_val)}L{format_hp(lambda_val)}DS{dataset_id}.npy"
        )
        weight_path = os.path.join(save_dir, weight_filename)

        batches = MinibatchStream(data_train, t.batch_size, t.steps_per_eval)
        for epoch in range(t.epochs):
            for data_batch in batches.epoch():
                model.params = opt.step(
                    lambda params: cost_fn_qsvdd(
                        params, model, data_batch, records, C=C_val, lambda_var=lambda_val
                    ),
                    model.params,
                )

            # batched: the same values as stacking per-sample calls, far faster on 389 images
            phi_matrix = forward(model, data_valid_normal)

            # Same objective as the training step above, through the shared
            # definition rather than a second copy of the arithmetic. The floor
            # stays at 0.01: this stage has no --no_floor equivalent.
            val_loss, _ = pqsvdd_parts(
                phi_matrix, C=C_val, lambda_var=lambda_val, q=0.95, dispersion_floor=0.01
            )
            val_loss = float(unwrap(val_loss))

            if val_loss < best_loss_this_round:
                best_loss_this_round = val_loss
                best_params_this_round = np.copy(model.params)
                np.save(weight_path, best_params_this_round)
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= t.patience:
                print(
                    f"[!] Early stopping at epoch {epoch}. best local valid loss: {best_loss_this_round:.6f}"
                )
                break

        model.params = best_params_this_round
        auc_local, _, _ = test_fn_qsvdd(model, data_test, label_test, data_train)
        print(f"Test AUC for this configuration: {auc_local:.4f}")

        all_trials.append(
            {
                "C": C_val,
                "gamma_lambda": lambda_val,
                "validation_loss": float(best_loss_this_round),
                "test_auc": float(auc_local),
                "weight_file": weight_filename,
            }
        )

        # Track the best combination by validation loss, never by test AUC
        if best_loss_this_round < best_global_val_loss:
            best_global_val_loss = best_loss_this_round
            best_global_config = {"C": C_val, "lambda": lambda_val}
            best_global_weight_file = weight_filename
            best_global_params = np.copy(best_params_this_round)
            best_global_auc = auc_local

    print("\n" + "=" * 50)
    print("=== Final test of the best combination ===")
    print(
        f"Best hyperparameters: C={best_global_config['C']}, Gamma={best_global_config['lambda']}"
    )
    print(f"Winning weight file: {best_global_weight_file}")
    print(f"Test AUC of the winner: {best_global_auc:.4f}")
    print("=" * 50 + "\n")

    final_results = {
        "architecture": arch,
        "dataset_id": dataset_id,
        "best_C": best_global_config["C"],
        "best_gamma_lambda": best_global_config["lambda"],
        "best_validation_loss": float(best_global_val_loss),
        "best_test_auc": float(best_global_auc),
        "best_weight_file": best_global_weight_file,
        "all_trials": all_trials,
    }

    json_path = os.path.join(save_dir, "best_tunning_results.json")
    with open(json_path, "w") as f:
        json.dump(final_results, f, indent=4)

    print(f"Detailed report saved to: {json_path}")
    return final_results
