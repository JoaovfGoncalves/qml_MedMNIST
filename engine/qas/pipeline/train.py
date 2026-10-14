import json
import os

import pennylane as qml
from pennylane import numpy as np

from engine.qas.evaluators import cost_fn_qsvdd, pqsvdd_parts, test_fn_qsvdd, unwrap
from engine.qas.model import CircuitModel
from engine.qas.pipeline.config import PipelineCfg
from engine.qas.pipeline.data import Data
from engine.qas import ASSETS_DIR
from engine.qas.search_space import GATE_SET

NOISE_CALIBRATION_CSV = str(ASSETS_DIR / "ibm_kingston_calibrations_2026-07-20T17_27_44Z.csv")


class MinibatchStream:
    """Training minibatches, one evaluation period ("epoch") at a time.

    steps_per_eval=None reproduces the original loop exactly: a fresh permutation per
    epoch and every batch of it, the last one possibly short. With steps_per_eval=k an
    epoch is k full batches drawn from a running permutation that is renewed when fewer
    than batch_size unseen samples remain.
    """

    def __init__(self, data, batch_size: int, steps_per_eval: int | None):
        self.data = data
        self.batch_size = batch_size
        self.steps_per_eval = steps_per_eval
        self._perm = None
        self._pos = 0

    def epoch(self):
        n, bs = len(self.data), self.batch_size
        if self.steps_per_eval is None:
            indices = np.random.permutation(n)
            shuffled = self.data[indices]
            for i in range(0, n, bs):
                yield shuffled[i : i + bs]
            return
        for _ in range(self.steps_per_eval):
            if self._perm is None or self._pos + bs > n:
                self._perm = np.random.permutation(n)
                self._pos = 0
            yield self.data[self._perm[self._pos : self._pos + bs]]
            self._pos += bs


def forward(model, X):
    try:
        return model(X)
    except Exception:
        return np.stack([model(x) for x in X])


def final_train(
    cfg: PipelineCfg, data: Data, arch: str, C: float, gamma: float, out_dir: str
) -> dict:
    """Train one architecture, early-stopped on validation loss, and test the best checkpoint.

    Writes args.txt, params_best.npy and records.txt to out_dir and returns the records.
    """
    t = cfg.train
    floor = None if t.no_floor else 0.01

    os.makedirs(out_dir, exist_ok=True)
    args_dict = {
        "learning_rate": t.learning_rate,
        "epochs": t.epochs,
        "patience": t.patience,
        "C": C,
        "gamma": gamma,
        "seed": cfg.seed,
        "arch": arch,
        "noise": t.noise,
        "save_dir": out_dir,
        "n_qubits": cfg.n_qubits,
        "n_encode_layers": cfg.n_encode_layers,
        "n_layers": cfg.n_layers,
        "dataset_id": cfg.data.dataset_id,
        "no_floor": t.no_floor,
        "steps_per_eval": t.steps_per_eval,
        "normal_label": cfg.data.normal_label,
        "n_train": cfg.data.n_train,
        "n_valid": cfg.data.n_valid,
        "gate_set": GATE_SET,
    }
    with open(os.path.join(out_dir, "args.txt"), "w") as f:
        json.dump(args_dict, f, indent=2)

    np.random.seed(cfg.seed)
    records = {"loss": [], "train_auc": [], "valid_auc": [], "test_auc": 0}

    """init device"""
    if t.noise:
        from engine.qas.utils.noise_model import build_custom_noise_model

        print("=== Noisy simulator enabled (hardware-informed: ibm_kingston) ===")
        active_qubits = list(range(cfg.n_qubits))
        custom_noise = build_custom_noise_model(NOISE_CALIBRATION_CSV, active_qubits)
        print(custom_noise)
        dev = qml.device("qiskit.aer", wires=cfg.n_qubits, noise_model=custom_noise, shots=512)
    else:
        dev = qml.device("default.qubit", wires=cfg.n_qubits)

    """init model"""
    model = CircuitModel(dev, cfg.n_qubits, cfg.n_encode_layers, cfg.n_layers, arch)

    if t.noise:
        opt = qml.SPSAOptimizer(maxiter=100, a=t.learning_rate, c=0.1)
        print("Optimizer: SPSA (suited to shot noise)")
    else:
        opt = qml.AdamOptimizer(t.learning_rate)
        print("Optimizer: Adam")

    # the standalone script loaded the data here
    np.random.set_state(data.rng_after_load)
    data_train, data_valid_normal = data.train, data.valid
    data_test, label_test = data.test, data.label_test

    """train"""
    best_loss = float("inf")
    best_params = None
    records["valid_loss"] = []

    batches = MinibatchStream(data_train, t.batch_size, t.steps_per_eval)
    patience_counter = 0

    for epoch in range(t.epochs):

        # Mini-batches keep the simulator responsive
        for data_batch in batches.epoch():

            model.params = opt.step(
                lambda params: cost_fn_qsvdd(
                    params,
                    model,
                    data_batch,
                    records,
                    C=C,
                    lambda_var=gamma,
                    dispersion_floor=floor,
                ),
                model.params,
            )

        phi_matrix = forward(model, data_valid_normal)
        val_loss, diag = pqsvdd_parts(
            phi_matrix, C=C, lambda_var=gamma, q=0.95, dispersion_floor=floor
        )
        val_loss = float(unwrap(val_loss))

        records["valid_loss"].append(val_loss)
        records.setdefault("valid_dispersion", []).append(diag["dispersion"])
        records.setdefault("valid_floor_active", []).append(diag["floor_active"])
        print(f"Epoch: {epoch}, valid loss: {val_loss:.6f}")

        if val_loss < best_loss:
            best_loss = val_loss
            best_params = np.array(model.params, copy=True)

            np.save(os.path.join(out_dir, "params_best.npy"), model.params)
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= t.patience:
            print(f"\n[!] Early stopping triggered at epoch {epoch}")
            break

    """test"""
    print("\n" + "=" * 50)
    print("=== FINAL EVALUATION OF THE OPTIMAL ARCHITECTURE ===")

    # Evaluate with the early-stopping best, not the last epoch
    model.params = best_params

    auc, _, _ = test_fn_qsvdd(model, data_test, label_test, data_train)
    records["test_auc"] = float(auc)
    print(f"Test AUC: {auc:.4f}")
    print("=" * 50 + "\n")

    """save records"""
    records["loss"] = [float(x) for x in records["loss"]]
    records["valid_loss"] = [float(x) for x in records["valid_loss"]]
    if "valid_auc" in records:
        del records["valid_auc"]

    with open(os.path.join(out_dir, "records.txt"), "w") as f:
        json.dump(records, f, indent=2)
    return records
