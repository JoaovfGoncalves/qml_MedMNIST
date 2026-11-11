import json
import os

import pennylane as qml
from pennylane import numpy as np

from engine.qas.evaluators import cost_fn_qsvdd, expert_qsvdd_evaluator, levy_flight_step, unwrap
from engine.qas.model import CircuitSearchModel, pennylane_space
from engine.qas.pipeline.config import PipelineCfg
from engine.qas.pipeline.data import Data
from engine.qas import ASSETS_DIR
from engine.qas.search_space import GATE_SET

PRUNED_SPACE_PATH = str(ASSETS_DIR / "pruned_space.npy")


def load_allowed_indices(banner: str) -> list:
    if not os.path.exists(PRUNED_SPACE_PATH):
        raise FileNotFoundError(f"Pruned space not found at: {PRUNED_SPACE_PATH}")
    # allow_pickle: the per-layer allow-lists have different lengths
    allowed = np.load(PRUNED_SPACE_PATH, allow_pickle=True).tolist()
    print("\n" + "=" * 50)
    print("[WARNING] NAS LIMITED MODE IS ACTIVE!")
    print(banner)
    return allowed


def train_supernet(cfg: PipelineCfg, data: Data, out_dir: str):
    """Train the weight-sharing supernet; writes args.txt, supernet_weights.npy,
    trajectory.npy (and diagnostics.json) to out_dir and returns params_space."""
    s = cfg.supernet
    n_layers, n_experts = cfg.n_layers, cfg.n_experts
    n_blocks = len(pennylane_space(cfg.n_qubits))
    warmup_epochs = s.warmup_epochs if s.warmup_epochs is not None else max(1, int(0.75 * s.epochs))
    floor = None if s.no_floor else 0.01

    os.makedirs(out_dir, exist_ok=True)
    args_dict = {
        "dataset_id": cfg.data.dataset_id,
        "epochs": s.epochs,
        "warmup_epochs": warmup_epochs,
        "save": out_dir,
        "seed": cfg.seed,
        "n_qubits": cfg.n_qubits,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "random_warmup": s.random_warmup,
        "lambda_cost_fn": s.lambda_var,
        "C_value": s.C,
        "learning_rate": s.learning_rate,
        "nas_limited": s.nas_limited,
        "no_floor": s.no_floor,
        "normal_label": cfg.data.normal_label,
        "n_train": cfg.data.n_train,
        "n_valid": cfg.data.n_valid,
        "gate_set": GATE_SET,
        "TRAINING_STRATEGY": (
            "BASELINE: Random Uniform + Gumbel-Softmax"
            if s.random_warmup
            else "ANTI-COLLAPSE: Levy Flight + Epsilon-Greedy"
        ),
    }
    with open(os.path.join(out_dir, "args.txt"), "w") as f:
        json.dump(args_dict, f, indent=2)

    if s.nas_limited:
        ALLOWED_INDICES = load_allowed_indices("Training restricted to the elite region:")
        for i, allowed in enumerate(ALLOWED_INDICES):
            print(f"  -> Layer {i} restricted to {len(allowed)} structural blocks.")
        print("=" * 50 + "\n")
    else:
        ALLOWED_INDICES = None

    np.random.seed(cfg.seed)
    records = {"loss": []}

    # default.qubit broadcasts over the batch; lightning.qubit loops it and is far slower at 8 qubits
    dev = qml.device("default.qubit", wires=cfg.n_qubits)
    model = CircuitSearchModel(dev, cfg.n_qubits, 1, n_layers, n_experts)
    opt = qml.AdamOptimizer(s.learning_rate)

    # the standalone script loaded the data here
    np.random.set_state(data.rng_after_load)
    data_train = data.train

    print("\n==============================")
    print(" STARTING SUPERNET TRAINING")
    print("==============================\n")

    trajectory_history = []
    if s.random_warmup:
        print("Baseline strategy: uniform subnet sampling; expert uniform during warm-up, then softmax with a temperature schedule (not Gumbel-Softmax)")
        for epoch in range(s.epochs):
            if s.nas_limited:
                subnet = [np.random.choice(ALLOWED_INDICES[i]) for i in range(n_layers)]
            else:
                subnet = np.random.randint(0, n_blocks, (n_layers,)).tolist()
            temp = max(0.5, 2.0 * (1 - epoch / warmup_epochs))

            if epoch < warmup_epochs:
                expert_idx = np.random.randint(n_experts)
            else:
                expert_idx = expert_qsvdd_evaluator(
                    model,
                    subnet,
                    data_train,
                    n_experts,
                    temperature=temp,
                    C=s.C,
                    lambda_var=s.lambda_var,
                )

            model.params_space[expert_idx] = opt.step(
                lambda params: cost_fn_qsvdd(
                    params=params,
                    model=model,
                    inputs=data_train,
                    records=records,
                    subnet=subnet,
                    C=s.C,
                    lambda_var=s.lambda_var,
                    dispersion_floor=floor,
                ),
                model.params_space[expert_idx],
            )

            if epoch % 10 == 0:
                loss_val = float(unwrap(records["loss"][-1]))
                print(f"Epoch {epoch:03d} | Loss: {loss_val:.6f} | Expert: {expert_idx}")
            trajectory_history.append(subnet)
    else:
        print("Lévy-Softmax with Epsilon-Greedy Strategy (Anti-Collapse)")
        if s.nas_limited:
            previous_subnet = [np.random.choice(ALLOWED_INDICES[i]) for i in range(n_layers)]
        else:
            previous_subnet = np.random.randint(0, n_blocks, (n_layers,)).tolist()
        best_subnet = previous_subnet
        best_loss = float("inf")
        patience_counter = 0
        max_patience = 15

        for epoch in range(s.epochs):
            temp = max(0.5, 2.0 * (1 - epoch / warmup_epochs))

            if epoch < warmup_epochs:
                epsilon = max(0.05, 1.0 - (epoch / warmup_epochs))
                if np.random.rand() < epsilon:
                    subnet = levy_flight_step(previous_subnet, beta=1.5, scale=5.0 * epsilon, n_blocks=n_blocks)
                    expert_idx = np.random.randint(n_experts)
                else:
                    subnet = levy_flight_step(previous_subnet, beta=1.5, scale=1.0, n_blocks=n_blocks)
                    expert_idx = expert_qsvdd_evaluator(
                        model,
                        subnet,
                        data_train,
                        n_experts,
                        temperature=temp,
                        C=s.C,
                        lambda_var=s.lambda_var,
                    )
            else:
                subnet = levy_flight_step(previous_subnet, beta=1.5, scale=0.5, n_blocks=n_blocks)
                expert_idx = expert_qsvdd_evaluator(
                    model,
                    subnet,
                    data_train,
                    n_experts,
                    temperature=0.5,
                    C=s.C,
                    lambda_var=s.lambda_var,
                )

            model.params_space[expert_idx] = opt.step(
                lambda params: cost_fn_qsvdd(
                    params,
                    model,
                    data_train,
                    records,
                    subnet,
                    C=s.C,
                    lambda_var=s.lambda_var,
                    dispersion_floor=floor,
                ),
                model.params_space[expert_idx],
            )

            loss_val = float(unwrap(records["loss"][-1]))

            if loss_val < best_loss:
                best_loss = loss_val
                best_subnet = subnet
                patience_counter = 0
                if np.random.rand() < 0.5:
                    previous_subnet = best_subnet
            else:
                patience_counter += 1

            if patience_counter >= max_patience:
                if s.nas_limited:
                    previous_subnet = [
                        np.random.choice(ALLOWED_INDICES[i]) for i in range(n_layers)
                    ]
                else:
                    previous_subnet = np.random.randint(
                        0, n_blocks, (n_layers,)
                    ).tolist()
                patience_counter = 0
            elif np.random.rand() < 0.2:
                previous_subnet = best_subnet

            if epoch % 10 == 0:
                print(
                    f"Epoch {epoch:03d} | Loss: {loss_val:.6f} | Best Loss: {best_loss:.6f} | Expert: {expert_idx}"
                )
            trajectory_history.append(subnet)

    print("\nSaving supernet weights...")
    weights_path = os.path.join(out_dir, "supernet_weights.npy")
    np.save(weights_path, np.array(model.params_space, dtype=object), allow_pickle=True)
    print(f"Success! Supernet training complete. Output folder: {out_dir}")

    if records.get("floor_active"):
        print("floor active in %.1f%% of evaluations" % (100 * np.mean(records["floor_active"])))
        print("median Delta: %.6f" % np.median(records["dispersion"]))

        with open(os.path.join(out_dir, "diagnostics.json"), "w") as f:
            json.dump(
                {
                    "floor_active_frac": float(np.mean(records["floor_active"])),
                    "dispersion_median": float(np.median(records["dispersion"])),
                    "dispersion_min": float(np.min(records["dispersion"])),
                    "dispersion_max": float(np.max(records["dispersion"])),
                    "n_evals": len(records["dispersion"]),
                },
                f,
                indent=2,
            )

    traj_path = os.path.join(out_dir, "trajectory.npy")
    np.save(traj_path, np.array(trajectory_history))
    return model.params_space


def load_supernet_weights(supernet_dir: str):
    """Weights exactly as the downstream scripts read them (object array, no grad)."""
    loaded = np.load(os.path.join(supernet_dir, "supernet_weights.npy"), allow_pickle=True)
    return np.array(loaded, requires_grad=False)
