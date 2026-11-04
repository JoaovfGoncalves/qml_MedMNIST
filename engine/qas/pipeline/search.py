import json
import os

import optuna
import pennylane as qml
from pennylane import numpy as np

from engine.qas.evaluators import evaluate_proxy_loss, expert_qsvdd_evaluator, test_fn_qsvdd
from engine.qas.model import CircuitSearchModel, pennylane_space
from engine.qas.pipeline.config import PipelineCfg
from engine.qas.pipeline.data import Data
from engine.qas.pipeline.supernet import load_allowed_indices
from engine.qas.search_space import GATE_SET


def search(cfg: PipelineCfg, data: Data, params_space, out_dir: str) -> list[tuple[str, float]]:
    """Rank architectures by validation proxy loss under the supernet weights.

    params_space is the supernet as load_supernet_weights returns it. Writes
    search_args.txt, nas_result_sorted.txt (and optuna_trials.csv for TPE) to out_dir and
    returns the ranking, best first.
    """
    s = cfg.search
    n_qubits, n_layers, n_experts = cfg.n_qubits, cfg.n_layers, cfg.n_experts
    n_blocks = len(pennylane_space(n_qubits))

    if s.nas_limited:
        ALLOWED_INDICES = load_allowed_indices("Search restricted to the pruned elite space.")
        print("=" * 50 + "\n")
    else:
        ALLOWED_INDICES = None

    np.random.seed(cfg.seed)

    print(
        f"[{s.searcher.upper()}] Loading Supernet setup: {n_qubits} Qubits, {n_layers}  Layers, {n_experts} Experts"
    )

    os.makedirs(out_dir, exist_ok=True)
    search_args = {
        "searcher": s.searcher,
        "n_search": s.n_search,
        "seed": cfg.seed,
        "lambda_cost_fn": s.lambda_var,
        "C_value": s.C,
        "dataset_id": cfg.data.dataset_id,
        "nas_limited": s.nas_limited,
        "normal_label": cfg.data.normal_label,
        "n_train": cfg.data.n_train,
        "n_valid": cfg.data.n_valid,
        "gate_set": GATE_SET,
    }
    with open(os.path.join(out_dir, "search_args.txt"), "w") as f:
        json.dump(search_args, f, indent=2)

    # the standalone script loaded the data here
    np.random.set_state(data.rng_after_load)
    data_train, data_valid_normal = data.train, data.valid
    data_test, label_test = data.test, data.label_test

    # default.qubit broadcasts over the batch; lightning.qubit loops it and is far slower at 8 qubits
    dev = qml.device("default.qubit", wires=n_qubits)
    model = CircuitSearchModel(dev, n_qubits, 1, n_layers, n_experts)
    model.params_space = params_space

    print("\n=============================================")
    print(f" STARTING ARCHITECTURE SEARCH: {s.searcher.upper()}")
    print("=============================================\n")

    result = {}

    if s.searcher == "random":
        for i in range(s.n_search):
            if s.nas_limited:
                subnet = [np.random.choice(ALLOWED_INDICES[j]) for j in range(n_layers)]
            else:
                subnet = np.random.randint(0, n_blocks, (n_layers,)).tolist()
            expert_idx = expert_qsvdd_evaluator(
                model,
                subnet,
                data_train,
                n_experts,
                C=s.C,
                lambda_var=s.lambda_var,
            )

            val_loss = evaluate_proxy_loss(model, subnet, data_valid_normal, expert_idx, C=s.C)

            result["-".join([str(x) for x in subnet])] = val_loss
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{s.n_search}: subnet: {subnet}, Proxy Loss: {val_loss:.6f}")

    elif s.searcher == "tpe":

        def objective(trial):
            if s.nas_limited:
                # suggest_categorical restricts Optuna to the allowed blocks
                subnet = [
                    trial.suggest_categorical(f"layer_{i}", ALLOWED_INDICES[i])
                    for i in range(n_layers)
                ]
            else:
                subnet = [
                    trial.suggest_int(f"layer_{i}", 0, n_blocks - 1)
                    for i in range(n_layers)
                ]
            expert_idx = expert_qsvdd_evaluator(
                model,
                subnet,
                data_train,
                n_experts,
                temperature=0.1,
                C=s.C,
                lambda_var=s.lambda_var,
            )

            return evaluate_proxy_loss(model, subnet, data_valid_normal, expert_idx, C=s.C)

        study = optuna.create_study(
            direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg.seed)
        )
        study.optimize(objective, n_trials=s.n_search)

        print("\nTPE search completed.")
        print(f"Best proxy loss found: {study.best_value:.6f}")

        study_df = study.trials_dataframe()
        study_df.to_csv(os.path.join(out_dir, "optuna_trials.csv"), index=False)

        for trial in study.trials:
            if trial.state == optuna.trial.TrialState.COMPLETE:
                sub = [trial.params[f"layer_{i}"] for i in range(n_layers)]
                result["-".join([str(x) for x in sub])] = trial.value
    else:
        raise ValueError(f"Unknown searcher '{s.searcher}'")

    sorted_result = list(result.items())
    sorted_result.sort(key=lambda x: x[1], reverse=False)

    best_subnet_str = sorted_result[0][0]
    best_subnet = [int(x) for x in best_subnet_str.split("-")]
    best_val_loss = sorted_result[0][1]

    print(f"\n=== FINAL AUC EVALUATION (UNSEEN TEST DATA) ===")
    best_expert_idx = expert_qsvdd_evaluator(
        model,
        best_subnet,
        data_train,
        n_experts,
        C=s.C,
        lambda_var=s.lambda_var,
    )

    auc_final, _, _ = test_fn_qsvdd(
        model, data_test, label_test, data_train, best_expert_idx, best_subnet
    )

    print(f"Search Strategy : {s.searcher.upper()}")
    print(f"Best Architecture: {best_subnet_str}")
    print(f"Proxy Loss (Valid): {best_val_loss:.6f}")
    print(f"AUC (Mixed Test) : {auc_final:.4f}")
    print("================================================\n")

    # Save sorted results
    with open(os.path.join(out_dir, "nas_result_sorted.txt"), "w") as f:
        f.write("\n".join(["{} {}".format(x[0], x[1]) for x in sorted_result]))

    print(f"Full results saved to: {out_dir}")
    return sorted_result


def load_ranking(search_dir: str) -> list[tuple[str, float]]:
    """nas_result_sorted.txt as validate_proxy.py parsed it."""
    with open(os.path.join(search_dir, "nas_result_sorted.txt")) as f:
        lines = f.readlines()
    return [(line.strip().split()[0], float(line.strip().split()[1])) for line in lines]
