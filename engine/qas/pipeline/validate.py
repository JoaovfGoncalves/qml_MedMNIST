import os

import pandas as pd
import pennylane as qml
from pennylane import numpy as np

from engine.qas.evaluators import expert_qsvdd_evaluator, test_fn_qsvdd
from engine.qas.model import CircuitSearchModel, N_CNOT_SUBSETS, encode_layer, pennylane_space, qas_layer
from engine.qas.pipeline.config import PipelineCfg
from engine.qas.pipeline.data import Data
from engine.qas.utils.correlations import calculate_robust_mann_whitney


def get_entanglement_and_cnots(
    subnet_str, params, dev_state, n_qubits, n_layers, sample_data, n_encode_layers=1
):
    """Von Neumann entanglement entropy across a bipartite split, and the CNOT count.

    Takes the trained parameters, so the entropy reflects the state the model
    actually reaches rather than a random one.
    """
    indices_arch = [int(x) for x in subnet_str.split("-")]
    space = pennylane_space(n_qubits)

    total_cnots = 0
    for idx in indices_arch:
        total_cnots += len(space[idx][1])

    @qml.qnode(dev_state)
    def mount_circuit(x, weights):
        for j in range(n_encode_layers):
            encode_layer(x, n_qubits)

        for j in range(n_layers):
            idx = indices_arch[j]
            Rs_list = space[idx][0]
            CNOTs_list = space[idx][1]
            qas_layer(weights, j, n_qubits, Rs=Rs_list, CNOTs=CNOTs_list, R_idx=None)

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)], qml.state()

    _, circuit_state = mount_circuit(sample_data, params)

    # Bipartite split, then von Neumann entropy from the singular values
    n_qubits_A = n_qubits // 2
    n_qubits_B = n_qubits - n_qubits_A
    dim_A = 2**n_qubits_A
    dim_B = 2**n_qubits_B

    state_matrix = np.reshape(circuit_state, (dim_A, dim_B))
    U, S, Vh = np.linalg.svd(state_matrix)

    probabilities = S**2
    valid_probabilities = probabilities[probabilities > 1e-12]
    entropy = -np.sum(valid_probabilities * np.log2(valid_probabilities))

    return float(entropy), int(total_cnots)


def validate(
    cfg: PipelineCfg, data: Data, params_space, ranking: list[tuple[str, float]], out_dir: str
) -> pd.DataFrame:
    """Test AUC (diagnostic only), entanglement and CNOT count of every searched arch.

    ranking is the search output, best first. Writes auc_correlation_results.csv and
    robust_pvalue_results.json to out_dir.
    """
    v = cfg.validate
    n_qubits, n_layers, n_experts = cfg.n_qubits, cfg.n_layers, cfg.n_experts
    n_encode_layers = 1

    np.random.seed(cfg.seed)

    print(f"[{n_qubits} Qubits | {n_layers} Layers | {n_experts} Experts]")

    eval_list = [{"subnet_str": arch, "loss": loss} for arch, loss in ranking]
    print(f"\nTotal architectures to evaluate: {len(eval_list)}")

    # the standalone script loaded the data here
    np.random.set_state(data.rng_after_load)
    data_train, data_test, label_test = data.train, data.test, data.label_test

    # default.qubit for the AUC pass: it broadcasts over the batch, lightning.qubit does not
    dev = qml.device("default.qubit", wires=n_qubits)
    # a separate instance for the qml.state() entanglement circuit
    dev_state = qml.device("default.qubit", wires=n_qubits)

    model = CircuitSearchModel(dev, n_qubits, n_encode_layers, n_layers, n_experts)
    model.params_space = params_space

    global_sample_data = data_train[0]  # one fixed sample, so entropies stay comparable

    final_data = []
    print("\nStarting final AUC, Entanglement and CNOTs evaluation...")

    for i, item in enumerate(eval_list):
        subnet = [int(x) for x in item["subnet_str"].split("-")]

        expert_idx = expert_qsvdd_evaluator(
            model,
            subnet,
            data_train,
            n_experts,
            C=v.C,
            lambda_var=v.lambda_var,
        )

        auc_final, _, _ = test_fn_qsvdd(model, data_test, label_test, data_train, expert_idx, subnet)

        # Rebuild this architecture's own (n_layers, n_qubits) slice of the shared weights:
        # params_space is (n_experts, n_layers, n_rotation_tuples, n_qubits); block
        # index // N_CNOT_SUBSETS selects which rotation tuple this layer uses.
        trained_params = np.zeros((n_layers, n_qubits))

        for j in range(n_layers):
            R_idx = subnet[j] // N_CNOT_SUBSETS
            trained_params[j] = model.params_space[expert_idx, j, R_idx, :]

        entanglement, total_cnots = get_entanglement_and_cnots(
            subnet_str=item["subnet_str"],
            params=trained_params,
            dev_state=dev_state,
            n_qubits=n_qubits,
            n_layers=n_layers,
            sample_data=global_sample_data,
            n_encode_layers=n_encode_layers,
        )

        final_data.append(
            {
                "subnet": item["subnet_str"],
                "validation_loss": item["loss"],
                "test_auc": auc_final,
                "entanglement": entanglement,
                "cnots": total_cnots,
                "group": "Top-50" if i < 50 else "Random-50",
            }
        )

        if (i + 1) % 10 == 0:
            print(f"Progress: {i + 1}/{len(eval_list)} evaluated...")

    df_results = pd.DataFrame(final_data)

    cols = ["subnet", "validation_loss", "test_auc", "entanglement", "cnots", "group"]
    df_results = df_results[cols]

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "auc_correlation_results.csv")
    df_results.to_csv(csv_path, index=False)

    print(f"\nSuccess! Results saved to: {csv_path}")

    # The bootstrap draws fresh Random-N samples from everything outside the fixed
    # Top-50 group, so it stays correct when eval_list covers all n_search results.
    print("\nRunning robust (bootstrapped) Mann-Whitney analysis...")
    calculate_robust_mann_whitney(
        csv_path,
        iterations=v.robust_iterations,
        seed=cfg.seed,
        save_dir=out_dir,
    )
    return df_results
