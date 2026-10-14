"""The QSVDD circuit: amplitude embedding, the SU(4) QCNN ansatz and the Pauli readouts.

Architecture reproduced exactly from the QSVDD paper / reference notebook: two full conv
layers (8 wires), two conv layers on the surviving {0,2,4,6} subset, one final conv layer on
{2,6}. Output is read out on wires (2, 6). Pooling-free variant, 75 parameters.
"""

import pennylane as qml

from engine.qsvdd.config import N_QUBITS, NUM_PARAMS_PER_CONV


def data_embedding(x):
    qml.AmplitudeEmbedding(x, wires=range(N_QUBITS), normalize=True, pad_with=0.0)


def U_SU4(params, wires):  # 15 params, arbitrary two-qubit SU(4) unitary
    qml.U3(params[0], params[1], params[2], wires=wires[0])
    qml.U3(params[3], params[4], params[5], wires=wires[1])
    qml.CNOT(wires=[wires[0], wires[1]])
    qml.RY(params[6], wires=wires[0])
    qml.RZ(params[7], wires=wires[1])
    qml.CNOT(wires=[wires[1], wires[0]])
    qml.RY(params[8], wires=wires[0])
    qml.CNOT(wires=[wires[0], wires[1]])
    qml.U3(params[9], params[10], params[11], wires=wires[0])
    qml.U3(params[12], params[13], params[14], wires=wires[1])


def conv_layer_1(U, params):
    for i in range(0, 8, 2):
        U(params, wires=[i, i + 1])
    for i in range(1, 7, 2):
        U(params, wires=[i, i + 1])
    U(params, wires=[7, 0])


def conv_layer_2(U, params):
    U(params, wires=[2, 4])
    U(params, wires=[6, 0])
    U(params, wires=[0, 2])
    U(params, wires=[4, 6])


def conv_layer_3(U, params):
    U(params, wires=[2, 6])


def qcnn_ansatz(U, params, n_params_per_layer=NUM_PARAMS_PER_CONV):
    p = [params[i * n_params_per_layer:(i + 1) * n_params_per_layer] for i in range(5)]
    conv_layer_1(U, p[0])
    conv_layer_1(U, p[1])
    conv_layer_2(U, p[2])
    conv_layer_2(U, p[3])
    conv_layer_3(U, p[4])


# ---------------------------------------------------------------------------
# Measurement scheme, generalized for latent_dim in {1, 3, 6, 9, 12, 15}
#
# The original notebook only shows the observable sets for dims 1, 3, 9 and 15
# (the last two inside a QAE branch, reused here as the intended pattern) and
# is truncated for 6 and 12. We complete it here following the same nesting:
#   1  -> {Z1}
#   3  -> {X1, X2, X1X2}                       (as in the original code)
#   6  -> {X1,Y1,Z1, X2,Y2,Z2}                  (single-qubit block)
#   9  -> 6 + {X1X2, Y1Y2, Z1Z2}                (as in the original code)
#   12 -> 9 + {X1Y2, Y1Z2, Z1X2}
#   15 -> 12 + {X1Z2, Y1X2, Z1Y2}               (as in the original code; full
#                                                 15-dim two-qubit Pauli basis)
# ---------------------------------------------------------------------------

_PAULI = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}


def get_observables(latent_dim, q1=2, q2=6):
    singles = [("X", q1), ("Y", q1), ("Z", q1),
               ("X", q2), ("Y", q2), ("Z", q2)]
    diag_corr = [("X", "X"), ("Y", "Y"), ("Z", "Z")]
    offdiag_corr = [("X", "Y"), ("Y", "Z"), ("Z", "X"),
                    ("X", "Z"), ("Y", "X"), ("Z", "Y")]

    def single_ops():
        return [_PAULI[p](w) for p, w in singles]

    def corr_ops(pairs):
        return [_PAULI[a](q1) @ _PAULI[b](q2) for a, b in pairs]

    if latent_dim == 1:
        return [qml.PauliZ(q1)]
    if latent_dim == 3:
        return [qml.PauliX(q1), qml.PauliX(q2), qml.PauliX(q1) @ qml.PauliX(q2)]
    if latent_dim == 6:
        return single_ops()
    if latent_dim == 9:
        return single_ops() + corr_ops(diag_corr)
    if latent_dim == 12:
        return single_ops() + corr_ops(diag_corr) + corr_ops(offdiag_corr[:3])
    if latent_dim == 15:
        return single_ops() + corr_ops(diag_corr) + corr_ops(offdiag_corr)
    raise ValueError(f"Unsupported latent_dim={latent_dim}. Choose from 1,3,6,9,12,15.")


# ---------------------------------------------------------------------------
# QNode builders: a noiseless simulator device, and a noisy variant for the Q4
# noise-robustness experiment. The noisy one applies a depolarizing channel on
# every wire once after the embedding and once after the ansatz (not after
# every gate), and is used for inference only.
# ---------------------------------------------------------------------------

def make_qcnn_qnode(device):
    @qml.qnode(device, interface="autograd", diff_method="backprop")
    def circuit(x, params, latent_dim):
        data_embedding(x)
        qcnn_ansatz(U_SU4, params)
        obs = get_observables(latent_dim)
        if len(obs) == 1:
            return qml.expval(obs[0])
        return [qml.expval(o) for o in obs]
    return circuit


def make_noisy_qcnn_circuit(latent_dim, depol_p, n_wires=N_QUBITS):
    """Non-differentiable evaluation circuit under a global depolarizing
    noise model, used only at inference time (Q4)."""
    dev = qml.device("default.mixed", wires=n_wires)

    @qml.qnode(dev)
    def circuit(x, params):
        data_embedding(x)
        for w in range(n_wires):
            qml.DepolarizingChannel(depol_p, wires=w)
        qcnn_ansatz(U_SU4, params)
        for w in range(n_wires):
            qml.DepolarizingChannel(depol_p, wires=w)
        obs = get_observables(latent_dim)
        if len(obs) == 1:
            return qml.expval(obs[0])
        return [qml.expval(o) for o in obs]
    return circuit


qcnn_device = qml.device("default.qubit", wires=N_QUBITS)
qcnn_qnode = make_qcnn_qnode(qcnn_device)


def draw_qcnn(latent_dim=9, **kwargs):
    """Matplotlib drawing of the QCNN for one latent_dim, on a dummy input and parameters."""
    import numpy as np

    fig, ax = qml.draw_mpl(qcnn_qnode, **kwargs)(
        np.ones(2 ** N_QUBITS) / 2 ** (N_QUBITS / 2), np.zeros(NUM_PARAMS_PER_CONV * 5), latent_dim)
    return fig, ax
