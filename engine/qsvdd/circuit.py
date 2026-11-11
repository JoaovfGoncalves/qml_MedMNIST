"""The QSVDD circuit: amplitude embedding, the SU(4) QCNN ansatz and the Pauli readouts.

Architecture reproduced exactly from the QSVDD paper / reference notebook: two full conv
layers (8 wires), two conv layers on the surviving {0,2,4,6} subset, one final conv layer on
{2,6}. Output is read out on wires (2, 6). Pooling-free variant, 75 parameters.

LAYOUTS also holds a 6-qubit mirror of it (8x8 features, notebook 05): two rings on the 6
wires, two on {0,2,4}, one final layer on (2,4), read out on (2,4); still 75 parameters.
Every function defaults to 8 qubits, which reproduces the original gate order exactly.
"""

from functools import lru_cache

import pennylane as qml

from engine.qsvdd.config import N_QUBITS, NUM_PARAMS_PER_CONV


def data_embedding(x, n_qubits=N_QUBITS):
    qml.AmplitudeEmbedding(x, wires=range(n_qubits), normalize=True, pad_with=0.0)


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


def ring_pairs(n):
    """Even pairs, then odd pairs, then the wrap-around (n-1, 0): the gate order of the
    original 8-wire conv layer."""
    return ([(i, i + 1) for i in range(0, n, 2)]
            + [(i, i + 1) for i in range(1, n - 1, 2)]
            + [(n - 1, 0)])


# Per register size: the wire pairs of each of the 5 conv layers (in gate order; one
# shared SU(4) block per layer) and the two readout wires.
_SUB8 = [(2, 4), (6, 0), (0, 2), (4, 6)]
_SUB6 = [(0, 2), (2, 4), (4, 0)]
LAYOUTS = {
    8: dict(layers=(ring_pairs(8), ring_pairs(8), _SUB8, _SUB8, [(2, 6)]), readout=(2, 6)),
    6: dict(layers=(ring_pairs(6), ring_pairs(6), _SUB6, _SUB6, [(2, 4)]), readout=(2, 4)),
}


def readout_wires(n_qubits=N_QUBITS):
    return LAYOUTS[n_qubits]["readout"]


def qcnn_ansatz(U, params, n_params_per_layer=NUM_PARAMS_PER_CONV, n_qubits=N_QUBITS):
    for i, pairs in enumerate(LAYOUTS[n_qubits]["layers"]):
        p = params[i * n_params_per_layer:(i + 1) * n_params_per_layer]
        for a, b in pairs:
            U(p, wires=[a, b])


# ---------------------------------------------------------------------------
# Measurement scheme for latent_dim in {1, 3, 6, 9, 12, 15}
#
# Identical to the 'svdd' branch of the reference implementation
# (github.com/qDNA-yonsei/QSVDD, QSVDD/qsvdd.ipynb), which defines every one of these
# sets on the readout wires (2, 6); here q1 = 2 and q2 = 6 (8 qubits) or (2, 4) (6 qubits):
#   1  -> {Z2}                                  (the second readout wire, as the reference)
#   3  -> {X1, X2, X1X2}
#   6  -> {X1,Y1,Z1, X2,Y2,Z2}
#   9  -> 6 + {X1X2, Y1Y2, Z1Z2}
#   12 -> 9 + {X1Y2, Y1Z2, Z1X2}
#   15 -> 12 + {X1Z2, Y1X2, Z1Y2}               (full 15-dim two-qubit Pauli basis)
# Before 2026-11-10 latent_dim = 1 read Z on q1 (wire 2) instead; the Q2 d = 1 points
# were rerun with this readout (scripts/rerun_q2_points.py).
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
        return [qml.PauliZ(q2)]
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

def _expvals(latent_dim, n_qubits):
    obs = get_observables(latent_dim, *readout_wires(n_qubits))
    if len(obs) == 1:
        return qml.expval(obs[0])
    return [qml.expval(o) for o in obs]


def make_qcnn_qnode(device, n_qubits=N_QUBITS):
    @qml.qnode(device, interface="autograd", diff_method="backprop")
    def circuit(x, params, latent_dim):
        data_embedding(x, n_qubits)
        qcnn_ansatz(U_SU4, params, n_qubits=n_qubits)
        return _expvals(latent_dim, n_qubits)
    return circuit


def make_noisy_qcnn_circuit(latent_dim, depol_p, n_wires=N_QUBITS):
    """Non-differentiable evaluation circuit under a global depolarizing
    noise model, used only at inference time (Q4)."""
    dev = qml.device("default.mixed", wires=n_wires)

    @qml.qnode(dev)
    def circuit(x, params):
        data_embedding(x, n_wires)
        for w in range(n_wires):
            qml.DepolarizingChannel(depol_p, wires=w)
        qcnn_ansatz(U_SU4, params, n_qubits=n_wires)
        for w in range(n_wires):
            qml.DepolarizingChannel(depol_p, wires=w)
        return _expvals(latent_dim, n_wires)
    return circuit


qcnn_device = qml.device("default.qubit", wires=N_QUBITS)
qcnn_qnode = make_qcnn_qnode(qcnn_device)


@lru_cache(maxsize=None)
def get_qnode(n_qubits=N_QUBITS):
    """The noiseless QCNN QNode for a register size; the module-level qcnn_qnode for 8."""
    if n_qubits == N_QUBITS:
        return qcnn_qnode
    return make_qcnn_qnode(qml.device("default.qubit", wires=n_qubits), n_qubits)


def draw_qcnn(latent_dim=9, n_qubits=N_QUBITS, **kwargs):
    """Matplotlib drawing of the QCNN for one latent_dim, on a dummy input and parameters."""
    import numpy as np

    fig, ax = qml.draw_mpl(get_qnode(n_qubits), **kwargs)(
        np.ones(2 ** n_qubits) / 2 ** (n_qubits / 2), np.zeros(NUM_PARAMS_PER_CONV * 5), latent_dim)
    return fig, ax
