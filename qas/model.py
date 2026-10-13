from typing import Sequence

import pennylane as qml
from pennylane import numpy as np

try:
    from search_space import FIXED_CNOTS, NAS_SEARCH_SPACE, N_CNOT_SUBSETS, N_ROTATION_TUPLES
except ModuleNotFoundError:
    # Reached when this module is imported as machine_learning.model from the repo
    # root, which is how utils/plot_winner_circuit.py and the notebooks load it.
    from machine_learning.search_space import (
        FIXED_CNOTS,
        NAS_SEARCH_SPACE,
        N_CNOT_SUBSETS,
        N_ROTATION_TUPLES,
    )

_ROTATION_GATES = {"rx": qml.RX, "ry": qml.RY, "rz": qml.RZ}

# The PennyLane view of the shared ordering in search_space.py; index i here and there
# are the same block.
NAS_search_space = [
    (tuple(_ROTATION_GATES[name] for name in rotations), cnots)
    for rotations, cnots in NAS_SEARCH_SPACE
]

# An architecture is one block index per layer, written "37-200" on the command line and
# carried as a tuple inside the QNode so the tape cache can key on it. CircuitModel
# accepts "" to mean the fixed non-searched ansatz.
Arch = str | Sequence[int]
Rotations = Sequence[type]  # one qml.RY / qml.RZ class per wire
Couplings = Sequence[Sequence[int]]  # CNOT wire pairs
Measurements = list  # of qml.measurements.ExpectationMP, one per qubit


def encode_layer(feature: np.ndarray, n_qubits: int) -> None:
    """Amplitude-embed one sample; consumes exactly 2**n_qubits features."""
    qml.AmplitudeEmbedding(features=feature, wires=range(n_qubits), normalize=True)


def layer(params: np.ndarray, j: int, n_qubits: int) -> None:
    """Fixed non-searched layer. params is (n_layers, n_qubits); j selects the row."""
    for i in range(n_qubits):
        qml.RY(params[j, i], wires=i)
    for conn in FIXED_CNOTS:
        qml.CNOT(wires=conn)


def qas_layer(
    params: np.ndarray,
    j: int,
    n_qubits: int,
    Rs: Rotations = (qml.RY,) * 8,
    CNOTs: Couplings = FIXED_CNOTS,
    R_idx: int | None = None,
) -> None:
    """One searched layer: a rotation per wire, then the block's CNOTs.

    R_idx is None for CircuitModel, whose params are (n_layers, n_qubits). For the
    supernet it is the rotation-tuple index, so params are (n_layers, 256, n_qubits)
    and the weights are shared by every block using that tuple.
    """
    for i in range(n_qubits):
        if R_idx is None:
            Rs[i](params[j, i], wires=i)
        else:
            Rs[i](params[j, R_idx, i], wires=i)
    for conn in CNOTs:
        qml.CNOT(wires=conn)


def circuit(
    feature: np.ndarray,
    params: np.ndarray,
    n_qubits: int = 8,
    n_encode_layers: int = 1,
    n_layers: int = 2,
    arch: Arch = "",
) -> Measurements:
    """Fixed-architecture circuit: <Z_i> on every qubit.

    params is (n_layers, n_qubits). arch="" runs the non-searched ansatz.
    """
    if arch == "":
        for j in range(n_encode_layers):
            encode_layer(feature, n_qubits)
        for j in range(n_layers):
            layer(params, j, n_qubits)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
    else:
        for j in range(n_encode_layers):
            encode_layer(feature, n_qubits)
        for j in range(n_layers):
            qas_layer(
                params,
                j,
                n_qubits,
                NAS_search_space[arch[j]][0],
                NAS_search_space[arch[j]][1],
            )
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]


def circuit_search(
    feature: np.ndarray,
    params: np.ndarray,
    n_qubits: int = 8,
    n_encode_layers: int = 1,
    n_layers: int = 2,
    arch: Sequence[int] = [],
) -> Measurements:
    """Supernet circuit: <Z_i> on every qubit.

    params is one expert slice, (n_layers, 256, n_qubits). Block index i draws its
    weights from row i // N_CNOT_SUBSETS; with the single fixed CNOT arrangement that is
    row i, so each block has its own weights.
    """
    for j in range(n_encode_layers):
        encode_layer(feature, n_qubits)
    for j in range(n_layers):
        qas_layer(
            params,
            j,
            n_qubits,
            NAS_search_space[arch[j]][0],
            NAS_search_space[arch[j]][1],
            R_idx=arch[j] // N_CNOT_SUBSETS,
        )
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]


class CircuitModel:
    """One fixed architecture. params is (n_layers, n_qubits)."""

    def __init__(
        self,
        dev: qml.devices.Device,
        n_qubits: int = 8,
        n_encode_layers: int = 1,
        n_layers: int = 2,
        arch: str = "",
        diff_method: str = "best",
    ) -> None:
        self.dev = dev
        self.n_qubits = n_qubits
        self.n_encode_layers = n_encode_layers
        self.n_layers = n_layers
        if arch != "":
            self.arch = [int(x) for x in arch.split("-")]
            assert len(self.arch) == n_layers
        else:
            self.arch = ""
        self.params = np.random.uniform(0, np.pi * 2, (n_layers, n_qubits))
        self._qnode = qml.QNode(circuit, dev, diff_method=diff_method)

    def __call__(self, x: np.ndarray, params: np.ndarray | None = None) -> np.ndarray:
        p = self.params if params is None else params
        arch = tuple(self.arch) if self.arch != "" else ""
        out = self._qnode(
            x,
            p,
            n_qubits=self.n_qubits,
            n_encode_layers=self.n_encode_layers,
            n_layers=self.n_layers,
            arch=arch,
        )
        return qml.math.stack(out, axis=-1)


class CircuitSearchModel:
    """Weight-sharing supernet.

    params_space is (n_experts, n_layers, 256, n_qubits): weights are shared per
    (layer, rotation tuple), so block index i uses slice i // N_CNOT_SUBSETS. Callers pick one
    expert by assigning self.params = self.params_space[expert_idx].
    """

    def __init__(
        self,
        dev: qml.devices.Device,
        n_qubits: int = 8,
        n_encode_layers: int = 1,
        n_layers: int = 2,
        n_experts: int = 5,
        diff_method: str = "best",
    ) -> None:
        self.dev = dev
        self.n_qubits = n_qubits
        self.n_encode_layers = n_encode_layers
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.params_space = np.random.uniform(
            0, np.pi * 2, (n_experts, n_layers, N_ROTATION_TUPLES, n_qubits)
        )
        self.params = None
        self._qnode = qml.QNode(circuit_search, dev, diff_method=diff_method)

    def __call__(
        self, x: np.ndarray, arch: Sequence[int], params: np.ndarray | None = None
    ) -> np.ndarray:
        p = self.params if params is None else params
        out = self._qnode(
            x,
            p,
            n_qubits=self.n_qubits,
            n_encode_layers=self.n_encode_layers,
            n_layers=self.n_layers,
            arch=tuple(arch),  # hashable, so the tape cache can reuse the circuit
        )
        # (n_qubits,) for one sample; (N, n_qubits) for a batch
        return qml.math.stack(out, axis=-1)
