"""The NAS block ordering, shared by the PennyLane model and the Qiskit analysis scripts.

An architecture string like "37-200" is one index per layer into NAS_SEARCH_SPACE, so this
ordering is what gives every stored architecture its meaning: the committed
auc_correlation_results.csv files, the winners in the analysis scripts, and the IBM Heron
runs all name blocks by position here. Reordering the space reinterprets all of them at
once, without raising anything, which is why FINGERPRINT is asserted below.

Rotations are held as lowercase names rather than gate objects so this module stays free
of both pennylane and qiskit; each consumer maps them to its own representation.
"""

import hashlib
import itertools

N_QUBITS = 8

ROTATION_SETS = {
    "ryrz": ("ry", "rz"),
    "rxry": ("rx", "ry"),
    "ryrx": ("ry", "rx"),
    "rxryrz": ("rx", "ry", "rz"),
}
GATE_SET = "rxry"
ROTATIONS = ROTATION_SETS[GATE_SET]

FIXED_CNOTS = ([0, 1], [2, 3], [4, 5], [6, 7], [1, 2], [3, 4], [5, 6], [7, 0])

ROTATION_TUPLES = list(itertools.product(ROTATIONS, repeat=N_QUBITS))
CNOT_SUBSETS = [list(FIXED_CNOTS)]
NAS_SEARCH_SPACE = list(itertools.product(ROTATION_TUPLES, CNOT_SUBSETS))

N_ROTATION_TUPLES = len(ROTATION_TUPLES)
N_CNOT_SUBSETS = len(CNOT_SUBSETS)
N_BLOCKS = len(NAS_SEARCH_SPACE)

FINGERPRINTS = {
    "ryrz": "c2c8973411e2e46b619554bf4d28dede",
    "rxry": "9ad2981ce32816b7e73643eb404f90a6",
    "ryrx": "0d7227292a7c12118832816d913a38e9",
}
assert hashlib.md5(repr(NAS_SEARCH_SPACE).encode()).hexdigest() == FINGERPRINTS[GATE_SET], (
    "NAS block ordering changed: every stored architecture string now refers to a "
    "different circuit"
)


def check_gate_set(recorded: str | None, source: str) -> None:
    """Refuse to reuse weights or architecture strings recorded under another gate set.

    recorded is the "gate_set" saved in a run's args.txt; None means the run predates
    gate-set recording, so it cannot be checked and is only warned about.
    """
    if recorded is None:
        print(f"[WARNING] {source} does not record a gate_set; assuming '{GATE_SET}'.")
    elif recorded != GATE_SET:
        raise ValueError(
            f"{source} was produced with gate_set='{recorded}', but search_space.GATE_SET "
            f"is '{GATE_SET}'. Its block indices name different circuits; set GATE_SET "
            f"back to '{recorded}' to reuse it."
        )
