"""The NAS block ordering, shared by the PennyLane model and the Qiskit analysis scripts.

An architecture string like "37-200" is one index per layer into the block list of a given
(gate set, qubit count), so this ordering is what gives every stored architecture its
meaning: the committed auc_correlation_results.csv files, the winners in the analysis
scripts, and the IBM Heron runs all name blocks by position here. Reordering a space
reinterprets all of them at once, without raising anything, which is why every space is
checked against a recorded fingerprint when it is built.

build_space(n_qubits, gate_set) is the single constructor; the module-level constants
(N_QUBITS, NAS_SEARCH_SPACE, ...) are the 8-qubit default space, unchanged, for the
standalone scripts and the analysis code that predate other qubit counts.

Rotations are held as lowercase names rather than gate objects so this module stays free
of both pennylane and qiskit; each consumer maps them to its own representation.
"""

import hashlib
import itertools
from functools import lru_cache

ROTATION_SETS = {
    "ryrz": ("ry", "rz"),
    "rxry": ("rx", "ry"),
    "ryrx": ("ry", "rx"),
    "rxryrz": ("rx", "ry", "rz"),  # no fingerprint yet, so build_space refuses it
}
GATE_SET = "rxry"

# md5 of repr(block list) per (gate_set, n_qubits). A space without an entry cannot be
# built: add its hash here deliberately, once, when the space is introduced.
FINGERPRINTS = {
    ("ryrz", 8): "c2c8973411e2e46b619554bf4d28dede",
    ("rxry", 8): "9ad2981ce32816b7e73643eb404f90a6",
    ("ryrx", 8): "0d7227292a7c12118832816d913a38e9",
    ("rxry", 6): "31fec8b15e6be8f52b3bbe8809add2e3",  # 64 blocks, ring [0,1][2,3][4,5][1,2][3,4][5,0]
}

# CNOT subsets per block; the space has a single fixed ring, so block index == rotation-tuple
# index and the supernet weight row of block i is row i.
N_CNOT_SUBSETS = 1


def ring_cnots(n_qubits: int) -> tuple:
    """The fixed CNOT ring: even pairs, then odd pairs closing the ring.

    For 8 qubits this is ([0, 1], [2, 3], [4, 5], [6, 7], [1, 2], [3, 4], [5, 6], [7, 0]),
    the ordering every stored 8-qubit architecture was recorded with.
    """
    if n_qubits < 2 or n_qubits % 2:
        raise ValueError(f"the CNOT ring needs an even number of qubits >= 2, got {n_qubits}")
    even = [[i, i + 1] for i in range(0, n_qubits, 2)]
    odd = [[i, (i + 1) % n_qubits] for i in range(1, n_qubits, 2)]
    return tuple(even + odd)


def fingerprint(space: list) -> str:
    return hashlib.md5(repr(space).encode()).hexdigest()


@lru_cache(maxsize=None)
def _build(n_qubits: int, gate_set: str) -> tuple:
    rotations = ROTATION_SETS[gate_set]
    rotation_tuples = list(itertools.product(rotations, repeat=n_qubits))
    cnot_subsets = [list(ring_cnots(n_qubits))]
    space = list(itertools.product(rotation_tuples, cnot_subsets))
    key = (gate_set, n_qubits)
    if key not in FINGERPRINTS:
        raise ValueError(
            f"No recorded fingerprint for gate_set='{gate_set}', n_qubits={n_qubits} "
            f"(md5 {fingerprint(space)}). Add it to search_space.FINGERPRINTS once, when this "
            "space is introduced, so later edits to the ordering are caught."
        )
    assert fingerprint(space) == FINGERPRINTS[key], (
        f"NAS block ordering changed for {key}: every stored architecture string now refers "
        "to a different circuit"
    )
    return tuple(space)


def build_space(n_qubits: int = 8, gate_set: str = GATE_SET) -> list:
    """Blocks of the (gate_set, n_qubits) space, in their recorded order (fingerprint-checked)."""
    return list(_build(n_qubits, gate_set))


def n_blocks(n_qubits: int = 8, gate_set: str = GATE_SET) -> int:
    return len(_build(n_qubits, gate_set))


def n_rotation_tuples(n_qubits: int = 8, gate_set: str = GATE_SET) -> int:
    return len(ROTATION_SETS[gate_set]) ** n_qubits


# --- the 8-qubit default space, as module constants -------------------------------------
N_QUBITS = 8
ROTATIONS = ROTATION_SETS[GATE_SET]
FIXED_CNOTS = ring_cnots(N_QUBITS)
ROTATION_TUPLES = list(itertools.product(ROTATIONS, repeat=N_QUBITS))
CNOT_SUBSETS = [list(FIXED_CNOTS)]
NAS_SEARCH_SPACE = build_space(N_QUBITS, GATE_SET)
N_ROTATION_TUPLES = len(ROTATION_TUPLES)
N_BLOCKS = len(NAS_SEARCH_SPACE)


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
