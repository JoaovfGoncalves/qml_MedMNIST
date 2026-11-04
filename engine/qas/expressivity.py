"""Expressivity of searched architectures, independent of any trained weights.

Two descriptors from Sim, Johnson & Aspuru-Guzik (2019), "Expressibility and entangling
capability of parameterized quantum circuits":

- expressibility: KL(P_circuit(F) || P_Haar(F)) of the fidelity F = |<psi(t1)|psi(t2)>|^2
  between states from independent uniform parameter draws. P_Haar(F) = (d-1)(1-F)^(d-2) for
  d = 2**n_qubits. Lower = closer to Haar = more expressive.
- entangling capability: mean Meyer-Wallach Q = 2 (1 - mean_k Tr rho_k^2) over parameter
  draws, in [0, 1].

The circuit is the searched ansatz exactly as the pipeline runs it (model.qas_layer, the
block's rotations then the fixed CNOT ring), applied to an input state: |0...0> as in the
paper, or an amplitude-embedded sample, since the QSVDD ansatz only ever sees embedded data.

Each architecture's metrics depend only on (arch, n_qubits, n_layers, input, n_pairs, bins,
seed), so expressivity_for_run caches them per pipeline seed as expressivity.csv next to
auc_correlation_results.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml

from engine.qas.model import encode_layer, pennylane_space, qas_layer

N_BINS = 75  # Sim et al.
N_PAIRS = 2000


def _parse(arch) -> list[int]:
    return [int(x) for x in arch.split("-")] if isinstance(arch, str) else [int(x) for x in arch]


_QNODES: dict = {}


def _state_qnode(n_qubits: int):
    if n_qubits not in _QNODES:
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev)
        def states(blocks, params, x):
            # params (n_layers, n_qubits, B): every gate broadcasts over the B draws
            space = pennylane_space(n_qubits)
            if x is not None:
                encode_layer(x, n_qubits)
            for j, b in enumerate(blocks):
                qas_layer(params, j, n_qubits, space[b][0], space[b][1])
            return qml.state()

        _QNODES[n_qubits] = states
    return _QNODES[n_qubits]


def sample_states(arch, n_qubits: int, n_layers: int, n_samples: int, x=None, rng=None):
    """(n_samples, 2**n_qubits) output states for uniform parameters in [0, 2 pi)."""
    blocks = _parse(arch)
    assert len(blocks) == n_layers, f"arch {arch} has {len(blocks)} layers, expected {n_layers}"
    rng = np.random.default_rng(rng)
    params = rng.uniform(0, 2 * np.pi, (n_layers, n_qubits, n_samples))
    return np.asarray(_state_qnode(n_qubits)(tuple(blocks), params, x))


def haar_bin_probs(n_qubits: int, bins: int = N_BINS) -> np.ndarray:
    """P_Haar(F) integrated over each of `bins` equal bins on [0, 1] (exact, via the CDF)."""
    d = 2**n_qubits
    edges = np.linspace(0, 1, bins + 1)
    return (1 - edges[:-1]) ** (d - 1) - (1 - edges[1:]) ** (d - 1)


def expressibility_from_states(psi_a, psi_b, n_qubits: int, bins: int = N_BINS) -> float:
    fid = np.abs(np.einsum("bi,bi->b", np.conj(psi_a), psi_b)) ** 2
    p, _ = np.histogram(fid, bins=bins, range=(0, 1))
    p = p / p.sum()
    q = haar_bin_probs(n_qubits, bins)
    mask = p > 0  # 0 log 0 = 0; q > 0 on every bin except where it underflows
    return float(np.sum(p[mask] * np.log(p[mask] / np.maximum(q[mask], 1e-300))))


def meyer_wallach(psi, n_qubits: int) -> np.ndarray:
    """Meyer-Wallach Q of each state in psi, shape (B,)."""
    psi = psi.reshape(-1, *([2] * n_qubits))
    purity = 0.0
    for k in range(n_qubits):
        m = np.moveaxis(psi, k + 1, 1).reshape(len(psi), 2, -1)
        rho = np.einsum("bik,bjk->bij", m, np.conj(m))
        purity = purity + np.real(np.einsum("bij,bji->b", rho, rho))
    return 2 * (1 - purity / n_qubits)


def expressivity(arch, n_qubits: int, n_layers: int, x=None, n_pairs: int = N_PAIRS,
                 bins: int = N_BINS, seed: int = 0) -> dict:
    """Expressibility (KL to Haar) and mean / std Meyer-Wallach Q for one architecture."""
    rng = np.random.default_rng(seed)
    psi = sample_states(arch, n_qubits, n_layers, 2 * n_pairs, x=x, rng=rng)
    q = meyer_wallach(psi, n_qubits)
    return dict(
        expressibility=expressibility_from_states(psi[:n_pairs], psi[n_pairs:], n_qubits, bins),
        mw_mean=float(q.mean()),
        mw_std=float(q.std()),
    )


def expressivity_table(archs, n_qubits: int, n_layers: int, inputs: dict, n_pairs: int = N_PAIRS,
                       bins: int = N_BINS, seed: int = 0) -> pd.DataFrame:
    """One row per arch; columns <metric>_<input name> for each entry of inputs.

    inputs maps a short name to an input vector, or to None for |0...0>.
    """
    rows = []
    for a in archs:
        row = {"subnet": a if isinstance(a, str) else "-".join(map(str, a))}
        for name, x in inputs.items():
            for k, v in expressivity(a, n_qubits, n_layers, x, n_pairs, bins, seed).items():
                row[f"{k}_{name}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def expressivity_for_run(run, seed: int, x_sample=None, n_pairs: int = N_PAIRS, bins: int = N_BINS,
                         recompute: bool = False) -> pd.DataFrame:
    """Expressivity of every architecture validated in one pipeline seed, cached on disk.

    Uses inputs "zero" (|0...0>) and, if x_sample is given, "data" (that amplitude-embedded
    sample). Returns the candidates table (auc_correlation_results.csv) joined with the
    metrics. The cache is <validate stage>/expressivity.csv; it is reused only if it covers
    every candidate and was computed with the same n_pairs, bins, seed and data sample.
    """
    cand = run.candidates(seed)
    n_qubits, n_layers = int(run.config["n_qubits"]), int(run.config["n_layers"])
    inputs = {"zero": None}
    if x_sample is not None:
        inputs["data"] = np.asarray(x_sample, dtype=float)
    import hashlib

    key = "|".join([f"pairs={n_pairs}", f"bins={bins}", f"seed={seed}", "data=" + (
        hashlib.md5(inputs["data"].tobytes()).hexdigest() if "data" in inputs else "none")])
    cache = Path(run.stage_dir(seed, "validate")) / "expressivity.csv"
    if cache.exists() and not recompute:
        df = pd.read_csv(cache)
        if (df.get("cache_key", pd.Series(dtype=str)) == key).all() and len(df) and \
                set(cand["subnet"]) <= set(df["subnet"]):
            return cand.merge(df.drop(columns="cache_key"), on="subnet", how="left")
    df = expressivity_table(cand["subnet"].unique(), n_qubits, n_layers, inputs, n_pairs, bins, seed)
    df.assign(cache_key=key).to_csv(cache, index=False)
    return cand.merge(df, on="subnet", how="left")
