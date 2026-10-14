"""Re-score a finished QAS seed on the test set from its saved final parameters.

The pipeline stores only the test AUC of the final model, not its per-image scores; these
are recomputed here (inference only, seconds) for ROC curves and score histograms. The data
split is rebuilt from the seed's config exactly as the pipeline built it, so the recomputed
AUC must equal the recorded final_test_auc; test_scores checks that.
"""

import numpy as np
import pennylane as qml

from engine.qas.evaluators import test_fn_qsvdd
from engine.qas.model import CircuitModel
from engine.qas.pipeline.config import PipelineCfg
from engine.qas.pipeline.data import load_data


def seed_config(run, seed) -> PipelineCfg:
    """The seed's PipelineCfg; the legacy layout predates config.json and ran on defaults."""
    path = run.seed_dir(seed) / "config.json"
    if path.exists():
        return PipelineCfg.from_json(str(path))
    return PipelineCfg(seed=seed, gate_set=run.config.get("gate_set", "rxry"))


def test_scores(run, seed, data=None, check=True):
    """(auc, scores, y_true) of the final model of `seed`; y_true == 1 is the anomaly."""
    cfg = seed_config(run, seed)
    data = data or load_data(cfg)
    arch = run.train_args(seed)["arch"]
    model = CircuitModel(qml.device("default.qubit", wires=cfg.n_qubits), cfg.n_qubits,
                         cfg.n_encode_layers, cfg.n_layers, arch)
    model.params = np.array(run.train_params(seed))
    auc, scores, y = test_fn_qsvdd(model, data.test, data.label_test, data.train)
    if check:
        recorded = run.train_records(seed)["test_auc"]
        if not np.isclose(auc, recorded, rtol=0, atol=1e-9):
            raise RuntimeError(f"seed {seed}: recomputed AUC {auc:.6f} != recorded {recorded:.6f}")
    return float(auc), np.asarray(scores, dtype=float), np.asarray(y)
