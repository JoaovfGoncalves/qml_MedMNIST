from dataclasses import dataclass

import numpy as np

from engine.qas.dataset import load_anomaly_dataset, load_feature_files
from engine.qas.pipeline.config import PipelineCfg


@dataclass
class Data:
    """One seed's splits, loaded once and shared by every stage.

    rng_after_load is the global numpy RNG state right after loading. The standalone
    scripts each seeded, loaded (which re-seeds and shuffles) and then kept drawing from
    the same stream, so every stage restores this state at the point where its script
    used to load, which keeps each stage's random draws identical to the script's.
    """

    train: np.ndarray
    valid: np.ndarray  # normal class only
    test: np.ndarray
    label_test: np.ndarray  # 1 = anomaly
    rng_after_load: tuple


def load_data(cfg: PipelineCfg) -> Data:
    d = cfg.data
    if d.features is not None:
        train, valid, test, label_test = load_feature_files(
            d.features,
            n_train=d.n_train,
            n_valid=d.n_valid,
            seed=cfg.seed,
            normal_label=d.normal_label,
            valid_holdout=d.valid_holdout,
            holdout_seed=d.holdout_seed,
        )
    else:
        if d.valid_holdout is not None:
            raise ValueError("data.valid_holdout only applies to data.features")
        train, valid, test, label_test = load_anomaly_dataset(
            dataset_id=d.dataset_id,
            n_train=d.n_train,
            n_valid=d.n_valid,
            seed=cfg.seed,
            normal_label=d.normal_label,
        )
    if train.shape[1] != 2**cfg.n_qubits:
        raise ValueError(
            f"{train.shape[1]} features per sample, but amplitude embedding on "
            f"n_qubits={cfg.n_qubits} needs {2**cfg.n_qubits}"
        )
    return Data(train, valid, test, label_test, np.random.get_state())
