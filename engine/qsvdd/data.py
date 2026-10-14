"""PneumoniaMNIST as a one-class problem for the QSVDD experiments.

The model trains on the images of `normal_label` only (the QSVDD "normal" class) and is
validated and tested on the full val / test splits, where every other image is an anomaly.
With the default normal_label = 1, PNEUMONIA is the class trained on (the data-rich one:
3494 vs 1214) and a genuinely healthy X-ray is the anomaly, so y == 1 means a true-NORMAL
image. See CLAUDE.md for why the convention is inverted.
"""

from dataclasses import dataclass

import numpy as np

from engine.common.data import resize_and_flatten
from engine.qsvdd.config import IMAGE_SIZE, NORMAL_LABEL, SEED


def _medmnist_split(split):
    import medmnist
    from medmnist import INFO

    info = INFO["pneumoniamnist"]
    return getattr(medmnist, info["python_class"])(split=split, download=True)


def _label_name(label):
    from medmnist import INFO

    return INFO["pneumoniamnist"]["label"][str(label)]


def load_pneumoniamnist_occ(normal_label=NORMAL_LABEL, seed=SEED):
    """(X_train_normal, X_val, y_val_anomaly, X_test, y_test_anomaly).

    `seed` is unused (kept from the original signature): the training set is the whole
    target-class split; subsample() draws smaller ones.
    """
    train_ds = _medmnist_split("train")
    val_ds = _medmnist_split("val")
    test_ds = _medmnist_split("test")

    y_train_full = train_ds.labels.flatten()
    y_val = val_ds.labels.flatten()
    y_test = test_ds.labels.flatten()

    normal_mask = y_train_full == normal_label
    x_train_normal_raw = train_ds.imgs[normal_mask]

    X_train_normal = resize_and_flatten(x_train_normal_raw, IMAGE_SIZE)
    X_val = resize_and_flatten(val_ds.imgs, IMAGE_SIZE)
    X_test = resize_and_flatten(test_ds.imgs, IMAGE_SIZE)

    # NOTE ON DIRECTION: normal_label=1 makes PNEUMONIA the target class we train
    # on (it is the data-rich class here: 3494 vs 1214), so a healthy X-ray is the
    # "anomaly". anomaly == 1 therefore means a genuinely NORMAL image.
    y_val_anomaly = (y_val != normal_label).astype(int)
    y_test_anomaly = (y_test != normal_label).astype(int)

    tgt = _label_name(normal_label)
    print(f"Target class trained on: '{tgt}' (label {normal_label}), "
          f"{len(X_train_normal)} training images")
    print(f"Val  set: {len(X_val)} images "
          f"({(y_val_anomaly == 0).sum()} target / {(y_val_anomaly == 1).sum()} anomaly)")
    print(f"Test set: {len(X_test)} images "
          f"({(y_test_anomaly == 0).sum()} target / {(y_test_anomaly == 1).sum()} anomaly)")

    return X_train_normal, X_val, y_val_anomaly, X_test, y_test_anomaly


def subsample(X, n, seed=SEED):
    rng = np.random.RandomState(seed)
    n = min(n, len(X))
    idx = rng.choice(len(X), size=n, replace=False)
    return X[idx]


def load_train_all():
    """The full training split (both classes) and its MedMNIST labels, resized like the
    circuit input; used by the supervised ceilings in baselines.classical_controls."""
    ds = _medmnist_split("train")
    return resize_and_flatten(ds.imgs, IMAGE_SIZE), ds.labels.flatten()


@dataclass
class OCCData:
    """The one-class splits every QSVDD experiment uses. y == 1 marks an anomaly."""

    X_train: np.ndarray   # target class only
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    normal_label: int = NORMAL_LABEL

    @property
    def meta(self) -> dict:
        """Ground-truth bookkeeping attached to every logged run (DATA_META)."""
        return dict(
            normal_label=self.normal_label,
            target_class=_label_name(self.normal_label),
            anomaly_class=_label_name(1 - self.normal_label),
            n_train_target=int(len(self.X_train)),
            n_val=int(len(self.X_val)),
            n_val_anomaly=int((self.y_val == 1).sum()),
            n_test=int(len(self.X_test)),
            n_test_target=int((self.y_test == 0).sum()),
            n_test_anomaly=int((self.y_test == 1).sum()),
        )


def load_occ_data(normal_label=NORMAL_LABEL) -> OCCData:
    data = OCCData(*load_pneumoniamnist_occ(normal_label=normal_label), normal_label=normal_label)
    print("ground truth ->", ", ".join(f"{k}={v}" for k, v in data.meta.items()))
    return data
