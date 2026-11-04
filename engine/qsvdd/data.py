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
from engine.qsvdd.config import FEATURES_6Q, IMAGE_SIZE, N_VAL_HOLDOUT, NORMAL_LABEL, SEED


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
    # both classes of the training split (MedMNIST labels), for the supervised ceilings in
    # q1_classical_controls; None = load the MedMNIST 16x16 split (load_train_all)
    X_train_all: np.ndarray | None = None
    y_train_all: np.ndarray | None = None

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


# ---------------------------------------------------------------------------
# 6-qubit variant: the precomputed 8x8 features of experiment_data/ (notebook 05)
# ---------------------------------------------------------------------------
def load_feature_occ(features=FEATURES_6Q, normal_label=NORMAL_LABEL, n_val=N_VAL_HOLDOUT,
                     split_seed=SEED) -> OCCData:
    """The one-class splits on experiment_data/<features> (64 values per row = 6 qubits).

    The files have train and test rows only, and QSVDD early-stops on validation AUC, which
    needs both classes. So the de-duplicated train rows are split, stratified by class and
    seeded with split_seed (fixed across training seeds), into a validation holdout of n_val
    rows and the rest; X_train is the normal_label rows of the rest. The test set is the whole
    test file. Rows are not normalised here: AmplitudeEmbedding(normalize=True) does it, as
    for the 16x16 pixels.
    """
    from sklearn.model_selection import train_test_split

    from engine.qas.dataset import read_feature_files

    x_tr, lab_tr, x_te, lab_te = read_feature_files(features)
    _, first = np.unique(x_tr, axis=0, return_index=True)
    keep = np.sort(first)
    n_dup = len(x_tr) - len(keep)
    x_tr, lab_tr = x_tr[keep], lab_tr[keep]
    x_rest, x_val, lab_rest, lab_val = train_test_split(
        x_tr, lab_tr, test_size=n_val, stratify=lab_tr, random_state=split_seed)

    data = OCCData(
        X_train=x_rest[lab_rest == normal_label],
        X_val=x_val, y_val=(lab_val != normal_label).astype(int),
        X_test=x_te, y_test=(lab_te != normal_label).astype(int),
        normal_label=normal_label, X_train_all=x_rest, y_train_all=lab_rest,
    )
    print(f"Features {features} ({x_tr.shape[1]} per row), {n_dup} duplicate train rows dropped")
    print(f"Target class trained on: '{_label_name(normal_label)}' (label {normal_label}), "
          f"{len(data.X_train)} training images")
    print(f"Val  set: {len(data.X_val)} rows, stratified holdout from train "
          f"({(data.y_val == 0).sum()} target / {(data.y_val == 1).sum()} anomaly)")
    print(f"Test set: {len(data.X_test)} rows "
          f"({(data.y_test == 0).sum()} target / {(data.y_test == 1).sum()} anomaly)")
    print("ground truth ->", ", ".join(f"{k}={v}" for k, v in data.meta.items()))
    return data


def feature_config(features=FEATURES_6Q, n_val=N_VAL_HOLDOUT, split_seed=SEED) -> dict:
    """Run-config fields that differ from base_config for the experiment_data features.

    experiment_data/ is gitignored, so the files' md5 is the provenance."""
    from engine.qas.dataset import feature_dir, feature_files_md5

    n_features = len(np.loadtxt(feature_dir(features) / "x_test.txt", max_rows=1))
    side = int(round(np.sqrt(n_features)))
    return dict(
        dataset="pneumoniamnist",
        features=features,
        features_md5=feature_files_md5(features),
        encoding=f"{side}x{side} features (experiment_data) + AmplitudeEmbedding (L2-normalized)",
        image_size=side,
        val_split=f"stratified holdout from train, n={n_val}, seed={split_seed}",
    )
