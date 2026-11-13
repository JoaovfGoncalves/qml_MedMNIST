import os
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from ucimlrepo import fetch_ucirepo

from engine.common.data import NORMAL_CLASS_NAMES, resize_and_flatten
from engine.paths import CACHE_DIR, EXPERIMENT_DATA_DIR

# Raw UCI data is cached here after the first successful fetch.
# All subsequent calls — even across subprocesses — read from disk instantly.
_CACHE_DIR = str(CACHE_DIR / "uci")


def _cache_path(dataset_id: int) -> str:
    return os.path.join(_CACHE_DIR, f"uci_{dataset_id}.npz")


def _load_raw(dataset_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (x_raw, y_raw), hitting the disk cache when available."""
    cache = _cache_path(dataset_id)

    if os.path.exists(cache):
        print(f"Loading UCI dataset (ID: {dataset_id}) from local cache...")
        data = np.load(cache, allow_pickle=True)
        x = np.array(data["x"])
        y = data["y"]
        if y.dtype == object and y.ndim == 1 and hasattr(y.flat[0], "values"):
            y = y.flat[0].values  # unwrap the DataFrame stored inside
        return x, y

    print(f"Fetching UCI dataset (ID: {dataset_id}) from repository...")
    dataset = fetch_ucirepo(id=dataset_id)
    x_raw = dataset.data.features.select_dtypes(include=[np.number]).values
    y_raw = dataset.data.targets

    # Always flatten to a plain numpy array before caching
    y_values = y_raw.values if hasattr(y_raw, "values") else np.array(y_raw)

    os.makedirs(_CACHE_DIR, exist_ok=True)
    np.savez(cache, x=x_raw, y=y_values)
    print(f"Dataset cached to: {cache} — future calls will skip the network.")

    return x_raw, y_values


PNEUMONIAMNIST_ID = 0  # sentinel dataset_id; UCI ids are all positive
PNEUMONIA_IMAGE_SIZE = 16  # 16x16 = 256 = 2**8 amplitudes, i.e. 8 qubits
PNEUMONIA_TARGET_LABEL = 1  # MedMNIST: 0 = healthy ("normal" in MedMNIST), 1 = pneumonia


def _resize_and_flatten(images: np.ndarray, image_size: int) -> np.ndarray:
    """(N, 28, 28) uint8 -> (N, image_size**2) float32 in [0, 1].

    The shared engine.common.data.resize_and_flatten, which the QSVDD pipeline uses too, so
    both pipelines amplitude-embed identical vectors.
    """
    return resize_and_flatten(images, image_size)


def load_pneumoniamnist(
    n_train: int | None = 200,
    n_valid: int | None = 50,
    seed: int | None = None,
    normal_label: int = PNEUMONIA_TARGET_LABEL,
    image_size: int = PNEUMONIA_IMAGE_SIZE,
    target_label: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PneumoniaMNIST as a one-class problem, in the same 4-tuple as load_anomaly_dataset.

    normal_label is the QSVDD "normal" class: the only class trained on and the only class
    in validation; every other image is an anomaly (label_test == 1).

    normal_label=1 (default) mirrors engine.qsvdd.data.load_pneumoniamnist_occ:
    PNEUMONIA is normal (3494 training images vs. 1214 healthy), so a healthy X-ray is the
    anomaly. This inversion is intentional; see CLAUDE.md. normal_label=0 is the clinical
    framing, healthy X-rays as normal and pneumonia as the anomaly.

    n_train / n_valid subsample the official train and val splits (None keeps the whole
    split). The test set is always the full official test split, so the AUC is comparable
    with the notebook's QSVDD numbers. target_label is the old name of normal_label.
    """
    if target_label is not None:
        normal_label = target_label
    import medmnist

    if seed is not None:
        np.random.seed(seed)

    DataClass = getattr(medmnist, medmnist.INFO["pneumoniamnist"]["python_class"])
    splits = {s: DataClass(split=s, download=True) for s in ("train", "val", "test")}

    def target_images(split: str, n: int | None) -> np.ndarray:
        ds = splits[split]
        idx = np.where(ds.labels.flatten() == normal_label)[0]
        np.random.shuffle(idx)
        if n is not None:
            idx = idx[:n]
        return _resize_and_flatten(ds.imgs[idx], image_size)

    data_train = target_images("train", n_train)
    data_valid_normal = target_images("val", n_valid)

    test_ds = splits["test"]
    data_test = _resize_and_flatten(test_ds.imgs, image_size)
    label_test = (test_ds.labels.flatten() != normal_label).astype(int)

    # L2 normalisation, as for the UCI path (AmplitudeEmbedding also normalises)
    def l2(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        return x / norms

    data_train, data_valid_normal, data_test = l2(data_train), l2(data_valid_normal), l2(data_test)

    # "healthy" rather than MedMNIST's own "normal", which clashes with the QSVDD meaning
    normal_name = NORMAL_CLASS_NAMES[normal_label]
    print(
        f"PneumoniaMNIST prepared — normal (training) class '{normal_name}' | "
        f"Train: {len(data_train)} | Validation: {len(data_valid_normal)} | "
        f"Test: {len(data_test)} ({(label_test == 0).sum()} normal / "
        f"{(label_test == 1).sum()} anomaly)"
    )

    return data_train, data_valid_normal, data_test, label_test


FEATURE_FILES = ("x_train.txt", "y_train.txt", "x_test.txt", "y_test.txt")


def feature_dir(name: str):
    """experiment_data/<name>, or name itself if it is an existing directory."""
    from pathlib import Path

    p = Path(name)
    return p if p.is_dir() else EXPERIMENT_DATA_DIR / name


def feature_files_md5(name: str) -> dict[str, str]:
    """md5 of each feature file: experiment_data/ is gitignored, so this is the provenance."""
    import hashlib

    d = feature_dir(name)
    return {f: hashlib.md5((d / f).read_bytes()).hexdigest() for f in FEATURE_FILES}


def read_feature_files(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(x_train, lab_train, x_test, lab_test) of experiment_data/<name>, unprocessed.

    The files label +1 = healthy, -1 = pneumonia; the labels are returned in the MedMNIST
    convention (0 = healthy, 1 = pneumonia).
    """
    d = feature_dir(name)
    x_train = np.loadtxt(d / "x_train.txt")
    y_train = np.loadtxt(d / "y_train.txt")
    x_test = np.loadtxt(d / "x_test.txt")
    y_test = np.loadtxt(d / "y_test.txt")
    for y in (y_train, y_test):
        if not set(np.unique(y)) <= {-1.0, 1.0}:
            raise ValueError(f"{d}: expected labels in {{-1, +1}}, got {np.unique(y)}")
    to_medmnist = lambda y: (y == -1).astype(int)  # +1 healthy -> 0, -1 pneumonia -> 1
    return x_train, to_medmnist(y_train), x_test, to_medmnist(y_test)


def feature_holdout_split(name: str, n_val: int, split_seed: int):
    """The validation holdout the QSVDD 6q uses (engine.qsvdd.data.load_feature_occ).

    The train file's duplicate rows are dropped, then the rest is split, stratified by class
    and seeded with split_seed (fixed across training seeds), into n_val validation rows and
    the remainder. Returns (x_rest, lab_rest, x_val, lab_val, x_test, lab_test, n_dup), rows
    unprocessed and labels in the MedMNIST convention.
    """
    from sklearn.model_selection import train_test_split

    x_tr, lab_tr, x_te, lab_te = read_feature_files(name)
    _, first = np.unique(x_tr, axis=0, return_index=True)
    keep = np.sort(first)
    n_dup = len(x_tr) - len(keep)
    x_tr, lab_tr = x_tr[keep], lab_tr[keep]
    x_rest, x_val, lab_rest, lab_val = train_test_split(
        x_tr, lab_tr, test_size=n_val, stratify=lab_tr, random_state=split_seed)
    return x_rest, lab_rest, x_val, lab_val, x_te, lab_te, n_dup


def load_feature_files(
    name: str,
    n_train: int | None = 200,
    n_valid: int | None = 50,
    seed: int | None = None,
    normal_label: int = PNEUMONIA_TARGET_LABEL,
    valid_holdout: int | None = None,
    holdout_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precomputed PneumoniaMNIST features (experiment_data/<name>) as a one-class problem.

    Same 4-tuple and conventions as load_pneumoniamnist. The files hold rows aligned with the
    MedMNIST train / test splits and labels +1 = healthy (MedMNIST 0), -1 = pneumonia
    (MedMNIST 1). There is no validation file, so the normal-class train rows are
    de-duplicated, shuffled with `seed`, and split into validation (the first n_valid) and
    training (the next n_train; None = all the rest), which keeps the two disjoint. The test
    set is the whole test file, label_test = 1 for the anomaly class. Rows are L2-normalised
    for amplitude embedding (which also makes the files' [0, pi] scaling irrelevant).

    valid_holdout=k uses the QSVDD 6q partition instead (feature_holdout_split with
    holdout_seed): training = every normal-class row outside the stratified holdout of k rows,
    validation = the holdout's normal-class rows. It needs n_train = n_valid = None; the rows
    are shuffled with `seed`, but the sets are the same for every seed.
    """
    if seed is not None:
        np.random.seed(seed)

    if valid_holdout is not None:
        if n_train is not None or n_valid is not None:
            raise ValueError("valid_holdout uses the whole partition: n_train and n_valid must be None")
        x_rest, lab_rest, x_val, lab_val, x_test, lab_test, n_dup = feature_holdout_split(
            name, valid_holdout, holdout_seed)
        train_rows = x_rest[lab_rest == normal_label]
        valid_rows = x_val[lab_val == normal_label]
        train_rows = train_rows[np.random.permutation(len(train_rows))]
        valid_rows = valid_rows[np.random.permutation(len(valid_rows))]
        how = f"normal rows of a stratified holdout of {valid_holdout}, seed {holdout_seed}, as the QSVDD 6q"
    else:
        if n_valid is None:
            raise ValueError("feature files have no validation split: n_valid must be an int "
                             "(or use valid_holdout)")
        x_train, lab_train, x_test, lab_test = read_feature_files(name)

        idx = np.where(lab_train == normal_label)[0]
        _, first = np.unique(x_train[idx], axis=0, return_index=True)
        n_dup = len(idx) - len(first)
        idx = idx[np.sort(first)]
        np.random.shuffle(idx)
        if n_valid + (n_train or 0) > len(idx):
            raise ValueError(f"n_valid + n_train exceeds the {len(idx)} unique normal training rows")
        valid_idx = idx[:n_valid]
        train_idx = idx[n_valid:] if n_train is None else idx[n_valid : n_valid + n_train]
        train_rows, valid_rows = x_train[train_idx], x_train[valid_idx]
        how = "carved from train"

    def l2(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        return x / norms

    data_train, data_valid_normal = l2(train_rows), l2(valid_rows)
    data_test = l2(x_test)
    label_test = (lab_test != normal_label).astype(int)

    normal_name = NORMAL_CLASS_NAMES[normal_label]
    print(
        f"Features {name} ({x_test.shape[1]} per row) — normal (training) class '{normal_name}' | "
        f"Train: {len(data_train)} | Validation: {len(data_valid_normal)} ({how}; "
        f"{n_dup} duplicate rows dropped) | Test: {len(data_test)} "
        f"({(label_test == 0).sum()} normal / {(label_test == 1).sum()} anomaly)"
    )
    return data_train, data_valid_normal, data_test, label_test


def load_anomaly_dataset(
    dataset_id: int = 148,
    n_train: int | None = 200,
    n_valid: int | None = 50,
    n_test_n: int = 50,
    n_test_a: int = 50,
    seed: int | None = None,
    normal_label: int = PNEUMONIA_TARGET_LABEL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads, pre-processes, and slices a UCI dataset for anomaly detection (QSVDD).

    Returns (data_train, data_valid_normal, data_test, label_test). The first three
    are (n, 8) float arrays, scaled and L2-normalized so amplitude embedding consumes
    them directly; label_test is (n_test_n + n_test_a,) with 1 marking an anomaly.
    Training and validation hold normals only.

    Supported dataset IDs:
        - 110: Yeast          (8 native features, minority classes = Anomaly)
        - 148: Statlog Shuttle (7 features padded to 8, class 1 = Normal)
        - 165: Concrete Strength (8 features, extreme quantiles = Anomaly)
        - 186: Wine Quality   (PCA to 8 features, grades 5-6 = Normal)
        - 372: HTRU2 Pulsar   (8 native features, pulsar = Anomaly)

    After the first successful fetch the raw data is written to
    .cache/uci/uci_<id>.npz so the UCI network call is never repeated,
    even across subprocesses or battery reruns.

    dataset_id == PNEUMONIAMNIST_ID (0) delegates to load_pneumoniamnist; n_test_n and
    n_test_a are ignored there, since that path always tests on the full test split, and
    normal_label picks the class trained on (n_train / n_valid = None: whole split).
    normal_label only applies to that path.
    """
    if dataset_id == PNEUMONIAMNIST_ID:
        return load_pneumoniamnist(
            n_train=n_train, n_valid=n_valid, seed=seed, normal_label=normal_label
        )

    if seed is not None:
        np.random.seed(seed)

    x_raw, y_raw = _load_raw(dataset_id)

    # ==============================================================
    # BINARIZATION AND QUANTUM STATE PREPARATION LOGIC
    # ==============================================================

    if dataset_id == 110:
        # Yeast: majority classes (CYT, NUC, MIT) = Normal (0)
        # minority classes (POX, ERL, VAC, etc.) = Anomaly (1)
        # y_raw comes back as an object array from cache; flatten to 1-D
        y_col = y_raw[:, 0] if y_raw.ndim > 1 else y_raw
        normal_classes = {"CYT", "NUC", "MIT"}
        ysb = np.array([0 if v in normal_classes else 1 for v in y_col])

        scaler = MinMaxScaler()
        x_processed = scaler.fit_transform(x_raw)

    elif dataset_id == 148:
        # Shuttle: class 1 = Normal (0), everything else = Anomaly (1)
        y_col = y_raw[:, 0] if y_raw.ndim > 1 else y_raw
        ysb = np.where(y_col.astype(float) == 1, 0, 1)

        # Scale → pad 7 features to 8 for 3-qubit amplitude embedding
        scaler = MinMaxScaler()
        x_scaled = scaler.fit_transform(x_raw)
        x_processed = np.pad(x_scaled, ((0, 0), (0, 1)), mode="constant", constant_values=0)

    elif dataset_id == 165:
        # Concrete Compressive Strength: continuous target
        # Bottom 10% and top 10% of strength values = Anomaly (1)
        y_col = y_raw[:, 0].astype(float) if y_raw.ndim > 1 else y_raw.astype(float)
        lower_bound = np.quantile(y_col, 0.10)
        upper_bound = np.quantile(y_col, 0.90)
        ysb = np.where((y_col <= lower_bound) | (y_col >= upper_bound), 1, 0)

        scaler = MinMaxScaler()
        x_processed = scaler.fit_transform(x_raw)

    else:
        raise ValueError(
            f"Unsupported dataset ID: {dataset_id}. "
            "Supported IDs: 0 (PneumoniaMNIST), 110 (Yeast), 148 (Shuttle), 165 (Concrete), "
            "186 (Wine Quality), 372 (Pulsar Stars)."
        )

    # 1. L2 normalisation (Amplitude Embedding requires unit-norm vectors)
    norms = np.linalg.norm(x_processed, axis=1, keepdims=True)
    # Guard against zero-norm rows after scaling
    norms[norms == 0] = 1e-10
    x_data = x_processed / norms

    # 2. Index separation by class
    idx_normal = np.where(ysb == 0)[0]
    idx_anomaly = np.where(ysb == 1)[0]

    np.random.shuffle(idx_normal)
    np.random.shuffle(idx_anomaly)

    # 3. Safe slicing
    # Training: normal data only
    data_train = x_data[idx_normal[:n_train]]

    # Validation: normal data only (for Optuna / proxy search)
    data_valid_normal = x_data[idx_normal[n_train : n_train + n_valid]]

    # Final test: mixture of normal and anomalies
    test_n_idx = idx_normal[n_train + n_valid : n_train + n_valid + n_test_n]
    test_a_idx = idx_anomaly[:n_test_a]
    indices_test = np.concatenate([test_n_idx, test_a_idx])
    np.random.shuffle(indices_test)

    data_test = x_data[indices_test]
    label_test = ysb[indices_test]

    print(
        f"Dataset prepared — Train: {len(data_train)} | "
        f"Validation: {len(data_valid_normal)} | Test: {len(data_test)}"
    )

    return data_train, data_valid_normal, data_test, label_test
