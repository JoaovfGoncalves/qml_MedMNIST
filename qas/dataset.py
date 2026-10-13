import os
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from ucimlrepo import fetch_ucirepo

# Raw UCI notebooks is cached here after the first successful fetch.
# All subsequent calls — even across subprocesses — read from disk instantly.
_CACHE_DIR = os.path.join(os.path.dirname(__file__), ".dataset_cache")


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

    Same TF bilinear resize as resize_and_flatten in qsvdd_pneumoniamnist.ipynb, so both
    pipelines amplitude-embed identical vectors.
    """
    import tensorflow as tf  # deferred: only the PneumoniaMNIST path needs it

    x = images.astype(np.float32)[..., np.newaxis] / 255.0
    x = tf.image.resize(x, (image_size, image_size), method="bilinear").numpy()
    return x.reshape(len(x), -1)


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

    normal_label=1 (default) mirrors load_pneumoniamnist_occ in qsvdd_pneumoniamnist.ipynb:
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
    normal_name = {0: "healthy", 1: "pneumonia"}[normal_label]
    print(
        f"PneumoniaMNIST prepared — normal (training) class '{normal_name}' | "
        f"Train: {len(data_train)} | Validation: {len(data_valid_normal)} | "
        f"Test: {len(data_test)} ({(label_test == 0).sum()} normal / "
        f"{(label_test == 1).sum()} anomaly)"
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

    After the first successful fetch the raw notebooks is written to
    .dataset_cache/uci_<id>.npz so the UCI network call is never repeated,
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
    # Training: normal notebooks only
    data_train = x_data[idx_normal[:n_train]]

    # Validation: normal notebooks only (for Optuna / proxy search)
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
