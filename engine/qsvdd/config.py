"""Experiment constants of the QSVDD study and the config every logged run starts from.

These are the defaults of every function in engine.qsvdd; a notebook overrides them by passing
arguments, not by editing this module.
"""

N_QUBITS = 8                 # amplitude encoding: 2**8 = 256 = 16x16 pixels
IMAGE_SIZE = 16
NUM_PARAMS_PER_CONV = 15     # SU(4) two-qubit unitary
N_PARAMS = NUM_PARAMS_PER_CONV * 5
LATENT_DIM = 9               # default latent dim, per QSVDD's own MNIST sweep optimum
# Training hyperparameters. The paper does not state lr or batch size; its reference code
# (github.com/qDNA-yonsei/QSVDD, QSVDD/qsvdd.ipynb) uses 500 steps, lr = 0.001, batch 16 and
# 600 training images (the paper says ~6000). This study uses lr = 0.01 and batch 32 on all the
# target-class images (3494); declared in notebooks/01_qsvdd.ipynb ("Diferenças em relação ao artigo").
STEPS = 500
LEARNING_RATE = 0.01         # reference code: 0.001
BATCH_SIZE = 32              # reference code: 16
SEED = 42

# --- experiment grid -------------------------------------------------------
LATENT_DIMS = [1, 3, 6, 9, 12, 15]
TRAIN_SIZES = [50, 150, 300, 600, None]   # None = the full target-class training set
NOISE_LEVELS = [0.0, 0.01, 0.02, 0.05, 0.1]
SEEDS = (0, 1, 2, 3, 4, 67, 13, 315, 26, 777)      # >= 10 seeds: results are high-variance, always report mean +/- std
EVAL_EVERY = 25              # validation-AUC checkpoint interval (early stopping)
NORMAL_LABEL = 1             # 1 = pneumonia is the one-class TARGET; see CLAUDE.md
CLASSICAL_EPOCHS = 200       # Q5 classical DSVDD baseline

# --- Q6: center ablation (data-driven center vs. the paper's c = 0) -------
CENTER_MODES = ("zero", "data")
CENTER_LATENT_DIMS = (9, 15)
CENTER_SEEDS = tuple(range(10))   # paired: same seed = same init params and minibatches

# --- reference numbers quoted next to results (see scripts/backfill_legacy.py)
UNTRAINED_BAR = 0.754        # untrained random-parameter control, 20 seeds
HARDWARE_QML_REF = 0.82      # supervised QML on real IBM hardware (Q4 reference line)

# --- 6-qubit variant (notebook 05): 8x8 features from experiment_data/ ------
FEATURES_6Q = "pneumoniamnist_224/pneumonia_emeds_64"
N_VAL_HOLDOUT = 524          # stratified validation holdout carved from train (= MedMNIST val size)
TRAIN_SIZES_6Q = [50, 150, 200, 300, 600, None]   # 200 = the QAS 6q E1 training size


def base_config(data_meta=None, **overrides):
    """Config fields shared by every QSVDD run. `overrides` win.

    data_meta is OCCData.meta (the split counts); it is merged before the overrides.
    """
    cfg = dict(
        model="qsvdd",
        dataset="pneumoniamnist",
        encoding=f"{IMAGE_SIZE}x{IMAGE_SIZE} bilinear + AmplitudeEmbedding (L2-normalized)",
        n_qubits=N_QUBITS,
        image_size=IMAGE_SIZE,
        n_params=N_PARAMS,
        latent_dim=LATENT_DIM,
        steps=STEPS,
        lr=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        seed=SEED,
        eval_every=EVAL_EVERY,
        use_data_driven_center=True,
        model_selection="best validation AUC (early stopping)",
        readout_wires=(2, 6),
        device="default.qubit",
        diff_method="backprop",
    )
    cfg.update(data_meta or {})
    cfg.update(overrides)
    return cfg
