"""Classical references for QSVDD: one-class controls, supervised ceilings, and the Keras
DSVDD of Q5 (same loss, c = 0, a small CNN encoder instead of the circuit).

The supervised ceilings label `y_train_all != normal_label` as the anomaly, the same
convention as y_test_anomaly. The Keras encoder (Q5 until 2026-11-10, superseded by
engine.qsvdd.dsvdd) is NOT reproducible from `seed`: tf.random.set_seed does not seed
Keras 3 initializers, so each call starts from different weights.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import OneClassSVM

from engine.qsvdd.config import BATCH_SIZE, CLASSICAL_EPOCHS, IMAGE_SIZE, LATENT_DIM, SEED


def l2_normalize(x):
    """Row-wise L2 normalisation, i.e. the vector the circuit's AmplitudeEmbedding sees."""
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def classical_controls(X_train_target, X_test, y_test_anomaly, X_train_all=None,
                       y_train_all=None, latent_dim=LATENT_DIM, seed=SEED, normal_label=1):
    """One-class baselines (QSVDD's real competition) + supervised information ceiling."""
    rows = {}
    c = X_train_target.mean(axis=0)
    rows["one-class: distance to class mean"] = roc_auc_score(
        y_test_anomaly, ((X_test - c) ** 2).sum(axis=1))
    idx = np.random.RandomState(seed).choice(len(X_train_target),
                                             min(800, len(X_train_target)), replace=False)
    oc = OneClassSVM(kernel="rbf", gamma="scale", nu=0.1).fit(X_train_target[idx])
    rows["one-class: OC-SVM (RBF)"] = roc_auc_score(y_test_anomaly, -oc.decision_function(X_test))
    pca = PCA(n_components=latent_dim).fit(X_train_target)
    rec = pca.inverse_transform(pca.transform(X_test))
    rows[f"one-class: PCA-{latent_dim} reconstruction error"] = roc_auc_score(
        y_test_anomaly, ((X_test - rec) ** 2).sum(axis=1))
    if X_train_all is not None:
        y_sup = (y_train_all != normal_label).astype(int)   # match y_test_anomaly convention
        for name, clf in [("logistic regression", LogisticRegression(max_iter=5000)),
                          ("random forest", RandomForestClassifier(n_estimators=300,
                                                                   random_state=seed, n_jobs=-1))]:
            clf.fit(X_train_all, y_sup)
            rows[f"SUPERVISED ceiling: {name}"] = roc_auc_score(
                y_test_anomaly, clf.predict_proba(X_test)[:, 1])
    return rows


def build_classical_encoder(latent_dim, image_size=IMAGE_SIZE):
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(image_size * image_size,))
    x = tf.keras.layers.Reshape((image_size, image_size, 1))(inputs)
    x = tf.keras.layers.Conv2D(8, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Conv2D(4, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Flatten()(x)
    outputs = tf.keras.layers.Dense(latent_dim, activation=None, use_bias=False)(x)
    return tf.keras.Model(inputs, outputs)


def train_classical_dsvdd(X_train, latent_dim, epochs=CLASSICAL_EPOCHS, lr=1e-3,
                          batch_size=BATCH_SIZE, seed=SEED, image_size=IMAGE_SIZE):
    """One minibatch step per "epoch"; raw (not L2-normalised) pixels, c = 0."""
    import tensorflow as tf

    tf.random.set_seed(seed)
    rng = np.random.RandomState(seed)
    model = build_classical_encoder(latent_dim, image_size)
    opt = tf.keras.optimizers.Adam(lr)
    X_train_tf = tf.constant(X_train, dtype=tf.float32)
    n = len(X_train)
    loss_history = []
    for _ in range(epochs):
        idx = rng.choice(n, size=min(batch_size, n), replace=False)
        xb = tf.gather(X_train_tf, idx)
        with tf.GradientTape() as tape:
            z = model(xb, training=True)
            loss = tf.reduce_mean(tf.reduce_sum(tf.square(z), axis=1))
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        loss_history.append(float(loss))
    return model, loss_history


def evaluate_classical_dsvdd(model, X_test, y_test_anomaly):
    import tensorflow as tf

    z = model(tf.constant(X_test, dtype=tf.float32), training=False).numpy()
    scores = np.sum(z ** 2, axis=1)
    return roc_auc_score(y_test_anomaly, scores), scores
