"""Classical Deep SVDD baseline (Q5 since 2026-11-10), in PyTorch.

Built to avoid the trivial solutions of Ruff et al., "Deep One-Class Classification"
(ICML 2018), and to match the QSVDD protocol:

- no bias term anywhere and no BatchNorm (a bias, or BatchNorm's shift, lets the network
  map every input to the centre, Ruff et al. Prop. 2); `assert_bias_free` checks it;
- input: the same L2-normalised vectors the circuit amplitude-embeds (16x16 or 8x8);
- centre: "zero" (c = 0, the setting Ruff et al. warn against, as in the original QSVDD
  paper) or "data" (mean output of the initial network over the training set, components
  with |c_i| < eps pushed to +-eps), fixed during training;
- the same optimiser budget as QSVDD (Adam, 500 steps of 32 images drawn with replacement)
  and the final step as the reported model: no early stopping, no anomaly labels.

Deterministic on CPU for a given seed. This replaces the Keras encoder of Q5, which had
convolution biases with c = 0 (it collapsed: up to 92 % of the test scores exactly zero)
and could not be seeded.
"""

import numpy as np

from engine.qsvdd.config import BATCH_SIZE, DSVDD_LR, DSVDD_WEIGHT_DECAY, STEPS

CENTER_EPS = 1e-6   # Ruff et al. use 0.1 on their output scale; outputs here are ~1e-2


def _torch():
    import torch

    torch.use_deterministic_algorithms(True)
    return torch


def build_encoder(side, latent_dim, channels=(8, 4), kernel=5):
    """conv-LeakyReLU-maxpool twice, then a linear map to latent_dim; every layer bias-free."""
    torch = _torch()
    nn = torch.nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.side = side
            self.conv1 = nn.Conv2d(1, channels[0], kernel, padding=kernel // 2, bias=False)
            self.conv2 = nn.Conv2d(channels[0], channels[1], kernel, padding=kernel // 2, bias=False)
            self.fc = nn.Linear(channels[1] * (side // 4) ** 2, latent_dim, bias=False)
            self.pool = nn.MaxPool2d(2)
            self.act = nn.LeakyReLU(0.1)

        def forward(self, x):
            x = x.view(-1, 1, self.side, self.side)
            x = self.pool(self.act(self.conv1(x)))
            x = self.pool(self.act(self.conv2(x)))
            return self.fc(x.flatten(1))

    return Encoder()


def assert_bias_free(model):
    names = [n for n, _ in model.named_parameters() if "bias" in n]
    assert not names, f"DSVDD encoder has bias parameters: {names}"
    from torch import nn

    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())


def _latents(model, X):
    torch = _torch()
    with torch.no_grad():
        return model(torch.as_tensor(X, dtype=torch.float32)).numpy().astype(float)


def train_dsvdd(X_train, X_test, latent_dim, side, center_mode="data", seed=0, steps=STEPS,
                batch_size=BATCH_SIZE, lr=DSVDD_LR, weight_decay=DSVDD_WEIGHT_DECAY):
    """Train one Deep SVDD; returns a dict with the test scores at step 0 and at the last step,
    the centre, the loss history and collapse diagnostics. X_* are already L2-normalised."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = build_encoder(side, latent_dim)
    assert_bias_free(model)
    n_params = int(sum(p.numel() for p in model.parameters()))

    z_train0 = _latents(model, X_train)
    if center_mode == "data":
        c = z_train0.mean(axis=0)
        small = np.abs(c) < CENTER_EPS
        c[small] = np.where(c[small] < 0, -CENTER_EPS, CENTER_EPS)
    elif center_mode == "zero":
        c = np.zeros(latent_dim)
    else:
        raise ValueError(f"center_mode must be 'zero' or 'data', got {center_mode!r}")
    z_test0 = _latents(model, X_test)
    scores_init = ((z_test0 - c) ** 2).sum(axis=1)

    c_t = torch.as_tensor(c, dtype=torch.float32)
    Xt = torch.as_tensor(X_train, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses = []
    for _ in range(steps):
        idx = torch.as_tensor(rng.randint(0, len(X_train), size=batch_size))
        loss = ((model(Xt[idx]) - c_t) ** 2).sum(dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    z_test = _latents(model, X_test)
    scores = ((z_test - c) ** 2).sum(axis=1)
    trace = lambda z: float(np.trace(np.atleast_2d(np.cov(z, rowvar=False))))
    return dict(
        scores=scores, scores_init=scores_init, center=c, loss_history=losses,
        n_params=n_params,
        center_norm=float(np.linalg.norm(c)),
        latent_trace_cov=trace(z_test), latent_trace_cov_init=trace(z_test0),
        collapse_ratio=trace(z_test) / max(trace(z_test0), 1e-30),
        weight_norm=float(sum(float((p.detach() ** 2).sum()) for p in model.parameters()) ** 0.5),
        final_loss=losses[-1], init_loss=losses[0],
    )
